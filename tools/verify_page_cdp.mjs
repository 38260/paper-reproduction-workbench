#!/usr/bin/env node
/* 通用页面验收：Node 22 自带 WebSocket，直连 Chrome CDP，零依赖。

用法（Bash 里先启动一个独立的 headless Chrome 实例）：
  chrome --headless=new --no-proxy-server --remote-debugging-port=9345 \
         --user-data-dir=<unique> about:blank &
  node tools/verify_page_cdp.mjs --port 9345 --url 'http://127.0.0.1:8765/#/loss' \
       --expect '损失敏感性,情形判定,Oracle' --out 'path/to/shot.png' --full

输出 JSON：DOM 断言、JS 错误列表、截图路径。
注意：只连接 CDP，不负责启动/杀死浏览器；浏览器由调用方按 PID 收尾。
*/
import fs from 'node:fs';
import path from 'node:path';

const argv = process.argv.slice(2);
const opt = {};
for (let i = 0; i < argv.length; i++) {
  if (argv[i].startsWith('--')) {
    const k = argv[i].slice(2);
    const v = (argv[i + 1] && !argv[i + 1].startsWith('--')) ? argv[++i] : true;
    opt[k] = v;
  }
}

const port = Number(opt.port || 9345);
const url = String(opt.url || 'http://127.0.0.1:8765/#/loss');
const out = opt.out ? String(opt.out) : null;
const expects = String(opt.expect || '').split(',').map((s) => s.trim()).filter(Boolean);
const clicks = String(opt.clicks || '').split(',').map((s) => s.trim()).filter(Boolean);
const full = !!opt.full;

const ver = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
const ws = new WebSocket(ver.webSocketDebuggerUrl);
await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });

let seq = 0;
const pending = new Map();
const errors = [];
ws.onmessage = (ev) => {
  const m = JSON.parse(ev.data);
  if (m.method === 'Runtime.exceptionThrown') {
    const d = m.params.exceptionDetails;
    errors.push('exception: ' + (d.exception?.description || d.text));
  }
  if (m.method === 'Log.entryAdded' && m.params.entry.level === 'error') {
    errors.push('log: ' + m.params.entry.text);
  }
  if (m.id && pending.has(m.id)) {
    const p = pending.get(m.id);
    pending.delete(m.id);
    if (m.error) p.reject(new Error(JSON.stringify(m.error)));
    else p.resolve(m.result);
  }
};

function cmd(method, params = {}, sessionId) {
  return new Promise((resolve, reject) => {
    const id = ++seq;
    pending.set(id, { resolve, reject });
    const msg = { id, method, params };
    if (sessionId) msg.sessionId = sessionId;
    ws.send(JSON.stringify(msg));
  });
}

const { targetId } = await cmd('Target.createTarget', { url: 'about:blank' });
const { sessionId: sid } = await cmd('Target.attachToTarget', { targetId, flatten: true });
await cmd('Page.enable', {}, sid);
await cmd('Runtime.enable', {}, sid);
await cmd('Log.enable', {}, sid);
await cmd('Emulation.setDeviceMetricsOverride', {
  width: 1440, height: 900, deviceScaleFactor: 1, mobile: false,
}, sid);

await cmd('Page.navigate', { url }, sid);

async function evalJs(expression) {
  const r = await cmd('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true }, sid);
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.text);
  return r.result.value;
}

// 轮询等待 SPA 渲染完成（hash 路由 + 异步 fetch，不用固定 sleep 猜）
const t0 = Date.now();
let ready = false;
while (Date.now() - t0 < 12000) {
  try {
    ready = !!await evalJs(`!!document.querySelector('#main h1') && document.querySelector('#main').innerText.length > 200`);
  } catch (e) { /* 页面尚未就绪 */ }
  if (ready) break;
  await new Promise((r) => setTimeout(r, 250));
}
await new Promise((r) => setTimeout(r, 600));

// 可选：依次点击选择器（用于验证方向 / 噪声档切换后的数据驱动渲染）
const clicked = [];
for (const sel of clicks) {
  const ok = await evalJs(`(() => {
    const el = document.querySelector(${JSON.stringify(sel)});
    if (!el) return false;
    el.click();
    return true;
  })()`);
  clicked.push({ selector: sel, ok });
  await new Promise((r) => setTimeout(r, 900));
}

const probeRaw = await evalJs(`(() => {
  const el = document.getElementById('main');
  const t = el ? el.innerText : '';
  return JSON.stringify({
    len: t.length,
    title: document.querySelector('#main h1')?.textContent || '',
    tables: el ? el.querySelectorAll('table').length : 0,
    cards: el ? el.querySelectorAll('.card').length : 0,
    charts: el ? el.querySelectorAll('svg.chart').length : 0,
    imgs: el ? el.querySelectorAll('img').length : 0,
    hasNaN: /NaN/.test(t),
    hasUndefined: /undefined/.test(t),
    hasEmpty: /暂无数据|页面加载失败/.test(t),
    hasPlaceholder: /待复现|模拟数据/.test(t),
    text: t
  });
})()`);
const probe = JSON.parse(probeRaw);
const missing = expects.filter((s) => !probe.text.includes(s));
const report = {
  url,
  ready,
  ...probe,
  text: undefined,
  clicks: clicked,
  expect_passed: missing.length === 0,
  missing,
  js_errors: errors,
};

if (out) {
  fs.mkdirSync(path.dirname(path.resolve(out)), { recursive: true });
  const shot = await cmd('Page.captureScreenshot', { format: 'png' }, sid);
  fs.writeFileSync(out, Buffer.from(shot.data, 'base64'));
  report.screenshot = out;
  report.screenshot_bytes = fs.statSync(out).size;

  if (full) {
    const metrics = await cmd('Page.getLayoutMetrics', {}, sid);
    const h = Math.ceil(metrics.cssContentSize?.height || 900);
    const w = 1440;
    const seg = 900;
    const base = out.replace(/\.png$/i, '');
    const shots = [];
    for (let y = 0, i = 0; y < h && i < 6; y += seg, i++) {
      await evalJs(`window.scrollTo(0, ${y}); document.documentElement.style.scrollBehavior='auto'; true`);
      await new Promise((r) => setTimeout(r, 350));
      const s = await cmd('Page.captureScreenshot', {
        format: 'png', captureBeyondViewport: true,
        clip: { x: 0, y, width: w, height: Math.min(seg, h - y), scale: 1 },
      }, sid);
      const p = `${base}.seg${i}.png`;
      fs.writeFileSync(p, Buffer.from(s.data, 'base64'));
      shots.push({ file: p, y, bytes: fs.statSync(p).size });
    }
    report.sampled_frames = shots;
  }
}

console.log(JSON.stringify(report, null, 2));
ws.close();
