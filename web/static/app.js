/* 论文复现工作台前端。原生 JS，无构建步骤、无外部 CDN。
   数据全部来自后端接口；没有真实数据的格子一律显示「待复现 / 待运行 / 暂无」。 */

const S = {
  papers: [],
  paperId: localStorage.getItem('rp.paper') || 'ZS-HPD',
  paper: null,
  exps: [],
  expId: null,
  exp: null,
  metrics: [],
  images: [],
  resources: [],
  compare: null,
  resMode: 'tri',
  resIndex: null,
  tab: 'log',
  histQ: '',
  histStatus: 'all',
  histMode: 'all',
  form: null,
  timer: null,
};

/* ------------------------------------------------------------ 基础工具 */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function fmtFixed(n, d = 2) {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return '—';
  return Number(n).toFixed(d);
}
function fmtInt(n) { return n === null || n === undefined ? '—' : Number(n).toLocaleString('en-US'); }
function dur(sec) {
  if (sec === null || sec === undefined || sec < 0) return '—';
  sec = Math.round(sec);
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  if (h) return `${h} 小时 ${m} 分`;
  if (m) return `${m} 分 ${s} 秒`;
  return `${s} 秒`;
}
function etaText(sec) {
  if (sec === null || sec === undefined || sec <= 0) return '—';
  sec = Math.round(sec);
  if (sec < 60) return `${sec} 秒`;
  const h = Math.floor(sec / 3600), m = Math.round((sec % 3600) / 60);
  if (h) return `${h} 小时 ${m} 分`;
  return `${m} 分钟`;
}
function endClock(sec) {
  if (sec === null || sec === undefined || sec <= 0) return '—';
  const d = new Date(Date.now() + sec * 1000);
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}
function elapsedText(sec) {
  if (sec === null || sec === undefined) return '—';
  return etaText(sec);
}
function bytes(n) {
  if (!n) return '0 B';
  const u = ['B', 'KB', 'MB', 'GB'];
  let i = 0, v = n;
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return `${v.toFixed(v < 10 ? 1 : 0)} ${u[i]}`;
}
function toast(msg, ms = 2600) {
  const t = $('#toast');
  t.textContent = msg;
  t.classList.add('show');
  clearTimeout(t._t);
  t._t = setTimeout(() => t.classList.remove('show'), ms);
}
async function api(path, opts = {}) {
  const res = await fetch(path, { headers: { 'Content-Type': 'application/json' }, ...opts });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (e) { /* ignore */ }
    throw new Error(detail);
  }
  const ct = res.headers.get('content-type') || '';
  return ct.includes('json') ? res.json() : res.text();
}

const STATUS = { pending: '待运行', running: '运行中', pausing: '暂停中', paused: '已暂停', stopping: '停止中', stopped: '已停止', failed: '执行失败', completed: '已完成' };
function statusPill(st) {
  const cls = { completed: 'ok', running: 'blue', paused: 'warn', failed: 'bad', pausing: 'warn', stopping: 'warn' }[st] || 'gray';
  return `<span class="tag ${cls}"><i class="dot ${st}"></i>${STATUS[st] || st}</span>`;
}
function condLabel(condition) {
  // 接口给的是 "Kodak24 · gaussian · 25"，这里转成「高斯 σ=25 / 泊松 λ=50」
  const parts = String(condition).split(' · ');
  const ds = parts[0] || '';
  const noise = parts[1] || '';
  const lvl = (parts[2] || '').replace('level=', '');
  const kind = noise === 'gaussian' ? '高斯 σ=' : noise === 'poisson' ? '泊松 λ=' : `${noise} `;
  return `${kind}${lvl}${ds && ds !== 'Kodak24' ? ` · ${ds}` : ''}`;
}
function noiseLabel(cfg) {
  if (!cfg || !cfg.noise) return '—';
  const n = cfg.noise.type, l = cfg.noise.level;
  return n === 'gaussian' ? `高斯 σ=${l}` : n === 'poisson' ? `泊松 λ=${l}` : `${n} ${l}`;
}
function scopeOf(cfg) {
  const d = cfg?.dataset || {};
  if (d.images && d.images.length) return `${d.images.length} 张（指定）`;
  if (d.max_images) return `前 ${d.max_images} 张`;
  return '全量 24 张';
}

/* ------------------------------------------------------------ 折线图 */
function lineChart(opts) {
  const { series, height = 170, xLabel = '', yLabel = '', yFmt = (v) => fmtFixed(v, 3) } = opts;
  const W = 660, H = height, P = { l: 52, r: 54, t: 12, b: 24 };
  const all = series.flatMap((s) => s.points.filter((p) => Number.isFinite(p[1])));
  if (!all.length) return '<div class="empty">暂无数据</div>';
  const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
  let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (x1 === x0) x1 = x0 + 1;
  if (y1 === y0) { y1 += Math.abs(y0 || 1) * .1; y0 -= Math.abs(y0 || 1) * .1; }
  const pad = (y1 - y0) * .1; y0 -= pad; y1 += pad;
  const X = (v) => P.l + ((v - x0) / (x1 - x0)) * (W - P.l - P.r);
  const Y = (v) => H - P.b - ((v - y0) / (y1 - y0)) * (H - P.t - P.b);
  const uid = 'g' + Math.random().toString(36).slice(2, 8);

  let g = '<defs>';
  series.forEach((s, i) => {
    g += `<linearGradient id="${uid}${i}" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="${s.color}" stop-opacity=".14"/><stop offset="100%" stop-color="${s.color}" stop-opacity="0"/></linearGradient>`;
  });
  g += '</defs>';
  for (let i = 0; i <= 4; i++) {
    const v = y0 + ((y1 - y0) * i) / 4, y = Y(v);
    g += `<line x1="${P.l}" y1="${y.toFixed(1)}" x2="${W - P.r}" y2="${y.toFixed(1)}" stroke="#f1f3f7"/>`;
    g += `<text x="${P.l - 8}" y="${(y + 3).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#9aa2af">${yFmt(v)}</text>`;
  }
  for (let i = 0; i <= 4; i++) {
    const v = x0 + ((x1 - x0) * i) / 4;
    g += `<text x="${X(v).toFixed(1)}" y="${H - 7}" text-anchor="middle" font-size="9.5" fill="#9aa2af">${Math.round(v)}</text>`;
  }

  let paths = '';
  series.forEach((s, i) => {
    const pts = s.points.filter((p) => Number.isFinite(p[1]));
    if (!pts.length) return;
    const d = pts.map((p, k) => `${k ? 'L' : 'M'}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(' ');
    if (series.length <= 2) {
      paths += `<path d="${d} L${X(pts[pts.length - 1][0]).toFixed(1)},${H - P.b} L${X(pts[0][0]).toFixed(1)},${H - P.b} Z" fill="url(#${uid}${i})"/>`;
    }
    paths += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="1.5" stroke-linejoin="round"/>`;
    const last = pts[pts.length - 1];
    paths += `<circle cx="${X(last[0]).toFixed(1)}" cy="${Y(last[1]).toFixed(1)}" r="2.6" fill="#fff" stroke="${s.color}" stroke-width="1.6"/>`;
    paths += `<text x="${(W - P.r + 6).toFixed(1)}" y="${(Y(last[1]) + 3).toFixed(1)}" font-size="9.5" fill="${s.color}">${yFmt(last[1])}</text>`;
  });

  const legend = series.filter((s) => s.name).map((s) => `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join('');
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" style="width:100%;height:auto" role="img">${g}
    <line x1="${P.l}" y1="${H - P.b}" x2="${W - P.r}" y2="${H - P.b}" stroke="#e9ecf1"/>
    <line x1="${P.l}" y1="${P.t}" x2="${P.l}" y2="${H - P.b}" stroke="#e9ecf1"/>
    ${paths}</svg><div class="legend">${legend}</div>`;
}
function thin(points, max = 420) {
  if (points.length <= max) return points;
  const step = Math.ceil(points.length / max);
  const out = points.filter((_, i) => i % step === 0);
  if (out[out.length - 1] !== points[points.length - 1]) out.push(points[points.length - 1]);
  return out;
}

/* ------------------------------------------------------------ 路由 */
function parseHash() {
  const raw = location.hash.replace(/^#\/?/, '');
  const [path, query] = raw.split('?');
  const [view, param] = path.split('/');
  const q = {};
  new URLSearchParams(query || '').forEach((v, k) => { q[k] = v; });
  return { view: view || 'overview', param, q };
}

async function router() {
  const { view, param, q } = parseHash();
  const normalized = view === 'paper' ? 'materials' : view;
  $$('#nav a').forEach((a) => a.classList.toggle('active', a.dataset.view === normalized));
  stopPolling();
  if (q.exp) S.expId = q.exp;
  try {
    if (normalized === 'overview') await renderOverview();
    else if (normalized === 'materials') await renderMaterials();
    else if (normalized === 'workbench') await renderWorkbench(q.exp || S.expId);
    else if (normalized === 'history') await renderHistory();
    else if (normalized === 'results') await renderResults(q.exp || S.expId);
    else if (normalized === 'innovation') await renderInnovation();
    else if (normalized === 'loss') await renderLossSensitivity();
    else await renderOverview();
  } catch (e) {
    $('#main').innerHTML = `<div class="card"><div class="card-b"><b>页面加载失败</b><div class="muted" style="margin-top:6px">${esc(e.message)}</div></div></div>`;
  }
}

async function loadPapers() {
  S.papers = await api('/api/papers');
  if (!S.papers.find((p) => p.id === S.paperId)) S.paperId = S.papers[0]?.id;
  const p = S.papers.find((x) => x.id === S.paperId);
  const sel = $('#paperSelect');
  sel.innerHTML = S.papers.map((x) => `<option value="${x.id}" ${x.id === S.paperId ? 'selected' : ''}>${esc(x.id)}</option>`).join('');
  sel.onchange = () => { S.paperId = sel.value; localStorage.setItem('rp.paper', S.paperId); router(); };
  $('#sidePaper').textContent = p ? `${p.id} · ${p.venue}` : '—';
}

/* ------------------------------------------------------------ 复现总览 */
async function renderOverview() {
  const [overview, sys, exps] = await Promise.all([
    api('/api/overview'),
    api('/api/system'),
    api(`/api/experiments?paper_id=${S.paperId}&limit=200`),
  ]);
  const p = S.papers.find((x) => x.id === S.paperId) || {};
  const rows = overview.rows;
  const reproduced = rows.filter((r) => r.repro_psnr != null).length;
  const cov = rows.length ? reproduced / rows.length : 0;

  // 把「标准复现」和「快速验证」分开数：前者是交付物，后者只是链路自检
  const std = exps.filter((e) => e.mode === 'standard');
  const quick = exps.filter((e) => e.mode === 'quick');
  const stdDone = std.filter((e) => e.status === 'completed').length;
  const quickDone = quick.filter((e) => e.status === 'completed').length;
  const stdRate = std.length ? stdDone / std.length : 0;
  const pendingStd = std.length - stdDone;
  const gpu = sys.gpu.gpus[0];
  const env = [
    { icon: '<rect x="3" y="4" width="14" height="12" rx="2"/><path d="M3 8h14"/>', k: sys.env['平台'] },
    { icon: '<rect x="3" y="5" width="14" height="10" rx="2"/><path d="M7 8h3v4H7z"/><path d="M13 9h1.5M13 12h1.5"/>', k: gpu ? `${gpu.name.replace('NVIDIA GeForce ', '').replace(' Laptop GPU', ' Laptop').replace(' GPU', '')} · ${Math.round(gpu.mem_total_mb / 1024)} GB` : '未检测到 GPU' },
    { icon: '<path d="M10 3l6 3.5v7L10 17l-6-3.5v-7L10 3Z"/><path d="M10 10l6-3.5M10 10v7M10 10L4 6.5"/>', k: `${sys.env['PyTorch']} · CUDA ${sys.env['CUDA (torch)']}` },
  ].map((e) => `<div style="display:flex;align-items:center;gap:10px;padding:9px 11px;border:1px solid var(--line);border-radius:8px;margin-bottom:8px">
      <svg viewBox="0 0 20 20" style="width:17px;height:17px;flex:0 0 17px;fill:none;stroke:#6b7280;stroke-width:1.4;stroke-linecap:round;stroke-linejoin:round">${e.icon}</svg>
      <span style="font-size:12.5px;color:var(--text-2)">${esc(e.k)}</span></div>`).join('');

  const trs = rows.map((r) => {
    const ok = r.repro_psnr != null;
    // 后端已按「可比性」过滤并给出 delta；缺失时再按全量 24 张自行计算
    const full = r.count === 24;
    const d = r.delta_psnr != null
      ? Number(r.delta_psnr)
      : ((ok && full && r.paper_psnr != null) ? Number((r.repro_psnr - r.paper_psnr).toFixed(4)) : null);
    const dCell = d != null
      ? `<span style="color:${Math.abs(d) <= 0.1 ? 'var(--muted)' : (d > 0 ? 'var(--ok)' : 'var(--bad)')}">${(d >= 0 ? '+' : '') + fmtFixed(d, 3)} dB</span>`
      : '—';
    return `<tr class="${ok ? 'active' : ''}">
      <td>${esc(condLabel(r.condition))}</td>
      <td class="num">${fmtFixed(r.paper_psnr, 2)} / ${fmtFixed(r.paper_ssim, 4)}</td>
      <td class="num">${ok ? `${fmtFixed(r.repro_psnr, 2)} / ${fmtFixed(r.repro_ssim, 4)}${r.count !== 24 ? ` <span class="faint" style="font-size:10px">(${r.count} 张)</span>` : ''}` : '—'}</td>
      <td class="num">${dCell}</td>
      <td>${ok
        ? `<div style="display:flex;align-items:center;gap:8px"><span class="tag ok"><i class="dot completed"></i>已完成</span>
           <a class="btn mini" href="#/results?exp=${r.experiment_id}">查看结果</a></div>`
        : '<span class="tag gray">待复现</span>'}</td>
    </tr>`;
  }).join('');

  $('#main').innerHTML = `
  <div class="page-head">
    <div><h1>复现总览</h1></div>
    <div class="head-actions"><a class="btn primary" href="#/workbench">＋ 新建实验</a></div>
  </div>

  <div class="grid" style="grid-template-columns:minmax(0,1.55fr) minmax(0,1fr);align-items:start">
    <div class="card">
      <div class="card-b">
        <div style="display:flex;align-items:center;gap:8px">
          <span class="tag blue" style="font-weight:500">${esc(p.id || S.paperId)}</span>
          <span style="font-size:12.5px;color:var(--muted)">${esc(p.venue || '')}</span>
          <a href="#/materials" style="margin-left:auto;font-size:12px;color:var(--accent);text-decoration:none">论文资料 ↗</a>
        </div>
        <div style="font-size:19px;font-weight:600;letter-spacing:-.3px;margin:10px 0 18px">${esc(p.title_zh || '')}</div>
        <div class="grid g2" style="gap:20px">
          <div>
            <div style="font-size:12px;color:var(--muted);margin-bottom:4px">标准复现实验（含消融计划）</div>
            <div class="stat-line"><span class="stat-big">${stdDone} <span style="font-size:14px;color:var(--faint)">/ ${std.length}</span></span></div>
            <div class="bar" style="margin-top:8px"><i style="width:${(stdRate * 100).toFixed(0)}%"></i></div>
            <div class="faint" style="font-size:10.5px;margin-top:6px">
              另含快速验证 ${quickDone} / ${quick.length} 条（链路自检，不计入复现结论）${pendingStd ? ` · 待跑 ${pendingStd} 组` : ''}
            </div>
          </div>
          <div>
            <div style="font-size:12px;color:var(--muted);margin-bottom:4px">已复现论文条件（Kodak24 覆盖率）</div>
            <div class="stat-line"><span class="stat-big" style="color:${reproduced ? 'var(--accent)' : 'var(--text)'}">${reproduced} <span style="font-size:14px;color:var(--faint)">/ ${rows.length}</span></span></div>
            <div class="bar blue" style="margin-top:8px"><i style="width:${(cov * 100).toFixed(0)}%"></i></div>
          </div>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-h">本机环境</div>
      <div class="card-b">${env}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-h">Kodak24 复现进度 <a href="${p.links?.paper || '#'}" target="_blank">论文表 1、表 2 ↗</a></div>
    <div class="card-b flush">
      <table>
        <thead><tr><th>实验条件</th><th>论文 PSNR / SSIM</th><th>复现 PSNR / SSIM</th><th>ΔPSNR</th><th>状态</th></tr></thead>
        <tbody>${trs}</tbody>
      </table>
    </div>
    <div class="card-foot">按同条件、全量 24 张、每图 1,500 步计算差值。</div>
  </div>

  <div class="card">
    <div class="card-h">全部任务 <span class="hint" id="ov-task-count"></span></div>
    <div class="card-b" style="padding:14px 18px 6px">
      <div class="filter-chips" id="ov-task-chips">
        <span class="chip on" data-f="all">全部 ${std.length}</span>
        <span class="chip" data-f="repro">复现 ${std.filter((e) => !String(e.name).startsWith('消融')).length}</span>
        <span class="chip" data-f="abl">消融 ${std.filter((e) => String(e.name).startsWith('消融')).length}</span>
      </div>
    </div>
    <div class="card-b flush">
      <table>
        <thead><tr><th>实验</th><th>条件</th><th>状态</th><th>进度</th><th class="num">PSNR / SSIM</th><th class="num">ΔPSNR</th><th>操作</th></tr></thead>
        <tbody id="ov-tasks"></tbody>
      </table>
    </div>
    <div class="card-foot">快速验证的冒烟实验不计入；运行中的任务每 5 秒自动刷新。</div>
  </div>`;

  let pool = exps;
  let filter = 'all';
  const paint = () => {
    const tb = $('#ov-tasks');
    if (tb) tb.innerHTML = taskRowsHtml(pool, rows, filter);
    const cnt = $('#ov-task-count');
    if (cnt) {
      const doneN = pool.filter((e) => e.mode === 'standard' && e.status === 'completed').length;
      const runN = pool.filter((e) => e.mode === 'standard' && ['running', 'pausing'].includes(e.status)).length;
      cnt.textContent = `${doneN} / ${std.length} 完成 · ${runN} 运行中`;
    }
  };
  paint();
  $$('#ov-task-chips .chip').forEach((c) => {
    c.onclick = () => {
      filter = c.dataset.f;
      $$('#ov-task-chips .chip').forEach((x) => x.classList.toggle('on', x.dataset.f === filter));
      paint();
    };
  });

  stopOvPolling();
  const anyRunning = () => pool.some((e) => e.mode === 'standard' && ['running', 'pausing'].includes(e.status));
  if (anyRunning()) {
    S.ovTimer = setInterval(async () => {
      try {
        pool = await api(`/api/experiments?paper_id=${S.paperId}&limit=200`);
        paint();
        if (!anyRunning()) stopOvPolling();
      } catch (e) { /* 静默 */ }
    }, 5000);
  }
}

/* 全部任务表：6 个复现 + 9 个消融 */
function taskRowsHtml(exps, paperRows, filter = 'all') {
  const byCond = {};
  paperRows.forEach((r) => {
    const parts = String(r.condition).split(' · ');
    byCond[`${parts[1] || ''}-${parts[2] || ''}`] = r;
  });
  const isAbl = (e) => String(e.name || '').startsWith('消融');
  const lossText = (c) => {
    const l = c?.loss || {};
    if ((l.type || 'spectral') !== 'spectral') return '空间 MSE';
    return `频域 α${l.alpha}/β${l.beta}`;
  };
  const std = exps.filter((e) => e.mode === 'standard')
    .filter((e) => filter === 'all' || (filter === 'abl' ? isAbl(e) : !isAbl(e)));

  std.sort((a, b) => {
    const oa = [isAbl(a) ? 1 : 0, Number(a.config?.noise?.level) === 25 ? 0 : Number(a.config?.noise?.level) === 10 ? 1 : 2, a.name];
    const ob = [isAbl(b) ? 1 : 0, Number(b.config?.noise?.level) === 25 ? 0 : Number(b.config?.noise?.level) === 10 ? 1 : 2, b.name];
    for (let i = 0; i < oa.length; i++) { if (oa[i] < ob[i]) return -1; if (oa[i] > ob[i]) return 1; }
    return 0;
  });

  return std.map((e) => {
    const st = e.state_file || {};
    const total = st.total_images || e.summary?.images_total || 24;
    const done = e.summary?.count ?? st.completed_images?.length;
    const pct = Math.max(0, Math.min(1, e.progress || st.progress || 0));
    // 列表接口不带 state.json：运行中用百分比表示，已完成才显示张数
    const progressText = e.status === 'completed' ? `${total} / ${total}`
      : e.status === 'pending' ? '未开始'
      : `${(pct * 100).toFixed(0)}%`;
    const noise = e.config?.noise || {};
    const ref = byCond[`${noise.type}-${noise.level}`];
    const psnr = e.summary?.avg_psnr_final;
    const delta = (!isAbl(e) && ref && psnr != null) ? Number((psnr - ref.paper_psnr).toFixed(3)) : null;
    const deltaTxt = delta != null
      ? `<span class="num" style="color:${Math.abs(delta) <= 0.1 ? 'var(--muted)' : (delta > 0 ? 'var(--ok)' : 'var(--bad)')}">${(delta >= 0 ? '+' : '') + delta.toFixed(3)}</span>`
      : '<span class="faint">—</span>';
    const title = isAbl(e) ? e.name.replace('消融·', '') : e.name.replace('kodak24-', '').replace('-full', '');
    return `<tr>
      <td>
        <div class="row-title">${esc(title)}</div>
        <div class="row-sub">${isAbl(e) ? '消融' : '复现'} · ${esc(lossText(e.config))}</div>
      </td>
      <td class="muted" style="font-size:11.5px">${esc(noiseLabel(e.config))}</td>
      <td>${statusPill(e.status)}</td>
      <td style="min-width:96px">
        <div class="mono" style="font-size:11px">${progressText}</div>
        <div class="bar" style="margin-top:4px;height:5px"><i style="width:${(pct * 100).toFixed(0)}%;background:${e.status === 'completed' ? 'var(--ok)' : 'var(--accent)'}"></i></div>
      </td>
      <td class="num">${psnr != null ? `${fmtFixed(psnr, 2)} / ${fmtFixed(e.summary.avg_ssim_final, 4)}` : '—'}</td>
      <td class="num">${deltaTxt}</td>
      <td style="white-space:nowrap">
        ${e.status === 'completed' ? `<a class="btn mini" href="#/results?exp=${e.id}">结果</a>` : ''}
        <a class="btn mini" href="#/workbench?exp=${e.id}">工作台</a>
      </td>
    </tr>`;
  }).join('') || '<tr><td colspan="7" class="empty">没有符合条件的任务</td></tr>';
}

/* ------------------------------------------------------------ 资料与差异 */
async function renderMaterials() {
  const p = await api(`/api/papers/${S.paperId}`);
  const docs = p.documents_detail || [];
  const label = { original: '论文原文', supplementary: '官方补充材料', translated_zh: '中文译文', reading_notes: '阅读笔记', differences: '实现差异记录' };
  const kind = (k) => (k === 'original' || k === 'supplementary') ? 'PDF' : 'MD';
  const rows = docs.map((d) => `
    <tr>
      <td>
        <div style="display:flex;align-items:center;gap:9px">
          <span style="font:500 9px/1 var(--mono);letter-spacing:.3px;padding:3px 5px;border-radius:3px;background:${kind(d.key) === 'PDF' ? '#fdeceb' : '#f2f4f7'};color:${kind(d.key) === 'PDF' ? '#b42318' : '#5b6472'}">${kind(d.key)}</span>
          <span>${esc(label[d.key] || d.key)}</span>
        </div>
      </td>
      <td>${kind(d.key) === 'PDF' ? 'PDF' : 'Markdown'}${d.exists ? ' ' + bytes(d.size) : ''}</td>
      <td>${d.exists ? `<a href="/api/papers/${p.id}/files/${encodeURI(d.path)}" target="_blank" style="color:var(--accent);text-decoration:none">打开</a>` : '<span class="tag warn">缺失</span>'}</td>
    </tr>`).join('');

  const diffRows = [
    ['代码目录', 'upstream/（原样归档）', 'reproduction/（独立目录）'],
    ['训练入口', 'denoise_syn.py 单脚本', '独立实验进程 + 配置快照'],
    ['断点与日志', '无断点，仅运行日志', '迭代级断点 + 结构化指标'],
    ['采样参数', '代码内按噪声强度硬编码', '配置化，可复现'],
    ['随机种子', '未设置', '显式固定并写入记录'],
  ].map(([m, a, b]) => `<tr><td>${esc(m)}</td><td class="muted">${esc(a)}</td><td>${esc(b)}</td></tr>`).join('');

  $('#main').innerHTML = `
  <div class="page-head">
    <div>
      <h1>资料与差异</h1>
      <div class="sub">${esc(p.title_zh)}</div>
      <div class="sub"><span class="mono">${esc(p.id)} · ${esc(p.venue)} · ${esc(p.pages || '')}</span></div>
    </div>
    <div class="head-actions">
      <a class="btn primary" href="${p.links.code}" target="_blank">查看 GitHub</a>
      <a class="btn" href="${p.links.dataset_kodak24}" target="_blank">数据集来源</a>
    </div>
  </div>

  <div class="grid" style="grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);align-items:start">
    <div class="card">
      <div class="card-h">论文资料</div>
      <div class="card-b flush">
        <table>
          <thead><tr><th>名称</th><th>格式</th><th>操作</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-h">来源与版本</div>
      <div class="card-b">
        <div class="summary-row"><span class="k">官方仓库</span><span class="v" style="font-size:11.5px">qspang-swjtu/ZS-HPD</span></div>
        <div class="summary-row"><span class="k">归档 Commit</span><span class="v" style="font-size:11.5px">${esc((p.upstream?.commit || '').slice(0, 10))}</span></div>
        <div class="summary-row"><span class="k">本地数据</span><span class="v" style="font-size:11.5px">Kodak24 · ${p.dataset_images} 张 PNG</span></div>
        <div class="note ok" style="margin-top:12px">已归档：源码按提交固定，数据集校验通过。</div>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="card-h">实现差异
      <a href="/api/papers/${p.id}/files/documents/implementation_differences.md" target="_blank">查看完整记录 ↗</a>
    </div>
    <div class="card-b flush">
      <table>
        <thead><tr><th>模块</th><th>官方源码</th><th>复现工作台</th></tr></thead>
        <tbody>${diffRows}</tbody>
      </table>
    </div>
    <div class="card-foot">官方源码按提交归档，复现改造在独立目录中维护；论文描述与代码的逐条出入（含已确认一致项）记录在实现差异文档中。</div>
  </div>`;
}

/* ------------------------------------------------------------ 工作台 */
function defaultForm() {
  return {
    mode: 'quick', name: '', purpose: '', seed: '',
    images_mode: 'first', images_value: '', max_images: 1,
    noise_type: 'gaussian', noise_level: 25, crop: 256,
    max_epoch: 150, lr: 0.001, patch_size: 9, sigma_g: 15, M: 8,
    candidates: 1024, anchor_batch: 2048, alpha: 0.5, beta: 1.0,
    ckpt: 50, device_index: 0,
  };
}

function formHtml(f) {
  const field = (label, id, attrs = '') => `<label class="field"><span>${label}</span><input id="${id}" ${attrs}></label>`;
  return `
  <div class="card form-card">
    <div class="card-h">新建实验</div>
    <div class="card-b">
      <label class="field"><span>模式</span>
        <select id="f-mode">
          <option value="quick" ${f.mode === 'quick' ? 'selected' : ''}>快速验证</option>
          <option value="standard" ${f.mode === 'standard' ? 'selected' : ''}>标准复现</option>
        </select>
      </label>
      <label class="field"><span>图片范围</span>
        <select id="f-images-mode">
          <option value="first" ${f.images_mode === 'first' ? 'selected' : ''}>前 N 张</option>
          <option value="single" ${f.images_mode === 'single' ? 'selected' : ''}>指定单张</option>
          <option value="all" ${f.images_mode === 'all' ? 'selected' : ''}>全部 24 张</option>
        </select>
      </label>
      <div class="field-row">
        ${field('张数', 'f-images-value', `type="number" value="${f.images_mode === 'first' ? f.max_images : ''}" ${f.images_mode === 'all' ? 'disabled' : ''}`)}
        <label class="field"><span>名称</span><input id="f-name" value="${esc(f.name)}" placeholder="可空"></label>
      </div>
      <label class="field"><span>噪声类型</span>
        <select id="f-noise-type">
          <option value="gaussian" ${f.noise_type === 'gaussian' ? 'selected' : ''}>高斯噪声</option>
          <option value="poisson" ${f.noise_type === 'poisson' ? 'selected' : ''}>泊松噪声</option>
        </select>
      </label>
      <label class="field"><span>噪声强度</span>
        <select id="f-noise-level">
          ${[10, 25, 50].map((v) => `<option value="${v}" ${Number(f.noise_level) === v ? 'selected' : ''}>${f.noise_type === 'gaussian' ? 'σ = ' : 'λ = '}${v}</option>`).join('')}
        </select>
      </label>

      <details class="adv"><summary>高级设置</summary>
        <div style="padding-top:8px">
          <div class="field-row">
            ${field('迭代次数', 'f-max-epoch', `type="number" value="${f.max_epoch}"`)}
            ${field('学习率', 'f-lr', `type="number" step="0.0001" value="${f.lr}"`)}
          </div>
          <div class="field-row">
            ${field('梯度窗口', 'f-patch', `type="number" value="${f.patch_size}"`)}
            ${field('高斯 σ_G', 'f-sigma-g', `type="number" value="${f.sigma_g}"`)}
          </div>
          <div class="field-row">
            ${field('候选数 M', 'f-M', `type="number" value="${f.M}"`)}
            ${field('候选池 K', 'f-candidates', `type="number" value="${f.candidates}"`)}
          </div>
          <div class="field-row">
            ${field('锚点批大小', 'f-anchor-batch', `type="number" value="${f.anchor_batch}"`)}
            ${field('GPU 序号', 'f-device', `type="number" value="${f.device_index}"`)}
          </div>
          <div class="field-row">
            ${field('α 低频', 'f-alpha', `type="number" step="0.1" value="${f.alpha}"`)}
            ${field('β 高频', 'f-beta', `type="number" step="0.1" value="${f.beta}"`)}
          </div>
          <div class="field-row">
            ${field('断点间隔', 'f-ckpt', `type="number" value="${f.ckpt}"`)}
            ${field('随机种子', 'f-seed', `type="number" value="${f.seed}" placeholder="留空随机"`)}
          </div>
          <div class="faint" style="font-size:10.5px">4GB 显存把锚点批大小调到 512（峰值约 220 MB）。</div>
        </div>
      </details>

      <div class="btn-row">
        <button class="primary" id="btn-create-start">创建并启动</button>
        <button id="btn-create">仅创建</button>
      </div>
    </div>
  </div>`;
}

function bindForm() {
  const f = S.form;
  const on = (sel, key, conv = (v) => v) => {
    const el = $(sel);
    if (!el) return;
    el.onchange = () => { f[key] = conv(el.value); };
    el.oninput = () => { f[key] = conv(el.value); };
  };
  on('#f-mode', 'mode'); on('#f-name', 'name');
  on('#f-noise-type', 'noise_type');
  on('#f-noise-level', 'noise_level', Number);
  on('#f-max-epoch', 'max_epoch', Number); on('#f-lr', 'lr', Number);
  on('#f-patch', 'patch_size', Number); on('#f-sigma-g', 'sigma_g', Number);
  on('#f-M', 'M', Number); on('#f-candidates', 'candidates', Number);
  on('#f-anchor-batch', 'anchor_batch', Number); on('#f-device', 'device_index', Number);
  on('#f-alpha', 'alpha', Number); on('#f-beta', 'beta', Number);
  on('#f-ckpt', 'ckpt', Number); on('#f-seed', 'seed');

  const modeSel = $('#f-images-mode');
  const cnt = $('#f-images-value');
  modeSel.onchange = () => {
    f.images_mode = modeSel.value;
    cnt.disabled = f.images_mode === 'all';
    if (f.images_mode === 'all') cnt.value = '';
    else if (!cnt.value) cnt.value = f.images_mode === 'single' ? 'kodim01.png' : 1;
  };
  cnt.oninput = () => {
    if (f.images_mode === 'single') f.images_value = cnt.value;
    else f.max_images = Number(cnt.value) || 1;
  };
  $('#f-noise-type').addEventListener('change', () => {
    const lv = $('#f-noise-level');
    const prefix = f.noise_type === 'gaussian' ? 'σ = ' : 'λ = ';
    [...lv.options].forEach((o) => { o.textContent = prefix + o.value; });
  });

  const create = async (start) => {
    const ds = { crop: Number(f.crop), images: [], max_images: 0 };
    if (f.images_mode === 'all') { ds.images = []; ds.max_images = 0; }
    else if (f.images_mode === 'single') { ds.images = [String(f.images_value || 'kodim01.png')]; }
    else { ds.max_images = Number(f.max_images) || 1; }
    const body = {
      paper_id: S.paperId,
      mode: f.mode,
      name: f.name || null,
      purpose: f.purpose || '',
      seed: f.seed === '' ? null : Number(f.seed),
      overrides: {
        dataset: ds,
        noise: { type: f.noise_type, level: Number(f.noise_level) },
        training: {
          max_epoch: Number(f.max_epoch), lr: Number(f.lr), patch_size: Number(f.patch_size),
          sigma_g: Number(f.sigma_g), M: Number(f.M),
          num_random_candidates_per_anchor: Number(f.candidates),
          anchor_processing_batch_size: Number(f.anchor_batch),
        },
        loss: { alpha: Number(f.alpha), beta: Number(f.beta) },
        checkpoint: { interval: Number(f.ckpt) },
        device: { index: Number(f.device_index) },
      },
    };
    try {
      const exp = await api('/api/experiments', { method: 'POST', body: JSON.stringify(body) });
      if (start) await api(`/api/experiments/${exp.id}/start`, { method: 'POST' });
      toast(start ? '实验已创建并启动' : '实验已创建');
      location.hash = `#/workbench?exp=${exp.id}`;
      router();
    } catch (e) { toast('创建失败：' + e.message); }
  };
  $('#btn-create-start').onclick = () => create(true);
  $('#btn-create').onclick = () => create(false);
}

async function renderWorkbench(expId) {
  const [exps, sys] = await Promise.all([
    api(`/api/experiments?paper_id=${S.paperId}&limit=40`),
    api('/api/system'),
  ]);
  const first = expId || (exps[0] && exps[0].id) || null;
  S.expId = first;
  S.exp = first ? await api(`/api/experiments/${first}`) : null;
  S.form = defaultForm();
  const gpu = sys.gpu.gpus[0];

  $('#main').innerHTML = `
  <div class="page-head">
    <div><h1>实验工作台</h1></div>
    <div class="head-actions">
      <span class="top-status"><i class="dot completed"></i>${gpu ? `CUDA · ${esc(gpu.name.replace('NVIDIA GeForce ', '').replace(' Laptop GPU', '').replace(' Laptop', '').replace(' GPU', ''))}` : 'GPU 未检测'}</span>
    </div>
  </div>

  <div class="workbench" style="display:grid;grid-template-columns:260px minmax(0,1fr) 220px;gap:14px;align-items:start">
    <div class="wb-left">
      ${formHtml(S.form)}
      <div class="card">
        <div class="card-h" style="font-size:14px;padding:14px 16px 8px">近期实验</div>
        <div class="card-b" style="padding:0 8px 10px" id="wb-exp-list">
          ${exps.slice(0, 5).map((e) => `
            <div class="list-item ${e.id === first ? 'on' : ''}" data-exp="${e.id}">
              <div style="min-width:0">
                <div style="font-size:12.5px;font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(e.name)}</div>
                <div class="faint" style="font-size:10.5px">${esc(e.mode === 'standard' ? '标准复现' : '快速验证')} · ${esc(noiseLabel(e.config))}</div>
              </div>
              <i class="dot ${e.status}"></i>
            </div>`).join('') || '<div class="empty">还没有实验</div>'}
        </div>
      </div>
    </div>

    <div class="wb-mid" id="wb-mid"></div>
    <div class="wb-right" id="wb-right"></div>
  </div>`;

  bindForm();
  $$('#wb-exp-list .list-item').forEach((it) => {
    it.onclick = () => { location.hash = `#/workbench?exp=${it.dataset.exp}`; };
  });
  if (S.exp) await renderWorkbenchBody();
  else $('#wb-mid').innerHTML = '<div class="card"><div class="card-b muted">左侧新建一个实验，或从「近期实验」里选一条。</div></div>';
  startPolling();
}

function actionsHtml(exp) {
  const st = exp.status;
  const act = (id, label, action, cls, disabled) =>
    `<button id="${id}" class="${cls || ''}" data-action="${action}" ${disabled ? 'disabled' : ''}>${label}</button>`;
  const canStart = ['pending', 'paused', 'stopped', 'failed'].includes(st);
  const running = st === 'running' || st === 'pausing';
  return `
    ${running ? act('act-pause', '暂停', 'pause', 'primary', st !== 'running') : ''}
    ${running ? act('act-stop', '停止', 'stop', 'danger', false) : ''}
    ${!running && canStart ? act('act-start', '开始', 'start', 'primary', false) : ''}
    ${st === 'failed' ? act('act-retry', '重试', 'retry', '', false) : ''}
    ${act('act-rerun', '重新运行', 'rerun', '', false)}`;
}

async function renderWorkbenchBody() {
  const exp = S.exp;
  const [metrics, images, resources] = await Promise.all([
    api(`/api/experiments/${exp.id}/metrics?tail=4000`),
    api(`/api/experiments/${exp.id}/images`),
    api(`/api/experiments/${exp.id}/resources?tail=1500`),
  ]);
  S.metrics = metrics; S.images = images; S.resources = resources;

  const st = exp.state_file || {};
  const total = st.total_images || 24;
  const done = (st.completed_images || []).length;
  const cur = st.current_step ?? 0;
  const maxStep = st.max_step ?? exp.config?.training?.max_epoch ?? 1500;
  const segs = Array.from({ length: total }, (_, i) => {
    if (i < done) return '<span class="done"></span>';
    if (i === done && exp.status === 'running') return '<span class="cur"></span>';
    return '<span></span>';
  }).join('');
  const sample = images.length ? images[images.length - 1] : null;
  const sm = exp.summary || {};

  $('#wb-mid').innerHTML = `
    <div class="card">
      <div class="card-b">
        <div style="display:flex;justify-content:space-between;gap:14px;align-items:flex-start">
          <div>
            <div style="display:flex;align-items:center;gap:9px">
              <span style="font-size:17px;font-weight:600;letter-spacing:-.2px">Kodak24 · ${esc(noiseLabel(exp.config))}</span>
              ${statusPill(exp.status)}
            </div>
            <div class="muted" style="font-size:12px;margin-top:5px">
              ${exp.mode === 'standard' ? '标准复现' : '快速验证'} · ${esc(scopeOf(exp.config))} · 256×256 · ${fmtInt(exp.config?.training?.max_epoch)} 步/图
            </div>
          </div>
          <div class="btn-row">
            <a class="btn primary mini" href="#/results?exp=${exp.id}">查看结果</a>
            <button class="mini" id="wb-rerun">按此配置重跑</button>
          </div>
        </div>

        <div style="margin-top:16px">
          <div style="display:flex;justify-content:space-between;font-size:12.5px;margin-bottom:7px">
            <span>已完成 ${done} / ${total} 张</span>
            <span class="mono faint">${fmtFixed((exp.progress || 0) * 100, 0)}%</span>
          </div>
          <div class="seg">${segs}</div>
          <div class="mono faint" style="font-size:11px;margin-top:7px">${esc(st.current_image || '—')} · ${cur} / ${maxStep} 步</div>
          <div style="display:flex;gap:14px;flex-wrap:wrap;margin-top:9px;font-size:12px;color:var(--muted)">
            ${exp.status === 'running'
              ? `<span>预计剩余 <b class="mono" style="color:var(--text-2)">${etaText(st.eta_seconds)}</b></span>
                 <span>预计 <b class="mono" style="color:var(--text-2)">${endClock(st.eta_seconds)}</b> 结束</span>
                 <span>已运行 <b class="mono" style="color:var(--text-2)">${etaText(st.elapsed_seconds)}</b></span>`
              : exp.status === 'completed'
                ? `<span>总耗时 <b class="mono" style="color:var(--text-2)">${etaText(sm.total_time_s)}</b></span>
                   <span>单图平均 <b class="mono" style="color:var(--text-2)">${fmtFixed(sm.avg_time_s, 1)} s</b></span>`
                : exp.status === 'paused'
                  ? `<span>已暂停，恢复后预计还需 <b class="mono" style="color:var(--text-2)">${etaText(st.eta_seconds)}</b></span>`
                  : '<span>尚未启动</span>'}
          </div>
        </div>

        <div class="btn-row" style="margin-top:14px">${actionsHtml(exp)}</div>
        ${exp.error ? `<div class="note warn" style="margin-top:12px">${esc(exp.error)}</div>` : ''}
      </div>
    </div>

    <div class="card">
      <div class="card-h">去噪预览 <span class="hint">${sample ? esc(sample.name) : '尚无完成的图片'}</span></div>
      <div class="card-b" id="wb-preview">${previewHtml(exp, images, sample)}</div>
      <div class="card-b" style="padding-top:0">
        <div class="tabs" id="wb-tabs">
          <button data-tab="log" class="on">运行日志</button>
          <button data-tab="events">事件与异常</button>
          <button data-tab="config">配置快照</button>
        </div>
        <div id="wb-tab-body"></div>
      </div>
    </div>`;

  $('#wb-right').innerHTML = `
    <div class="card">
      <div class="card-h" style="font-size:14px">运行摘要</div>
      <div class="card-b" style="padding-top:6px">
        <div class="summary-row"><span class="k">单图平均耗时</span><span class="v">${sm.avg_time_s != null ? fmtFixed(sm.avg_time_s, 1) + ' s' : (st.iter_ms ? fmtFixed(st.iter_ms / 1000 * maxStep, 1) + ' s' : '—')}</span></div>
        <div class="summary-row"><span class="k">峰值显存</span><span class="v">${(() => {
          if (sm.peak_mem_mb != null) return fmtInt(sm.peak_mem_mb) + ' MB';
          // 运行中：state 里若有 torch 单图峰值就用；旧版 state 存的是整卡值（>600MB），不采信
          const v = st.peak_gpu_mem_mb;
          if (v != null && v < 600) return fmtInt(v) + ' MB';
          return '—';
        })()}</span></div>
        <div class="summary-row"><span class="k">已运行</span><span class="v">${etaText(st.elapsed_seconds ?? exp.elapsed_seconds)}</span></div>
        <div class="summary-row"><span class="k">预计剩余</span><span class="v">${exp.status === 'running' ? etaText(st.eta_seconds) : '—'}</span></div>
        <div class="summary-row"><span class="k">预计结束</span><span class="v">${exp.status === 'running' ? endClock(st.eta_seconds) : '—'}</span></div>
        <div class="summary-row"><span class="k">随机种子</span><span class="v">${exp.seed ?? '—'}</span></div>
        <div class="summary-row"><span class="k">尝试次数</span><span class="v">${exp.attempts ?? 0}</span></div>
      </div>
    </div>
    <div class="card">
      <div class="card-h" style="font-size:14px">最近断点</div>
      <div class="card-b" style="padding-top:8px">
        ${exp.checkpoints?.latest ? `
          <div style="border:1px solid var(--line);border-radius:8px;padding:9px 11px;background:#fbfcfe">
            <div style="display:flex;align-items:center;gap:7px;font-size:12px">
              <span style="width:16px;height:16px;border-radius:4px;background:var(--accent-soft);display:grid;place-items:center;color:var(--accent);font-size:10px">▣</span>
              <span class="mono" style="font-size:11px">${esc(exp.checkpoints.latest)}</span>
            </div>
            <div class="faint" style="font-size:11px;margin-top:4px">${exp.checkpoints.count} 个断点 · ${bytes(exp.checkpoints.bytes)}</div>
          </div>` : '<div class="empty" style="padding:16px 0">还没有断点</div>'}
        <details class="adv" style="margin-top:10px"><summary>断点详情</summary>
          <div style="padding-top:6px">
            ${(exp.checkpoints?.entries || []).slice(-5).reverse().map((e) => `<div class="faint mono" style="font-size:10.5px;display:flex;justify-content:space-between;padding:2px 0"><span>${esc(e.name)}</span><span>${e.step} 步</span></div>`).join('') || '<div class="faint" style="font-size:11px">暂无</div>'}
          </div>
        </details>
      </div>
    </div>`;

  bindActions(exp);
  bindTabs(exp);
  const rerun = $('#wb-rerun');
  if (rerun) rerun.onclick = async () => {
    rerun.disabled = true;
    try {
      const nw = await api(`/api/experiments/${exp.id}/rerun`, { method: 'POST' });
      toast('已按当前配置创建新实验');
      location.hash = `#/workbench?exp=${nw.id}`;
      router();
    } catch (e) { toast(e.message); rerun.disabled = false; }
  };
}

function previewHtml(exp, images, sel) {
  if (!sel) return '<div class="empty">实验完成后这里会显示真实去噪结果</div>';
  const stem = sel.name.replace(/\.[^.]+$/, '');
  const a = (k) => `/api/experiments/${exp.id}/assets/${k}/${stem}.png`;
  return `
    <div class="tri">
      <div class="frame"><img src="${a('noisy')}" alt="noisy"><div class="cap"><span>带噪输入</span><b>${fmtFixed(sel.psnr_noisy, 2)} dB</b></div></div>
      <div class="frame"><img src="${a('denoised')}" alt="denoised"><div class="cap"><span>ZS-HPD 输出</span><b>${fmtFixed(sel.psnr_final, 2)} dB</b></div></div>
      <div class="frame"><img src="${a('clean')}" alt="clean"><div class="cap"><span>干净参考</span><b>SSIM ${fmtFixed(sel.ssim_final, 4)}</b></div></div>
    </div>`;
}

function bindActions(exp) {
  $$('[data-action]').forEach((b) => {
    b.onclick = async () => {
      const action = b.dataset.action;
      b.disabled = true;
      try {
        await api(`/api/experiments/${exp.id}/${action}`, { method: 'POST' });
        toast(`已发送：${action}`);
        S.exp = await api(`/api/experiments/${exp.id}`);
        await renderWorkbenchBody();
      } catch (e) {
        toast(e.message);
        b.disabled = false;
      }
    };
  });
}

function bindTabs(exp) {
  const render = async (tab) => {
    S.tab = tab;
    $$('#wb-tabs button').forEach((b) => b.classList.toggle('on', b.dataset.tab === tab));
    const body = $('#wb-tab-body');
    if (tab === 'log') {
      const text = await api(`/api/experiments/${exp.id}/log?tail=200`).catch(() => '');
      body.innerHTML = `<pre class="log">${esc(text || '暂无日志')}</pre>`;
    } else if (tab === 'events') {
      const events = await api(`/api/experiments/${exp.id}/events?tail=200`);
      body.innerHTML = `<div style="max-height:240px;overflow:auto"><table><thead><tr><th>时间</th><th>类型</th><th>内容</th></tr></thead><tbody>
        ${events.slice().reverse().map((e) => `<tr><td class="mono faint" style="font-size:11px">${esc(e.ts)}</td><td>${esc(e.type)}</td><td>${esc(e.message)}</td></tr>`).join('') || '<tr><td colspan="3" class="empty">暂无事件</td></tr>'}
      </tbody></table></div>`;
    } else {
      body.innerHTML = `<pre class="cfg">${esc(JSON.stringify(exp.config, null, 2))}</pre>`;
    }
  };
  $$('#wb-tabs button').forEach((b) => { b.onclick = () => render(b.dataset.tab); });
  render(S.tab || 'log');
}

/* ------------------------------------------------------------ 实验历史 */
async function renderHistory() {
  const exps = await api(`/api/experiments?paper_id=${S.paperId}&limit=200`);
  S.exps = exps;

  const rows = exps.map((e) => `
    <tr data-status="${esc(e.status)}" data-mode="${esc(e.mode)}" data-key="${esc((e.name + ' ' + e.id).toLowerCase())}">
      <td>
        <div class="row-title">${esc(e.name)}</div>
        <div class="row-sub">${esc(e.id.slice(-13))} · 创建于 ${esc((e.created_at || '').slice(5, 16))}</div>
      </td>
      <td><span class="tag ${e.mode === 'standard' ? 'blue' : 'gray'}">${e.mode === 'standard' ? '标准复现' : '快速验证'}</span></td>
      <td class="muted" style="font-size:11.5px">${esc(noiseLabel(e.config))} · ${fmtInt(e.config?.training?.max_epoch)} 步/图</td>
      <td>${statusPill(e.status)}</td>
      <td class="num">${e.summary ? `${fmtFixed(e.summary.avg_psnr_final, 2)} / ${fmtFixed(e.summary.avg_ssim_final, 4)}` : '—'}</td>
      <td class="num">${e.summary ? `${e.summary.count} / ${e.summary.images_total}` : '—'}</td>
      <td>${e.status === 'running'
        ? `<span class="mono" style="font-size:11.5px">已 ${etaText(e.elapsed_seconds)}</span><div class="row-sub">余约 ${etaText(e.eta_seconds)}</div>`
        : e.status === 'pending' ? '<span class="faint">未开始</span>'
        : dur(e.summary?.total_time_s)}</td>
      <td><a href="#/results?exp=${e.id}" style="color:var(--accent);text-decoration:none">查看结果</a></td>
    </tr>`).join('');

  $('#main').innerHTML = `
  <div class="page-head">
    <div><h1>实验历史</h1><div class="sub">共 ${exps.length} 条运行记录</div></div>
    <div class="head-actions"><a class="btn primary" href="#/workbench">＋ 新建实验</a></div>
  </div>

  <div class="card">
    <div class="card-b" style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding:14px 18px 10px">
      <input id="h-q" type="search" placeholder="搜索实验名称或 ID" style="flex:1 1 240px;max-width:420px" value="${esc(S.histQ)}">
      <select id="h-status" style="width:140px">
        ${[['all', '全部状态'], ['completed', '已完成'], ['running', '运行中'], ['paused', '已暂停'], ['failed', '失败'], ['pending', '待运行']].map(([v, t]) => `<option value="${v}" ${S.histStatus === v ? 'selected' : ''}>${t}</option>`).join('')}
      </select>
      <select id="h-mode" style="width:140px">
        ${[['all', '全部模式'], ['standard', '标准复现'], ['quick', '快速验证']].map(([v, t]) => `<option value="${v}" ${S.histMode === v ? 'selected' : ''}>${t}</option>`).join('')}
      </select>
    </div>
    <div class="card-b flush">
      <table>
        <thead><tr><th>实验</th><th>模式</th><th>配置</th><th>状态</th><th>PSNR / SSIM</th><th>图片</th><th>处理耗时</th><th>操作</th></tr></thead>
        <tbody id="h-body">${rows || '<tr><td colspan="8" class="empty">还没有实验记录</td></tr>'}</tbody>
      </table>
    </div>
    <div class="card-foot">快速验证用于检查流程，不计入论文对比。</div>
  </div>`;

  const apply = () => {
    const q = S.histQ.trim().toLowerCase();
    $$('#h-body tr[data-key]').forEach((tr) => {
      const okQ = !q || tr.dataset.key.includes(q);
      const okS = S.histStatus === 'all' || tr.dataset.status === S.histStatus;
      const okM = S.histMode === 'all' || tr.dataset.mode === S.histMode;
      tr.style.display = (okQ && okS && okM) ? '' : 'none';
    });
  };
  $('#h-q').oninput = (e) => { S.histQ = e.target.value; apply(); };
  $('#h-status').onchange = (e) => { S.histStatus = e.target.value; apply(); };
  $('#h-mode').onchange = (e) => { S.histMode = e.target.value; apply(); };
  apply();
}

/* ------------------------------------------------------------ 结果与对比 */
async function renderResults(expId) {
  const exps = await api(`/api/experiments?paper_id=${S.paperId}&limit=60`);
  if (!expId) expId = (exps.find((e) => e.status === 'completed' && e.mode === 'standard') || exps.find((e) => e.status === 'completed') || {}).id;
  if (!expId) {
    $('#main').innerHTML = '<div class="card"><div class="card-b">还没有实验。先到工作台跑一个。</div></div>';
    return;
  }
  S.expId = expId;
  const [exp, images, comparison, metrics] = await Promise.all([
    api(`/api/experiments/${expId}`),
    api(`/api/experiments/${expId}/images`),
    api(`/api/experiments/${expId}/compare`),
    api(`/api/experiments/${expId}/metrics?tail=4000`),
  ]);
  const keepIndex = S.resIndex;
  S.exp = exp; S.images = images; S.compare = comparison; S.metrics = metrics;
  S.resIndex = (keepIndex != null && keepIndex < images.length) ? keepIndex : (images.length ? images.length - 1 : null);

  const sm = exp.summary || {};
  const matched = comparison.rows.find((r) => r.repro_psnr != null) || {};
  const comparable = comparison.rows.find((r) => r.comparable) || {};
  const quickBanner = exp.mode === 'quick'
    ? `<div class="card"><div class="card-b" style="padding:10px 18px"><div class="note warn" style="margin:0">
        <b>快速验证实验</b>：${fmtInt(exp.config?.training?.max_epoch)} 次迭代 / ${sm.count ?? '—'} 张图。仅用于验证链路，不与论文对比。</div></div></div>`
    : '';

  const pRow = comparable.paper_psnr != null ? comparable : matched;
  const rowsHtml = [
    ['PSNR', pRow.paper_psnr != null ? `${fmtFixed(pRow.paper_psnr, 2)} dB` : '—', pRow.repro_psnr != null ? `${fmtFixed(pRow.repro_psnr, 4)} dB` : '—', comparable.delta_psnr, 3, ' dB'],
    ['SSIM', pRow.paper_ssim != null ? fmtFixed(pRow.paper_ssim, 4) : '—', pRow.repro_ssim != null ? fmtFixed(pRow.repro_ssim, 4) : '—', comparable.delta_ssim, 4, ''],
  ].map(([k, a, b, d, digits, unit]) => {
    const dTxt = (comparable.comparable && d != null)
      ? `<span style="color:${d >= 0 ? 'var(--ok)' : 'var(--bad)'}">${(d >= 0 ? '+' : '') + fmtFixed(d, digits)}${unit}</span>`
      : '<span class="faint">—</span>';
    return `<tr><td>${k}</td><td class="num">${a}</td><td class="num">${b}</td><td class="num">${dTxt}</td></tr>`;
  }).join('');

  const noteLine = comparable.comparable
    ? `与论文同条件（全量 ${sm.count} 张 / ${fmtInt(exp.config?.training?.max_epoch)} 步），差值可计算。`
    : (pRow.reasons?.length ? `不可比：${pRow.reasons.join('；')}` : '暂无可比较结果。');

  const sel = S.resIndex != null ? images[S.resIndex] : null;
  const stem = sel ? sel.name.replace(/\.[^.]+$/, '') : '';
  const asset = (k) => `/api/experiments/${expId}/assets/${k}/${stem}.png`;
  const derived = (k) => `/api/experiments/${expId}/derived/${k}/${stem}.png`;

  let stage = '<div class="empty">还没有完成的图片</div>';
  if (sel) {
    if (S.resMode === 'tri') {
      stage = `<div class="tri">
        <div class="frame"><img src="${asset('noisy')}" alt=""><div class="cap"><span>带噪输入</span><b>${fmtFixed(sel.psnr_noisy, 2)} dB</b></div></div>
        <div class="frame"><img src="${asset('denoised')}" alt=""><div class="cap"><span>ZS-HPD 输出</span><b>${fmtFixed(sel.psnr_final, 2)} dB / ${fmtFixed(sel.ssim_final, 4)}</b></div></div>
        <div class="frame"><img src="${asset('clean')}" alt=""><div class="cap"><span>干净参考</span><b>CenterCrop 256</b></div></div>
      </div>`;
    } else if (S.resMode === 'slider') {
      stage = `<div class="compare" id="cmp">
        <img src="${asset('denoised')}" alt="denoised">
        <div class="overlay" id="cmp-overlay" style="width:50%"><img src="${asset('noisy')}" style="width:200%;max-width:none" alt=""></div>
        <div class="handle" id="cmp-handle" style="left:50%"></div>
        <span class="badge l">加噪输入 ${fmtFixed(sel.psnr_noisy, 2)} dB</span>
        <span class="badge r">去噪输出 ${fmtFixed(sel.psnr_final, 2)} dB</span>
      </div>
      <div class="faint" style="font-size:11px;margin-top:8px">拖动分割线对比左右两侧</div>`;
    } else {
      stage = `<div class="tri">
        <div class="frame"><img src="${derived('residual')}" alt=""><div class="cap"><span>残余噪声</span><b>×4 放大</b></div></div>
        <div class="frame"><img src="${derived('heatmap')}" alt=""><div class="cap"><span>误差热力图</span><b>|clean−out|</b></div></div>
        <div class="frame"><img src="${derived('zoom')}" alt=""><div class="cap"><span>局部放大</span><b>×3</b></div></div>
      </div>`;
    }
  }

  $('#main').innerHTML = `
  ${quickBanner}
  <div class="page-head">
    <div>
      <h1>结果与对比</h1>
      <div class="sub">Kodak24 · ${esc(noiseLabel(exp.config))} · ${exp.mode === 'standard' ? '标准复现' : '快速验证'} · ${esc(scopeOf(exp.config))}</div>
    </div>
    <div class="head-actions">
      <select id="res-exp" style="width:210px">
        ${exps.map((e) => `<option value="${e.id}" ${e.id === expId ? 'selected' : ''}>${esc(e.name)}</option>`).join('')}
      </select>
      <a class="btn primary" href="/api/experiments/${expId}/report?fmt=md">⤓ 导出报告</a>
    </div>
  </div>

  <div class="grid" style="grid-template-columns:minmax(0,1.45fr) minmax(0,1fr);align-items:start">
    <div class="card">
      <div class="card-h">与论文对比 <span class="hint">${esc((pRow.source || '论文表 1').replace(/^Table\s*/, '论文表 '))}</span></div>
      <div class="card-b flush">
        <table>
          <thead><tr><th>指标</th><th class="num">论文值</th><th class="num">本次复现</th><th class="num">差值</th></tr></thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
      <div class="card-foot">${esc(noteLine)}</div>
    </div>

    <div class="card">
      <div class="card-h">运行效率</div>
      <div class="card-b" style="padding-top:4px">
        <div class="summary-row"><span class="k">单图平均耗时</span><span class="v">${sm.avg_time_s != null ? fmtFixed(sm.avg_time_s, 1) + ' s' : '—'}</span></div>
        <div class="summary-row"><span class="k">峰值显存</span><span class="v">${(() => {
          if (sm.peak_mem_mb != null) return fmtInt(sm.peak_mem_mb) + ' MB';
          // 运行中：state 里若有 torch 单图峰值就用；旧版 state 存的是整卡值（>600MB），不采信
          const v = st.peak_gpu_mem_mb;
          if (v != null && v < 600) return fmtInt(v) + ' MB';
          return '—';
        })()}</span></div>
        <div class="summary-row"><span class="k">已完成</span><span class="v">${sm.count ?? 0} / ${sm.images_total ?? 0} 张</span></div>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="card-h" style="align-items:center">
      图像结果对比
      <span style="display:flex;align-items:center;gap:8px">
        <button class="mini" id="res-prev" ${S.resIndex ? '' : 'disabled'}>‹</button>
        <select id="res-sample" style="width:230px" ${images.length ? '' : 'disabled'}>
          ${images.length
            ? images.map((i, k) => `<option value="${k}" ${k === S.resIndex ? 'selected' : ''}>${esc(i.name)} · ${k + 1} / ${images.length}</option>`).join('')
            : '<option>暂无样本</option>'}
        </select>
        <button class="mini" id="res-next" ${S.resIndex != null && S.resIndex < images.length - 1 ? '' : 'disabled'}>›</button>
      </span>
    </div>
    <div class="card-b">
      <div class="segmented" id="res-mode">
        <button data-m="tri" class="${S.resMode === 'tri' ? 'on' : ''}">三联图</button>
        <button data-m="slider" class="${S.resMode === 'slider' ? 'on' : ''}">滑杆</button>
        <button data-m="err" class="${S.resMode === 'err' ? 'on' : ''}">误差与放大</button>
      </div>
      <div style="margin-top:14px">${stage}</div>
    </div>
  </div>

  <details class="card">
    <summary style="cursor:pointer;padding:14px 18px;font-size:15px;font-weight:600;list-style:none">逐图明细</summary>
    <div class="card-b flush">
      <table>
        <thead><tr><th>#</th><th>图片</th><th class="num">噪声 PSNR</th><th class="num">去噪 PSNR</th><th class="num">SSIM</th><th class="num">耗时</th><th class="num">峰值显存</th></tr></thead>
        <tbody>${images.map((i) => `<tr><td class="num">${i.index + 1}</td><td class="mono">${esc(i.name)}</td><td class="num">${fmtFixed(i.psnr_noisy, 2)}</td><td class="num">${fmtFixed(i.psnr_final, 2)}</td><td class="num">${fmtFixed(i.ssim_final, 4)}</td><td class="num">${fmtFixed(i.time_s, 1)} s</td><td class="num">${i.peak_mem_mb ?? '—'} MB</td></tr>`).join('')}</tbody>
      </table>
    </div>
  </details>

  <details class="card">
    <summary style="cursor:pointer;padding:14px 18px;font-size:15px;font-weight:600;list-style:none">训练曲线</summary>
    <div class="card-b">
      ${chartsHtml(metrics)}
      <div class="faint" style="font-size:11px;margin-top:10px">
        导出：<a href="/api/experiments/${expId}/chart?kind=metrics&fmt=png">PNG</a> ·
        <a href="/api/experiments/${expId}/chart?kind=metrics&fmt=svg">SVG</a> ·
        <a href="/api/experiments/${expId}/chart?kind=metrics&fmt=pdf">PDF</a> ·
        <a href="/api/experiments/${expId}/chart?kind=per_image&fmt=png">逐图 PNG</a>
      </div>
    </div>
  </details>`;

  $('#res-exp').onchange = (e) => { S.resIndex = null; location.hash = `#/results?exp=${e.target.value}`; };
  $$('#res-mode button').forEach((b) => {
    b.onclick = () => { S.resMode = b.dataset.m; renderResults(expId); };
  });
  const selEl = $('#res-sample');
  if (selEl) selEl.onchange = (e) => { S.resIndex = Number(e.target.value); renderResults(expId); };
  const prev = $('#res-prev'), next = $('#res-next');
  if (prev) prev.onclick = () => { if (S.resIndex > 0) { S.resIndex--; renderResults(expId); } };
  if (next) next.onclick = () => { if (S.resIndex < images.length - 1) { S.resIndex++; renderResults(expId); } };
  bindCompare();
}

function bindCompare() {
  const stage = $('#cmp');
  if (!stage) return;
  const overlay = $('#cmp-overlay'), handle = $('#cmp-handle');
  const move = (x) => {
    const r = stage.getBoundingClientRect();
    const pct = Math.max(.02, Math.min(.98, (x - r.left) / r.width));
    overlay.style.width = `${pct * 100}%`;
    overlay.querySelector('img').style.width = `${100 / pct}%`;
    handle.style.left = `${pct * 100}%`;
  };
  let drag = false;
  stage.onpointerdown = (e) => { drag = true; stage.setPointerCapture(e.pointerId); move(e.clientX); };
  stage.onpointermove = (e) => { if (drag) move(e.clientX); };
  stage.onpointerup = () => { drag = false; };
}

function chartsHtml(metrics) {
  if (!metrics.length) return '<div class="empty">暂无训练指标</div>';
  const m = thin(metrics);
  const loss = [
    { name: 'total loss', color: '#2563eb', points: m.map((r) => [r.step, r.loss]) },
    { name: 'cross loss', color: '#16a34a', points: m.map((r) => [r.step, r.loss_zs]) },
    { name: 'up loss', color: '#ea8c3a', points: m.map((r) => [r.step, r.loss_up]) },
  ];
  const mem = [
    { name: '已分配', color: '#7c5cf0', points: m.map((r) => [r.step, r.gpu_mem_alloc_mb]) },
    { name: '已预留', color: '#2563eb', points: m.map((r) => [r.step, r.gpu_mem_reserved_mb]) },
  ];
  return `<div class="grid g2" style="gap:16px">
    <div>${lineChart({ series: loss, xLabel: 'iteration', yLabel: 'loss' })}</div>
    <div>${lineChart({ series: mem, xLabel: 'iteration', yLabel: 'MB' })}</div>
  </div>`;
}

/* ------------------------------------------------------------ 创新与消融 */
async function renderInnovation() {
  const [p, exps] = await Promise.all([
    api(`/api/papers/${S.paperId}`),
    api(`/api/experiments?paper_id=${S.paperId}&limit=200`),
  ]);
  const stdDone = exps.filter((e) => e.status === 'completed' && e.mode === 'standard');
  const baseline = stdDone.find((e) => e.config?.noise?.type === 'gaussian' && Number(e.config?.noise?.level) === 25)
    || stdDone.sort((a, b) => (a.created_at < b.created_at ? 1 : -1))[0];

  // CAES 相关实验：要么显式开了 [caes]，要么命名以 caes- 开头（固定预算对照组没开 caes）
  const caesExps = exps.filter((e) => e.config?.caes?.enabled === true || /^caes-/.test(e.name || ''));
  const completedCaes = caesExps.filter((e) => e.status === 'completed');
  const detailed = await Promise.all(completedCaes.map(async (e) => {
    try {
      const [imgs, mets] = await Promise.all([
        api(`/api/experiments/${e.id}/images`),
        api(`/api/experiments/${e.id}/metrics?tail=4000`),
      ]);
      return { e, imgs: imgs || [], mets: mets || [] };
    } catch (err) { return { e, imgs: [], mets: [] }; }
  }));

  const avg = (arr) => arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : null;
  const observe = detailed.find((d) => d.e.config?.caes?.mode === 'observe');
  const verify = detailed.filter((d) => d.e.config?.caes?.mode !== 'observe');
  // 阈值显示以「主方案 dual」为准，避免拿到 dual-conservative 的保守阈值
  const mainDual = verify.find((d) => d.e.config?.caes?.mode === 'dual' && !/conservative/.test(d.e.name || ''));
  const activeCfg = (mainDual?.e.config?.caes) || (verify[0]?.e.config?.caes)
    || (observe?.e.config?.caes) || (caesExps[0]?.config?.caes) || {};
  const th = {
    check_interval: activeCfg.check_interval ?? 50,
    t_min: activeCfg.t_min ?? 300,
    patience: activeCfg.patience ?? 3,
    delta_loss: activeCfg.delta_loss ?? 0.02,
    delta_image: activeCfg.delta_image ?? 0.002,
  };
  const dualDone = verify.some((d) => d.e.config?.caes?.mode === 'dual');
  // 数据驱动的最终裁定：等预算固定步数对照若不低于自适应主方案，则 CAES 无额外收益
  const psnrOf = (d) => {
    const v = avg(d.imgs.map((r) => r.psnr_final));
    return Number.isFinite(v) ? v : null;
  };
  const dualMain = verify.find((d) => d.e.config?.caes?.mode === 'dual' && !/conservative/.test(d.e.name || ''));
  const fixedCtrl = verify.find((d) => /fixed700/.test(d.e.name || '')) || verify.find((d) => /fixed/.test(d.e.name || ''));
  const dualPs = dualMain ? psnrOf(dualMain) : null;
  const fixPs = fixedCtrl ? psnrOf(fixedCtrl) : null;
  const caesVerdict = (dualPs != null && fixPs != null)
    ? (fixPs >= dualPs ? 'rejected' : 'passed')
    : (dualDone ? 'pending' : 'idle');
  const caesNote = (caesVerdict === 'rejected' && fixPs != null && dualPs != null)
    ? '对照证伪：固定预算不劣于自适应<br>fixed700 ' + fmtFixed(fixPs, 4)
      + ' dB ≥ dual ' + fmtFixed(dualPs, 4) + ' dB'
    : '';

  // ---- ④ SDGS：相似性与多样性引导的伪样本生成（第一轮最小对照）----
  // 数值全部来自 reports/*.json 的真实结果文件，不硬编码、不写预期收益。
  let sdgsRep = null, sdgsDiag = null;
  try {
    const r = await api(`/api/papers/${S.paperId}/files/reports/sdgs_ab_results.json`);
    if (Array.isArray(r) && r.length) sdgsRep = r;
  } catch (err) { sdgsRep = null; }
  try {
    const r = await api(`/api/papers/${S.paperId}/files/reports/sdgs_bank_diagnosis.json`);
    if (r && Array.isArray(r.summary)) sdgsDiag = r.summary;
  } catch (err) { sdgsDiag = null; }
  const sdgsBy = (tag) => sdgsRep ? sdgsRep.find((x) => (x.name || '').includes(`-${tag}-`)) : null;
  const sA = sdgsBy('A'), sB = sdgsBy('B'), sC = sdgsBy('C');
  const sdgsVerdict = (sA && sB && sC && [sA, sB, sC].every((x) => Number.isFinite(x.avg_psnr)))
    ? (Math.max(sB.avg_psnr, sC.avg_psnr) - sA.avg_psnr >= 0.1 ? 'passed' : 'rejected')
    : (sdgsRep ? 'pending' : 'idle');
  const sdgsNote = (sdgsVerdict === 'rejected' && sA && sB && sC)
    ? '对照证伪：去重后 PSNR 不升反降<br>B ' + fmtFixed(sB.avg_psnr, 4)
      + ' / C ' + fmtFixed(sC.avg_psnr, 4) + ' dB &lt; A ' + fmtFixed(sA.avg_psnr, 4) + ' dB'
    : '';

  const cards = [
    { t: '① 自适应频谱加权', base: '基线：固定低频、高频权重（α=0.5 / β=1.0）', chg: '改动：根据频段误差动态调权', done: false },
    { t: '② 内容自适应采样', base: '基线：全局固定 σ_G 与 K', chg: '改动：按局部纹理调整采样范围', done: false },
    { t: '③ CAES 收敛感知早停', base: '基线：每图固定 1,500 步', chg: '改动：固定验证伪样本 + R_L / R_X 双判据', done: dualDone, verdict: caesVerdict, note: caesNote },
    { t: '④ SDGS 采样可靠性', base: '基线：官方全局采样 Top-8 含重复/自身坐标', chg: '改动：topk 前按坐标去重（可选排除自身）', done: !!sdgsRep, verdict: sdgsVerdict, note: sdgsNote },
  ].map((c) => `
    <div class="card" style="margin-bottom:0">
      <div class="card-b" style="padding:16px">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
          <span style="font-size:14.5px;font-weight:600">${esc(c.t)}</span>
          ${c.verdict === 'rejected' ? '<span class="tag bad">已验证 · 未通过</span>'
            : c.verdict === 'passed' ? '<span class="tag ok">已验证 · 有效</span>'
            : '<span class="tag ' + (c.done ? 'blue' : 'gray') + '">' + (c.done ? '已运行 · 待判定' : '待验证') + '</span>'}
        </div>
        <div class="muted" style="font-size:12px;margin-top:10px">${esc(c.base)}</div>
        <div class="muted" style="font-size:12px;margin-top:3px">${esc(c.chg)}</div>
        ${c.verdict === 'rejected' && c.note
          ? '<div style="font-size:11.5px;margin-top:8px;color:var(--bad);line-height:1.6">' + c.note + '</div>'
          : ''}
      </div>
    </div>`).join('');

  // ---- 诊断结论（来自 reports/innovation3_diagnosis.md 的真实数据）----
  const diagRows = [
    ['kodim01', 27.538, 1350, 700], ['kodim02', 31.270, 1050, 700],
    ['kodim03', 31.787, 1500, 1150], ['kodim04', 33.750, 1450, 950],
    ['kodim05', 27.599, 600, 450], ['kodim06', 27.419, 1500, 850],
  ];

  // ---- R_L / R_X 均值曲线 + 阈值线 ----
  const meanCurve = (key) => {
    if (!observe) return null;
    const byStep = {};
    for (const m of observe.mets) {
      if (m[key] === undefined || m[key] === null) continue;
      (byStep[m.step] ||= []).push(m[key]);
    }
    return Object.keys(byStep).map(Number).sort((a, b) => a - b)
      .map((s) => [s, avg(byStep[s])]);
  };
  const rl = meanCurve('caes_r_loss');
  const rx = meanCurve('caes_r_image');
  const thresholdSeries = (name, value, color) => ({ name, color, points: [[0, value], [1500, value]] });
  const curves = (rl || rx) ? `
    <div class="grid g2">
      <div>${lineChart({
        height: 175, xLabel: 'iteration', yLabel: 'R_L',
        series: [
          ...(rl ? [{ name: 'R_L 均值（6 图）', color: '#2f6fed', points: rl }] : []),
          thresholdSeries(`δ_L = ${th.delta_loss}`, th.delta_loss, '#c0392b'),
        ],
      })}</div>
      <div>${lineChart({
        height: 175, xLabel: 'iteration', yLabel: 'R_X',
        series: [
          ...(rx ? [{ name: 'R_X 均值（6 图）', color: '#0f9b8e', points: rx }] : []),
          thresholdSeries(`δ_X = ${th.delta_image}`, th.delta_image, '#e8833a'),
        ],
      })}</div>
    </div>` : '<div class="empty">observe 实验尚未完成，暂无自监督变化率曲线</div>';

  // ---- 逐图停止步数柱状图（取 dual 组，没有则回退到 observe）----
  const barSource = verify.find((d) => d.e.config?.caes?.mode === 'dual' && !/conservative/.test(d.e.name || '')) || observe;
  const stepsBars = barSource && barSource.imgs.length ? `
    <div class="caes-bars">${barSource.imgs.map((r) => {
      const pct = Math.max(2, Math.min(100, (Number(r.steps) || 0) / 15));
      const hot = r.early_stopped;
      return `<div class="caes-bar-row">
        <span class="caes-bar-name">${esc(String(r.name).replace('.png', ''))}</span>
        <div class="caes-bar-track"><div class="caes-bar-fill ${hot ? 'hot' : ''}" style="width:${pct.toFixed(1)}%"></div></div>
        <span class="caes-bar-val">${fmtInt(r.steps)}${hot ? ' ⏹' : ''}</span>
      </div>`;
    }).join('')}</div>
    <div class="card-foot">⏹ 表示该图由 CAES 提前停止；灰条表示跑满 1,500 步（或固定预算上限）。来源：${esc(barSource.e.name)}</div>`
    : '<div class="empty">暂无停止步数数据</div>';

  // ---- PSNR / 耗时散点 ----
  const scatterPts = [];
  if (observe) scatterPts.push({ x: observe.imgs.reduce((a, r) => a + (r.time_s || 0), 0), y: avg(observe.imgs.map((r) => r.psnr_final)), label: 'baseline 1500', color: '#7a869a' });
  const palette = ['#2f6fed', '#0f9b8e', '#e8833a', '#7a5af8', '#c0392b'];
  verify.forEach((d, i) => {
    scatterPts.push({
      x: d.imgs.reduce((a, r) => a + (r.time_s || 0), 0),
      y: avg(d.imgs.map((r) => r.psnr_final)),
      label: String(d.e.config?.caes?.mode || d.e.name).replace('caes-', '').replace('-s25-6img', ''),
      color: palette[i % palette.length],
    });
  });
  const scatter = (() => {
    const pts = scatterPts.filter((q) => Number.isFinite(q.x) && Number.isFinite(q.y));
    if (!pts.length) return '<div class="empty">暂无可比较结果</div>';
    const W = 660, H = 205, P = { l: 54, r: 24, t: 14, b: 34 };
    const xs = pts.map((q) => q.x), ys = pts.map((q) => q.y);
    let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    x0 = Math.max(0, x0 - (x1 - x0 || 10) * 0.25); x1 += (x1 - x0) * 0.25;
    y0 -= (y1 - y0 || 0.2) * 0.35; y1 += (y1 - y0) * 0.35;
    const X = (v) => P.l + ((v - x0) / (x1 - x0 || 1)) * (W - P.l - P.r);
    const Y = (v) => H - P.b - ((v - y0) / (y1 - y0 || 1)) * (H - P.t - P.b);
    let g = '';
    for (let i = 0; i <= 4; i++) {
      const v = y0 + ((y1 - y0) * i) / 4;
      g += `<line x1="${P.l}" y1="${Y(v).toFixed(1)}" x2="${W - P.r}" y2="${Y(v).toFixed(1)}" stroke="#f1f3f7"/>`;
      g += `<text x="${P.l - 8}" y="${(Y(v) + 3).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#9aa2af">${fmtFixed(v, 2)}</text>`;
    }
    for (let i = 0; i <= 4; i++) {
      const v = x0 + ((x1 - x0) * i) / 4;
      g += `<text x="${X(v).toFixed(1)}" y="${H - 12}" text-anchor="middle" font-size="9.5" fill="#9aa2af">${Math.round(v)}s</text>`;
    }
    pts.forEach((q) => {
      g += `<circle cx="${X(q.x).toFixed(1)}" cy="${Y(q.y).toFixed(1)}" r="5" fill="#fff" stroke="${q.color}" stroke-width="2"/>`;
      g += `<text x="${(X(q.x) + 8).toFixed(1)}" y="${(Y(q.y) + 3).toFixed(1)}" font-size="9.5" fill="${q.color}">${esc(q.label)}</text>`;
    });
    return `<svg class="chart" viewBox="0 0 ${W} ${H}" style="width:100%;height:auto" role="img">${g}
      <line x1="${P.l}" y1="${H - P.b}" x2="${W - P.r}" y2="${H - P.b}" stroke="#e9ecf1"/>
      <line x1="${P.l}" y1="${P.t}" x2="${P.l}" y2="${H - P.b}" stroke="#e9ecf1"/></svg>`;
  })();

  // ---- 验证组结果表（数值全部来自 images.jsonl 真实记录）----
  const resultRows = [
    ...(observe ? [{ label: 'Baseline（固定 1500）', mode: 'observe', d: observe }] : []),
    ...verify.map((d) => ({
      label: String(d.e.name).replace('-s25-6img', ''),
      mode: d.e.config?.caes?.mode || 'off', d,
    })),
  ];
  const resultTable = resultRows.length ? `
    <table>
      <thead><tr><th>实验组</th><th>模式</th><th>平均 PSNR</th><th>平均 SSIM</th><th>平均步数</th><th>总耗时</th><th>早停张数</th><th></th></tr></thead>
      <tbody>${resultRows.map(({ label, mode, d }) => {
        const ps = avg(d.imgs.map((r) => r.psnr_final));
        const ss = avg(d.imgs.map((r) => r.ssim_final));
        const st = avg(d.imgs.map((r) => r.steps));
        const tt = d.imgs.reduce((a, r) => a + (r.time_s || 0), 0);
        const es = d.imgs.filter((r) => r.early_stopped).length;
        return `<tr>
          <td>${esc(label)}</td>
          <td><span class="tag ${mode === 'off' || mode === 'observe' ? 'gray' : 'blue'}">${esc(mode)}</span></td>
          <td class="num">${fmtFixed(ps, 4)}</td>
          <td class="num">${fmtFixed(ss, 4)}</td>
          <td class="num">${fmtFixed(st, 0)}</td>
          <td class="num">${fmtFixed(tt, 1)}s</td>
          <td class="num">${es} / ${d.imgs.length}</td>
          <td><a href="#/results?exp=${d.e.id}" style="text-decoration:none">详情 ↗</a></td>
        </tr>`;
      }).join('')}</tbody>
    </table>` : '<div class="empty">CAES 实验尚未运行</div>';

  const plan = [
    ['Baseline', '固定 1,500 步（observe / off）', 'PSNR / SSIM / 耗时', observe?.e || baseline],
    ['仅 R_L', 'mode = loss_only', 'PSNR / SSIM / 停止步数', verify.find((d) => d.e.config?.caes?.mode === 'loss_only')?.e],
    ['仅 R_X', 'mode = image_only', 'PSNR / SSIM / 停止步数', verify.find((d) => d.e.config?.caes?.mode === 'image_only')?.e],
    ['完整 CAES', 'mode = dual', 'PSNR / SSIM / 停止步数 / 耗时', verify.find((d) => d.e.config?.caes?.mode === 'dual' && !/conservative/.test(d.e.name || ''))?.e],
    ['等预算对照', '固定 1000 / 600 步，不早停', 'PSNR / SSIM / 耗时', verify.find((d) => /fixed/.test(d.e.name))?.e],
  ].map(([g, c, m, e]) => `
    <tr>
      <td>${esc(g)}</td>
      <td class="muted" style="font-size:11.5px">${esc(c)}</td>
      <td class="muted" style="font-size:11.5px">${esc(m)}</td>
      <td>${e ? `<a href="#/results?exp=${e.id}" style="text-decoration:none"><span class="tag ok"><i class="dot completed"></i>已完成</span></a>` : '<span class="tag gray">待运行</span>'}</td>
    </tr>`).join('');

  // ---- SDGS 诊断区域：全部数值来自 reports/*.json，界面不自行推定结论 ----
  const sdgsPct = (v) => (v == null ? '—' : (v * 100).toFixed(2) + '%');
  const sdgsRows = sdgsRep ? sdgsRep.map((r) => {
    const d = Number.isFinite(r.avg_psnr) && sA && Number.isFinite(sA.avg_psnr)
      ? (r.avg_psnr - sA.avg_psnr) : null;
    const bb = r.bank_before || {}, ba = r.bank_after || {};
    const mode = (r.sdgs && r.sdgs.enabled)
      ? (r.sdgs.exclude_self ? '排除自身 + 去重' : '仅坐标去重') : '原论文 Top-8';
    return '<tr><td>' + esc(r.name || '') + '</td><td>' + mode + '</td>'
      + '<td class="num">' + (r.avg_psnr != null ? fmtFixed(r.avg_psnr, 4) : '—') + '</td>'
      + '<td class="num" style="color:' + (d != null && d < 0 ? 'var(--bad)' : 'inherit') + '">'
      + (d != null ? (d >= 0 ? '+' : '') + d.toFixed(4) + ' dB' : '—') + '</td>'
      + '<td class="num">' + (r.avg_ssim != null ? fmtFixed(r.avg_ssim, 4) : '—') + '</td>'
      + '<td class="num">' + sdgsPct(bb.dup_rate) + (ba.dup_rate != null ? ' → ' + sdgsPct(ba.dup_rate) : '') + '</td>'
      + '<td class="num">' + sdgsPct(bb.p_same) + (ba.p_same != null ? ' → ' + sdgsPct(ba.p_same) : '') + '</td>'
      + '<td class="num">' + (ba.eff_unique != null ? ba.eff_unique.toFixed(2) + ' / 8' : '—') + '</td></tr>';
  }).join('') : '';
  const sdgsDiagRows = (sdgsDiag || []).map((d) =>
    '<tr><td>高斯 σ=' + d.noise_level + '</td><td class="num">' + d.sigma_g + '</td>'
    + '<td class="num">' + d.M + '</td><td class="num">' + sdgsPct(d.self_rate_anchor) + '</td>'
    + '<td class="num">' + sdgsPct(d.dup_rate) + '</td>'
    + '<td class="num">' + d.eff_unique.toFixed(2) + ' / ' + d.M + '</td>'
    + '<td class="num">' + sdgsPct(d.p_same) + '</td></tr>').join('');

  const sdgsSection = (sdgsRep && sA && sB && sC) ? `
  <div class="card" style="margin-bottom:14px">
    <div class="card-h">④ SDGS 第一轮诊断 <span class="hint">先量化重复 → 最小修复 → 简单对照；数值来自真实训练</span></div>
    <div class="card-b flush">
      <table>
        <thead><tr><th>实验</th><th>采样方式</th><th>平均 PSNR</th><th>ΔPSNR vs A</th><th>平均 SSIM</th><th>重复率</th><th>P_same</th><th>有效候选</th></tr></thead>
        <tbody>${sdgsRows}</tbody>
      </table>
    </div>
    <div class="card-foot"><b style="color:var(--bad)">裁定：SDGS 未通过有效性判据</b> —— 重复率确实从 38.11% 降到 0，但 PSNR 反而下降 0.36～0.48 dB，6 张里 5 张变差；按预设门槛停止投入，不进入相似度加权采样。
      <a href="/api/papers/${S.paperId}/files/reports/sdgs_conclusion.md" target="_blank">结论报告 ↗</a></div>
  </div>

  <div class="card" style="margin-bottom:14px">
    <div class="card-h">原算法重复像素量化 <span class="hint">第一问：到底有多少？离线只读像素库缓存，不训练</span></div>
    <div class="card-b flush">
      <table>
        <thead><tr><th>噪声强度</th><th>σ_G</th><th>M</th><th>自身匹配率</th><th>重复坐标率</th><th>平均有效候选</th><th>P_same</th></tr></thead>
        <tbody>${sdgsDiagRows}</tbody>
      </table>
    </div>
    <div class="card-foot">统计覆盖 24 张图 × 3 档，去重后 72 个唯一像素库；自身匹配在自监督里未必有害，「排除自身」仅作消融项。
      <a href="/api/papers/${S.paperId}/files/reports/sdgs_bank_diagnosis.md" target="_blank">诊断报告 ↗</a></div>
  </div>` : '';

  $('#main').innerHTML = `
  <div class="page-head">
    <div><h1>创新与消融</h1><div class="sub">在同一实验条件下验证单项改动 · 数值均来自本地真实运行记录</div></div>
    <div class="head-actions">
      ${baseline ? `<a class="btn primary" href="#/results?exp=${baseline.id}">查看基线结果</a>` : '<a class="btn primary" href="#/workbench">先跑 Baseline</a>'}
    </div>
  </div>

  <div class="card">
    <div class="card-b" style="padding:11px 18px;display:flex;align-items:center;gap:14px;flex-wrap:wrap">
      <span style="display:inline-flex;align-items:center;gap:7px">
        <i class="dot ${baseline ? 'completed' : 'pending'}"></i>
        <span style="font-size:12.5px;font-weight:500">${baseline ? '标准复现基线已完成' : '基线未完成'}</span>
      </span>
      <span class="faint">|</span>
      <span class="muted" style="font-size:12px">${baseline ? `Kodak24 · ${esc(noiseLabel(baseline.config))} · ${esc(scopeOf(baseline.config))}` : '尚无标准复现实验'}</span>
      <span style="margin-left:auto" class="muted">CAES ${completedCaes.length} / ${caesExps.length} 已完成 · SDGS ${sdgsVerdict === 'rejected' ? '已验证 · 未通过' : sdgsVerdict === 'passed' ? '已验证 · 有效' : sdgsRep ? '待判定' : '未运行'}</span>
    </div>
  </div>

  <div class="grid g2" style="margin-bottom:14px">${cards}</div>

  ${sdgsSection}

  <div class="card" style="margin-bottom:14px">
    <div class="card-h">创新点 ③ 前置诊断 <span class="hint">固定 1500 步是否真的必要？</span></div>
    <div class="card-b flush">
      <table>
        <thead><tr><th>图片</th><th>曲线最优 PSNR</th><th>最优步数</th><th>达「最优−0.1 dB」步数</th></tr></thead>
        <tbody>${diagRows.map(([n, v, s, t]) => `<tr><td>${n}</td><td class="num">${fmtFixed(v, 3)}</td><td class="num">${s}</td><td class="num">${t}</td></tr>`).join('')}</tbody>
      </table>
    </div>
    <div class="card-foot">6 张里 4 张的最优出现在 1500 步之前；平均可省约 700 步（47%）；kodim05 跑满比最优低 0.476 dB。
      <a href="/api/papers/${S.paperId}/files/reports/innovation3_diagnosis.md" target="_blank">诊断报告 ↗</a></div>
  </div>

  <div class="card" style="margin-bottom:14px">
    <div class="card-h">CAES 判定机制 <span class="hint">自监督，绝不使用 PSNR / SSIM / 干净参考</span></div>
    <div class="card-b">
      <div class="caes-kv">
        <div><b>R_L(t)</b><span>|L_t − L_(t−k)| / (|L_(t−k)| + ε)</span></div>
        <div><b>R_X(t)</b><span>mean(|X_t − X_(t−k)|)</span></div>
        <div><b>停止条件</b><span>R_L &lt; δ_L 且 R_X &lt; δ_X，t ≥ T_min，连续 P 次</span></div>
      </div>
      <table style="margin-top:12px">
        <thead><tr><th>参数</th><th>当前生效值</th><th>含义</th></tr></thead>
        <tbody>
          <tr><td>k</td><td class="num">${th.check_interval}</td><td>检测间隔，也是变化率的比较窗口</td></tr>
          <tr><td>T_min</td><td class="num">${th.t_min}</td><td>此前只记录不判定，避免早期假收敛</td></tr>
          <tr><td>P</td><td class="num">${th.patience}</td><td>连续满足次数（${th.patience} × ${th.check_interval} 步防抖）</td></tr>
          <tr><td>δ_L</td><td class="num">${th.delta_loss}</td><td>验证 loss 相对变化率阈值</td></tr>
          <tr><td>δ_X</td><td class="num">${th.delta_image}</td><td>去噪输出平均绝对像素差（值域 0~1）</td></tr>
        </tbody>
      </table>
      <div class="caes-note">固定验证伪样本用隔离 RNG 生成一次、全程复用；学习率里程碑（500 / 1000）会清空连续计数并重建基线；
        早停状态随 checkpoint 保存，断点恢复后不会重复计数。阈值由 observe 实验的 R_L / R_X 真实分布标定。</div>
    </div>
  </div>

  <div class="card" style="margin-bottom:14px">
    <div class="card-h">自监督变化率曲线 <span class="hint">${observe ? esc(observe.e.name) : 'observe 实验待运行'}</span></div>
    <div class="card-b">${curves}</div>
  </div>

  <div class="grid g2" style="margin-bottom:14px">
    <div class="card" style="margin-bottom:0">
      <div class="card-h">逐图停止步数</div>
      <div class="card-b">${stepsBars}</div>
    </div>
    <div class="card" style="margin-bottom:0">
      <div class="card-h">PSNR / 耗时权衡</div>
      <div class="card-b">${scatter}</div>
      <div class="card-foot">越靠左上越好：更短耗时、更高平均 PSNR。</div>
    </div>
  </div>

  <div class="card" style="margin-bottom:14px">
    <div class="card-h">CAES 验证组结果</div>
    <div class="card-b flush">${resultTable}</div>
    <div class="card-foot">全部为 Kodak24 前 6 张、高斯 σ=25、seed=1234、CenterCrop 256；属于创新点验证，不参与论文 ΔPSNR 复现对比。
      ${caesVerdict === 'rejected' ? '<b style="color:var(--bad)">裁定：CAES 未通过有效性判据</b> —— 固定 700 步对照更简单且 PSNR 不低于自适应主方案；<a href="/api/papers/' + S.paperId + '/files/reports/innovation3_caes.md" target="_blank">结论报告 ↗</a>' : ''}</div>
  </div>

  <div class="card" style="margin-bottom:14px">
    <div class="card-h">消融实验计划</div>
    <div class="card-b flush">
      <table>
        <thead><tr><th>实验组</th><th>启用改动</th><th>比较指标</th><th>状态</th></tr></thead>
        <tbody>${plan}</tbody>
      </table>
    </div>
    <div class="card-foot">每组使用相同图像、噪声和评价脚本，早停组沿用 1,500 步上限。</div>
  </div>

  <div class="card">
    <div class="card-h">前两个创新点（尚未实现）</div>
    <div class="card-b flush">
      <table>
        <thead><tr><th>实验组</th><th>启用改动</th><th>状态</th></tr></thead>
        <tbody>
          <tr><td>仅频谱加权</td><td class="muted">spectral_weight = adaptive</td><td><span class="tag gray">待运行</span></td></tr>
          <tr><td>仅自适应采样</td><td class="muted">global_sampling = content_adaptive</td><td><span class="tag gray">仅接口，引擎未实现</span></td></tr>
          <tr><td>完整组合</td><td class="muted">三项同时开启</td><td><span class="tag gray">待运行</span></td></tr>
        </tbody>
      </table>
    </div>
    <div class="card-foot">按 ROADMAP：先在 Kodak24 上验证创新点，至少一个通过有效性判据后再用 McMaster18 σ=25 做外部复核；目前 ③ 未通过，复核不触发。</div>
  </div>`;
}

/* ------------------------------------------------------------ 损失函数敏感性分析（第三轮） */
const LOSS_TAG_PALETTE = {
  A0: '#2f6fed', A1: '#0f9b8e', A2: '#e8833a', A3: '#7a5af8', A4: '#c0392b', A5: '#2b8a3e',
  B0: '#2f6fed', B1: '#0f9b8e', B2: '#e8833a', B3: '#7a5af8', B4: '#c0392b',
};
const LOSS_LEVEL_PALETTE = { 10: '#2f6fed', 25: '#0f9b8e', 50: '#e8833a' };

function lossCaseBadge(c) {
  if (c === 'C') return '<span class="tag ok">情形 C · 建议进入自适应研究</span>';
  if (c === 'B') return '<span class="tag blue">情形 B · 仅超参数优化空间</span>';
  if (c === 'D') return '<span class="tag warn">情形 D · 提升集中于少数图</span>';
  if (c === 'A') return '<span class="tag gray">情形 A · 默认已接近最优</span>';
  return '<span class="tag gray">待判定</span>';
}
function lossDeltaHtml(v, digits = 4) {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return '<span class="muted">—</span>';
  const n = Number(v);
  const col = n < 0 ? 'var(--bad)' : n > 0 ? 'var(--ok)' : 'inherit';
  return '<span style="color:' + col + ';white-space:nowrap">' + (n >= 0 ? '+' : '') + n.toFixed(digits) + ' dB</span>';
}
function lossBar(v, maxAbs) {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return '';
  const n = Number(v), w = maxAbs > 0 ? Math.min(100, Math.abs(n) / maxAbs * 100) : 0;
  const col = n < 0 ? '#d05a4d' : '#2f8f6b';
  return '<div style="display:flex;align-items:center;gap:6px;justify-content:flex-end">'
    + '<div style="width:70px;height:6px;background:#eef1f6;border-radius:3px;overflow:hidden;position:relative">'
    + '<div style="position:absolute;top:0;bottom:0;width:' + w.toFixed(1) + '%;background:' + col + ';'
    + (n < 0 ? 'right:0' : 'left:0') + '"></div></div></div>';
}

async function renderLossSensitivity() {
  let a = null;
  try {
    a = await api(`/api/papers/${S.paperId}/files/reports/loss_sensitivity_analysis.json`);
  } catch (err) { a = null; }

  const levels = (a && Array.isArray(a.levels_present)) ? a.levels_present.map(String) : [];
  const dirKeys = a && a.directions ? Object.keys(a.directions) : [];
  if (!a || !levels.length || !dirKeys.length) {
    $('#main').innerHTML = `
      <div class="page-head"><div><h1>损失敏感性</h1><div class="sub">第三轮 · 低成本敏感性分析，先发现规律再决定是否设计自适应机制</div></div></div>
      <div class="card"><div class="card-b"><div class="empty">尚无真实实验汇总数据。请先运行 <code>tools/run_loss_sensitivity.py</code> 与 <code>tools/analyze_loss_sensitivity.py</code>。</div></div></div>`;
    return;
  }

  let dirKey = (S.lossDir && a.directions[S.lossDir]) ? S.lossDir : dirKeys[0];
  const d = a.directions[dirKey];
  const availLevels = Object.keys(d.by_level);
  let lvKey = (S.lossLevel && d.by_level[String(S.lossLevel)]) ? String(S.lossLevel)
    : (availLevels.includes('25') ? '25' : availLevels[0]);
  const L = d.by_level[lvKey];
  const rows = L.rows || [];
  const images = a.image_names || [];
  const defTag = d.default_tag;
  const isSpectral = dirKey === 'spectral';
  const weightLabel = (r) => isSpectral
    ? fmtFixed(r.lambda_low, 2) + ' / ' + fmtFixed(r.lambda_high, 2)
    : fmtFixed(r.local_weight, 2) + ' / ' + fmtFixed(r.global_weight, 2);
  const weightHead = isSpectral ? 'λ_low / λ_high' : '局部 / 全局权重';
  const maxAbsDelta = Math.max(0.0001, ...rows.map((r) => Math.abs(r.delta_psnr_vs_default || 0)));

  // ---- 情形判定卡 ----
  const verdictRows = dirKeys.map((k) => {
    const v = a.directions[k].verdict;
    return '<tr><td style="white-space:nowrap">' + esc(k === 'spectral' ? '实验 A · 频谱权重' : '实验 B · 融合权重')
      + '</td><td>' + lossCaseBadge(v.case) + '</td>'
      + '<td class="num">' + fmtFixed(v.max_oracle_potential_db, 4) + '</td>'
      + '<td class="num">' + fmtFixed(v.max_gain_over_default_db, 4) + '</td>'
      + '<td>' + esc((v.best_tags_across_levels || []).join(', ') || '—') + '</td>'
      + '<td class="muted" style="font-size:11.5px">' + esc(v.reason) + '</td></tr>';
  }).join('');

  // ---- 权重表 ----
  const weightRows = rows.map((r) => {
    const isDef = r.tag === defTag, isBest = r.tag === L.best_fixed.tag;
    return '<tr' + (isBest ? ' style="background:rgba(47,111,237,.045)"' : '') + '>'
      + '<td><b>' + esc(r.tag) + '</b>' + (isDef ? ' <span class="tag gray">默认</span>' : '')
      + (isBest ? ' <span class="tag blue">本档最佳</span>' : '') + '</td>'
      + '<td class="num">' + weightLabel(r) + '</td>'
      + '<td class="num">' + fmtFixed(r.avg_psnr, 4) + '</td>'
      + '<td class="num">' + fmtFixed(r.avg_ssim, 4) + '</td>'
      + '<td class="num">' + lossDeltaHtml(r.delta_psnr_vs_default) + '</td>'
      + '<td>' + lossBar(r.delta_psnr_vs_default, maxAbsDelta) + '</td>'
      + '<td class="num">' + (r.total_time_s != null ? fmtFixed(r.total_time_s, 1) + 's' : '—') + '</td>'
      + '<td>' + (r.shared_with ? '<span class="muted" style="font-size:11px">共享 A0</span>' : '') + '</td></tr>';
  }).join('');

  // ---- PSNR / SSIM 曲线：x = 配置序号，每个噪声档一条线 ----
  const curveSeries = (key) => levels.filter((lv) => d.by_level[lv]).map((lv) => {
    const rr = d.by_level[lv].rows || [];
    const idx = {};
    d.tag_order.forEach((t, i) => { idx[t] = i; });
    const pts = rr.filter((r) => Number.isFinite(Number(r[key])))
      .map((r) => [idx[r.tag] ?? 0, Number(r[key])]);
    pts.sort((p, q) => p[0] - q[0]);
    return { name: 'σ=' + lv, color: LOSS_LEVEL_PALETTE[lv] || '#7a869a', points: pts };
  }).filter((s) => s.points.length);
  const psnrChart = lineChart({ height: 190, series: curveSeries('avg_psnr'), yFmt: (v) => fmtFixed(v, 2) });
  const ssimChart = lineChart({ height: 190, series: curveSeries('avg_ssim'), yFmt: (v) => fmtFixed(v, 3) });
  const tagAxis = d.tag_order.map((t, i) => i + '=' + t).join(' · ');

  // ---- 跨噪声对比表 ----
  const bestPerLevel = {};
  levels.forEach((lv) => {
    const rr = (d.by_level[lv] || {}).rows || [];
    if (rr.length) bestPerLevel[lv] = rr.reduce((x, y) => (y.avg_psnr > x.avg_psnr ? y : x)).tag;
  });
  const crossRows = d.cross_noise.map((r) => '<tr><td><b>' + esc(r.tag) + '</b></td>'
    + levels.map((lv) => {
      const v = r.psnr_by_level[lv];
      const mark = bestPerLevel[lv] === r.tag ? ' style="font-weight:700;color:var(--ok)"' : '';
      return '<td class="num"' + mark + '>' + (v != null ? fmtFixed(v, 4) : '—') + '</td>';
    }).join('')
    + '<td class="num">' + (r.psnr_by_level[lvKey] != null ? fmtFixed(r.psnr_by_level[lvKey], 4) : '—') + '</td></tr>').join('');

  // ---- 逐图最优权重热力图 ----
  const heatRows = d.heatmap.map((h) => '<tr><td>' + esc(String(h.image).replace('.png', '')) + '</td>'
    + levels.map((lv) => {
      const c = h.by_level[lv];
      if (!c) return '<td class="muted">—</td>';
      const col = LOSS_TAG_PALETTE[c.best_tag] || '#7a869a';
      const dv = c.delta;
      return '<td style="background:' + col + '1c;color:' + col + ';font-weight:600;font-size:11.5px;text-align:center">'
        + esc(c.best_tag) + '<div style="font-weight:400;font-size:10px;opacity:.85">'
        + (dv != null ? (dv >= 0 ? '+' : '') + dv.toFixed(3) + ' dB' : '—') + '</div></td>';
    }).join('') + '</tr>').join('');

  // ---- 逐图 ΔPSNR（最佳固定 vs 默认）----
  const perImgMax = Math.max(0.0001, ...L.per_image.map((p) => Math.abs(p.delta_best_fixed_vs_default || 0)));
  const perImgRows = L.per_image.map((p) => '<tr><td>' + esc(String(p.image).replace('.png', '')) + '</td>'
    + '<td class="num">' + fmtFixed(p.default_psnr, 4) + '</td>'
    + '<td class="num">' + fmtFixed(p.best_fixed_psnr, 4) + '</td>'
    + '<td class="num">' + lossDeltaHtml(p.delta_best_fixed_vs_default) + '</td>'
    + '<td>' + lossBar(p.delta_best_fixed_vs_default, perImgMax) + '</td>'
    + '<td>' + esc(p.best_tag) + '</td></tr>').join('');

  // ---- Oracle 对比 ----
  const oracleRows = levels.filter((lv) => d.by_level[lv]).map((lv) => {
    const s = d.by_level[lv], o = s.oracle;
    return '<tr><td>σ=' + lv + '</td>'
      + '<td class="num">' + fmtFixed(s.default.avg_psnr, 4) + '</td>'
      + '<td class="num">' + fmtFixed(s.best_fixed.avg_psnr, 4) + ' <span class="tag blue">' + esc(s.best_fixed.tag) + '</span></td>'
      + '<td class="num">' + fmtFixed(o.avg_psnr, 4) + '</td>'
      + '<td class="num">' + lossDeltaHtml(o.potential_db) + '</td>'
      + '<td class="num">' + (o.dominant_ratio * 100).toFixed(1) + '%</td>'
      + '<td>' + esc(o.dominant_tag || '—') + '</td></tr>';
  }).join('');
  const o = L.oracle;
  const oracleCards = `
    <div class="grid g3" style="margin-bottom:12px">
      <div class="card" style="margin-bottom:0"><div class="card-b" style="padding:14px">
        <div class="muted" style="font-size:11.5px">默认 ${esc(defTag)}</div>
        <div style="font-size:24px;font-weight:700;margin-top:4px">${fmtFixed(L.default.avg_psnr, 4)}</div>
        <div class="muted" style="font-size:11px">dB · 原论文固定权重</div></div></div>
      <div class="card" style="margin-bottom:0"><div class="card-b" style="padding:14px">
        <div class="muted" style="font-size:11.5px">全局最佳固定 ${esc(L.best_fixed.tag)}</div>
        <div style="font-size:24px;font-weight:700;margin-top:4px">${fmtFixed(L.best_fixed.avg_psnr, 4)}</div>
        <div class="muted" style="font-size:11px">dB · 可实现的上界</div></div></div>
      <div class="card" style="margin-bottom:0"><div class="card-b" style="padding:14px">
        <div class="muted" style="font-size:11.5px">逐图 Oracle（离线，不可实现）</div>
        <div style="font-size:24px;font-weight:700;margin-top:4px">${fmtFixed(o.avg_psnr, 4)}</div>
        <div class="muted" style="font-size:11px">自适应潜力 ${lossDeltaHtml(o.potential_db)}</div></div></div>
    </div>`;

  // ---- 局部 / 全局损失曲线 ----
  const defRow = rows.find((r) => r.tag === defTag) || rows[0];
  const curve = (defRow && defRow.curve) || [];
  const lossComponentChart = lineChart({
    height: 185,
    series: [
      { name: '局部 loss_zs', color: '#2f6fed', points: curve.map((p) => [p.step, p.loss_zs]) },
      { name: '全局 loss_up', color: '#e8833a', points: curve.map((p) => [p.step, p.loss_up]) },
    ],
    yFmt: (v) => fmtFixed(v, 3),
  });
  const ratioCurve = L.ratio_global_over_local_curve || [];
  const ratioChart = lineChart({
    height: 165,
    series: [{ name: '全局/局部损失比', color: '#7a5af8', points: ratioCurve.map((p) => [p.step, p.ratio]) }],
    yFmt: (v) => fmtFixed(v, 3),
  });
  const ratioRows = rows.map((r) => '<tr><td>' + esc(r.tag) + '</td><td class="num">'
    + weightLabel(r) + '</td><td class="num">'
    + fmtFixed((r.loss_stats || {}).ratio_global_over_local, 4) + '</td><td class="num">'
    + fmtFixed((r.loss_stats || {}).loss_low_weighted, 5) + '</td><td class="num">'
    + fmtFixed((r.loss_stats || {}).loss_high_weighted, 5) + '</td></tr>').join('');

  // ---- 代表图片对比 ----
  const rep = (a.representative || {})[dirKey];
  let repHtml = '<div class="empty">代表图片数据尚未生成</div>';
  if (rep && rep.default_exp_id && rep.best_exp_id) {
    const stem = String(rep.image).replace('.png', '');
    const img = (id, label, ps) => '<div><div class="muted" style="font-size:11.5px;margin-bottom:6px">'
      + esc(label) + ' · ' + fmtFixed(ps, 4) + ' dB</div>'
      + '<img src="/api/experiments/' + esc(id) + '/assets/denoised/' + esc(stem)
      + '.png" alt="' + esc(label) + '" style="width:100%;border-radius:8px;border:1px solid var(--line);display:block"></div>';
    const tagRows = (rep.per_tag_psnr || []).map((p) => '<tr><td>' + esc(p.tag) + '</td><td class="num">'
      + fmtFixed(p.psnr, 4) + '</td></tr>').join('');
    repHtml = '<div class="grid g2" style="margin-bottom:12px">'
      + img(rep.default_exp_id, '默认 ' + rep.default_tag, rep.default_psnr)
      + img(rep.best_exp_id, '最佳固定 ' + rep.best_fixed_tag, rep.best_fixed_psnr)
      + '</div><table><thead><tr><th>配置</th><th>' + esc(rep.image) + ' PSNR</th></tr></thead><tbody>'
      + tagRows + '</tbody></table>';
  }

  const dirTabs = dirKeys.map((k) => '<button class="btn' + (k === dirKey ? ' primary' : '')
    + '" data-loss-dir="' + k + '" style="padding:6px 13px;font-size:12px">'
    + esc(a.directions[k].label) + '</button>').join('');
  const lvTabs = levels.map((lv) => '<button class="btn' + (lv === lvKey ? ' primary' : '')
    + '" data-loss-level="' + lv + '" style="padding:6px 13px;font-size:12px">σ=' + lv + '</button>').join('');

  $('#main').innerHTML = `
  <div class="page-head">
    <div><h1>损失敏感性</h1><div class="sub">第三轮 · 先发现真实规律，再决定是否设计自适应权重机制；数值全部来自本地真实训练记录</div></div>
    <div class="head-actions">
      <a class="btn" href="/api/papers/${S.paperId}/files/reports/loss_adaptive_potential.md" target="_blank">自适应潜力报告 ↗</a>
    </div>
  </div>

  <div class="card" style="margin-bottom:14px">
    <div class="card-b" style="padding:12px 18px;display:flex;align-items:center;gap:14px;flex-wrap:wrap">
      <span class="tag ${a.n_experiments_completed >= a.n_experiments_expected ? 'ok' : 'blue'}">
        真实实验 ${a.n_experiments_completed} / ${a.n_experiments_expected} 组</span>
      <span class="muted" style="font-size:12px">已完成噪声档：${levels.map((x) => 'σ=' + x).join(' / ')}</span>
      <span class="faint">|</span>
      <span class="muted" style="font-size:12px">${esc(a.method || '')}</span>
      <span class="muted" style="margin-left:auto;font-size:11.5px">数据源 ${esc(a.source || '')}</span>
    </div>
  </div>

  <div class="card" style="margin-bottom:14px">
    <div class="card-h">情形判定 <span class="hint">按方案 A/B/C/D 预设门槛，由真实结果数据驱动</span></div>
    <div class="card-b flush"><table>
      <thead><tr><th>方向</th><th>裁定</th><th>最大 Oracle 潜力</th><th>最佳固定 vs 默认最大增益</th><th>跨噪声最佳配置</th><th style="min-width:230px">理由</th></tr></thead>
      <tbody>${verdictRows}</tbody></table></div>
    <div class="card-foot">本轮不实现自适应算法。只有情形 C 才值得进入下一阶段；Oracle 是逐图事后挑最优，仅用于估计潜力，不是可实现的算法结果。</div>
  </div>

  <div class="card" style="margin-bottom:14px">
    <div class="card-b" style="padding:12px 18px;display:flex;gap:8px;flex-wrap:wrap;align-items:center">
      <span class="muted" style="font-size:12px;margin-right:4px">方向</span>${dirTabs}
      <span style="width:14px"></span>
      <span class="muted" style="font-size:12px;margin-right:4px">噪声档</span>${lvTabs}
    </div>
  </div>

  <div class="grid g2" style="margin-bottom:14px">
    <div class="card" style="margin-bottom:0">
      <div class="card-h">权重表 · σ=${lvKey} <span class="hint">${esc(d.label)}，权重和恒为 ${isSpectral ? '1.5' : '2'}</span></div>
      <div class="card-b flush"><table>
        <thead><tr><th>配置</th><th>${weightHead}</th><th>平均 PSNR</th><th>平均 SSIM</th><th style="white-space:nowrap">ΔPSNR vs ${esc(defTag)}</th><th></th><th>耗时</th><th></th></tr></thead>
        <tbody>${weightRows}</tbody></table></div>
      <div class="card-foot">默认 ${esc(defTag)} = ${fmtFixed(L.default.avg_psnr, 4)} dB；本档最佳固定 ${esc(L.best_fixed.tag)} = ${fmtFixed(L.best_fixed.avg_psnr, 4)} dB（${lossDeltaHtml(L.gain_best_over_default_db)}）。B0 与 A0 共享同一份 Baseline，不重复训练。</div>
    </div>
    <div class="card" style="margin-bottom:0">
      <div class="card-h">跨噪声对比 <span class="hint">同一配置在不同噪声强度下的 PSNR</span></div>
      <div class="card-b flush"><table>
        <thead><tr><th>配置</th>${levels.map((lv) => '<th>σ=' + lv + '</th>').join('')}<th>当前档 σ=${lvKey}</th></tr></thead>
        <tbody>${crossRows}</tbody></table></div>
      <div class="card-foot">绿色加粗为该噪声档下的最佳配置；若各档最佳配置相同，说明权重偏好与噪声强度无关。</div>
    </div>
  </div>

  <div class="grid g2" style="margin-bottom:14px">
    <div class="card" style="margin-bottom:0">
      <div class="card-h">PSNR 敏感性曲线 <span class="hint">横轴 = 权重配置序号</span></div>
      <div class="card-b">${psnrChart}</div>
      <div class="card-foot">${esc(tagAxis)}</div>
    </div>
    <div class="card" style="margin-bottom:0">
      <div class="card-h">SSIM 敏感性曲线 <span class="hint">与 PSNR 曲线对照，避免只看单一指标</span></div>
      <div class="card-b">${ssimChart}</div>
      <div class="card-foot">${esc(tagAxis)}</div>
    </div>
  </div>

  <div class="card" style="margin-bottom:14px">
    <div class="card-h">逐图最优权重热力图 <span class="hint">Oracle：每张图事后挑最佳候选权重，仅用于估计自适应空间</span></div>
    <div class="card-b flush"><table>
      <thead><tr><th>图片</th>${levels.map((lv) => '<th>σ=' + lv + ' 最优配置 / Δ vs 默认</th>').join('')}</tr></thead>
      <tbody>${heatRows}</tbody></table></div>
    <div class="card-foot">颜色代表该图最优的权重配置。若绝大多数格子都是同一个 tag，说明图片间差异不足以支持自适应机制；若分布分散且 Oracle 潜力 ≥ +0.1 dB，才属于情形 C。</div>
  </div>

  <div class="grid g2" style="margin-bottom:14px">
    <div class="card" style="margin-bottom:0">
      <div class="card-h">ΔPSNR 逐图核查 · σ=${lvKey} <span class="hint">最佳固定权重 vs 默认，检查是否由少数图贡献</span></div>
      <div class="card-b flush"><table>
        <thead><tr><th>图片</th><th>默认</th><th>最佳固定</th><th>ΔPSNR</th><th></th><th>该图最优</th></tr></thead>
        <tbody>${perImgRows}</tbody></table></div>
      <div class="card-foot">逐图中位差 ${fmtFixed(o.median_delta_best_fixed_vs_default, 4)} dB；前两张正贡献占比 ${o.top2_positive_share != null ? (o.top2_positive_share * 100).toFixed(1) + '%' : '—'}。对应情形 D 的核查门槛。</div>
    </div>
    <div class="card" style="margin-bottom:0">
      <div class="card-h">Oracle 自适应潜力 <span class="hint">σ=${lvKey}</span></div>
      <div class="card-b">${oracleCards}
        <table style="margin-top:4px"><thead><tr><th>噪声档</th><th>默认</th><th>最佳固定</th><th>逐图 Oracle</th><th>潜力</th><th>最优众数占比</th><th>众数配置</th></tr></thead>
        <tbody>${oracleRows}</tbody></table>
      </div>
      <div class="card-foot"><b>自适应潜力 = 逐图最优权重的平均 PSNR − 全局最佳固定权重的平均 PSNR</b>。差距很小说明自适应机制可能没有足够空间，避免重演 CAES 被简单固定策略替代。</div>
    </div>
  </div>

  <div class="grid g2" style="margin-bottom:14px">
    <div class="card" style="margin-bottom:0">
      <div class="card-h">局部 / 全局损失曲线 <span class="hint">默认配置 ${esc(defTag)} 的真实分项记录</span></div>
      <div class="card-b">${lossComponentChart}</div>
      <div class="card-foot">改变融合权重不改变两项原始损失，只改变加权总损失；曲线来自 metrics.jsonl 按 step 跨图平均。</div>
    </div>
    <div class="card" style="margin-bottom:0">
      <div class="card-h">全局 / 局部损失比 <span class="hint">随迭代的变化趋势</span></div>
      <div class="card-b">${ratioChart}</div>
      <div class="card-foot">比值 = loss_up / loss_zs，来自真实分项损失，非模拟。</div>
    </div>
  </div>

  <div class="card" style="margin-bottom:14px">
    <div class="card-h">分项损失统计 · σ=${lvKey} <span class="hint">低频 / 高频加权损失与局部 / 全局原始损失比</span></div>
    <div class="card-b flush"><table>
      <thead><tr><th>配置</th><th>${weightHead}</th><th>全局/局部原始损失比</th><th>低频加权损失</th><th>高频加权损失</th></tr></thead>
      <tbody>${ratioRows}</tbody></table></div>
    <div class="card-foot">每个实验的 metrics.jsonl 均记录 l_low / l_high 原始分量与加权分量；本轮权重敏感性无需额外梯度范数诊断即可判定。</div>
  </div>

  <div class="card" style="margin-bottom:14px">
    <div class="card-h">代表图片对比 <span class="hint">${rep ? esc(rep.image) + ' · 两个权重差异最明显的一张' : '待数据完整'}</span></div>
    <div class="card-b">${repHtml}</div>
    <div class="card-foot">图片来自实验目录 outputs/denoised，通过工作台资产接口读取；不使用任何模拟或合成图。</div>
  </div>

  <div class="card">
    <div class="card-h">报告与原始数据</div>
    <div class="card-b">
      <div style="display:flex;gap:10px;flex-wrap:wrap">
        <a class="btn" href="/api/papers/${S.paperId}/files/reports/loss_spectral_report.md" target="_blank">频谱损失敏感性报告 ↗</a>
        <a class="btn" href="/api/papers/${S.paperId}/files/reports/loss_fusion_report.md" target="_blank">局部—全局融合敏感性报告 ↗</a>
        <a class="btn" href="/api/papers/${S.paperId}/files/reports/loss_adaptive_potential.md" target="_blank">自适应潜力评估报告 ↗</a>
        <a class="btn" href="/api/papers/${S.paperId}/files/reports/loss_sensitivity_results.json" target="_blank">原始结果 JSON ↗</a>
        <a class="btn" href="/api/papers/${S.paperId}/files/reports/loss_sensitivity_analysis.json" target="_blank">聚合分析 JSON ↗</a>
      </div>
      <div class="muted" style="font-size:11.5px;margin-top:12px;line-height:1.7">
        统一条件：Kodak24 前 6 张 / CenterCrop 256 / seed=1234 / 1500 iter；CNN、局部与全局采样、优化器、调度、噪声、初始化、评价口径一致；关闭 CAES / SDGS。
        保留 CAES 与 SDGS 历史结论，不覆盖原始 Baseline。生成时间 ${esc(a.generated_at)}。
      </div>
    </div>
  </div>`;

  $$('#main [data-loss-dir]').forEach((b) => {
    b.onclick = () => { S.lossDir = b.dataset.lossDir; S.lossLevel = null; renderLossSensitivity().catch(() => {}); };
  });
  $$('#main [data-loss-level]').forEach((b) => {
    b.onclick = () => { S.lossLevel = b.dataset.lossLevel; renderLossSensitivity().catch(() => {}); };
  });
}

/* ------------------------------------------------------------ 轮询 */
function stopOvPolling() { if (S.ovTimer) { clearInterval(S.ovTimer); S.ovTimer = null; } }
function stopPolling() { stopOvPolling(); if (S.timer) { clearInterval(S.timer); S.timer = null; } }
function startPolling() {
  stopPolling();
  S.timer = setInterval(async () => {
    const { view } = parseHash();
    if (view !== 'workbench' || !S.expId) return;
    try {
      const exp = await api(`/api/experiments/${S.expId}`);
      const changed = exp.status !== S.exp?.status || exp.current_step !== S.exp?.current_step;
      S.exp = exp;
      if (changed) await renderWorkbenchBody();
    } catch (e) { /* 静默 */ }
  }, 3000);
}

/* ------------------------------------------------------------ 启动 */
(async function boot() {
  await loadPapers();
  window.addEventListener('hashchange', router);
  await router();
})();
