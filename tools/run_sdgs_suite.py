"""SDGS 第一轮最小对照实验：回答「去除重复像素后，去噪效果有没有明显提高」。

三组，全部 Kodak24 前 6 张 / 高斯 σ=25 / seed=1234 / 1500 步 / 同评价口径：

  A 原论文 baseline     sdgs.enabled = false
  B 仅去重              exclude_self = false, deduplicate = true
  C 排除自身 + 去重      exclude_self = true,  deduplicate = true

按研究顺序（诊断 → 最小修复 → 简单对照），**本轮不实现相似度加权采样**：
若 B/C 相对 A 没有稳定收益，就按用户设定的门槛停止投入，不重蹈 CAES「先做完机制再证伪」的覆辙。

变量控制：SDGS 只改写像素库坐标；像素库在 fork_rng 内用固定 seed 构建，
不消耗训练 RNG 流；同 seed 下请求 R=M*4 个候选的前 M 个与官方直接请求 M 个完全一致。
CNN、SWL 损失、噪声输入、模型初始化、学习率调度、训练步数全部不变。

用法：
  .venv-zshpd/Scripts/python.exe tools/run_sdgs_suite.py --dry-run
  .venv-zshpd/Scripts/python.exe tools/run_sdgs_suite.py
  .venv-zshpd/Scripts/python.exe tools/run_sdgs_suite.py --no-wait
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8765"
PAPER_ID = "ZS-HPD"
IMAGES = [f"kodim{i:02d}.png" for i in range(1, 7)]
REPORT_DIR = ROOT / "papers" / "ZS-HPD" / "reports"


def _req(method: str, path: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        BASE + path, data=data, method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"{method} {path} -> HTTP {exc.code}: {exc.read().decode('utf-8')}"
        ) from exc


def _health() -> None:
    try:
        out = _req("GET", "/api/health")
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"工作台未启动或不可达：{exc}\n请先运行 start.bat / start.sh") from exc
    print(f"[sdgs] 工作台在线：{out}")


def base_overrides() -> dict:
    return {
        "dataset": {"images": IMAGES, "crop": 256, "max_images": 0},
        "noise": {"type": "gaussian", "level": 25},
        "training": {
            "max_epoch": 1500,
            "log_interval": 50,
            "probe_psnr_interval": 0,
            "scheduler_milestones": [500, 1000],
        },
        "checkpoint": {"interval": 100},
        "innovation": {
            "spectral_weight": "paper",
            "global_sampling": "paper",
            "early_stop": False,
        },
        "caes": {"enabled": False},
    }


def sdgs_override(enabled: bool, exclude_self: bool) -> dict:
    return {"sdgs": {
        "enabled": enabled,
        "exclude_self": exclude_self,
        "deduplicate": True,
        "oversample": 4,
    }}


def build_suite() -> list[dict]:
    common = dict(seed=1234, paper_id=PAPER_ID, mode="quick")
    return [
        {
            **common,
            "name": "sdgs-A-baseline-s25-6img",
            "purpose": "实验A：原论文采样，作为唯一对照基准",
            "overrides": {**base_overrides(), **sdgs_override(False, False)},
        },
        {
            **common,
            "name": "sdgs-B-dedup-s25-6img",
            "purpose": "实验B：仅坐标去重（不排除自身），验证去重本身是否有收益",
            "overrides": {**base_overrides(), **sdgs_override(True, False)},
        },
        {
            **common,
            "name": "sdgs-C-dedup-self-s25-6img",
            "purpose": "实验C：排除自身 + 坐标去重，检验排除自身是否额外有益",
            "overrides": {**base_overrides(), **sdgs_override(True, True)},
        },
    ]


def create_and_start(spec: dict, dry_run: bool) -> str | None:
    print(f"[sdgs] 创建：{spec['name']}  sdgs={spec['overrides']['sdgs']}")
    if dry_run:
        print(json.dumps(spec["overrides"], ensure_ascii=False, indent=2))
        return None
    exp = _req("POST", "/api/experiments", spec)
    exp_id = exp["id"]
    print(f"[sdgs]   -> {exp_id}")
    _req("POST", f"/api/experiments/{exp_id}/start", {})
    print("[sdgs]   -> 已启动")
    return exp_id


def wait(exp_id: str, timeout_s: int = 2400) -> dict:
    t0 = time.time()
    last = ""
    while time.time() - t0 < timeout_s:
        try:
            exp = _req("GET", f"/api/experiments/{exp_id}")
        except Exception as exc:  # noqa: BLE001
            # 工作台可能被重启，但实验是独立进程，训练不受影响；继续等即可。
            print(f"[sdgs]   轮询失败（实验进程独立，不受影响）：{exc}")
            time.sleep(5)
            continue
        status, step = exp.get("status"), exp.get("current_step")
        msg = f"{status} step={step}"
        if msg != last:
            print(f"[sdgs]   {exp_id}: {msg}")
            last = msg
        if status in ("completed", "failed", "stopped", "paused"):
            return exp
        time.sleep(5)
    raise TimeoutError(f"{exp_id} 在 {timeout_s}s 内未结束")


def _avg(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    return sum(vals) / len(vals) if vals else None


def summarize(exp: dict) -> dict:
    """汇总单个实验；失败/未产出 images.jsonl 的实验返回结构化失败摘要，不再崩溃。"""
    d = Path(exp["dir"])
    state = json.loads((d / "state.json").read_text(encoding="utf-8"))
    img_path = d / "images.jsonl"
    images = ([json.loads(l) for l in img_path.read_text(encoding="utf-8").splitlines() if l.strip()]
              if img_path.exists() else [])
    bank_path = d / "bank_stats.jsonl"
    bank = [json.loads(l) for l in bank_path.read_text(encoding="utf-8").splitlines() if l.strip()] if bank_path.exists() else []
    s = state.get("summary", {})
    avg_psnr = s.get("avg_psnr_final")
    avg_ssim = s.get("avg_ssim_final")
    if avg_psnr is None and images:
        avg_psnr = _avg(images, "psnr_final")
    if avg_ssim is None and images:
        avg_ssim = _avg(images, "ssim_final")
    return {
        "id": exp["id"],
        "name": exp.get("name"),
        "status": state.get("status"),
        "error": state.get("error"),
        "sdgs": (exp.get("config") or {}).get("sdgs", {}),
        "avg_psnr": avg_psnr,
        "avg_ssim": avg_ssim,
        "total_time_s": s.get("total_time_s"),
        "per_image_psnr": [r.get("psnr_final") for r in images],
        "per_image_ssim": [r.get("ssim_final") for r in images],
        "bank_before": {k: _avg([b["before"] for b in bank], k) for k in
                        ("dup_rate", "p_same", "eff_unique", "self_rate_anchor")} if bank else None,
        "bank_after": {k: _avg([b["after"] for b in bank], k) for k in
                       ("dup_rate", "p_same", "eff_unique", "self_rate_anchor", "insufficient_ratio")} if bank else None,
    }


def collect_results() -> list[dict]:
    """收集 A/B/C 三组各自最新已完成的实验，供汇总报告使用。

    重跑单组（例如 --names B,C）时，之前完成的 A 仍会被自动纳入对比。
    """
    exps = _req("GET", f"/api/experiments?paper_id={PAPER_ID}&limit=200")
    if isinstance(exps, dict):
        exps = exps.get("experiments") or exps.get("items") or []
    out = []
    for tag in ("A", "B", "C"):
        hits = [e for e in exps
                if (e.get("name") or "").startswith(f"sdgs-{tag}-")
                and e.get("status") == "completed"]
        if not hits:
            print(f"[sdgs] 汇总：{tag} 组暂无已完成实验")
            continue
        e = sorted(hits, key=lambda x: x.get("created_at") or "")[-1]
        out.append(summarize(_req("GET", f"/api/experiments/{e['id']}")))
    return out


def write_report(results: list[dict]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "sdgs_ab_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    a = next((r for r in results if r["name"] and "-A-" in r["name"]), None)
    lines = [
        "# SDGS 最小对照实验：去重是否带来去噪收益（真实结果）",
        "",
        "> 条件：Kodak24 前 6 张、高斯 σ=25、seed=1234、1500 步、CenterCrop 256，",
        "> CNN / SWL 损失 / 噪声输入 / 模型初始化 / 学习率调度全部不变，只改像素库坐标。",
        "> 本轮**未做**相似度加权采样、未做 σ=10/50、未做 3 seed 复核。",
        "",
        "| 实验 | 平均 PSNR | 平均 SSIM | 总耗时 | ΔPSNR vs A | 去重前重复率 | 去重后重复率 | 去重前 P_same | 去重后 P_same | 有效候选不足 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        if r.get("avg_psnr") is None:
            lines.append(f"| {r['name']} | 未完成 | — | — | — | — | — | — | — | — |")
            continue
        dp = r["avg_psnr"] - a["avg_psnr"] if a and a.get("avg_psnr") is not None else None
        bb, ba = r.get("bank_before") or {}, r.get("bank_after") or {}
        f = lambda v: "—" if v is None else f"{v*100:.2f}%"
        lines.append(
            f"| {r['name']} | {r['avg_psnr']:.4f} | {r['avg_ssim']:.4f} | "
            f"{(r['total_time_s'] or 0):.1f}s | "
            f"{'—' if dp is None else f'{dp:+.4f} dB'} | "
            f"{f(bb.get('dup_rate'))} | {f(ba.get('dup_rate'))} | "
            f"{f(bb.get('p_same'))} | {f(ba.get('p_same'))} | "
            f"{f(ba.get('insufficient_ratio'))} |"
        )
    lines += ["", "## 逐图 ΔPSNR（避免平均被个别图片主导）", ""]
    if a and a.get("per_image_psnr"):
        lines.append("| 图片 | A baseline | B 仅去重 | C 排除自身+去重 | ΔB | ΔC |")
        lines.append("|---|---|---|---|---|---|")
        b = next((r for r in results if r["name"] and "-B-" in r["name"]), None)
        c = next((r for r in results if r["name"] and "-C-" in r["name"]), None)
        for i in range(len(a["per_image_psnr"])):
            pa = a["per_image_psnr"][i]
            pb = b["per_image_psnr"][i] if b and b.get("per_image_psnr") else None
            pc = c["per_image_psnr"][i] if c and c.get("per_image_psnr") else None
            lines.append(
                f"| kodim{i+1:02d} | {pa:.4f} | {pb:.4f} | {pc:.4f} | "
                f"{pb-pa:+.4f} | {pc-pa:+.4f} |"
            )
    lines += [
        "",
        "## 判读规则（沿用 ROADMAP，全部为待测门槛而非已实现收益）",
        "",
        "- 去重有效：ΔPSNR 稳定 ≥ +0.1 dB，且逐图增益不被单张图主导，额外耗时可接受；",
        "- 若 B/C 与 A 相当或更差：如实记录负面结果，停止投入，不继续加权采样；",
        "- 还需补的简单对照：增大 M / 增加候选数 / 仅去重，排除「搜索预算变多」的解释。",
        "",
        "原始逐图与逐库统计见 `sdgs_ab_results.json` 及各实验目录 `bank_stats.jsonl`。",
    ]
    (REPORT_DIR / "sdgs_ab_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[sdgs] 报告：{REPORT_DIR / 'sdgs_ab_results.md'}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", default="A,B,C", help="只跑指定组，逗号分隔，如 --names B,C")
    ap.add_argument("--collect-only", action="store_true", help="不跑实验，只汇总已有 A/B/C 结果")
    ap.add_argument("--no-wait", action="store_true", help="只创建并启动，不等待完成")
    ap.add_argument("--dry-run", action="store_true", help="只打印配置，不创建实验")
    args = ap.parse_args()

    if args.collect_only:
        _health()
        write_report(collect_results())
        return 0

    if not args.dry_run:
        _health()
    wanted = {x.strip().upper() for x in args.names.split(",")}
    suite = [s for s in build_suite() if s["name"].split("-")[1] in wanted]
    print(f"[sdgs] 本次运行 {len(suite)} 组：{args.names}")

    results = []
    for spec in suite:
        exp_id = create_and_start(spec, args.dry_run)
        if exp_id is None:
            continue
        if args.no_wait:
            results.append({"id": exp_id, "name": spec["name"], "status": "started"})
            continue
        exp = wait(exp_id)
        s = summarize(exp)
        results.append(s)
        if s["status"] != "completed":
            print(f"[sdgs] 未成功 {s['name']}: status={s['status']} error={s.get('error')}")
        else:
            print(f"[sdgs] 完成 {s['name']}: PSNR={s['avg_psnr']} SSIM={s['avg_ssim']} time={s['total_time_s']}s")

    if results and not args.dry_run:
        failed = [r for r in results if r.get("status") not in (None, "completed", "started")]
        if failed:
            print(f"[sdgs] 注意：本次 {len(failed)} 组未成功，报告仅汇总已完成的 A/B/C。")
        write_report(collect_results())
    return 0


if __name__ == "__main__":
    sys.exit(main())
