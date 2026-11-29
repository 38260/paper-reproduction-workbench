"""第三轮：损失函数敏感性分析实验编排（真实实验，不含任何模拟数据）。

两个方向：
  实验 A（频谱损失权重）：[loss] alpha=lambda_low, beta=lambda_high，权重和恒为 1.5；
      局部/全局融合保持默认 1:1。
  实验 B（局部—全局融合权重）：[loss] local_weight / global_weight，权重和恒为 2；
      频谱权重固定回原论文 0.5 / 1.0。
      （用户方案里的 alpha/beta 对应这里的 local_weight/global_weight；
       现有 loss.alpha/beta 是实验 A 的低/高频权重，两者不冲突。）

A0 与 B0 是同一份默认配置，只训练一次，两组共享这个 Baseline。

统一条件：Kodak24 前 6 张 / CenterCrop 256 / seed=1234 / 1500 步 /
CNN、局部与全局采样、优化器与学习率调度、噪声生成、模型初始化、评价口径全部不变；
关闭 CAES / SDGS / 其它未验证创新机制。

用法：
  .venv-zshpd/Scripts/python.exe tools/run_loss_sensitivity.py --dry-run
  .venv-zshpd/Scripts/python.exe tools/run_loss_sensitivity.py --stage2
  .venv-zshpd/Scripts/python.exe tools/run_loss_sensitivity.py --stage3
  .venv-zshpd/Scripts/python.exe tools/run_loss_sensitivity.py --all
  .venv-zshpd/Scripts/python.exe tools/run_loss_sensitivity.py --collect-only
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
REPORT_DIR = ROOT / "papers" / PAPER_ID / "reports"

# 实验 A：tag, lambda_low, lambda_high（和 1.5）
A_SPECS = [
    ("A0", 0.50, 1.00), ("A1", 1.25, 0.25), ("A2", 1.00, 0.50),
    ("A3", 0.75, 0.75), ("A4", 0.25, 1.25), ("A5", 0.00, 1.50),
]
# 实验 B：tag, local_weight, global_weight（和 2）；B0 == A0，不单独训练
B_SPECS = [
    ("B0", 1.00, 1.00), ("B1", 0.00, 2.00), ("B2", 0.50, 1.50),
    ("B3", 1.50, 0.50), ("B4", 2.00, 0.00),
]
LEVELS = (10, 25, 50)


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
    print(f"[loss] 工作台在线：{out}", flush=True)


def base_overrides(level: int) -> dict:
    return {
        "dataset": {"images": IMAGES, "crop": 256, "max_images": 0},
        "noise": {"type": "gaussian", "level": level},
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
        "sdgs": {"enabled": False},
    }


def spec_for(tag: str, level: int) -> dict | None:
    """B0 与 A0 配置完全相同，不单独训练；汇总时用 A0 同档数据补一行。"""
    if tag == "B0":
        return None
    common = dict(seed=1234, paper_id=PAPER_ID, mode="quick")
    base = base_overrides(level)
    if tag.startswith("A"):
        _name, lo, hi = next(x for x in A_SPECS if x[0] == tag)
        loss = {"alpha": lo, "beta": hi}
        purpose = f"实验A {tag}：低频 {lo} / 高频 {hi}（和 1.5），局部:全局 = 1:1"
    else:
        _name, wl, wg = next(x for x in B_SPECS if x[0] == tag)
        loss = {"alpha": 0.5, "beta": 1.0, "local_weight": wl, "global_weight": wg}
        purpose = f"实验B {tag}：局部 {wl} / 全局 {wg}（和 2），频谱权重固定 0.5/1.0"
    return {
        **common,
        "name": f"loss-{tag}-s{level}-6img",
        "purpose": purpose,
        "overrides": {**base, "loss": loss},
    }


def all_tags() -> list[str]:
    return [x[0] for x in A_SPECS] + [x[0] for x in B_SPECS[1:]]


def build_specs(levels: list[int], tags: list[str]) -> list[dict]:
    out = []
    for level in levels:
        for tag in tags:
            spec = spec_for(tag, level)
            if spec is not None:
                out.append(spec)
    return out


def create_and_start(spec: dict, dry_run: bool) -> str | None:
    print(f"[loss] 创建：{spec['name']}  loss={spec['overrides']['loss']}", flush=True)
    if dry_run:
        return None
    exp = _req("POST", "/api/experiments", spec)
    exp_id = exp["id"]
    _req("POST", f"/api/experiments/{exp_id}/start", {})
    print(f"[loss]   -> {exp_id} 已启动", flush=True)
    return exp_id


def wait(exp_id: str, timeout_s: int = 1800) -> dict:
    t0 = time.time()
    last = ""
    while time.time() - t0 < timeout_s:
        try:
            exp = _req("GET", f"/api/experiments/{exp_id}")
        except Exception as exc:  # noqa: BLE001
            print(f"[loss]   轮询失败（实验进程独立，不受影响）：{exc}", flush=True)
            time.sleep(5)
            continue
        status, step = exp.get("status"), exp.get("current_step")
        msg = f"{status} step={step}"
        if msg != last:
            print(f"[loss]   {exp_id}: {msg}", flush=True)
            last = msg
        if status in ("completed", "failed", "stopped", "paused"):
            return exp
        time.sleep(5)
    raise TimeoutError(f"{exp_id} 在 {timeout_s}s 内未结束")


def _avg(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    return sum(vals) / len(vals) if vals else None


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def summarize(exp: dict) -> dict:
    """汇总单个实验：逐图 PSNR/SSIM + 分项损失统计 + 抽稀曲线。"""
    d = Path(exp["dir"])
    state = json.loads((d / "state.json").read_text(encoding="utf-8"))
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    images = _read_jsonl(d / "images.jsonl")
    mets = _read_jsonl(d / "metrics.jsonl")
    loss_cfg = cfg.get("loss") or {}
    s = state.get("summary") or {}
    psnr = s.get("avg_psnr_final")
    ssim = s.get("avg_ssim_final")
    if psnr is None and images:
        psnr = _avg(images, "psnr_final")
    if ssim is None and images:
        ssim = _avg(images, "ssim_final")

    # 分项损失均值（全部 step、全部图片）
    loss_keys = (
        "loss", "loss_zs", "loss_up", "l_low", "l_high",
        "loss_low_weighted", "loss_high_weighted",
        "loss_local_weighted", "loss_global_weighted",
        "l_low_zs", "l_high_zs", "l_low_up", "l_high_up",
    )
    loss_stats = {k: _avg(mets, k) for k in loss_keys}
    lz, lu = loss_stats.get("loss_zs"), loss_stats.get("loss_up")
    loss_stats["ratio_global_over_local"] = (lu / lz) if (lz and lu and abs(lz) > 1e-12) else None

    # 按 step 跨图平均，得到一条可绘制的曲线（log_interval=50 → 约 30 个点）
    by_step: dict[int, list[dict]] = {}
    for m in mets:
        if isinstance(m.get("step"), int):
            by_step.setdefault(m["step"], []).append(m)
    curve = []
    for st in sorted(by_step):
        rows = by_step[st]
        curve.append({
            "step": st,
            "loss": _avg(rows, "loss"),
            "loss_zs": _avg(rows, "loss_zs"),
            "loss_up": _avg(rows, "loss_up"),
            "l_low": _avg(rows, "l_low"),
            "l_high": _avg(rows, "l_high"),
        })

    name = exp.get("name") or state.get("name") or ""
    tag = name.split("-")[1] if name.startswith("loss-") else ""
    level = cfg.get("noise", {}).get("level")
    return {
        "id": exp["id"],
        "name": name,
        "tag": tag,
        "direction": "A" if tag.startswith("A") else "B",
        "level": level,
        "status": state.get("status"),
        "error": state.get("error"),
        "lambda_low": loss_cfg.get("alpha"),
        "lambda_high": loss_cfg.get("beta"),
        "local_weight": loss_cfg.get("local_weight", 1.0),
        "global_weight": loss_cfg.get("global_weight", 1.0),
        "avg_psnr": psnr,
        "avg_ssim": ssim,
        "total_time_s": s.get("total_time_s"),
        "per_image_psnr": [r.get("psnr_final") for r in images],
        "per_image_ssim": [r.get("ssim_final") for r in images],
        "loss_stats": loss_stats,
        "curve": curve,
    }


def refresh_analysis() -> None:
    """把最新真实结果同步到工作台可视化 JSON 与三份报告；失败不影响实验。"""
    import importlib.util

    p = ROOT / "tools" / "analyze_loss_sensitivity.py"
    try:
        spec = importlib.util.spec_from_file_location("analyze_loss_sensitivity_rt", p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        a = m.build(write=True)
        for name, fn in (
            ("loss_spectral_report.md", m.report_spectral),
            ("loss_fusion_report.md", m.report_fusion),
            ("loss_adaptive_potential.md", m.report_adaptive),
        ):
            (REPORT_DIR / name).write_text(fn(a), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        print(f"[loss] 分析同步失败（不影响实验）：{exc}", flush=True)


def collect_results() -> list[dict]:
    exps = _req("GET", f"/api/experiments?paper_id={PAPER_ID}&limit=400")
    if isinstance(exps, dict):
        exps = exps.get("experiments") or exps.get("items") or []
    hits = [e for e in exps
            if (e.get("name") or "").startswith("loss-")
            and e.get("status") == "completed"]
    # 每个 (tag, level) 取最新完成的一次
    latest: dict[tuple[str, int], dict] = {}
    for e in sorted(hits, key=lambda x: x.get("created_at") or ""):
        parts = (e.get("name") or "").split("-")
        if len(parts) < 3:
            continue
        tag, lvl = parts[1], parts[2]
        if not lvl.startswith("s"):
            continue
        try:
            level = int(lvl[1:])
        except ValueError:
            continue
        latest[(tag, level)] = e

    rows = [summarize(_req("GET", f"/api/experiments/{e['id']}")) for e in latest.values()]

    # B0 与 A0 共享同一份 baseline：补一行引用，避免任何重复训练
    for level in LEVELS:
        a0 = next((r for r in rows if r["tag"] == "A0" and r["level"] == level), None)
        if a0 and not any(r["tag"] == "B0" and r["level"] == level for r in rows):
            b0 = dict(a0)
            b0.update({
                "tag": "B0", "direction": "B",
                "local_weight": 1.0, "global_weight": 1.0,
                "shared_with": f"loss-A0-s{level}-6img",
                "name": f"loss-B0-s{level}-6img (共享 A0)",
            })
            rows.append(b0)

    rows.sort(key=lambda r: (r["direction"], r["level"], r["tag"]))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "method": "真实实验；Kodak24 前 6 张 / CenterCrop 256 / seed=1234 / 1500 步；关闭 CAES/SDGS",
        "conditions": {
            "images": IMAGES, "crop": 256, "seed": 1234, "max_epoch": 1500,
            "levels": list(LEVELS),
            "a_weights": [{"tag": t, "lambda_low": lo, "lambda_high": hi} for t, lo, hi in A_SPECS],
            "b_weights": [{"tag": t, "local_weight": wl, "global_weight": wg} for t, wl, wg in B_SPECS],
            "shared_baseline": "A0 == B0（同一份实验，不重复训练）",
        },
        "experiments": rows,
    }
    (REPORT_DIR / "loss_sensitivity_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    refresh_analysis()
    return rows


def print_summary(rows: list[dict]) -> None:
    print("\n[loss] ===== 已完成实验汇总 =====", flush=True)
    for level in LEVELS:
        sub = [r for r in rows if r["level"] == level and r.get("avg_psnr") is not None]
        if not sub:
            continue
        print(f"--- σ={level} ---", flush=True)
        for r in sorted(sub, key=lambda x: x["tag"]):
            print(f"  {r['tag']:>3}  PSNR={r['avg_psnr']:.4f}  SSIM={r['avg_ssim']:.4f}  "
                  f"time={r.get('total_time_s')}s  {r['name']}", flush=True)
    print(f"[loss] 共 {len(rows)} 行（含 B0 共享行）；原始结果："
          f"{REPORT_DIR / 'loss_sensitivity_results.json'}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage2", action="store_true", help="阶段二：只跑 σ=25 的全部权重配置")
    ap.add_argument("--stage3", action="store_true", help="阶段三：只跑 σ=10 / 50 的全部权重配置")
    ap.add_argument("--all", action="store_true", help="跑全部 3 档全部权重配置")
    ap.add_argument("--levels", default="", help="自定义噪声档，逗号分隔，如 10,25")
    ap.add_argument("--names", default="", help="只跑指定 tag，逗号分隔，如 A1,B2")
    ap.add_argument("--collect-only", action="store_true", help="不跑实验，只汇总已有结果")
    ap.add_argument("--no-wait", action="store_true", help="只创建并启动，不等待完成")
    ap.add_argument("--dry-run", action="store_true", help="只打印配置，不创建实验")
    ap.add_argument("--skip-completed", action="store_true",
                    help="断点续跑：跳过已有 completed 结果的 (tag, level)，不重复训练")
    ap.add_argument("--force", action="store_true",
                    help="与 --skip-completed 配合时仍强制重跑（默认忽略）")
    args = ap.parse_args()

    if args.collect_only:
        _health()
        print_summary(collect_results())
        return 0

    if args.stage2:
        levels = [25]
    elif args.stage3:
        levels = [10, 50]
    elif args.all:
        levels = list(LEVELS)
    elif args.levels:
        levels = [int(x) for x in args.levels.split(",")]
    else:
        levels = [25]

    tags = [x.strip().upper() for x in args.names.split(",")] if args.names else all_tags()
    if "B0" in tags:
        print("[loss] B0 与 A0 配置完全相同，按规范不单独训练（汇总时自动补行）", flush=True)
        tags = [t for t in tags if t != "B0"]
    specs = build_specs(levels, tags)
    print(f"[loss] 本次 {len(specs)} 组实验：levels={levels} tags={tags}", flush=True)

    if not args.dry_run:
        _health()

    if args.skip_completed and not args.force and not args.dry_run:
        try:
            done = {(r["tag"], r["level"]) for r in collect_results()
                    if r.get("status") == "completed" and r.get("tag")}
        except Exception as exc:  # noqa: BLE001
            print(f"[loss] 读取已完成结果失败，按全量执行：{exc}", flush=True)
            done = set()

        def _key(name: str) -> tuple[str, int]:
            parts = name.split("-")
            return parts[1], int(parts[2][1:])

        before = len(specs)
        specs = [s for s in specs if _key(s["name"]) not in done]
        print(f"[loss] 断点续跑：已完成 {len(done)} 个 (tag, level)，"
              f"跳过 {before - len(specs)} 组，剩余 {len(specs)} 组", flush=True)

    for spec in specs:
        if args.dry_run:
            print(json.dumps(spec, ensure_ascii=False, indent=2), flush=True)
            continue
        exp_id = create_and_start(spec, False)
        if exp_id is None or args.no_wait:
            continue
        exp = wait(exp_id)
        s = summarize(exp)
        if s["status"] != "completed":
            print(f"[loss] 未成功 {s['name']}: status={s['status']} error={s.get('error')}", flush=True)
        else:
            print(f"[loss] 完成 {s['name']}: PSNR={s['avg_psnr']} SSIM={s['avg_ssim']} "
                  f"time={s['total_time_s']}s", flush=True)
        # 每完成一组就增量落盘：即使编排进程被中断，已完成结果仍可从工作台汇总
        if not args.dry_run:
            try:
                collect_results()
            except Exception as exc:  # noqa: BLE001
                print(f"[loss] 增量汇总失败（不影响后续实验）：{exc}", flush=True)

    if not args.dry_run:
        print_summary(collect_results())
    return 0


if __name__ == "__main__":
    sys.exit(main())
