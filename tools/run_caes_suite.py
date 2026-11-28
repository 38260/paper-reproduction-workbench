"""CAES 实验套件：通过工作台 HTTP API 创建并串行启动实验。

分两阶段，对应「先确认问题，再设计/验证方案」的研究顺序：

  --stage observe   只跑 observe 模式（不早停），记录真实 R_L / R_X 曲线，
                    同时作为 1500 步固定预算 Baseline；跑完用它标定阈值。
  --stage verify    用标定后的阈值跑 dual / dual-conservative / loss_only /
                    image_only，以及 fixed-700 / fixed-1000 两个等预算对照。

阈值从 papers/ZS-HPD/configs/caes_calibrated.json 读取；文件不存在时用
configs.py 的默认值并打印醒目提示（此时 verify 结果不应写进正式结论）。

等预算对照是**证伪关键**：若「无脑少跑 700 步」和 CAES 结果差不多，
自适应的额外复杂度就没有收益，结论必须如实写成「不必要的复杂化」。

用法：
  .venv-zshpd/Scripts/python.exe tools/run_caes_suite.py --stage observe
  .venv-zshpd/Scripts/python.exe tools/run_caes_suite.py --stage verify
  .venv-zshpd/Scripts/python.exe tools/run_caes_suite.py --stage verify --no-wait
  .venv-zshpd/Scripts/python.exe tools/run_caes_suite.py --stage observe --dry-run

所有实验都用 Kodak24 前 6 张、高斯 σ=25、seed=1234，与
reports/innovation3_diagnosis.md 的诊断实验条件完全一致，便于逐图对齐。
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
CALIBRATED = ROOT / "papers" / "ZS-HPD" / "configs" / "caes_calibrated.json"

FALLBACK_THRESHOLDS = {
    "delta_loss": 0.02,
    "delta_image": 0.002,
    "t_min": 300,
    "patience": 3,
    "check_interval": 50,
}


def _req(method: str, path: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        BASE + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{method} {path} -> HTTP {exc.code}: {exc.read().decode('utf-8')}") from exc


def _health() -> None:
    try:
        out = _req("GET", "/api/health")
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"工作台未启动或不可达：{exc}\n请先运行 start.bat / start.sh") from exc
    print(f"[suite] 工作台在线：{out}")


def thresholds() -> dict:
    if CALIBRATED.exists():
        th = json.loads(CALIBRATED.read_text(encoding="utf-8"))
        print(f"[suite] 使用标定阈值：{CALIBRATED.name}")
        print(f"[suite]   主方案 δ_L={th['delta_loss']} δ_X={th['delta_image']} P={th['patience']} T_min={th['t_min']}")
        c = th.get("conservative") or {}
        print(f"[suite]   保守方案 δ_L={c.get('delta_loss')} δ_X={c.get('delta_image')} P={c.get('patience')}")
        return th
    print("[suite] ⚠ 未找到 caes_calibrated.json，使用未标定默认阈值（仅用于 observe）")
    return dict(FALLBACK_THRESHOLDS)


def base_overrides(max_epoch: int = 1500) -> dict:
    return {
        "dataset": {"images": IMAGES, "crop": 256, "max_images": 0},
        "noise": {"type": "gaussian", "level": 25},
        "training": {
            "max_epoch": max_epoch,
            "log_interval": 50,
            "probe_psnr_interval": 50,
            "scheduler_milestones": [500, 1000],
        },
        "checkpoint": {"interval": 100},
        "innovation": {
            "spectral_weight": "paper",
            "global_sampling": "paper",
            "early_stop": False,
        },
    }


def caes_override(mode: str, th: dict) -> dict:
    return {
        "caes": {
            "enabled": mode != "off",
            "mode": mode,
            "check_interval": th.get("check_interval", 50),
            "t_min": th.get("t_min", 300),
            "patience": th.get("patience", 3),
            "delta_loss": th.get("delta_loss", 0.02),
            "delta_image": th.get("delta_image", 0.002),
            "val_pairs": 4,
            "reset_on_lr_milestone": True,
        }
    }


def build_suite(stage: str, th: dict) -> list[dict]:
    common = dict(seed=1234, paper_id=PAPER_ID, mode="quick")
    if stage == "observe":
        return [{
            **common,
            "name": "caes-observe-s25-6img",
            "purpose": "CAES 阈值标定：固定 1500 步，仅记录 R_L/R_X，绝不早停（同时作为 Baseline）",
            "overrides": {**base_overrides(), **caes_override("observe", th)},
        }]

    cons = th.get("conservative") or th
    return [
        {
            **common,
            "name": "caes-dual-s25-6img",
            "purpose": "CAES 主方案（省算力优先）：R_L 与 R_X 双判据",
            "overrides": {**base_overrides(), **caes_override("dual", th)},
        },
        {
            **common,
            "name": "caes-dual-conservative-s25-6img",
            "purpose": "CAES 保守方案（质量优先）：更严阈值、保留防抖",
            "overrides": {**base_overrides(), **caes_override("dual", cons)},
        },
        {
            **common,
            "name": "caes-loss-only-s25-6img",
            "purpose": "CAES 消融 A：仅验证 loss 变化率 R_L",
            "overrides": {**base_overrides(), **caes_override("loss_only", th)},
        },
        {
            **common,
            "name": "caes-image-only-s25-6img",
            "purpose": "CAES 消融 B：仅去噪输出稳定性 R_X",
            "overrides": {**base_overrides(), **caes_override("image_only", th)},
        },
        {
            **common,
            "name": "caes-fixed700-s25-6img",
            "purpose": "证伪对照：无脑固定 700 步（与 dual 平均停止步数接近），不早停",
            "overrides": {**base_overrides(700), **caes_override("off", th)},
        },
        {
            **common,
            "name": "caes-fixed1000-s25-6img",
            "purpose": "等预算对照：固定 1000 步，不早停",
            "overrides": {**base_overrides(1000), **caes_override("off", th)},
        },
    ]


def create_and_start(spec: dict, dry_run: bool) -> str | None:
    print(f"[suite] 创建：{spec['name']}  mode={spec['mode']} seed={spec['seed']}")
    if dry_run:
        print(json.dumps(spec["overrides"], ensure_ascii=False, indent=2))
        return None
    exp = _req("POST", "/api/experiments", spec)
    exp_id = exp["id"]
    print(f"[suite]   -> {exp_id}")
    _req("POST", f"/api/experiments/{exp_id}/start", {})
    print("[suite]   -> 已启动")
    return exp_id


def wait(exp_id: str, timeout_s: int = 1800) -> dict:
    t0 = time.time()
    last = ""
    while time.time() - t0 < timeout_s:
        exp = _req("GET", f"/api/experiments/{exp_id}")
        status = exp.get("status")
        step = exp.get("current_step")
        msg = f"{status} step={step}"
        if msg != last:
            print(f"[suite]   {exp_id}: {msg}")
            last = msg
        if status in ("completed", "failed", "stopped", "paused"):
            return exp
        time.sleep(5)
    raise TimeoutError(f"{exp_id} 在 {timeout_s}s 内未结束")


def summarize(exp_id: str) -> dict:
    exp = _req("GET", f"/api/experiments/{exp_id}")
    d = Path(exp["dir"])
    state = json.loads((d / "state.json").read_text(encoding="utf-8"))
    images = [json.loads(l) for l in (d / "images.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return {
        "id": exp_id,
        "status": state.get("status"),
        "mode": exp.get("mode"),
        "caes": (exp.get("config") or {}).get("caes", {}).get("mode", "off"),
        "avg_psnr": state.get("summary", {}).get("avg_psnr_final"),
        "avg_ssim": state.get("summary", {}).get("avg_ssim_final"),
        "avg_steps": state.get("summary", {}).get("avg_steps"),
        "total_time_s": state.get("summary", {}).get("total_time_s"),
        "early_stopped": state.get("summary", {}).get("early_stopped_count"),
        "steps_per_image": [r.get("steps") for r in images],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("observe", "verify"), required=True)
    ap.add_argument("--no-wait", action="store_true", help="只创建并启动，不等待完成")
    ap.add_argument("--dry-run", action="store_true", help="只打印配置，不创建实验")
    args = ap.parse_args()

    if not args.dry_run:
        _health()
    th = thresholds()
    suite = build_suite(args.stage, th)
    print(f"[suite] stage={args.stage} 共 {len(suite)} 个实验")

    results = []
    for spec in suite:
        exp_id = create_and_start(spec, args.dry_run)
        if exp_id is None:
            continue
        if args.no_wait:
            results.append({"id": exp_id, "status": "started"})
            continue
        wait(exp_id)
        s = summarize(exp_id)
        results.append(s)
        print(f"[suite] 完成 {s['id']}: PSNR={s['avg_psnr']} steps={s['avg_steps']} time={s['total_time_s']}s")

    if results:
        out = ROOT / "papers" / "ZS-HPD" / "reports" / f"caes_{args.stage}_results.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[suite] 汇总写入 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
