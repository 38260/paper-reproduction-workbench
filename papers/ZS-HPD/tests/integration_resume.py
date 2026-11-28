"""真实中断恢复测试（需要 GPU 与实际训练，不是 mock）。

流程：
    启动 → 跑到中途「暂停」→ 恢复 → 再跑到中途「强杀进程」→ 从断点恢复 → 完成
断言：
    1. 暂停后确实写出了 checkpoint，且状态为 paused；
    2. 恢复时从 checkpoint 记录的 step 继续，而不是从 0 开始；
    3. 进程被强杀后状态仍为 running（真实崩溃现场），恢复后能继续；
    4. 最终 images.jsonl 只有一条记录（没有把同一张图重复算两次），steps == max_epoch。

用法：
    python integration_resume.py --epochs 120 --ckpt 20
"""

from __future__ import annotations

import argparse
import json

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
REPO = PAPER.parent.parent
RUNNER = PAPER / "reproduction" / "runner.py"
WORK = PAPER / "experiments" / f"_resume_test_{time.strftime('%Y%m%d_%H%M%S')}"
PY = REPO / ".venv-zshpd" / "Scripts" / "python.exe"


def read_state() -> dict:
    p = WORK / "state.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def wait_for(pred, timeout: float, interval: float = 0.5, desc: str = "") -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(interval)
    print(f"  ! 等待超时（{desc}）")
    return False


def spawn() -> subprocess.Popen:
    log = open(WORK / "logs" / "stdout.log", "a", encoding="utf-8")
    return subprocess.Popen(
        [str(PY), "-u", str(RUNNER), "--experiment-dir", str(WORK), "--config", str(WORK / "config.json")],
        cwd=str(REPO),
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--ckpt", type=int, default=20)
    args = ap.parse_args()

    (WORK / "logs").mkdir(parents=True)

    # 用标准配置构造一个短跑版本，保证路径与真实实验完全一致
    import tomllib

    with open(PAPER / "configs" / "quick_validation.toml", "rb") as f:
        cfg = tomllib.load(f)
    cfg.setdefault("dataset", {})["path"] = str(PAPER / "datasets" / "kodak24")
    cfg["dataset"]["images"] = ["kodim01.png"]
    cfg["training"]["max_epoch"] = args.epochs
    cfg["training"]["log_interval"] = 5
    cfg.setdefault("checkpoint", {})["interval"] = args.ckpt
    cfg.setdefault("experiment", {})["seed"] = 1234
    cfg.setdefault("paper", {})["id"] = "ZS-HPD"
    (WORK / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    (WORK / "control.json").write_text(json.dumps({"command": None}), encoding="utf-8")
    (WORK / "state.json").write_text(json.dumps({"status": "pending"}), encoding="utf-8")

    report = {"epochs": args.epochs, "ckpt_interval": args.ckpt}
    t_start = time.time()

    # ---- 1. 启动并暂停 ----
    print("[1] 启动实验，跑到 40 步后请求暂停")
    proc = spawn()
    ok = wait_for(lambda: (read_state().get("current_step") or 0) >= 40, 600, desc="跑到 40 步")
    assert ok, "实验没能跑到 40 步"
    (WORK / "control.json").write_text(json.dumps({"command": "pause", "issued_at": time.time()}), encoding="utf-8")
    proc.wait(timeout=180)
    st = read_state()
    assert st.get("status") == "paused", f"暂停后状态应为 paused，实际 {st.get('status')}"
    manifest = json.loads((WORK / "checkpoints" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["entries"], "暂停后没有产生 checkpoint"
    pause_step = max(e["step"] for e in manifest["entries"].values())
    report["paused_at_step"] = pause_step
    report["ckpt_after_pause"] = manifest["latest"]
    print(f"    OK 暂停于 step {pause_step}，checkpoint={manifest['latest']}")

    # ---- 2. 恢复并强杀 ----
    print("[2] 恢复实验，再跑一段后强杀进程（模拟崩溃）")
    proc = spawn()
    ok = wait_for(
        lambda: (read_state().get("current_step") or 0) >= min(pause_step + 2 * args.ckpt, args.epochs - 10),
        600,
        desc="恢复到中途",
    )
    assert ok, "恢复后没有继续推进"
    resumed_step = read_state().get("current_step")
    proc.kill()
    proc.wait(timeout=30)
    time.sleep(1.5)
    st = read_state()
    assert st.get("status") == "running", f"强杀后 state 应停留在 running（崩溃现场），实际 {st.get('status')}"
    report["killed_at_step"] = resumed_step
    print(f"    OK 在 step {resumed_step} 处强杀，state 仍为 running")

    # ---- 3. 再次恢复直到完成 ----
    print("[3] 从断点恢复并跑完")
    proc = spawn()
    ok = wait_for(lambda: read_state().get("status") in ("completed", "failed", "stopped", "paused"), 1800, desc="完成")
    proc.wait(timeout=60)
    st = read_state()
    assert ok and st.get("status") == "completed", f"最终状态异常：{st.get('status')} / {st.get('error')}"

    rows = [json.loads(x) for x in (WORK / "images.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(rows) == 1, f"images.jsonl 应有 1 条记录，实际 {len(rows)}"
    assert rows[0]["steps"] == args.epochs, f"最终步数 {rows[0]['steps']} != {args.epochs}"
    report["final"] = rows[0]
    report["wall_seconds"] = round(time.time() - t_start, 1)

    log = (WORK / "logs" / "run.log").read_text(encoding="utf-8", errors="replace")
    report["resume_events"] = log.count("从 ckpt_") + log.count("恢复（图片")
    assert "从 ckpt_" in log, "日志里没有断点恢复记录"

    (WORK / "resume_test_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n==== 通过 ====")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
