"""实验进程入口。

用法：
    python runner.py --experiment-dir <实验目录> --config <config.json>

约定：
  * 退出码 0 = 正常结束（completed / paused / stopped 都算正常退出）
  * 退出码 2 = 执行失败（可从最近 checkpoint 重试）
真实验状态一律以实验目录下的 state.json 为准，工作台只读它。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPRO_DIR = Path(__file__).resolve().parent
PAPER_DIR = REPRO_DIR.parent
REPO_ROOT = PAPER_DIR.parent.parent

for p in (str(REPO_ROOT), str(REPRO_DIR), str(PAPER_DIR / "upstream")):
    if p not in sys.path:
        sys.path.insert(0, p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment-dir", required=True)
    ap.add_argument("--config", required=True, help="工作台写好的 config.json 快照")
    ap.add_argument("--no-resume", action="store_true", help="忽略已有 checkpoint，从第 0 步开始")
    args = ap.parse_args()

    from configs import training_fingerprint  # noqa: E402
    from engine import ExperimentRunner  # noqa: E402

    exp_dir = Path(args.experiment_dir).resolve()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg.pop("_source", None)

    runner = ExperimentRunner(cfg, exp_dir, resume=not args.no_resume)
    runner.stream(
        "boot",
        f"pid={__import__('os').getpid()} config_hash={training_fingerprint(cfg)} "
        f"python={sys.version.split()[0]}",
    )
    status = runner.run()
    return 0 if status in ("completed", "paused", "stopped") else 2


if __name__ == "__main__":
    sys.exit(main())
