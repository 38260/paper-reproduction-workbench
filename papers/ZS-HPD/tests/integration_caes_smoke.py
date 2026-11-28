"""CAES 引擎集成冒烟：1 张图 × 120 步，真实跑 GPU 训练循环。

验证四件事：
  1. 固定验证伪样本能在 fork_rng 隔离下构建，_caes_eval 不崩；
  2. 检测点把 caes_* 字段写进 metrics.jsonl；
  3. 学习率里程碑（50 / 100）被区间判定捕获并跳过；
  4. checkpoint 里带 caes 状态，能被 ConvergenceAwareEarlyStopper 读回。

手动运行（需要 CUDA，约 15 秒），不纳入 pytest：
    .venv-zshpd/Scripts/python.exe papers/ZS-HPD/tests/integration_caes_smoke.py
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER / "reproduction"))

from configs import load_config  # noqa: E402
from engine import ExperimentRunner  # noqa: E402


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="caes_smoke_"))
    print(f"[smoke] 临时实验目录：{tmp}")
    try:
        cfg = load_config(PAPER / "configs" / "standard_kodak24_s25.toml")
        cfg["dataset"]["images"] = ["kodim01.png"]
        cfg["training"].update({
            "max_epoch": 120,
            "log_interval": 20,
            "scheduler_milestones": [50, 100],
        })
        cfg["checkpoint"]["interval"] = 50
        cfg["caes"] = {
            "enabled": True,
            "mode": "observe",
            "check_interval": 20,
            "t_min": 0,
            "patience": 2,
            "delta_loss": 0.02,
            "delta_image": 0.002,
            "val_pairs": 2,
            "reset_on_lr_milestone": True,
        }
        cfg.pop("_source", None)
        (tmp / "config.json").write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")

        status = ExperimentRunner(cfg, tmp, resume=False).run()
        assert status == "completed", f"实验未正常完成：{status}"

        # 1) 检测点字段
        metrics = _jsonl(tmp / "metrics.jsonl")
        caes_rows = [m for m in metrics if "caes_r_loss" in m]
        assert len(caes_rows) == 6, f"应有 6 个检测点，实际 {len(caes_rows)}"
        assert [m["step"] for m in caes_rows] == [20, 40, 60, 80, 100, 120]
        print(f"[smoke] 检测点：{[m['step'] for m in caes_rows]}")

        # 2) 里程碑跳过（50 落在 (40,60]，100 落在 (80,100]）
        skipped = [(m["step"], m["caes_skipped"]) for m in caes_rows if m.get("caes_skipped")]
        assert any(s == "lr_milestone" for _, s in skipped), f"未捕获里程碑：{skipped}"
        assert caes_rows[0]["caes_skipped"] == "baseline"
        print(f"[smoke] 跳过项：{skipped}")

        # 3) 真实 R_L / R_X 数值（observe 模式也要算出来）
        valid = [m for m in caes_rows if m.get("caes_r_loss") is not None]
        assert valid, "没有产生任何 R_L / R_X 数值"
        print(f"[smoke] R_L 样例：{[m['caes_r_loss'] for m in valid[:3]]}")
        print(f"[smoke] R_X 样例：{[m['caes_r_image'] for m in valid[:3]]}")

        # 4) checkpoint 里的 CAES 状态可读回
        from caes import CAESConfig, ConvergenceAwareEarlyStopper
        from checkpoint_manager.torch_store import CheckpointStore

        store = CheckpointStore(tmp / "checkpoints", keep_last=3)
        payload, entry = store.latest_valid(image_index=0, config_hash=None)
        assert payload is not None, "没有可用 checkpoint"
        assert "caes" in payload, "checkpoint 缺少 caes 状态"
        state = payload["caes"]
        conf = CAESConfig.from_cfg(cfg)
        restored = ConvergenceAwareEarlyStopper(conf, cfg["training"]["scheduler_milestones"])
        restored.load_state_dict(state)
        assert restored.last_check_step == state["last_check_step"]
        assert restored.last_val_loss is not None
        print(f"[smoke] checkpoint {entry['name']} 内 caes 状态：step={restored.last_check_step} hits={restored.hits}")

        # 5) 图片记录
        images = _jsonl(tmp / "images.jsonl")
        assert len(images) == 1 and images[0]["steps"] == 120
        assert images[0]["caes_mode"] == "observe" and images[0]["early_stopped"] is False
        print(f"[smoke] 图片记录：PSNR={images[0]['psnr_final']} steps={images[0]['steps']} caes_checks={images[0]['caes_checks']}")

        print("[smoke] PASS：CAES 引擎集成正常")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
