"""复现差距判定规则测试：确认「不可比就不算差距」这条底线不被绕过。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "platform"))

from experiment_manager.report import compare  # noqa: E402

PAPER = {
    "results": [
        {"key": "g25", "dataset": "Kodak24", "noise": "gaussian", "level": 25,
         "paper_psnr": 29.88, "paper_ssim": 0.8376, "source": "Table 1"},
        {"key": "g50", "dataset": "Kodak24", "noise": "gaussian", "level": 50,
         "paper_psnr": 26.36, "paper_ssim": 0.7332, "source": "Table 1"},
    ],
    "efficiency": {"inference_latency_s": 28, "peak_memory_mb": 780, "params_exact_from_code": 126195},
}


def _exp(**over):
    cfg = {
        "noise": {"type": "gaussian", "level": 25},
        "dataset": {"crop": 256, "images": [], "max_images": 0},
        "training": {"max_epoch": 1500},
        "loss": {"alpha": 0.5, "beta": 1.0},
        "innovation": {"spectral_weight": "paper", "early_stop": False},
    }
    for k, v in over.items():
        if isinstance(v, dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    return {"config": cfg, "summary": {"avg_psnr_final": 29.81, "avg_ssim_final": 0.835, "count": 24,
                                       "avg_time_s": 30.2, "peak_mem_mb": 910, "params": 126195}}


def test_full_standard_run_is_comparable_and_within_tolerance():
    row = [r for r in compare(_exp(), PAPER)["rows"] if r["key"] == "g25"][0]
    assert row["comparable"] is True
    assert row["delta_psnr"] == -0.07
    assert row["verdict"] == "达预期"


def test_quick_mode_is_not_comparable():
    exp = _exp()
    exp["config"]["training"]["max_epoch"] = 150
    row = [r for r in compare(exp, PAPER)["rows"] if r["key"] == "g25"][0]
    assert row["comparable"] is False
    assert row["verdict"] == "条件不可比"
    assert any("150" in x for x in row["reasons"])


def test_subset_is_not_comparable():
    exp = _exp()
    exp["config"]["dataset"]["max_images"] = 2
    row = [r for r in compare(exp, PAPER)["rows"] if r["key"] == "g25"][0]
    assert row["comparable"] is False


def test_other_noise_level_not_attributed():
    row = [r for r in compare(_exp(), PAPER)["rows"] if r["key"] == "g50"][0]
    assert row["repro_psnr"] is None
    assert row["verdict"] == "未复现"


def test_large_drop_is_flagged():
    exp = _exp()
    exp["summary"]["avg_psnr_final"] = 28.9
    row = [r for r in compare(exp, PAPER)["rows"] if r["key"] == "g25"][0]
    assert row["verdict"] == "未达预期"


def test_innovation_switch_blocks_comparability():
    exp = _exp()
    exp["config"]["innovation"]["spectral_weight"] = "adaptive"
    row = [r for r in compare(exp, PAPER)["rows"] if r["key"] == "g25"][0]
    assert row["verdict"] == "条件不可比"


def test_efficiency_rows_built():
    rows = compare(_exp(), PAPER)["efficiency"]
    assert {r["metric"] for r in rows} == {"单图平均耗时", "峰值显存", "网络参数量"}
