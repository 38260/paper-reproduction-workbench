"""第三轮损失敏感性分析引擎的验收测试。

原则：所有实验数值只能来自真实结果文件 reports/loss_sensitivity_results.json；
本文件不生成、不注入任何实验数值。classify() 的分支测试只验证判定逻辑本身，
输入是极小的逻辑样本，不参与任何实验结论，也不写入结果文件。
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "papers" / "ZS-HPD" / "reports"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "analyze_loss_sensitivity", ROOT / "tools" / "analyze_loss_sensitivity.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _load_module()


@pytest.fixture(scope="module")
def src():
    p = REPORTS / "loss_sensitivity_results.json"
    assert p.exists(), "缺少真实结果文件，请先运行 run_loss_sensitivity.py"
    return json.loads(p.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def analysis(mod):
    """用最新真实结果即时重算（不落盘），避免分析产物滞后于增量汇总。"""
    return mod.build(write=False)


def test_completed_count_matches_real_results(mod, src, analysis):
    """聚合文件里的完成数必须等于真实结果中 completed 且 PSNR 有效的行数。"""
    real = [
        r for r in src["experiments"]
        if r.get("status") == "completed"
        and isinstance(r.get("avg_psnr"), (int, float))
        and math.isfinite(r["avg_psnr"])
        and not r.get("shared_with")  # B0 共享 A0，不重复计数
    ]
    assert analysis["n_experiments_completed"] == len(real)


def test_no_fabricated_psnr(mod, src, analysis):
    """每个聚合行的 PSNR 都必须在真实结果里有同 tag/level/direction 的原始值。"""
    real = {}
    for r in src["experiments"]:
        if r.get("status") == "completed" and isinstance(r.get("avg_psnr"), (int, float)):
            real[(r["direction"], str(r["level"]), r["tag"])] = float(r["avg_psnr"])
    direction_key = {"A": "spectral", "B": "fusion"}
    for key, d in analysis["directions"].items():
        for lv, lv_data in d["by_level"].items():
            for row in lv_data["rows"]:
                k = (next(k for k, v in direction_key.items() if v == key), lv, row["tag"])
                assert k in real, f"聚合行凭空出现：{k}"
                assert abs(float(row["avg_psnr"]) - real[k]) < 1e-9


def test_levels_not_invented(mod, analysis):
    """只报告真实完成的噪声档，缺失档位不补数据。"""
    assert set(analysis["levels_present"]) <= {10, 25, 50}
    for key, d in analysis["directions"].items():
        for lv in d["by_level"]:
            assert lv in [str(x) for x in analysis["levels_present"]]
            assert d["by_level"][lv]["rows"], f"{key} σ={lv} 没有任何真实行"


def test_oracle_formula(mod, analysis):
    """自适应潜力 = 逐图最优平均 PSNR − 全局最佳固定平均 PSNR。"""
    for key, d in analysis["directions"].items():
        for lv, lv_data in d["by_level"].items():
            o = lv_data["oracle"]
            if o["potential_db"] is None or o["avg_psnr"] is None:
                continue
            expected = o["avg_psnr"] - lv_data["best_fixed"]["avg_psnr"]
            assert abs(o["potential_db"] - expected) < 1e-9


def test_verdict_is_data_driven(mod, analysis):
    """裁定必须是 A/B/C/D（或数据不足占位），且理由与情形对应。"""
    for key, v in analysis["verdict"].items():
        assert v["case"] in ("A", "B", "C", "D", "—")
        assert isinstance(v["reason"], str) and v["reason"]
        assert analysis["directions"][key]["verdict"]["case"] == v["case"]


def test_three_reports_exist_and_are_real(mod, analysis):
    names = ["loss_spectral_report.md", "loss_fusion_report.md", "loss_adaptive_potential.md"]
    for n in names:
        p = REPORTS / n
        assert p.exists(), f"缺少报告 {n}"
        txt = p.read_text(encoding="utf-8")
        assert "真实" in txt and "情形" in txt, f"{n} 缺少数据口径说明"
        assert "数据源" in txt or "真实训练" in txt or "真实实验" in txt


def test_chart_export_from_real_analysis(mod, analysis, tmp_path):
    """总览图必须由真实聚合数据生成，且能导出 PNG/SVG。"""
    import sys
    sys.path.insert(0, str(ROOT / "platform"))
    from visualization import charts

    png = charts.plot_loss_sensitivity(analysis, tmp_path / "overview.png", "png")
    svg = charts.plot_loss_sensitivity(analysis, tmp_path / "overview.svg", "svg")
    assert png.stat().st_size > 5000 and svg.stat().st_size > 5000


def test_classify_logic_branches(mod):
    """纯逻辑测试：验证 A/B/C/D 四种判定分支（不产生任何实验数据）。"""

    # 情形 A：默认接近最优
    v = mod.classify({25: {"gain_best_over_default_db": 0.02,
                           "best_fixed": {"tag": "A0"},
                           "oracle": {"potential_db": 0.02, "dominant_ratio": 1.0,
                                      "median_delta_best_fixed_vs_default": 0.02,
                                      "top2_positive_share": 0.4}}})
    assert v["case"] == "A"

    # 情形 C：Oracle 潜力大且逐图最优分散
    v = mod.classify({25: {"gain_best_over_default_db": 0.6,
                           "best_fixed": {"tag": "A3"},
                           "oracle": {"potential_db": 0.35, "dominant_ratio": 0.4,
                                      "median_delta_best_fixed_vs_default": 0.3,
                                      "top2_positive_share": 0.3}}})
    assert v["case"] == "C"

    # 情形 D：平均提升由少数图贡献（逐图中位差 ≤ 0）
    v = mod.classify({10: {"gain_best_over_default_db": 0.2,
                           "best_fixed": {"tag": "A2"},
                           "oracle": {"potential_db": 0.05, "dominant_ratio": 0.8,
                                      "median_delta_best_fixed_vs_default": -0.01,
                                      "top2_positive_share": 0.9}},
                       25: {"gain_best_over_default_db": 0.2,
                            "best_fixed": {"tag": "A2"},
                            "oracle": {"potential_db": 0.05, "dominant_ratio": 0.8,
                                       "median_delta_best_fixed_vs_default": -0.01,
                                       "top2_positive_share": 0.9}}})
    assert v["case"] == "D"

    # 情形 B：多档稳定优于默认、同一最佳配置、图片间最优一致
    v = mod.classify({10: {"gain_best_over_default_db": 0.2,
                           "best_fixed": {"tag": "A2"},
                           "oracle": {"potential_db": 0.02, "dominant_ratio": 0.9,
                                      "median_delta_best_fixed_vs_default": 0.1,
                                      "top2_positive_share": 0.4}},
                       25: {"gain_best_over_default_db": 0.2,
                            "best_fixed": {"tag": "A2"},
                            "oracle": {"potential_db": 0.02, "dominant_ratio": 0.9,
                                       "median_delta_best_fixed_vs_default": 0.1,
                                       "top2_positive_share": 0.4}}})
    assert v["case"] == "B"

    # 空数据不臆造结论
    assert mod.classify({})["case"] == "—"
