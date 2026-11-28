"""配置指纹与噪声覆盖规则的单元测试（不依赖 GPU）。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPRO = Path(__file__).resolve().parents[1] / "reproduction"
sys.path.insert(0, str(REPRO))

from configs import DEFAULTS, load_config, resolved_params, training_fingerprint  # noqa: E402


def _cfg(tmp_path, **over):
    import tomllib

    base = {
        "experiment": {"seed": 1234},
        "dataset": {"path": "datasets/kodak24"},
        "noise": {"type": "gaussian", "level": 25},
        "training": {"max_epoch": 1500},
    }
    p = tmp_path / "c.toml"
    buf = []
    for sec, vals in base.items():
        buf.append(f"[{sec}]")
        for k, v in vals.items():
            buf.append(f"{k} = {v!r}".replace("'", '"'))
    p.write_text("\n".join(buf), encoding="utf-8")
    return load_config(p)


def test_defaults_are_filled(tmp_path):
    cfg = _cfg(tmp_path)
    assert cfg["training"]["patch_size"] == 9
    assert cfg["loss"]["alpha"] == 0.5
    assert cfg["checkpoint"]["interval"] == 100


def test_fingerprint_ignores_log_interval(tmp_path):
    cfg = _cfg(tmp_path)
    fp1 = training_fingerprint(cfg)
    cfg["training"]["log_interval"] = 999
    cfg["checkpoint"]["interval"] = 7
    assert training_fingerprint(cfg) == fp1


def test_fingerprint_changes_with_training_params(tmp_path):
    cfg = _cfg(tmp_path)
    fp1 = training_fingerprint(cfg)
    cfg["training"]["max_epoch"] = 1200
    assert training_fingerprint(cfg) != fp1


def test_fingerprint_changes_with_noise_level(tmp_path):
    cfg = _cfg(tmp_path)
    fp1 = training_fingerprint(cfg)
    cfg["noise"]["level"] = 50
    assert training_fingerprint(cfg) != fp1


@pytest.mark.parametrize(
    "level,sigma,m",
    [(10, 8, 4), (24, 8, 4), (25, 10, 8), (26, 15, 8), (50, 15, 8)],
)
def test_upstream_noise_override_rule(tmp_path, level, sigma, m):
    cfg = _cfg(tmp_path)
    cfg["noise"]["level"] = level
    out = resolved_params(cfg)
    assert out["sigma_g_effective"] == sigma
    assert out["M_effective"] == m


def test_override_can_be_disabled(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["noise"]["level"] = 50
    cfg["training"]["auto_override_by_noise"] = False
    out = resolved_params(cfg)
    assert out["sigma_g_effective"] == DEFAULTS["training"]["sigma_g"]
    assert out["M_effective"] == DEFAULTS["training"]["M"]


def test_fingerprint_tolerates_missing_new_field(tmp_path):
    """新增指纹字段后，老配置快照（缺 loss.type）不能抛错，且应与显式 spectral 同指纹。"""
    cfg = _cfg(tmp_path)
    cfg["loss"].pop("type", None)          # 模拟 16:31 之前写下的旧快照
    fp_old = training_fingerprint(cfg)
    cfg["loss"]["type"] = "spectral"
    assert training_fingerprint(cfg) == fp_old
    cfg["loss"]["type"] = "mse"
    assert training_fingerprint(cfg) != fp_old


def test_caes_disabled_absent_or_observe_keeps_fingerprint(tmp_path):
    """最关键的回归：引入 CAES 不能让任何历史实验的断点失效。"""
    cfg = _cfg(tmp_path)
    baseline = training_fingerprint(cfg)          # 默认 enabled=false

    cfg["caes"]["enabled"] = True
    cfg["caes"]["mode"] = "observe"               # 只观测、不改变训练轨迹
    assert training_fingerprint(cfg) == baseline

    cfg["caes"]["enabled"] = False
    cfg["caes"]["mode"] = "dual"
    assert training_fingerprint(cfg) == baseline

    cfg.pop("caes")                               # 老配置根本没有 [caes] 段
    assert training_fingerprint(cfg) == baseline


def test_caes_active_changes_fingerprint(tmp_path):
    cfg = _cfg(tmp_path)
    baseline = training_fingerprint(cfg)
    cfg["caes"]["enabled"] = True
    cfg["caes"]["mode"] = "dual"
    fp = training_fingerprint(cfg)
    assert fp != baseline

    cfg["caes"]["mode"] = "loss_only"
    assert training_fingerprint(cfg) != fp
    cfg["caes"]["mode"] = "dual"
    assert training_fingerprint(cfg) == fp


def test_caes_params_change_fingerprint(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["caes"].update({"enabled": True, "mode": "dual"})
    fp = training_fingerprint(cfg)
    base_caes = dict(cfg["caes"])
    for key, value in (("patience", 5), ("delta_loss", 0.05), ("check_interval", 25), ("t_min", 500)):
        cfg["caes"] = dict(base_caes) | {key: value}
        assert training_fingerprint(cfg) != fp, key
    cfg["caes"] = base_caes
    assert training_fingerprint(cfg) == fp


def test_defaults_expose_caes(tmp_path):
    cfg = _cfg(tmp_path)
    assert cfg["caes"]["enabled"] is False
    assert cfg["caes"]["mode"] == "dual"
    assert cfg["caes"]["check_interval"] == 50
