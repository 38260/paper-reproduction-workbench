"""CAES 判定器单元测试（纯 CPU，不跑训练）。

覆盖：双判据、t_min、patience 防抖、lr 里程碑重置、observe 不早停、
消融分支、checkpoint 状态往返。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPRO = Path(__file__).resolve().parents[1] / "reproduction"
sys.path.insert(0, str(REPRO))

from caes import CAESConfig, ConvergenceAwareEarlyStopper, describe_caes  # noqa: E402


def _conf(**kw) -> CAESConfig:
    raw = {
        "enabled": True,
        "mode": "dual",
        "check_interval": 50,
        "t_min": 0,
        "patience": 2,
        "delta_loss": 0.01,
        "delta_image": 0.001,
        "val_pairs": 4,
        "reset_on_lr_milestone": True,
    }
    raw.update(kw)
    return CAESConfig.from_cfg({"caes": raw})


def _img(value: float = 0.0) -> torch.Tensor:
    return torch.full((1, 3, 4, 4), value, dtype=torch.float32)


def test_first_check_only_builds_baseline():
    s = ConvergenceAwareEarlyStopper(_conf(), milestones=[])
    r = s.observe(50, 1.0, _img())
    assert r["skipped"] == "baseline"
    assert r["r_loss"] is None and r["r_image"] is None
    assert r["stop"] is False
    assert s.last_check_step == 50


def test_dual_needs_both_conditions():
    conf = _conf(patience=1)
    # loss 变化大、图像稳定 -> 不触发
    s = ConvergenceAwareEarlyStopper(conf, milestones=[])
    s.observe(50, 1.0, _img())
    r = s.observe(100, 1.5, _img())
    assert r["cond_loss"] is False and r["cond_image"] is True
    assert r["stop"] is False and r["hits"] == 0

    # loss 稳定、图像变化大 -> 不触发
    s2 = ConvergenceAwareEarlyStopper(conf, milestones=[])
    s2.observe(50, 1.0, _img())
    r2 = s2.observe(100, 1.0, _img(0.5))
    assert r2["cond_loss"] is True and r2["cond_image"] is False
    assert r2["stop"] is False

    # 两者都稳定 -> 触发
    s3 = ConvergenceAwareEarlyStopper(conf, milestones=[])
    s3.observe(50, 1.0, _img())
    r3 = s3.observe(100, 1.0, _img())
    assert r3["stop"] is True and s3.stop_step == 100


def test_t_min_blocks_early_stop():
    conf = _conf(t_min=200, patience=1)
    s = ConvergenceAwareEarlyStopper(conf, milestones=[])
    s.observe(50, 1.0, _img())
    r = s.observe(100, 1.0, _img())
    assert r["stop"] is False and r["hits"] == 0
    r2 = s.observe(200, 1.0, _img())
    assert r2["stop"] is True


def test_patience_requires_consecutive_hits():
    conf = _conf(t_min=0, patience=3)
    s = ConvergenceAwareEarlyStopper(conf, milestones=[])
    s.observe(50, 1.0, _img())
    assert s.observe(100, 1.0, _img())["hits"] == 1
    assert s.observe(150, 1.0, _img())["hits"] == 2
    assert s.observe(200, 1.0, _img())["hits"] == 3
    # 中间插入一次「不稳定」应清零，而不是累计
    s2 = ConvergenceAwareEarlyStopper(conf, milestones=[])
    s2.observe(50, 1.0, _img())
    s2.observe(100, 1.0, _img())
    assert s2.observe(150, 2.0, _img())["hits"] == 0
    assert s2.observe(200, 2.0, _img())["hits"] == 1
    assert s2.observe(250, 2.0, _img())["hits"] == 2
    assert s2.observe(300, 2.0, _img())["stop"] is True


def test_lr_milestone_resets_observation_window():
    conf = _conf(t_min=0, patience=2)
    s = ConvergenceAwareEarlyStopper(conf, milestones=[500])
    s.observe(50, 1.0, _img())
    assert s.observe(100, 1.0, _img())["hits"] == 1
    # (100, 500] 跨过里程碑 500：本次不判定，计数清零、基线重建
    r = s.observe(500, 1.0, _img())
    assert r["skipped"] == "lr_milestone"
    assert r["hits"] == 0 and r["stop"] is False
    assert s.last_check_step == 500
    assert s.observe(550, 1.0, _img())["hits"] == 1
    assert s.observe(600, 1.0, _img())["stop"] is True


def test_milestone_between_checks_is_caught():
    """里程碑不落在检测点上时也必须被捕获（用区间判断而不是相等判断）。"""
    conf = _conf(t_min=0, patience=2, check_interval=100)
    s = ConvergenceAwareEarlyStopper(conf, milestones=[450])
    s.observe(100, 1.0, _img())
    s.observe(200, 1.0, _img())
    r = s.observe(500, 1.0, _img())  # (200, 500] 含 450
    assert r["skipped"] == "lr_milestone"


def test_reset_can_be_disabled():
    conf = _conf(t_min=0, patience=1, reset_on_lr_milestone=False)
    s = ConvergenceAwareEarlyStopper(conf, milestones=[500])
    s.observe(50, 1.0, _img())
    r = s.observe(500, 1.0, _img())
    assert r["skipped"] is None and r["stop"] is True


def test_observe_mode_never_stops():
    conf = _conf(mode="observe", t_min=0, patience=1)
    s = ConvergenceAwareEarlyStopper(conf, milestones=[])
    for step in range(50, 501, 50):
        r = s.observe(step, 1.0, _img())
        assert r["stop"] is False
        assert r["hits"] == 0
    assert s.stopped is False


def test_ablation_modes_reject_the_missing_signal():
    """loss-only 看不到图像漂移，image-only 看不到 loss 漂移。"""
    for mode, changed_loss, changed_img in (("loss_only", 1.5, 0.0), ("image_only", 1.0, 0.5)):
        conf = _conf(mode=mode, t_min=0, patience=1)
        s = ConvergenceAwareEarlyStopper(conf, milestones=[])
        s.observe(50, 1.0, _img())
        assert s.observe(100, changed_loss, _img(changed_img))["stop"] is False
        # 下一步两个信号都稳定，单信号模式才触发
        assert s.observe(150, changed_loss, _img(changed_img))["stop"] is True


def test_mode_differs_on_which_signal_matters():
    """loss 稳但图像在变：loss_only 停、image_only 不停 —— 这正是双判据的动机。"""
    base = dict(t_min=0, patience=1)
    s_loss = ConvergenceAwareEarlyStopper(_conf(mode="loss_only", **base), milestones=[])
    s_loss.observe(50, 1.0, _img())
    assert s_loss.observe(100, 1.0, _img(0.5))["stop"] is True

    s_img = ConvergenceAwareEarlyStopper(_conf(mode="image_only", **base), milestones=[])
    s_img.observe(50, 1.0, _img())
    assert s_img.observe(100, 1.0, _img(0.5))["stop"] is False


def test_state_dict_roundtrip_preserves_hits_and_baseline():
    conf = _conf(t_min=0, patience=2)
    s = ConvergenceAwareEarlyStopper(conf, milestones=[])
    s.observe(50, 1.0, _img())
    s.observe(100, 1.0, _img())  # hits = 1
    state = s.state_dict()

    s2 = ConvergenceAwareEarlyStopper(conf, milestones=[])
    s2.load_state_dict(state)
    assert s2.hits == 1 and s2.last_check_step == 100
    assert s2.last_val_loss == 1.0
    # 从断点继续，只需再命中一次即可停止
    assert s2.observe(150, 1.0, _img())["stop"] is True


def test_config_defaults_and_invalid_mode():
    conf = CAESConfig.from_cfg({})
    assert conf.enabled is False and conf.mode == "dual"
    assert conf.active is False and conf.evaluating is False
    with pytest.raises(ValueError):
        CAESConfig.from_cfg({"caes": {"enabled": True, "mode": "nonsense"}})


def test_describe_caes():
    d = describe_caes({"caes": {"enabled": True, "mode": "dual", "patience": 5}})
    assert d["enabled"] is True and d["active"] is True
    assert d["params"]["patience"] == 5
    assert "r_loss" in d["formula"]
