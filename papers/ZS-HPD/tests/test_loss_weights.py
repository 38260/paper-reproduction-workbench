"""第三轮：损失权重可配置性与历史指纹兼容性单元测试（CPU 可跑，不依赖 GPU）。

覆盖：
  * 复现层 spectral_loss 与官方 dual_band_freq_loss 在默认权重下数值一致；
  * 实验 A 六组权重（含 alpha=0 边界）都有限、和为 1.5；
  * 实验 B 五组权重（含 0/2、2/0 边界）梯度正确、和为 2；
  * 默认局部/全局融合权重与历史 `loss_zs + loss_up` 逐位等价；
  * 默认融合权重不改变历史训练指纹，偏离默认才改变。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPRO = Path(__file__).resolve().parents[1] / "reproduction"
UPSTREAM = Path(__file__).resolve().parents[1] / "upstream"
for _p in (str(REPRO), str(UPSTREAM)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from configs import DEFAULTS, training_fingerprint  # noqa: E402
from innovations import fusion_weights, fuse_losses, make_loss_fn, spectral_loss  # noqa: E402
import model as up_model  # noqa: E402  官方实现，只读对照

# 实验 A：lambda_low / lambda_high（对应 [loss] alpha / beta），和恒为 1.5
A_WEIGHTS = [
    (0.50, 1.00), (1.25, 0.25), (1.00, 0.50),
    (0.75, 0.75), (0.25, 1.25), (0.00, 1.50),
]
# 实验 B：local / global 融合权重（用户方案里的 alpha / beta），和恒为 2
B_WEIGHTS = [(1.00, 1.00), (0.00, 2.00), (0.50, 1.50), (1.50, 0.50), (2.00, 0.00)]


def _cfg(**loss_overrides) -> dict:
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    cfg["loss"] = dict(cfg["loss"])
    cfg["loss"].update(loss_overrides)
    return cfg


def _pair(H: int = 32, W: int = 32):
    torch.manual_seed(7)
    return torch.rand(1, 3, H, W), torch.rand(1, 3, H, W)


def test_spectral_loss_matches_official_defaults():
    """默认 0.5/1.0 时，复现层与官方 dual_band_freq_loss 必须数值一致。"""
    pred, target = _pair()
    ours, _low, _high = spectral_loss(pred, target, 0.5, 1.0, 0.2, "soft")
    official = up_model.dual_band_freq_loss(pred, target)  # 默认 lambda_low=0.5 / lambda_high=1
    assert torch.allclose(ours, official, atol=1e-6), f"ours={ours} official={official}"


def test_all_a_weights_finite_and_sum_1_5():
    pred, target = _pair()
    for lo, hi in A_WEIGHTS:
        assert abs(lo + hi - 1.5) < 1e-9, f"权重和不是 1.5: {lo}+{hi}"
        total, low, high = spectral_loss(pred, target, lo, hi, 0.2, "soft")
        assert torch.isfinite(total) and float(total) >= 0.0
        assert torch.isfinite(low) and torch.isfinite(high)
        # 加权损失必须等于 alpha*low + beta*high，而不是只记录总 Loss
        assert torch.allclose(total, lo * low + hi * high, atol=1e-6)


def test_a5_zero_low_weight_boundary():
    """A5 的 lambda_low=0 不能出现除零或 NaN。"""
    pred, target = _pair()
    total, low, high = spectral_loss(pred, target, 0.0, 1.5, 0.2, "soft")
    assert torch.isfinite(total)
    assert torch.allclose(total, 1.5 * high, atol=1e-6)


def test_make_loss_fn_paper_records_components():
    """make_loss_fn(paper) 必须把原始低/高频分量写进 state。"""
    pred, target = _pair()
    fn = make_loss_fn(_cfg(alpha=1.25, beta=0.25))
    st: dict = {}
    total = fn(pred, target, st)
    expected, low, high = spectral_loss(pred, target, 1.25, 0.25, 0.2, "soft")
    assert torch.allclose(total, expected, atol=1e-6)
    assert abs(st["l_low"] - float(low)) < 1e-6
    assert abs(st["l_high"] - float(high)) < 1e-6


def test_fuse_default_is_exact_sum():
    """默认 1.0/1.0 必须与历史 `loss_zs + loss_up` 浮点逐位一致。"""
    lz = torch.tensor(0.31234567, dtype=torch.float64, requires_grad=True)
    lu = torch.tensor(0.76543210, dtype=torch.float64, requires_grad=True)
    assert torch.equal(fuse_losses(lz, lu, 1.0, 1.0), lz + lu)


def test_all_b_weights_finite_correct_gradient_and_sum_2():
    for wl, wg in B_WEIGHTS:
        assert abs(wl + wg - 2.0) < 1e-9, f"权重和不是 2: {wl}+{wg}"
        lz = torch.tensor(0.3, requires_grad=True)
        lu = torch.tensor(0.7, requires_grad=True)
        loss = fuse_losses(lz, lu, wl, wg)
        assert torch.isfinite(loss)
        loss.backward()
        assert abs(lz.grad.item() - wl) < 1e-6, "局部分支梯度应等于其权重"
        assert abs(lu.grad.item() - wg) < 1e-6, "全局分支梯度应等于其权重"
        assert abs(loss.item() - (wl * 0.3 + wg * 0.7)) < 1e-6


def test_fusion_weights_reads_config():
    assert fusion_weights(_cfg()) == (1.0, 1.0)
    assert fusion_weights(_cfg(local_weight=0.5, global_weight=1.5)) == (0.5, 1.5)
    # 模拟老配置：完全没有这两个键
    old = _cfg()
    old["loss"].pop("local_weight")
    old["loss"].pop("global_weight")
    assert fusion_weights(old) == (1.0, 1.0)


def test_fusion_default_keeps_historical_fingerprint():
    """默认 / 无该段 / 显式 1.0-1.0 三种情况，历史 hash 必须逐字节一致。"""
    h0 = training_fingerprint(_cfg())
    old = _cfg()
    old["loss"].pop("local_weight")
    old["loss"].pop("global_weight")
    assert training_fingerprint(old) == h0, "老配置（无融合权重段）hash 不应变化"
    assert training_fingerprint(_cfg(local_weight=1.0, global_weight=1.0)) == h0
    # 偏离默认才允许改变指纹（训练结果确实会变）
    assert training_fingerprint(_cfg(local_weight=0.0, global_weight=2.0)) != h0
    assert training_fingerprint(_cfg(local_weight=2.0, global_weight=0.0)) != h0


def test_spectral_weight_change_changes_fingerprint():
    h0 = training_fingerprint(_cfg())
    assert training_fingerprint(_cfg(alpha=1.25, beta=0.25)) != h0
    assert training_fingerprint(_cfg(alpha=0.0, beta=1.5)) != h0
