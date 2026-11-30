"""网络结构变体的单元测试（不依赖 GPU / 数据集）。

覆盖三件事：
  1. baseline 变体与官方网络逐位同构（参数量、输出形状），非 baseline 变体的参数量符合设计；
  2. 空洞卷积只扩大感受野、不增加参数（这是它相对其它方案的唯一优势，必须成立）；
  3. 训练指纹：baseline 不改变历史 hash，非 baseline 一定改变 hash（断点不能跨结构复用）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

PAPER = Path(__file__).resolve().parents[1]
REPRO = PAPER / "reproduction"
for _p in (str(REPRO), str(PAPER / "upstream")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from arch import (  # noqa: E402
    ARCH_DEFAULTS,
    build_network,
    describe_arch,
    param_count,
    receptive_field,
    variant_layers,
)
from configs import training_fingerprint  # noqa: E402


def _cfg(**arch) -> dict:
    return {
        "paper": {"id": "ZS-HPD"},
        "experiment": {"seed": 1234},
        "dataset": {"images": ["kodim01.png"], "crop": 256, "max_images": 0},
        "noise": {"type": "gaussian", "level": 25},
        "training": {"max_epoch": 1500},
        "loss": {"type": "spectral", "alpha": 0.5, "beta": 1.0},
        "innovation": {"spectral_weight": "paper", "global_sampling": "paper", "early_stop": False},
        "arch": {**ARCH_DEFAULTS, **arch},
    }


@pytest.mark.parametrize(
    "variant,params",
    [
        ("baseline", 126_195),
        ("dilated", 126_195),   # 同核大小 + 同通道数 → 参数完全不变
        ("attention", 126_825),  # +630：SE(48→6→48)
        ("unet", 231_683),
    ],
)
def test_param_count(variant, params):
    net = build_network(_cfg(variant=variant), 3)
    assert param_count(net) == params


@pytest.mark.parametrize("variant", ["baseline", "dilated", "attention", "unet"])
def test_forward_shape_matches_input(variant):
    net = build_network(_cfg(variant=variant), 3).eval()
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        y = net(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_baseline_is_upstream_network():
    import model as up_model

    net = build_network(_cfg(), 3)
    assert type(net) is up_model.network
    assert set(net.state_dict()) == set(up_model.network(3).state_dict())


def test_dilated_receptive_field_and_params():
    assert receptive_field(variant_layers({"variant": "baseline"})) == 15
    assert receptive_field(variant_layers({"variant": "dilated", "dilated_layers": [4], "dilation": 2})) == 17
    assert receptive_field(variant_layers({"variant": "dilated", "dilated_layers": [3, 5], "dilation": 3})) == 23
    # 感受野变大但卷积核不变 → 参数不变
    assert param_count(build_network(_cfg(variant="dilated", dilated_layers=[3, 5], dilation=3), 3)) == 126_195


def test_describe_arch_reports_rf():
    d = describe_arch(_cfg(variant="dilated"))
    assert d["receptive_field"] == 17 and d["receptive_field_baseline"] == 15
    assert describe_arch(_cfg())["variant"] == "baseline"


def test_unknown_variant_is_rejected():
    with pytest.raises(ValueError):
        build_network(_cfg(variant="transformer"), 3)


def test_fingerprint_baseline_unchanged():
    """老配置（无 [arch] 段）与显式 baseline 必须算出同一个 hash，否则历史断点全部失效。"""
    cfg = _cfg()
    legacy = {k: v for k, v in cfg.items() if k != "arch"}
    assert training_fingerprint(cfg) == training_fingerprint(legacy)

    cfg["arch"]["dilation"] = 4  # baseline 下这些字段无作用，不应影响 hash
    assert training_fingerprint(cfg) == training_fingerprint(legacy)


def test_fingerprint_changes_for_each_variant():
    base = training_fingerprint(_cfg())
    hashes = {base}
    for variant in ("dilated", "attention", "unet"):
        h = training_fingerprint(_cfg(variant=variant))
        assert h != base, variant
        hashes.add(h)
    assert len(hashes) == 4

    # 同变体不同超参也必须区分（否则断点会跨结构恢复）
    assert training_fingerprint(_cfg(variant="dilated", dilation=3)) != training_fingerprint(
        _cfg(variant="dilated")
    )
