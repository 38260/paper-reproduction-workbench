"""SDGS 最小去重模块与训练指纹兼容性的单元测试（CPU 可跑，不依赖 GPU）。"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPRO = Path(__file__).resolve().parents[1] / "reproduction"
sys.path.insert(0, str(REPRO))

from configs import DEFAULTS, training_fingerprint  # noqa: E402
from sdgs import build_dedup_bank, postprocess_bank  # noqa: E402


def _bank(H: int = 4, W: int = 4, R: int = 8) -> torch.Tensor:
    """构造含自身与重复候选的坐标库：k=0/1 是锚点自身，其余为不同坐标。"""
    coords = torch.zeros(1, H, W, R, 2, dtype=torch.long)
    for r in range(H):
        for c in range(W):
            for k in range(R):
                if k in (0, 1):
                    rr, cc = r, c
                else:
                    # 用步距 7 展开到一维再映射回二维，保证 k=2..7 给出 6 个互异坐标
                    idx = (r * W + c + k * 7) % (H * W)
                    rr, cc = idx // W, idx % W
                coords[0, r, c, k, 0] = rr
                coords[0, r, c, k, 1] = cc
    return coords


def _flat(out: torch.Tensor, W: int = 4) -> torch.Tensor:
    return out[0, ..., 0] * W + out[0, ..., 1]


def test_postprocess_removes_duplicates_and_self():
    out, before, after = postprocess_bank(_bank(), M=4, exclude_self=True, deduplicate=True)
    assert out.shape == (1, 4, 4, 4, 2)
    flat = _flat(out)
    s, _ = torch.sort(flat, dim=-1)
    assert bool((s[..., 1:] != s[..., :-1]).all()), "输出仍含重复坐标"
    ar = torch.arange(4).view(4, 1, 1)
    ac = torch.arange(4).view(1, 4, 1)
    assert not bool((flat == ar * 4 + ac).any()), "输出仍含锚点自身"
    assert before["dup_rate"] > 0
    assert after["dup_rate"] == 0.0
    assert after["p_same"] == 0.0
    assert after["insufficient_ratio"] == 0.0


def test_dedup_only_keeps_self_when_allowed():
    out, _before, after = postprocess_bank(_bank(), M=4, exclude_self=False, deduplicate=True)
    flat = _flat(out)
    ar = torch.arange(4).view(4, 1, 1)
    ac = torch.arange(4).view(1, 4, 1)
    assert bool((flat == ar * 4 + ac).any()), "仅去重时自身应仍可作为候选"
    assert after["dup_rate"] == 0.0
    assert after["p_same"] == 0.0


def test_insufficient_candidates_reported_not_silently_filled():
    b = torch.zeros(1, 2, 2, 8, 2, dtype=torch.long)  # 所有候选都是同一坐标
    _out, _before, after = postprocess_bank(b, M=4, exclude_self=True, deduplicate=True)
    assert after["insufficient_ratio"] == 1.0
    assert after["dup_rate"] > 0, "不足时输出含重复，engine 必须丢弃并扩大候选池重试"


def test_sdgs_off_keeps_historical_fingerprint():
    base = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    h0 = training_fingerprint(base)
    c1 = dict(base)
    c1.pop("sdgs", None)
    assert training_fingerprint(c1) == h0, "无 sdgs 段不应改变历史指纹"
    c2 = dict(base)
    c2["sdgs"] = dict(DEFAULTS["sdgs"])
    c2["sdgs"]["enabled"] = False
    assert training_fingerprint(c2) == h0, "enabled=false 不应改变历史指纹"
    c3 = dict(base)
    c3["sdgs"] = dict(DEFAULTS["sdgs"])
    c3["sdgs"]["enabled"] = True
    h3 = training_fingerprint(c3)
    assert h3 != h0, "启用 SDGS 后指纹必须改变"
    c4 = dict(base)
    c4["sdgs"] = dict(DEFAULTS["sdgs"])
    c4["sdgs"]["enabled"] = True
    c4["sdgs"]["exclude_self"] = False
    assert training_fingerprint(c4) != h3, "采样参数必须进指纹"


# ---------------- v2：topk 前按坐标去重 ----------------

def _upstream_on_path() -> None:
    upstream = REPRO.parent / "upstream"
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))


def _tiny_img(H: int = 16, W: int = 16) -> torch.Tensor:
    torch.manual_seed(7)
    return torch.rand(1, 3, H, W)


def test_build_dedup_bank_equivalent_to_official_when_disabled():
    """退化情况必须与官方逐位一致 —— 变量控制的最强保证。

    关闭去重/排除自身后，build_dedup_bank 与 upstream build_random_blank
    在相同 seed 下必须输出完全相同的坐标，证明两者共享同一批 1024 个候选。
    """
    _upstream_on_path()
    import tools as up_tools  # noqa: E402

    H = W = 16
    img = _tiny_img(H, W)
    M, K, BS, patch, sigma, seed = 4, 64, 256, 3, 2.0, 123
    kw = dict(patch_size=patch, M=M, num_random_candidates_per_anchor=K,
              similarity_metric="l1", anchor_processing_batch_size=BS,
              sigma=sigma, device=img.device)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        official = up_tools.build_random_blank(img, **kw)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        out, _before, _after = build_dedup_bank(
            img, **{**kw, "deduplicate": False, "exclude_self": False})
    assert out.shape == official.shape == (1, H, W, M, 2)
    assert torch.equal(out, official), "关闭去重/排除自身后必须与官方采样器逐位一致"


def test_build_dedup_bank_produces_unique_coords():
    """topk 前去重后，Top-M 必须互异、不含自身，且不足比例为 0。"""
    _upstream_on_path()
    H = W = 16
    img = _tiny_img(H, W)
    M, K, BS, patch, sigma = 4, 64, 256, 3, 2.0
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        out, _before, after = build_dedup_bank(
            img, M=M, patch_size=patch, num_random_candidates_per_anchor=K,
            similarity_metric="l1", anchor_processing_batch_size=BS,
            sigma=sigma, deduplicate=True, exclude_self=True, device=img.device)
    flat = out[0, ..., 0] * W + out[0, ..., 1]
    s, _ = torch.sort(flat, dim=-1)
    assert bool((s[..., 1:] != s[..., :-1]).all()), "Top-M 仍含重复坐标"
    ar = torch.arange(H).view(H, 1, 1)
    ac = torch.arange(W).view(1, W, 1)
    assert not bool((flat == ar * W + ac).any()), "exclude_self=True 时仍含自身"
    assert after["dup_rate"] == 0.0
    assert after["p_same"] == 0.0
    assert after["insufficient_ratio"] == 0.0
    assert after["request_R"] == K
    assert after["final_M"] == M
