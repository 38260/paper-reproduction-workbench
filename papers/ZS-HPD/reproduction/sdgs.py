"""SDGS 第一阶段最小改进：像素库坐标去重（Coordinate-Deduplicated Pixel Bank）。

设计约束（对应「先诊断、再最小改进」的研究顺序）：
  * 不修改官方 upstream/tools.py，不修改 CNN、SWL 损失、训练步数、学习率调度；
  * 输出 shape 与官方 build_random_blank 完全一致 (1,H,W,M,2)，下游无需改动；
  * 同 seed 下候选生成、RNG 消耗、fp16 计算与官方逐行一致，变量控制最干净。

实现路线（v2，build_dedup_bank）：在官方 torch.topk **之前**把重复坐标/自身坐标
的距离置为 +inf，使 Top-M 直接选出 M 个互异坐标。
  早期方案（postprocess_bank）是「请求 M*oversample 个 topk 候选再事后去重」，
  实测发现行不通：官方 topk 选的是距离最小的候选，而偏移经 round + clamp 后
  边界/角点处大量候选塌缩成同一坐标（自身距离恰为 0 排最前），
  R=32/64/128 仍各有 0.30% 锚点凑不满 M=8。
  tools/diagnose_sdgs_candidates.py 实测：1024 候选中每锚点互异坐标数最少 211，
  不足 M=8 的锚点为 0/65536 —— 问题只在 topk 被重复坐标占满，不在候选池。
  postprocess_bank 保留作离线诊断/回归对照，训练路径已改用 build_dedup_bank。

本模块不实现相似度加权、空间多样性等后续机制；它们必须等去重收益被验证后再做。
"""
from __future__ import annotations

import torch

from configs import SDGS_DEFAULTS  # 单一来源，避免两处默认值漂移


def _metrics(flat: torch.Tensor, anchor: torch.Tensor, M: int) -> dict:
    """flat / anchor: (H,W,M) 与 (H,W,1) 的扁平坐标 id。"""
    self_hit = flat == anchor
    s, _ = torch.sort(flat, dim=-1)
    neq = torch.ones_like(s, dtype=torch.bool)
    neq[..., 1:] = s[..., 1:] != s[..., :-1]
    unique = neq.sum(-1).float()
    eq = (flat.unsqueeze(-1) == flat.unsqueeze(-2)).float()
    ordered_pairs = eq.sum(dim=(-1, -2)) - M
    p_same = ordered_pairs / (M * (M - 1))
    return {
        "self_rate_anchor": float(self_hit.any(-1).float().mean()),
        "self_rate_slot": float(self_hit.float().mean()),
        "dup_rate": 1.0 - float(unique.mean()) / M,
        "eff_unique": float(unique.mean()),
        "p_same": float(p_same.mean()),
        "p_same_nonzero_ratio": float((p_same > 0).float().mean()),
    }


def postprocess_bank(
    coords_request: torch.Tensor,
    M: int,
    exclude_self: bool = True,
    deduplicate: bool = True,
    chunk_rows: int = 32,
) -> tuple[torch.Tensor, dict, dict]:
    """把 (1,H,W,R,2) 的候选坐标压成 (1,H,W,M,2) 的互异坐标。

    返回 (coords_out, before, after)：
      before = 官方原本 Top-M（未处理）的真实统计；
      after  = 输出像素库的真实统计（含不足比例）。
    """
    c = coords_request[0]                              # (H, W, R, 2)
    H, W, R, _ = c.shape
    dev = c.device
    flat_all = c[..., 0] * W + c[..., 1]               # (H, W, R)
    ar = torch.arange(H, device=dev, dtype=torch.long).view(H, 1, 1)
    ac = torch.arange(W, device=dev, dtype=torch.long).view(1, W, 1)
    anchor_all = ar * W + ac                           # (H, W, 1)

    tri = torch.tril(torch.ones(R, R, dtype=torch.bool, device=dev), diagonal=-1)
    out_flat = torch.empty(H, W, M, dtype=torch.long, device=dev)
    insufficient = 0

    for s in range(0, H, chunk_rows):
        e = min(H, s + chunk_rows)
        flat = flat_all[s:e]                           # (h, W, R)
        anchor = anchor_all[s:e]
        valid = torch.ones_like(flat, dtype=torch.bool)
        if exclude_self:
            valid &= flat != anchor
        if deduplicate:
            # 对每个位置 j，若存在 k<j 且坐标相同，则 j 是重复槽位
            eq = flat.unsqueeze(-1) == flat.unsqueeze(-2)
            dup = (eq & tri).any(dim=-2)
            valid &= ~dup
        # 稳定排序：有效（False）排前，且保持 topk 的距离顺序
        order = torch.argsort((~valid).to(torch.uint8), dim=-1, stable=True)
        out_flat[s:e] = flat.gather(-1, order[..., :M])
        insufficient += int((valid.sum(-1) < M).sum())

    # 不足时不静默用重复坐标补齐：由 engine 扩大候选池做有限重试。
    # 本次输出仅供判定 insufficient_ratio，engine 不会采用含不足的结果。
    before = _metrics(flat_all[..., :M], anchor_all, M)
    after = _metrics(out_flat, anchor_all, M)
    after["insufficient_ratio"] = insufficient / (H * W)
    after["request_R"] = R
    after["final_M"] = M

    rr = out_flat // W
    cc = out_flat % W
    coords_out = torch.stack((rr, cc), dim=-1).unsqueeze(0)   # (1,H,W,M,2)
    return coords_out.to(coords_request.dtype), before, after


def build_dedup_bank(
    image_batch_tensor: torch.Tensor,
    M: int,
    patch_size: int = 9,
    num_random_candidates_per_anchor: int = 1024,
    similarity_metric: str = "l1",
    anchor_processing_batch_size: int = 2048,
    sigma: float = 10.0,
    exclude_self: bool = True,
    deduplicate: bool = True,
    device=None,
) -> tuple[torch.Tensor, dict, dict]:
    """与 upstream/tools.py::build_random_blank 逐行等价的采样器，唯一差别：

    在 torch.topk **之前**，把「同一锚点内重复出现的坐标」以及（可选）自身坐标
    对应的距离置为 +inf，使 Top-M 选出的是 M 个**互异**、且距离最小的坐标。

    为什么必须在 topk 之前做（而不是请求 M*oversample 个候选再事后去重）：
      官方 topk 选的是 patch 距离最小的候选；偏移经 round + clamp 到图像边界后，
      边界/角点附近大量候选会塌缩成同一坐标，自身坐标的距离恰为 0 而排在最前。
      实测（tools/diagnose_sdgs_candidates.py）：1024 个候选中每锚点互异坐标数
      最少 211、中位 716，凑不满 M=8 的锚点为 0/65536 —— 候选池根本不缺互异坐标，
      只是 topk 的前 R 个被重复坐标占满，所以扩大 R 收效很慢且内存暴涨。

    等价性保证（变量控制）：
      * 候选生成顺序、RNG 消耗、fp16 计算、unfold、rgb_to_ycbr 全部与官方一致；
      * 相同坐标的 patch 距离完全相同，去重只是把「重复槽位」顺延到下一个
        最相似的不同坐标，等价于「官方 topk 序列按序去重后取前 M」；
      * deduplicate=False 且 exclude_self=False 时，输出与官方逐位一致（有单测覆盖）；
      * 输出 shape 与官方相同 (1,H,W,M,2)，下游 random_noisy / 断点 / 缓存均不用改。

    返回 (coords, before, after)：
      before = 官方原本 Top-M（未去重）的真实统计；
      after  = 输出像素库的真实统计，含 insufficient_ratio（按实测应为 0）。
    """
    import sys as _sys
    from pathlib import Path as _Path

    import torch.nn.functional as F

    upstream = _Path(__file__).resolve().parent.parent / "upstream"
    if str(upstream) not in _sys.path:
        _sys.path.insert(0, str(upstream))
    import tools as up_tools  # noqa: E402  官方模块，复用 rgb_to_ycbr

    if device is None:
        device = image_batch_tensor.device
    compute_dtype = torch.float16
    image_batch_tensor = image_batch_tensor.to(dtype=compute_dtype)
    B, C, H, W = image_batch_tensor.shape
    K = num_random_candidates_per_anchor
    N_pixels = H * W
    padding = patch_size // 2

    ycbr = up_tools.rgb_to_ycbr(image_batch_tensor.to(dtype=torch.float16))
    y_channel = ycbr[:, 0:1, :, :]
    unfolded = F.unfold(y_channel, kernel_size=patch_size, padding=padding, stride=1)
    anchor_patches = unfolded.permute(0, 2, 1).contiguous().to(device)

    r_coords, c_coords = torch.meshgrid(
        torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
    anchor_coords = torch.stack((r_coords.ravel(), c_coords.ravel()), dim=-1)
    anchor_coords_batch = anchor_coords.unsqueeze(0).expand(B, -1, -1).to(device)
    anchor_flat_all = (r_coords * W + c_coords).ravel().to(device)   # (N,)

    out = torch.zeros(B, N_pixels, M, 2, dtype=torch.long, device=device)
    n_batches = (N_pixels + anchor_processing_batch_size - 1) // anchor_processing_batch_size
    before_flats: list[torch.Tensor] = []
    after_flats: list[torch.Tensor] = []

    for i in range(n_batches):
        s = i * anchor_processing_batch_size
        e = min((i + 1) * anchor_processing_batch_size, N_pixels)
        if s == e:
            continue
        cur = anchor_patches[:, s:e, :]                     # (B, A, D)
        cur_coords = anchor_coords_batch[:, s:e, :]         # (B, A, 2)
        ar = cur_coords[..., 0].unsqueeze(-1)               # (B, A, 1)
        ac = cur_coords[..., 1].unsqueeze(-1)

        # 与官方逐行一致：先 r 后 c，按锚点子批顺序消耗 RNG
        off_r = torch.normal(mean=0.0, std=sigma, size=(B, e - s, K), device=device)
        off_c = torch.normal(mean=0.0, std=sigma, size=(B, e - s, K), device=device)
        cr = torch.round(ar + off_r).long().clamp(0, H - 1)
        cc = torch.round(ac + off_c).long().clamp(0, W - 1)
        cand_idx = cr * W + cc                              # (B, A, K)

        batch_idx = torch.arange(B, device=device).view(B, 1, 1)
        cand_patches = anchor_patches[batch_idx, cand_idx, :]
        cand_coords = anchor_coords_batch[batch_idx, cand_idx, :]
        diff = cand_patches - cur.unsqueeze(2)
        if similarity_metric == "l2":
            dist = torch.norm(diff, p=2, dim=3)
        elif similarity_metric == "l1":
            dist = torch.norm(diff, p=1, dim=3)
        else:
            raise ValueError(f"build_dedup_bank 暂不支持 similarity_metric={similarity_metric}")

        # 官方口径的 Top-M，仅用于 before 统计
        _, top_raw = torch.topk(dist, k=M, dim=2, largest=False)
        raw_flat = cand_idx.gather(2, top_raw)               # (B, A, M)

        # ---- 关键：topk 之前按坐标去重 ----
        if deduplicate or exclude_self:
            A = e - s
            BA = B * A
            f2 = cand_idx.reshape(BA, K)
            invalid = torch.zeros(BA * K, dtype=torch.bool, device=device)
            if deduplicate:
                # stable sort：相同坐标按原索引升序，保留首次出现（距离最小那次）
                sv, si = torch.sort(f2, dim=-1, stable=True)
                neq = torch.ones_like(sv, dtype=torch.bool)
                neq[..., 1:] = sv[..., 1:] != sv[..., :-1]
                row_off = torch.arange(BA, device=device).view(-1, 1) * K
                first_lin = (si + row_off)[neq]              # 每个互异坐标首次出现的线性位置
                invalid = torch.ones(BA * K, dtype=torch.bool, device=device)
                invalid[first_lin] = False
            if exclude_self:
                a_flat = anchor_flat_all[s:e].view(1, -1, 1).expand(B, -1, K).reshape(BA, K)
                invalid |= (f2 == a_flat).reshape(-1)
            dist = dist.reshape(BA, K).contiguous().masked_fill(
                invalid.view(BA, K), float("inf")).view(B, A, K)

        _, top_idx = torch.topk(dist, k=M, dim=2, largest=False)
        out_flat = cand_idx.gather(2, top_idx)
        gathered = torch.gather(
            cand_coords, dim=2,
            index=top_idx.unsqueeze(-1).expand(-1, -1, -1, 2))
        out[:, s:e, :, :] = gathered
        before_flats.append(raw_flat.detach().cpu())
        after_flats.append(out_flat.detach().cpu())

        del cur, cur_coords, off_r, off_c, cr, cc, cand_idx, cand_patches, cand_coords
        del diff, dist, top_raw, raw_flat, top_idx, out_flat, gathered
        if device.type == "cuda":
            torch.cuda.empty_cache()

    bf = torch.cat(before_flats, dim=1)[0].reshape(H, W, M)
    af = torch.cat(after_flats, dim=1)[0].reshape(H, W, M)
    anchor = (torch.arange(H).view(H, 1, 1) * W
              + torch.arange(W).view(1, W, 1)).expand(H, W, 1)
    before = _metrics(bf, anchor, M)
    after = _metrics(af, anchor, M)
    srt, _ = torch.sort(af, dim=-1)
    neq = torch.ones_like(srt, dtype=torch.bool)
    neq[..., 1:] = srt[..., 1:] != srt[..., :-1]
    after["insufficient_ratio"] = float((neq.sum(-1) < M).float().mean())
    after["request_R"] = K
    after["final_M"] = M

    return out.reshape(B, H, W, M, 2), before, after
