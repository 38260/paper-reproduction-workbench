"""SDGS 诊断：官方 1024 个随机候选中，每个锚点到底有多少个互异坐标？

背景：engine 里「请求 M*oversample 个 topk 候选再事后去重」在 oversample=4/8/16
（R=32/64/128）下仍有 0.30% 锚点凑不满 M=8。原因是官方 build_random_blank 的
torch.topk 选的是 patch 距离最小的候选，而偏移经 round + clamp 到图像边界后，
边界/角点附近大量候选会塌缩成同一坐标（自身坐标距离恰为 0，会被优先选中），
因此单纯增大 R 收效很慢。

本脚本不训练 CNN、不读取干净图像、不计算 PSNR/SSIM，只精确复现官方
build_random_blank 的候选坐标生成过程（同 seed / 同子批顺序 / 同 σ_G / 同 clamp），
统计「全部 K=1024 个候选中每个锚点的互异坐标数」，用于判断：
  * 方案 A（topk 之前先按坐标去重）：是否所有锚点都 >= M，能否一次调用彻底解决；
  * 方案 B（事后扩大 R）：需要多大的 R 才够。

用法： .venv-zshpd/Scripts/python.exe tools/diagnose_sdgs_candidates.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "papers" / "ZS-HPD" / "reproduction"))

H = W = 256
K = 1024      # num_random_candidates_per_anchor
BS = 2048     # anchor_processing_batch_size
SIGMA_G = 10  # 高斯 σ=25 -> 官方规则 σ_G=10
M = 8
SEED = 1234 + 7717 * 1  # engine: seed = experiment.seed + 7717 * (idx + 1), idx=0


def main() -> int:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[diag] device={dev}  H=W={H}  K={K}  BS={BS}  sigma_g={SIGMA_G}  M={M}  seed={SEED}")
    print("[diag] 精确复现 build_random_blank 的候选坐标生成（不计算距离、不排序）")

    r, c = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    anchor_flat = (r * W + c).reshape(-1)           # (H*W,)
    ar_all = anchor_flat // W
    ac_all = anchor_flat % W
    n = H * W
    n_batches = (n + BS - 1) // BS

    unique_counts = []
    unique_no_self = []
    self_hit_counts = []

    devices = [dev.index or 0] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(SEED)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(SEED)
        for i in range(n_batches):
            s, e = i * BS, min((i + 1) * BS, n)
            ar = ar_all[s:e].view(1, -1, 1)
            ac = ac_all[s:e].view(1, -1, 1)
            # 与官方逐行一致：先 r 后 c，按锚点子批顺序消耗 RNG
            off_r = torch.normal(mean=0.0, std=SIGMA_G, size=(1, e - s, K), device=dev)
            off_c = torch.normal(mean=0.0, std=SIGMA_G, size=(1, e - s, K), device=dev)
            cr = torch.round(ar + off_r).long().clamp(0, H - 1)
            cc = torch.round(ac + off_c).long().clamp(0, W - 1)
            flat = (cr * W + cc)[0]                  # (A, K)

            sv, _ = torch.sort(flat, dim=-1)         # O(K log K)，避免 O(K^2)
            neq = torch.ones_like(sv, dtype=torch.bool)
            neq[..., 1:] = sv[..., 1:] != sv[..., :-1]
            u = neq.sum(-1)                          # (A,) 互异坐标数

            self_flat = anchor_flat[s:e].view(-1, 1)
            hit = (flat == self_flat).any(-1)        # 自身是否出现在候选中
            unique_counts.append(u.float().cpu())
            unique_no_self.append((u - hit.long()).float().cpu())
            self_hit_counts.append(hit.float().cpu())
            del off_r, off_c, cr, cc, flat, sv, neq, u

    u = torch.cat(unique_counts)
    u_ns = torch.cat(unique_no_self)
    sh = torch.cat(self_hit_counts)

    def report(tag: str, x: torch.Tensor) -> None:
        xs, _ = torch.sort(x)
        p = lambda q: float(xs[int(q * (len(xs) - 1))])
        short = int((x < M).sum())
        print(f"[diag] {tag}: min={float(x.min()):.0f}  p1={p(0.01):.0f}  p5={p(0.05):.0f}  "
              f"median={p(0.5):.0f}  mean={float(x.mean()):.1f}  不足 M={M} 的锚点={short}/{len(x)} "
              f"({short/len(x)*100:.3f}%)")

    report("全部候选中互异坐标数      ", u)
    report("排除自身后互异坐标数      ", u_ns)
    print(f"[diag] 自身出现在候选中的锚点比例 = {float(sh.mean())*100:.2f}%")
    print("[diag] 结论：若「排除自身后」min >= M，则 topk 前按坐标去重可一次凑满，无需事后扩大 R。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
