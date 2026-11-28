"""SDGS 第一阶段：像素库离线诊断。

只读已有的 cache/bank_imgNNN_*.pt 坐标缓存，统计官方 build_random_blank() 产出的
Top-M 像素库是否存在「自身匹配 / 重复坐标 / 同坐标训练对」问题。

严格约束：
  - 不训练 CNN、不重新构建像素库、不读取干净图像、不使用 PSNR/SSIM 做任何决策；
  - 所有数值来自已落盘的真实缓存，可复现；
  - 不做任何算法改动，也不宣称任何性能收益。
"""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
CACHE_GLOB = str(ROOT / "papers/ZS-HPD/experiments/*/cache/bank_*.pt")
OUT_DIR = ROOT / "papers/ZS-HPD/reports"

# 官方 denoise_syn.py:277-285 / reproduction/configs.py:resolved_params()
# 按高斯噪声强度硬覆盖 (sigma_g, M)
NOISE_LEVEL_OF_SIGMA_G = {8: 10, 10: 25, 15: 50}


def key_of(params: dict, img: str) -> tuple:
    return (
        params.get("sigma"),
        params.get("M"),
        params.get("patch_size"),
        params.get("similarity_metric"),
        params.get("num_random_candidates_per_anchor"),
        params.get("anchor_processing_batch_size"),
        img,
    )


def analyse(coords: torch.Tensor, sigma_g: float) -> dict:
    """coords: (1, H, W, M, 2)。全部向量化，无 Python 逐像素循环。"""
    c = coords[0].long().cpu()
    H, W, M = c.shape[:3]
    flat = c[..., 0] * W + c[..., 1]                       # (H, W, M) 唯一坐标 id

    ar = torch.arange(H, dtype=torch.long).view(H, 1, 1)
    ac = torch.arange(W, dtype=torch.long).view(1, W, 1)
    anchor = ar * W + ac                                   # (H, W, 1)
    self_hit = (flat == anchor)                            # (H, W, M)

    # 去重后的有效候选数：排序后统计相邻不等的次数
    s, _ = torch.sort(flat, dim=-1)
    neq = torch.ones_like(s, dtype=torch.bool)
    neq[..., 1:] = s[..., 1:] != s[..., :-1]
    unique = neq.sum(-1).float()                           # (H, W)

    # 同坐标训练对概率：sum_i n_i(n_i-1) / (M(M-1))
    eq = (flat.unsqueeze(-1) == flat.unsqueeze(-2)).float()
    ordered_pairs = eq.sum(dim=(-1, -2)) - M
    p_same = ordered_pairs / (M * (M - 1))

    # 边界 vs 内部（clamp 会把越界候选压到边缘）
    edge = int(max(1, min(sigma_g, min(H, W) // 2)))
    mask = torch.zeros(H, W, dtype=torch.bool)
    mask[:edge, :] = True
    mask[-edge:, :] = True
    mask[:, :edge] = True
    mask[:, -edge:] = True

    mean = lambda t: float(t.mean())
    return {
        "H": H, "W": W, "M": M,
        "self_rate_anchor": mean(self_hit.any(-1).float()),
        "self_rate_slot": mean(self_hit.float()),
        "dup_rate": 1.0 - mean(unique) / M,
        "eff_unique": mean(unique),
        "p_same": mean(p_same),
        "p_same_nonzero_ratio": mean((p_same > 0).float()),
        "dup_rate_edge": 1.0 - float(unique[mask].mean()) / M,
        "dup_rate_inner": 1.0 - float(unique[~mask].mean()) / M,
        "edge_width": edge,
    }


def main() -> None:
    files = sorted(glob.glob(CACHE_GLOB))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seen: dict[tuple, str] = {}
    rows: list[dict] = []
    dup_files = 0

    for path in files:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        params = blob.get("params") or {}
        img = Path(path).stem.split("_")[-1]
        key = key_of(params, img)
        if key in seen:
            dup_files += 1
            del blob
            continue
        seen[key] = path
        sigma_g = params.get("sigma")
        row = analyse(blob["coords"], float(sigma_g or 25))
        row.update({
            "img": img,
            "sigma_g": sigma_g,
            "noise_level": NOISE_LEVEL_OF_SIGMA_G.get(sigma_g),
            "M": params.get("M"),
            "patch_size": params.get("patch_size"),
            "similarity_metric": params.get("similarity_metric"),
            "num_random_candidates": params.get("num_random_candidates_per_anchor"),
            "anchor_bs": params.get("anchor_processing_batch_size"),
            "config_hash": str(blob.get("config_hash", ""))[:12],
            "file": os.path.relpath(path, ROOT).replace("\\", "/"),
        })
        rows.append(row)
        del blob

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["sigma_g"], r["M"])].append(r)

    summary = []
    for (sigma_g, M), rs in sorted(groups.items(), key=lambda kv: (float(kv[0][0] or 0), kv[0][1] or 0)):
        avg = lambda k: sum(x[k] for x in rs) / len(rs)
        summary.append({
            "noise_level": rs[0]["noise_level"],
            "sigma_g": sigma_g, "M": M, "n_images": len(rs),
            "self_rate_anchor": avg("self_rate_anchor"),
            "self_rate_slot": avg("self_rate_slot"),
            "dup_rate": avg("dup_rate"),
            "eff_unique": avg("eff_unique"),
            "p_same": avg("p_same"),
            "p_same_nonzero_ratio": avg("p_same_nonzero_ratio"),
            "dup_rate_edge": avg("dup_rate_edge"),
            "dup_rate_inner": avg("dup_rate_inner"),
        })

    payload = {
        "method": "只读像素库坐标缓存离线统计；不训练、不使用干净图、不参与采样决策",
        "sigma_g_to_noise_level": NOISE_LEVEL_OF_SIGMA_G,
        "cache_files_total": len(files),
        "unique_banks": len(rows),
        "duplicate_cache_files_skipped": dup_files,
        "limitation": "缓存来自固定 seed (1234 + 7717*(img_idx+1))，尚未做 3 seed 复核；未测量 PSNR/SSIM",
        "summary": summary,
        "per_image": rows,
    }
    (OUT_DIR / "sdgs_bank_diagnosis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# SDGS 第一阶段：像素库离线诊断（真实测量，非预期）",
        "",
        "> 数据源：`papers/ZS-HPD/experiments/*/cache/bank_imgNNN_*.pt` 中已落盘的坐标张量。",
        "> 未训练 CNN、未读取干净图像、未修改任何采样代码、未使用 PSNR/SSIM。",
        f"> 缓存文件 {len(files)} 个，按 (σ_G, M, patch, metric, 候选数, batch, 图片) 去重后统计 {len(rows)} 个唯一像素库，跳过重复 {dup_files} 个。",
        "",
        "## 代码事实（已核对 `upstream/tools.py`）",
        "",
        "- `build_random_blank()`：`torch.normal(std=σ_G)` → `round().long()` → `clamp(0,H-1/W-1)` → 扁平索引；**没有排除锚点自身，没有对候选坐标去重**。",
        "- Top-M：`torch.topk(all_distances_sub, k=M, largest=False)`，按距离排序取前 M，**不区分候选质量权重**。",
        "- `random_noisy()`：`m_indices1 != m_indices2` 只保证**库索引不同**，不保证**实际坐标不同**；两张伪图均由同一张含噪图按坐标 gather 得到。",
        "",
        "## σ_G 与噪声强度映射（官方 `denoise_syn.py:277-285`，本地 `configs.py:resolved_params()`）",
        "",
        "| 高斯噪声 σ | σ_G | M |",
        "|---|---|---|",
        "| 10（level<25） | 8 | 4 |",
        "| 25 | 10 | 8 |",
        "| 50（level>25） | 15 | 8 |",
        "",
        "表中 σ_G 是**候选偏移的高斯标准差**，不是噪声强度。",
        "",
        "## 量化结果",
        "",
        "| 噪声 σ | σ_G | M | 图片数 | 自身匹配率(锚点) | 自身匹配率(槽位) | 重复坐标率 | 平均有效候选 | 同坐标训练对概率 P_same | P_same>0 锚点比 | 边界重复率 | 内部重复率 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summary:
        lines.append(
            f"| {s['noise_level']} | {s['sigma_g']} | {s['M']} | {s['n_images']} | "
            f"{s['self_rate_anchor']*100:.2f}% | {s['self_rate_slot']*100:.2f}% | "
            f"{s['dup_rate']*100:.2f}% | {s['eff_unique']:.2f} / {s['M']} | "
            f"{s['p_same']*100:.2f}% | {s['p_same_nonzero_ratio']*100:.2f}% | "
            f"{s['dup_rate_edge']*100:.2f}% | {s['dup_rate_inner']*100:.2f}% |"
        )
    lines += [
        "",
        "指标定义：",
        "",
        "- 自身匹配率(锚点)：M 个候选中至少一个等于锚点坐标的锚点占比；",
        "- 自身匹配率(槽位)：自身候选占全部 M 个槽位的比例；",
        "- 重复坐标率 `R_dup = 1 − E[unique]/M`；",
        "- 同坐标训练对概率 `P_same = Σ n_i(n_i−1) / (M(M−1))`，即均匀抽两个不同索引却落在同一坐标的概率；",
        "- 边界/内部：距图像边缘 < σ_G 的区域与其余区域。",
        "",
        "## 关键辨析（避免过度解读）",
        "",
        "1. **自身匹配本身不等于有害**：锚点自身的 patch 距离为 0，天然是最相似候选；在 Noise2Noise 式自监督里，"
        "它与另一个相似像素恰好构成「内容相同、噪声独立」的理想训练对。",
        "2. **真正直接有害的是同坐标训练对 P_same**：若两个不同索引指向同一坐标，从同一张含噪图 gather 出的"
        "u1 与 u2 完全相同，该位置监督信号退化为恒等映射，可能诱导网络保留噪声。",
        "3. 边界重复率仅略高于内部，说明主因是 `round` 离散化 + 高斯候选集中在锚点附近，而非 `clamp` 边界效应。",
        "4. **本诊断未测量任何 PSNR/SSIM 变化，不能据此推断性能损失**；是否存在可观的去噪收益必须由最小改进实验回答。",
        "5. 局限：缓存来自固定 seed（`1234 + 7717×(img_idx+1)`），尚未做 3 seed 复核。",
        "",
        "逐图明细见同目录 `sdgs_bank_diagnosis.json`（`per_image`）。",
    ]
    (OUT_DIR / "sdgs_bank_diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[diag] cache_files={len(files)} unique_banks={len(rows)} duplicates_skipped={dup_files}")
    print(f"[diag] {'noise':>6} {'sG':>3} {'M':>3} {'imgs':>5} {'self_anchor':>12} {'dup_rate':>10} {'eff_unique':>11} {'P_same':>9} {'edge':>8} {'inner':>8}")
    for s in summary:
        print(f"[diag] {str(s['noise_level']):>6} {str(s['sigma_g']):>3} {str(s['M']):>3} {s['n_images']:>5} "
              f"{s['self_rate_anchor']*100:>11.2f}% {s['dup_rate']*100:>9.2f}% "
              f"{s['eff_unique']:>11.2f} {s['p_same']*100:>8.2f}% "
              f"{s['dup_rate_edge']*100:>7.2f}% {s['dup_rate_inner']*100:>7.2f}%")
    print(f"[diag] 报告：{OUT_DIR / 'sdgs_bank_diagnosis.md'}")


if __name__ == "__main__":
    main()
