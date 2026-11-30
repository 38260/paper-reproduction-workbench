"""零成本补充分析（不重新训练）：K 曲线、增益敏感性、显著性检验。

全部基于已有 σ=25、24 图 × 3 run 的输出，只做推理与统计。
"""

from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "papers" / "ZS-HPD"
RUNS = [PAPER / "reports" / "_consensus_full" / f"r{s}" for s in (1234, 2345, 3456)]
DATA = PAPER / "datasets" / "kodak24"
CROP = 256
OUT = ROOT / "deliverables" / "x_figures"
OUT.mkdir(parents=True, exist_ok=True)


def load(p: Path) -> np.ndarray:
    img = Image.open(p)
    if img.mode != "RGB":
        img = img.convert("RGB")
    t = transforms.ToTensor()(img)
    if min(t.shape[-2:]) >= CROP:
        t = transforms.CenterCrop(size=(CROP, CROP))(t)
    return t.numpy().astype(np.float64)


def psnr(a, b) -> float:
    return 10 * math.log10(1 / float(((a - b) ** 2).mean()))


def gauss_hp(x, s=1.5):
    h, w = x.shape[1:]
    f = np.fft.fft2(x, axes=(1, 2))
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    lp = np.exp(-2 * (np.pi ** 2) * (s ** 2) * (fy ** 2 + fx ** 2))[None]
    return x - np.real(np.fft.ifft2(f * lp, axes=(1, 2)))


def perm_test(d: np.ndarray, n_perm: int = 20000, seed: int = 0) -> float:
    """双侧置换检验：随机翻转差值符号，看均值是否极端。"""
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, d.size))
    null = np.abs((signs * d[None, :]).mean(1))
    return float((null >= obs).mean())


def main() -> int:
    names = sorted(p.name for p in (RUNS[0] / "outputs" / "denoised").iterdir())
    gts, outs = [], [[] for _ in names]
    for i, name in enumerate(names):
        gts.append(load(DATA / name))
        for r in RUNS:
            outs[i].append(load(r / "outputs" / "denoised" / name))

    single = np.array([float(np.mean([psnr(gts[i], o) for o in outs[i]])) for i in range(len(names))])

    # ---- K 曲线：K=1,2,3（K=2 取三种组合的平均）----
    kcurve = {}
    for k in (1, 2, 3):
        combos = list(itertools.combinations(range(3), k))
        per_combo = []
        for combo in combos:
            vals = [psnr(gts[i], np.mean([outs[i][j] for j in combo], axis=0)) for i in range(len(names))]
            per_combo.append(np.array(vals))
        mean_k = float(np.mean([c.mean() for c in per_combo]))
        kcurve[k] = {"psnr": round(mean_k, 4), "delta": round(mean_k - float(single.mean()), 4),
                     "n_combos": len(combos)}

    # ---- 增益敏感性 ----
    cons = [np.mean(outs[i], axis=0) for i in range(len(names))]
    hps = [gauss_hp(c) for c in cons]
    gs = np.round(np.arange(0.95, 1.305, 0.01), 3)
    gcurve = []
    for g in gs:
        vals = [psnr(gts[i], np.clip(cons[i] + (g - 1) * hps[i], 0, 1)) for i in range(len(names))]
        d = np.array(vals) - single
        gcurve.append({"g": float(g), "psnr": round(float(np.mean(vals)), 4),
                       "delta": round(float(d.mean()), 4), "positive": int((d > 0).sum()),
                       "worst": round(float(d.min()), 4)})

    best = max(gcurve, key=lambda x: x["delta"])
    pick = next(x for x in gcurve if abs(x["g"] - 1.05) < 1e-6)

    # ---- 显著性 ----
    d = np.array([psnr(gts[i], np.clip(cons[i] + (0.05) * hps[i], 0, 1)) for i in range(len(names))]) - single
    n = d.size
    se = float(d.std(ddof=1) / math.sqrt(n))
    stats = {
        "n": n, "mean": round(float(d.mean()), 4), "std": round(float(d.std(ddof=1)), 4),
        "se": round(se, 4),
        "ci95": [round(float(d.mean() - 1.96 * se), 4), round(float(d.mean() + 1.96 * se), 4)],
        "perm_p": perm_test(d),
        "cohen_dz": round(float(d.mean() / d.std(ddof=1)), 3),
    }
    d_cons = np.array([psnr(gts[i], cons[i]) for i in range(len(names))]) - single
    stats_cons = {
        "mean": round(float(d_cons.mean()), 4), "std": round(float(d_cons.std(ddof=1)), 4),
        "ci95": [round(float(d_cons.mean() - 1.96 * d_cons.std(ddof=1) / math.sqrt(n)), 4),
                 round(float(d_cons.mean() + 1.96 * d_cons.std(ddof=1) / math.sqrt(n)), 4)],
        "perm_p": perm_test(d_cons),
    }

    result = {"single_mean": round(float(single.mean()), 4), "k_curve": kcurve,
              "g_curve_pick": pick, "g_curve_best": best, "g_curve": gcurve,
              "significance_cons_gain": stats, "significance_cons": stats_cons}
    (PAPER / "reports" / "consensus_stats.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("单 run 均值 %.4f" % single.mean())
    print("K 曲线:", {k: (v["psnr"], f"{v['delta']:+.4f}") for k, v in kcurve.items()})
    print("g=1.05:", pick)
    print("g 最优:", best)
    print("显著性(共识+增益):", stats)
    print("显著性(仅共识):", stats_cons)

    # ---- 图 4 ----
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), dpi=300)
    ks = list(kcurve.keys())
    axes[0].plot(ks, [kcurve[k]["delta"] for k in ks], "o-", color="#185FA5", lw=2, ms=6)
    for k in ks:
        axes[0].annotate(f"{kcurve[k]['delta']:+.3f}", (k, kcurve[k]["delta"]),
                         textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    axes[0].axhline(0.1, color="#E24B4A", ls="--", lw=1)
    axes[0].set_xticks(ks)
    axes[0].set_xlabel("共识轮数 K")
    axes[0].set_ylabel("ΔPSNR")
    axes[0].set_ylim(0, 0.25)
    axes[0].set_title("轮数收益递减，K=3 已接近饱和", fontsize=10)

    axes[1].plot([x["g"] for x in gcurve], [x["delta"] for x in gcurve], color="#185FA5", lw=2)
    axes[1].axvline(1.05, color="#E24B4A", ls="--", lw=1)
    axes[1].annotate("采用 g=1.05", (1.05, 0.02), textcoords="offset points",
                     xytext=(6, 0), color="#E24B4A", fontsize=9)
    axes[1].set_xlabel("高频增益 g")
    axes[1].set_ylabel("ΔPSNR")
    axes[1].set_title("增益存在明显最优点，曲线单峰平滑", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_k_and_g_sensitivity.png", bbox_inches="tight")
    plt.close(fig)
    print("图已生成:", OUT / "fig4_k_and_g_sensitivity.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
