"""种子组合敏感性：检验增益是否依赖某一对/某一组特定种子。

不重新训练，基于 _consensus_full 已有 3 个 run 的输出。
输出各 K=1/2/3 组合的 ΔPSNR、正收益张数、最差一张。

注意：这只能排除「增益来自特定种子对」的弱怀疑，
不能替代「用另一组种子独立复跑整个 K=3 集成」。
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "papers" / "ZS-HPD"
SEEDS = (1234, 2345, 3456)
RUNS = [PAPER / "reports" / "_consensus_full" / f"r{s}" for s in SEEDS]
DATA = PAPER / "datasets" / "kodak24"
CROP = 256


def load(p: Path) -> np.ndarray:
    img = Image.open(p)
    if img.mode != "RGB":
        img = img.convert("RGB")
    t = transforms.ToTensor()(img)
    if min(t.shape[-2:]) >= CROP:
        t = transforms.CenterCrop(size=(CROP, CROP))(t)
    return t.numpy().astype(np.float64)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    return 10 * math.log10(1 / float(((a - b) ** 2).mean()))


def main() -> int:
    names = sorted(p.name for p in (RUNS[0] / "outputs" / "denoised").iterdir())
    gts = [load(DATA / n) for n in names]
    outs = [[load(r / "outputs" / "denoised" / n) for r in RUNS] for n in names]
    n = len(names)

    single = np.array([float(np.mean([psnr(gts[i], o) for o in outs[i]])) for i in range(n)])

    table = {}
    for k in (1, 2, 3):
        rows = []
        for combo in itertools.combinations(range(3), k):
            d = np.array([
                psnr(gts[i], np.mean([outs[i][j] for j in combo], axis=0)) - single[i]
                for i in range(n)
            ])
            rows.append({
                "seeds": [SEEDS[j] for j in combo],
                "delta": round(float(d.mean()), 4),
                "positive": int((d > 0).sum()),
                "worst": round(float(d.min()), 4),
            })
        table[f"K={k}"] = rows

    # 两个不同口径，切勿混用：
    #   within_image：同一张图在 3 个 run 之间的 PSNR 波动（训练随机性）
    #   across_image：24 张图平均 PSNR 的离散度（图像难度差异）
    per_run = np.array([[psnr(gts[i], outs[i][j]) for j in range(3)] for i in range(n)])
    run_mean = per_run.mean(0)
    within_image = float(np.mean([per_run[i].std(ddof=1) for i in range(n)]))
    across_image = float(per_run.mean(1).std(ddof=1))

    result = {
        "baseline_single_run_mean": round(float(single.mean()), 4),
        "run_level_means": [round(float(x), 4) for x in run_mean],
        "within_image_seed_std": round(within_image, 4),
        "across_image_std": round(across_image, 4),
        "combos": table,
        "caveat": "仅证明增益不依赖特定种子对；不等于用新种子独立复跑完整 K=3 集成。",
    }
    (PAPER / "reports" / "seed_combo_sensitivity.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("baseline single-run mean: %.4f" % single.mean())
    print("run-level means: %s" % [f"{x:.4f}" for x in run_mean])
    print("within-image seed std (同图 3 run): %.4f" % within_image)
    print("across-image std (24 图难度差异): %.3f" % across_image)
    for k, rows in table.items():
        print(f"--- {k} ---")
        for r in rows:
            print("  %s: %+.4f  pos %d/%d  worst %+.4f"
                  % (r["seeds"], r["delta"], r["positive"], n, r["worst"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
