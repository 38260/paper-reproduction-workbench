"""拆解创新点 X 的增益来源：平均 vs 高频补偿，以及两者的交互。

四分解（全部基于 _consensus_full 已有输出，不重新训练）：
    A 单次训练                     baseline
    B 单次训练 + 高频补偿 g=1.05   单次补偿
    C 三次平均（共识）              平均
    D 共识 + 高频补偿               完整方法

由此得到：
    平均的贡献        = C - A
    补偿在单次上的贡献 = B - A
    补偿在共识上的贡献 = D - C
    交互项            = (D - A) - (C - A) - (B - A)

回答的问题：评审建议的「单次 + 补偿」若也有效，说明只跑一次也能拿到部分收益；
若「补偿在共识上的贡献」明显大于「补偿在单次上的贡献」，则支持「先平均、再增强」的顺序。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "papers" / "ZS-HPD"
RUNS = [PAPER / "reports" / "_consensus_full" / f"r{s}" for s in (1234, 2345, 3456)]
DATA = PAPER / "datasets" / "kodak24"
CROP = 256
GAIN = 1.05
HP_SIGMA = 1.5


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


def gauss_hp(x: np.ndarray, s: float = HP_SIGMA) -> np.ndarray:
    h, w = x.shape[1:]
    f = np.fft.fft2(x, axes=(1, 2))
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    lp = np.exp(-2 * (np.pi ** 2) * (s ** 2) * (fy ** 2 + fx ** 2))[None]
    return x - np.real(np.fft.ifft2(f * lp, axes=(1, 2)))


def apply_gain(x: np.ndarray, g: float = GAIN) -> np.ndarray:
    return np.clip(x + (g - 1) * gauss_hp(x), 0, 1)


def main() -> int:
    names = sorted(p.name for p in (RUNS[0] / "outputs" / "denoised").iterdir())
    rows = []
    for name in names:
        gt = load(DATA / name)
        outs = [load(r / "outputs" / "denoised" / name) for r in RUNS]
        cons = np.mean(outs, axis=0)

        a = float(np.mean([psnr(gt, o) for o in outs]))          # 单次
        b = float(np.mean([psnr(gt, apply_gain(o)) for o in outs]))  # 单次+补偿
        c = psnr(gt, cons)                                        # 共识
        d = psnr(gt, apply_gain(cons))                            # 共识+补偿

        rows.append({"img": name, "A_single": round(a, 4), "B_single_gain": round(b, 4),
                     "C_cons": round(c, 4), "D_cons_gain": round(d, 4)})

    A = float(np.mean([r["A_single"] for r in rows]))
    B = float(np.mean([r["B_single_gain"] for r in rows]))
    C = float(np.mean([r["C_cons"] for r in rows]))
    D = float(np.mean([r["D_cons_gain"] for r in rows]))

    contrib_avg = C - A
    contrib_gain_single = B - A
    contrib_gain_cons = D - C
    interaction = (D - A) - contrib_avg - contrib_gain_single

    # 逐图正收益情况
    pos_single_gain = sum(1 for r in rows if r["B_single_gain"] > r["A_single"])
    pos_cons = sum(1 for r in rows if r["C_cons"] > r["A_single"])
    pos_cons_gain = sum(1 for r in rows if r["D_cons_gain"] > r["C_cons"])

    result = {
        "note": "全部基于 _consensus_full 已有输出，未重新训练；口径 = 8bit PNG，CenterCrop 256。",
        "levels": {
            "A_single": round(A, 4),
            "B_single_plus_gain": round(B, 4),
            "C_consensus": round(C, 4),
            "D_consensus_plus_gain": round(D, 4),
        },
        "contributions": {
            "average_3runs": round(contrib_avg, 4),
            "gain_on_single": round(contrib_gain_single, 4),
            "gain_on_consensus": round(contrib_gain_cons, 4),
            "interaction": round(interaction, 4),
        },
        "share_of_total": {
            "average_pct": round(contrib_avg / (D - A) * 100, 1),
            "gain_pct": round((D - A - contrib_avg) / (D - A) * 100, 1),
        },
        "positive_counts": {
            "consensus": f"{pos_cons}/{len(rows)}",
            "single_plus_gain": f"{pos_single_gain}/{len(rows)}",
            "consensus_plus_gain": f"{pos_cons_gain}/{len(rows)}",
        },
        "per_image": rows,
    }
    (PAPER / "reports" / "single_plus_gain.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"A 单次训练            {A:.4f}")
    print(f"B 单次 + 补偿         {B:.4f}  ({B - A:+.4f}, {pos_single_gain}/{len(rows)} 正)")
    print(f"C 共识 K=3            {C:.4f}  ({C - A:+.4f}, {pos_cons}/{len(rows)} 正)")
    print(f"D 共识 + 补偿         {D:.4f}  ({D - A:+.4f}, {pos_cons_gain}/{len(rows)} 正)")
    print()
    print(f"拆解：平均 {contrib_avg:+.4f} | 补偿(单次) {contrib_gain_single:+.4f} "
          f"| 补偿(共识) {contrib_gain_cons:+.4f} | 交互 {interaction:+.4f}")
    print(f"占总提升：平均 {result['share_of_total']['average_pct']}% "
          f"| 补偿 {result['share_of_total']['gain_pct']}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
