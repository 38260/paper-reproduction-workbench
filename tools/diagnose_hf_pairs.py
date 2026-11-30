"""诊断：伪样本对 (u1,u2) 的噪声在高频是否独立 —— 即 N2N 假设是否成立。

问题
----
1×1500 的输出高频能量只有真实图的 0.43~0.47。若 N2N 假设成立（信号相同、噪声独立），
高频本应可学；若候选池是按**含噪 patch** 的距离选出来的，噪声本身也被"匹配"了，
那么 u2 的高频对 u1 而言就不是独立的噪声，而是相关的噪声 —— 网络学到的是
「把这份相关噪声平均掉」，于是系统性压制高频。

做法
----
用官方 `build_random_blank` 原样建库（参数同标准复现配置），然后复刻 `random_noisy`
的采样规则（m1 != m2）取对，但额外把坐标留下来。借助 clean 图把 u 分解为
u = s + n（同一坐标处），分别计算：

    coh(u1,u2)  整体相干
    coh(s1,s2)  信号相干（应接近 1：这是"信号相同"）
    coh(n1,n2)  噪声相干（N2N 要求接近 0）

并对照两种建库方式：
    official       —— 官方：含噪图直接算 L1 距离
    lowpass_match  —— 先在 σ=1.5 高斯低通图上算距离（高频噪声不参与匹配）

若 official 的 coh(n1,n2) 明显大于 0，而 lowpass_match 显著下降，
则「高频丢失」的根因就是匹配度量，修法也随之确定。

只读诊断，不训练、不改 reproduction/。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "papers" / "ZS-HPD"
EXP = PAPER / "experiments" / "zs-hpd-20261130-161805-99ef"
sys.path.insert(0, str(PAPER / "upstream"))

import tools as up_tools  # noqa: E402

BANDS = 8
PAIRS = 20
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 标准复现配置（σ=25 → 自动覆盖为 sigma_g=10, M=8）
CFG = dict(patch_size=9, M=8, num_random_candidates_per_anchor=1024,
           anchor_processing_batch_size=2048, similarity_metric="l1", sigma=10)


def load_np(p: Path) -> np.ndarray:
    from PIL import Image
    a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0
    return a.transpose(2, 0, 1)  # (3,H,W)


def to_tensor(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(a).unsqueeze(0).float().to(DEVICE)


def gauss_lowpass(x: torch.Tensor, sigma: float) -> torch.Tensor:
    r = int(3 * sigma)
    g = torch.arange(-r, r + 1, dtype=torch.float32, device=x.device)
    k = torch.exp(-(g ** 2) / (2 * sigma ** 2))
    k = (k / k.sum())
    C = x.shape[1]
    kh = k.view(1, 1, -1, 1).repeat(C, 1, 1, 1)
    kw = k.view(1, 1, 1, -1).repeat(C, 1, 1, 1)
    x = F.conv2d(x, kh, padding=(r, 0), groups=C)
    return F.conv2d(x, kw, padding=(0, r), groups=C)


def radial_masks(h: int, w: int) -> list[np.ndarray]:
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    rad = np.sqrt(fy ** 2 + fx ** 2)
    rad = rad / rad.max()
    return [((rad >= i / BANDS) & (rad < (i + 1) / BANDS)) for i in range(BANDS)]


def band_coherence(a: np.ndarray, b: np.ndarray, masks: list[np.ndarray]) -> np.ndarray:
    """带内平均相干：|Σ A·conj(B)|² / (Σ|A|²·Σ|B|²)，跨通道取均值。"""
    A = np.fft.fft2(a, axes=(1, 2))
    B = np.fft.fft2(b, axes=(1, 2))
    out = []
    for m in masks:
        if m.sum() < 4:
            out.append(np.nan)
            continue
        a_m = A[:, m]
        b_m = B[:, m]
        num = np.abs((a_m * np.conj(b_m)).sum(1)) ** 2
        den = (np.abs(a_m) ** 2).sum(1) * (np.abs(b_m) ** 2).sum(1)
        out.append(float(np.mean(num / np.maximum(den, 1e-30))))
    return np.array(out)


def band_energy(a: np.ndarray, masks: list[np.ndarray]) -> np.ndarray:
    A = np.fft.fft2(a, axes=(1, 2))
    P = (np.abs(A) ** 2).mean(0)
    return np.array([P[m].mean() if m.sum() else np.nan for m in masks])


def main() -> int:
    names = sorted(p.name for p in (EXP / "outputs" / "denoised").iterdir())
    masks = radial_masks(256, 256)  # Kodak24 全部 CenterCrop 到 256x256

    agg = {k: [] for k in ("official", "lowpass_match")}
    for name in names:
        noisy = load_np(EXP / "outputs" / "noisy" / name)
        clean = load_np(EXP / "outputs" / "clean" / name)
        noise = noisy - clean
        nt = to_tensor(noisy)

        variants = {
            "official": nt,
            "lowpass_match": gauss_lowpass(nt, 1.5),
        }
        for tag, src in variants.items():
            torch.manual_seed(1234)
            coords = up_tools.build_random_blank(
                src,
                patch_size=CFG["patch_size"], M=CFG["M"],
                num_random_candidates_per_anchor=CFG["num_random_candidates_per_anchor"],
                similarity_metric=CFG["similarity_metric"],
                anchor_processing_batch_size=CFG["anchor_processing_batch_size"],
                sigma=CFG["sigma"], device=DEVICE,
            )
            coords = coords[0].cpu().numpy().astype(np.int64)

            rng = np.random.default_rng(0)
            cu, cs, cn, en = [], [], [], []
            h, w, M, _ = coords.shape
            for _ in range(PAIRS):
                m1 = rng.integers(0, M, size=(h, w))
                m2 = rng.integers(0, M, size=(h, w))
                bad = m1 == m2
                while bad.any():
                    m2[bad] = rng.integers(0, M, size=int(bad.sum()))
                    bad = m1 == m2
                c1 = np.take_along_axis(coords, m1[..., None, None], axis=2)[..., 0, :]
                c2 = np.take_along_axis(coords, m2[..., None, None], axis=2)[..., 0, :]
                u1 = noisy[:, c1[..., 0], c1[..., 1]]
                u2 = noisy[:, c2[..., 0], c2[..., 1]]
                s1 = clean[:, c1[..., 0], c1[..., 1]]
                s2 = clean[:, c2[..., 0], c2[..., 1]]
                n1 = noise[:, c1[..., 0], c1[..., 1]]
                n2 = noise[:, c2[..., 0], c2[..., 1]]
                cu.append(band_coherence(u1, u2, masks))
                cs.append(band_coherence(s1, s2, masks))
                cn.append(band_coherence(n1, n2, masks))
                en.append(band_energy(n1, masks) / np.maximum(band_energy(s1, masks), 1e-30))

            res = {
                "coh_u": np.nanmean(cu, 0),
                "coh_s": np.nanmean(cs, 0),
                "coh_n": np.nanmean(cn, 0),
                "noise_to_signal": np.nanmean(en, 0),
            }
            agg[tag].append(res)
            print(f"[{tag}] {name}: coh(n)=" + " ".join(f"{v:.2f}" for v in res["coh_n"]), flush=True)

    print("\n=== 频带剖面（6 图平均；band0=低频，band7=最高频）===")
    print(f"{'band':>5}{'噪声/信号':>12}" + "".join(f"{t:>28}" for t in agg))
    print(f"{'':5}{'':12}" + "".join(f"{'coh(u)  coh(s)  coh(n)':>28}" for _ in agg))
    summary = {}
    for i in range(BANDS):
        line = f"{i:>5}{np.mean([a['noise_to_signal'][i] for a in agg['official']]):>12.3f}"
        for tag in agg:
            cu = np.mean([a["coh_u"][i] for a in agg[tag]])
            cs = np.mean([a["coh_s"][i] for a in agg[tag]])
            cn = np.mean([a["coh_n"][i] for a in agg[tag]])
            line += f"{cu:>10.3f}{cs:>9.3f}{cn:>9.3f}"
        print(line, flush=True)

    for tag in agg:
        summary[tag] = {
            "coh_u": [float(np.mean([a["coh_u"][i] for a in agg[tag]])) for i in range(BANDS)],
            "coh_s": [float(np.mean([a["coh_s"][i] for a in agg[tag]])) for i in range(BANDS)],
            "coh_n": [float(np.mean([a["coh_n"][i] for a in agg[tag]])) for i in range(BANDS)],
        }
    summary["noise_to_signal"] = [float(np.mean([a["noise_to_signal"][i] for a in agg["official"]]))
                                  for i in range(BANDS)]
    summary["meta"] = {"pairs_per_image": PAIRS, "images": names, "bands": BANDS,
                       "cfg": CFG, "lowpass_sigma": 1.5}
    out = PAPER / "reports" / "hf_pair_diagnosis.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
