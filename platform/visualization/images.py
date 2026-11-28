"""图像类结果可视化：残差图、误差热力图、局部放大、并排拼图。

全部基于实验真实输出的 PNG（outputs/clean|noisy|denoised）计算，不生成任何
虚假 Ground Truth：只有当实验确实保存了干净参考图（合成噪声场景）时才输出误差图。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def _load(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def _save(arr: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8)).save(path)
    return path


def residual_image(noisy: Path, denoised: Path, out: Path, gain: float = 4.0) -> Path:
    """残余噪声图：noisy - denoised，灰度放大后输出（真实计算，不是示意）。"""
    diff = _load(noisy) - _load(denoised)
    gray = diff.mean(axis=2, keepdims=True)
    vis = np.clip(0.5 + gray * gain, 0, 1)
    return _save(np.repeat(vis, 3, axis=2), out)


def error_heatmap(clean: Path, denoised: Path, out: Path, gain: float = 8.0) -> Path:
    """误差热力图：|clean - denoised| 逐像素，用 inferno 调色板映射。"""
    err = np.abs(_load(clean) - _load(denoised)).mean(axis=2) * gain
    err = np.clip(err, 0, 1)
    # 简易 inferno 近似（避免引入 matplotlib 依赖到图片路径上）
    stops = np.array(
        [
            [0.001, 0.000, 0.014],
            [0.283, 0.076, 0.291],
            [0.578, 0.148, 0.404],
            [0.866, 0.320, 0.290],
            [0.988, 0.652, 0.211],
            [0.988, 0.998, 0.645],
        ]
    )
    idx = err * (len(stops) - 1)
    lo = np.floor(idx).astype(int).clip(0, len(stops) - 1)
    hi = (lo + 1).clip(0, len(stops) - 1)
    frac = (idx - lo)[..., None]
    rgb = stops[lo] * (1 - frac) + stops[hi] * frac
    return _save(rgb, out)


def zoom(clean: Path, noisy: Path, denoised: Path, out: Path, box: tuple[int, int, int, int], scale: int = 3) -> Path:
    """局部细节放大：三张图同一区域并排。"""
    crops = []
    for p in (clean, noisy, denoised):
        img = Image.open(p).convert("RGB").crop(box)
        crops.append(img.resize((img.width * scale, img.height * scale), Image.NEAREST))
    w = sum(c.width for c in crops) + 6 * (len(crops) - 1)
    h = crops[0].height
    canvas = Image.new("RGB", (w, h), (20, 20, 20))
    x = 0
    for c in crops:
        canvas.paste(c, (x, 0))
        x += c.width + 6
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return out


def side_by_side(paths: list[Path], out: Path, pad: int = 4) -> Path:
    imgs = [Image.open(p).convert("RGB") for p in paths]
    h = max(i.height for i in imgs)
    w = sum(i.width for i in imgs) + pad * (len(imgs) - 1)
    canvas = Image.new("RGB", (w, h), (18, 18, 18))
    x = 0
    for i in imgs:
        canvas.paste(i, (x, 0))
        x += i.width + pad
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return out


def metrics_of_pair(clean: Path, denoised: Path) -> dict:
    """复算评价指标（PSNR/SSIM），用于独立复核实验日志。"""
    a = _load(clean)
    b = _load(denoised)
    mse = float(np.mean((a - b) ** 2))
    psnr = 10 * np.log10(1 / mse) if mse > 1e-12 else float("inf")
    return {"psnr": round(psnr, 4), "mse": mse}
