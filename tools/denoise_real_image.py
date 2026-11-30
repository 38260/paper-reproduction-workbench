"""任意真实图片的零样本去噪（不额外加噪）。

与 `tools/run_arch_suite.py` 的区别：
  * 那是**合成噪声评测**：给干净图加 σ，才有 GT 算 PSNR；
  * 这是**真实去噪**：直接把输入当含噪图，输出就是去噪结果，没有 GT、不报 PSNR。

流程对齐官方 `upstream/denoise_real.py` + `configs/config_real.toml`：
patch 7 / M 10 / sigma 20（像素库搜索半径）/ Adam lr 5e-4 / MultiStepLR[500,1000] /
1500 步 / 每图独立训练 / `denoised = clamp(x − model(x))`。

几何处理：官方下采样要求 H、W 为偶数，奇数尺寸会用反射补 1 像素，
训练完再裁回原尺寸（不缩放、不加黑边）。

用法：
  .venv-zshpd/Scripts/python.exe tools/denoise_real_image.py --image test/111.png
  .venv-zshpd/Scripts/python.exe tools/denoise_real_image.py --image foo.jpg --sigma 10 --steps 1000
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from PIL import Image
from torch.optim.lr_scheduler import MultiStepLR
from torchvision.utils import save_image

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "papers" / "ZS-HPD"
sys.path[:0] = [str(PAPER / "reproduction"), str(PAPER / "upstream")]

import model as up_model  # noqa: E402
import tools as up_tools  # noqa: E402
from arch import build_network  # noqa: E402


def pad_even(im: Image.Image) -> tuple[Image.Image, tuple[int, int]]:
    """反射补到偶数尺寸；返回补后的图和原始 (w, h)。"""
    w, h = im.size
    W, H = w + (w % 2), h + (h % 2)
    if (W, H) == (w, h):
        return im, (w, h)
    out = Image.new("RGB", (W, H))
    out.paste(im, (0, 0))
    if H > h:  # 复制最后一行
        out.paste(im.crop((0, h - 1, w, h)).resize((w, 1)), (0, h))
    if W > w:  # 复制最后一列
        out.paste(im.crop((w - 1, 0, w, h)).resize((1, h)), (w, 0))
    if H > h and W > w:
        out.paste(im.crop((w - 1, h - 1, w, h)), (w, h))
    return out, (w, h)


def sigma_estimate(t: torch.Tensor) -> float:
    """Immerkær 快速噪声估计（Laplacian 的 MAD），用于「去噪前后」对比，不做质量判据。"""
    k = torch.tensor(
        [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]],
        device=t.device, dtype=t.dtype,
    ).view(1, 1, 3, 3)
    x = t.mean(dim=1, keepdim=True)
    lap = torch.nn.functional.conv2d(x, k, padding=1)
    return float(math.sqrt(math.pi / 2) * lap.abs().mean() / 6.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--sigma", type=float, default=20.0, help="像素库搜索半径（官方 real 配置 20）")
    ap.add_argument("--patch", type=int, default=7)
    ap.add_argument("--M", type=int, default=10)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out-dir", default=str(ROOT / "deliverables" / "real-denoise"))
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()

    src = Path(args.image)
    raw = Image.open(src).convert("RGB")
    padded, (W0, H0) = pad_even(raw)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x = torch.from_numpy(np.array(padded, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
    print(f"[real] {src.name} {raw.size} → 偶数 {padded.size}，device={dev}")

    d1, d2, d3, d4 = up_tools.content_aware_downsample_larger_region(x)
    t0 = time.time()
    bank = up_tools.build_random_blank(
        x, args.patch, args.M,
        num_random_candidates_per_anchor=1024,
        similarity_metric="l1",
        anchor_processing_batch_size=2048,
        sigma=args.sigma,
        device=x.device,
    )
    print(f"[real] 像素库构建 {time.time() - t0:.1f}s")

    net = build_network({"arch": {"variant": "baseline"}}, x.shape[1]).to(dev)
    opt = optim.Adam(net.parameters(), lr=args.lr)
    sched = MultiStepLR(opt, milestones=[500, 1000], gamma=0.5)
    sigma_in = sigma_out = sigma_estimate(x)

    t0 = time.time()
    for step in range(args.steps):
        up1, up2 = up_tools.random_noisy(x, bank, M=args.M)
        da, db = (d1, d2) if step % 2 == 0 else (d3, d4)
        net.train()
        pred_a = da - net(da)
        pred_b = db - net(db)
        l_zs = 0.5 * (
            up_model.dual_band_freq_loss(pred_a, db)
            + up_model.dual_band_freq_loss(pred_b, da)
        )
        pred_up = up1 - net(up1)
        l_up = up_model.dual_band_freq_loss(pred_up, up2)
        loss = l_zs + l_up
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % 250 == 0 or step + 1 == args.steps:
            print(f"[real] step {step + 1}/{args.steps} loss={float(loss):.4f} "
                  f"({time.time() - t0:.1f}s)", flush=True)

    net.eval()
    with torch.no_grad():
        den = torch.clamp(x - net(x), 0, 1)
    sigma_out = sigma_estimate(den)
    peak = torch.cuda.max_memory_allocated() / 1024 / 1024 if dev.type == "cuda" else 0.0

    def _save(t: torch.Tensor, path: Path) -> None:
        save_image(t[:, :, :H0, :W0], path)

    _save(x, out_dir / "input.png")
    _save(den, out_dir / "denoised.png")
    save_image(torch.clamp((den - x)[:, :, :H0, :W0] * 6 + 0.5, 0, 1), out_dir / "diff_x6.png")

    info = {
        "image": str(src),
        "size": [W0, H0],
        "hyper": {"sigma": args.sigma, "patch": args.patch, "M": args.M,
                  "steps": args.steps, "lr": args.lr, "seed": args.seed,
                  "added_noise": None},
        "noise_estimate_before": round(sigma_in, 4),
        "noise_estimate_after": round(sigma_out, 4),
        "mean_abs_change": round(float((den - x).abs().mean()), 5),
        "peak_mem_mb": round(float(peak), 1),
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "result.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[real] 噪声估计 {sigma_in:.2f} → {sigma_out:.2f}，平均改动 {info['mean_abs_change']:.4f}，"
          f"耗时 {info['seconds']:.1f}s，峰值 {peak:.0f}MB")
    print(f"[real] 输出：{out_dir}\\denoised.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
