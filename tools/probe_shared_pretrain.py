"""验证「跨图共享预训练 + 逐图微调」是否真的成立。

设计（与用户提出的方案一致）
  * 每张图各自建像素库，严禁跨图配对；
  * 混合共训：每步随机抽一张图，从其自己的库采伪样本，更新同一个网络；
    总步数可配（3000 = 6 图下每图 500 步的等价预算；24 图则每图 125 步）；
  * 逐图微调：复制共享权重，每份只在自己的库上训 200 步，lr 降到 1/4（2.5e-4）且不再衰减。

对照：单图从零训 1500 步（已实测基线，24 图均值 29.7843，见 _consensus_full/per_image.csv）。

同时记录墙钟时间，用于判断「训练成本降到百分之多少」。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from PIL import Image
from torch.optim.lr_scheduler import MultiStepLR
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "papers" / "ZS-HPD"
SRC = PAPER / "experiments" / "zs-hpd-20261130-161805-99ef"
sys.path.insert(0, str(PAPER / "reproduction"))
sys.path.insert(0, str(PAPER / "upstream"))

import tools as up_tools  # noqa: E402
import utils as up_utils  # noqa: E402
from arch import build_network  # noqa: E402
from innovations import fuse_losses, fusion_weights, make_loss_fn  # noqa: E402

DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
CROP = 256


def load_t(p: Path) -> torch.Tensor:
    img = Image.open(p)
    if img.mode != "RGB":
        img = img.convert("RGB")
    t = transforms.ToTensor()(img)
    if min(t.shape[-2:]) >= CROP:
        t = transforms.CenterCrop(size=(CROP, CROP))(t)
    return t.unsqueeze(0)


def psnr(a, b) -> float:
    return 10 * math.log10(1 / float(((a - b) ** 2).mean()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrain-steps", default="3000,12000")
    ap.add_argument("--finetune-steps", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cfg = json.loads((SRC / "config.json").read_text(encoding="utf-8"))
    data_dir = (PAPER / "datasets" / "kodak24").resolve()
    names = sorted(p.name for p in data_dir.iterdir() if p.suffix.lower() == ".png")
    if args.limit:
        names = names[: args.limit]
    N = len(names)
    print(f"[shared] {N} 张图，设备 {DEV}", flush=True)

    # ---- 数据与像素库 ----
    t0 = time.time()
    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
    cleans, noisies, quads, banks = [], [], [], []
    for idx, name in enumerate(names):
        clean = load_t(data_dir / name).to(DEV)
        noise = up_utils.add_noise(clean, "gaussian", 25)
        d1, d2, d3, d4 = up_tools.content_aware_downsample_larger_region(noise)
        with torch.random.fork_rng(devices=[DEV.index or 0] if DEV.type == "cuda" else []):
            torch.manual_seed(1234 + 7717 * (idx + 1))
            bank = up_tools.build_random_blank(
                noise, patch_size=9, M=8, num_random_candidates_per_anchor=1024,
                similarity_metric="l1", anchor_processing_batch_size=2048,
                sigma=10, device=DEV)
        cleans.append(clean)
        noisies.append(noise)
        quads.append((d1, d2, d3, d4))
        banks.append(bank)
    prep_s = time.time() - t0
    print(f"[shared] 预计算完成（clean/noisy/下采样/库）用时 {prep_s:.1f}s", flush=True)

    loss_fn = make_loss_fn(cfg)
    w_local, w_global = fusion_weights(cfg)
    M = 8

    results = {}
    for pt_steps in [int(s) for s in args.pretrain_steps.split(",")]:
        torch.manual_seed(20261130)
        torch.cuda.manual_seed_all(20261130)
        net = build_network(cfg, 3).to(DEV)
        opt = optim.AdamW(net.parameters(), lr=1e-3)
        milestones = [max(1, int(pt_steps * 1000 / 3000)), max(1, int(pt_steps * 2000 / 3000))]
        sched = MultiStepLR(opt, milestones=milestones, gamma=0.1)

        t_pt = time.time()
        net.train()
        for step in range(pt_steps):
            k = int(torch.randint(0, N, (1,)).item())
            u1, u2 = up_tools.random_noisy(noisies[k], banks[k], M=M)
            d1, d2, d3, d4 = quads[k]
            if step % 2 == 0:
                d_a, d_b = d1, d2
            else:
                d_a, d_b = d3, d4
            pred_a = d_a - net(d_a)
            pred_b = d_b - net(d_b)
            loss_zs = 0.5 * (loss_fn(pred_a, d_b, {}) + loss_fn(pred_b, d_a, {}))
            pred_up = u1 - net(u1)
            loss_up = loss_fn(pred_up, u2, {})
            loss = fuse_losses(loss_zs, loss_up, w_local, w_global)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if (step + 1) % max(1, pt_steps // 6) == 0:
                print(f"[shared]   pretrain {step+1}/{pt_steps} loss={float(loss):.4f}", flush=True)
        pt_wall = time.time() - t_pt
        shared_state = deepcopy(net.state_dict())

        # ---- 逐图微调 ----
        t_ft = time.time()
        vals = []
        for idx in range(N):
            fnet = build_network(cfg, 3).to(DEV)
            fnet.load_state_dict(shared_state)
            fopt = optim.AdamW(fnet.parameters(), lr=2.5e-4)
            fnet.train()
            for step in range(args.finetune_steps):
                u1, u2 = up_tools.random_noisy(noisies[idx], banks[idx], M=M)
                d1, d2, d3, d4 = quads[idx]
                d_a, d_b = (d1, d2) if step % 2 == 0 else (d3, d4)
                pred_a = d_a - fnet(d_a)
                pred_b = d_b - fnet(d_b)
                loss_zs = 0.5 * (loss_fn(pred_a, d_b, {}) + loss_fn(pred_b, d_a, {}))
                pred_up = u1 - fnet(u1)
                loss_up = loss_fn(pred_up, u2, {})
                loss = fuse_losses(loss_zs, loss_up, w_local, w_global)
                fopt.zero_grad(set_to_none=True)
                loss.backward()
                fopt.step()
            fnet.eval()
            with torch.no_grad():
                out = torch.clamp(noisies[idx] - fnet(noisies[idx]), 0, 1)
                vals.append(psnr(cleans[idx].cpu(), out.cpu()))
            del fnet, fopt
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
        ft_wall = time.time() - t_ft
        mean = float(np.mean(vals))
        results[pt_steps] = {
            "pretrain_steps": pt_steps, "finetune_steps": args.finetune_steps,
            "psnr": round(mean, 4),
            "pretrain_wall_s": round(pt_wall, 1), "finetune_wall_s": round(ft_wall, 1),
        }
        print(f"[shared] pretrain={pt_steps} → PSNR {mean:.4f} "
              f"(共训 {pt_wall:.0f}s + 微调 {ft_wall:.0f}s)", flush=True)

    base = 29.7843
    print("\n[shared] ==== 汇总（对照：单图从零 1500 步 = 29.7843，24 图总耗时约 610s）====")
    for k, v in results.items():
        total = v["pretrain_wall_s"] + v["finetune_wall_s"] + prep_s
        print(f"  共训 {k:>5} 步: PSNR {v['psnr']:.4f} ({v['psnr']-base:+.4f})  "
              f"总耗时 {total:.0f}s = 基线的 {total/610*100:.0f}%")
    (PAPER / "reports" / "shared_pretrain_probe.json").write_text(
        json.dumps({"results": results, "baseline_psnr": base, "prep_s": round(prep_s, 1),
                    "images": N, "note": "对照基线为同噪声实例、单图 1500 步的 3 run 均值"},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
