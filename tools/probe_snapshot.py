"""验证：单次训练内的快照集成（snapshot ensemble）能否零额外成本拿到正向提升。

动机
----
同噪声下多轮共识（×3 时间）+0.19 dB 已证实，但成本不可接受。
若能在**一次** 1500 步训练内、按 checkpoint 取多个时间点的权重做输出平均，
推理只多几次前向，训练成本不变 —— 这就是「免费」的集成。

风险（先验）：1×4500 步已验证「训练后半程在拟合噪声」，快照可能取到过拟合权重，
互相之间高度相关，平均后反而掉点。用数据判定，不预设立场。

只读复用 ExperimentRunner 的产物，不改训练逻辑。
"""

from __future__ import annotations

import json
import math
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "papers" / "ZS-HPD"
SRC = PAPER / "experiments" / "zs-hpd-20261130-161805-99ef"
OUT = PAPER / "reports" / "_probe_snapshot"

sys.path.insert(0, str(PAPER / "reproduction"))
sys.path.insert(0, str(PAPER / "upstream"))
sys.path.insert(0, str(ROOT / "platform"))

import utils as up_utils  # noqa: E402
from arch import build_network  # noqa: E402
from engine import ExperimentRunner  # noqa: E402


def load(p: Path) -> torch.Tensor:
    img = Image.open(p)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return transforms.ToTensor()(img).unsqueeze(0)


def psnr(a, b) -> float:
    return 10 * math.log10(1 / float(torch.nn.functional.mse_loss(a, b)))


def main() -> int:
    cfg0 = json.loads((SRC / "config.json").read_text(encoding="utf-8"))
    names = sorted(p.name for p in (SRC / "outputs" / "denoised").iterdir())
    clean = [load(SRC / "outputs" / "clean" / n) for n in names]
    noises = [load(SRC / "outputs" / "noisy" / n) for n in names]

    orig = up_utils.add_noise
    cur = {"i": 0}

    def fixed(img, t, lv):  # noqa: ANN001
        i = cur["i"]
        cur["i"] += 1
        return noises[i].to(img.device, img.dtype)

    up_utils.add_noise = fixed
    try:
        cfg = deepcopy(cfg0)
        cfg["experiment"]["seed"] = 1234
        cfg["experiment"]["name"] = "probe-snapshot-250"
        cfg["dataset"]["path"] = str((SRC / "outputs" / "clean").resolve())
        cfg["dataset"]["crop"] = 256
        cfg["checkpoint"]["interval"] = 250
        cfg["checkpoint"]["keep_last"] = 8
        cfg["training"]["probe_psnr_interval"] = 0
        cfg["caes"]["enabled"] = False
        cfg["sdgs"]["enabled"] = False
        cfg["innovation"]["early_stop"] = False
        cfg["arch"]["variant"] = "baseline"
        exp = OUT / "run"
        cur["i"] = 0
        status = ExperimentRunner(cfg, exp, resume=False).run()
        print(f"[snapshot] 训练状态={status}", flush=True)
        if status != "completed":
            return 1
    finally:
        up_utils.add_noise = orig

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sets = [("S1", [1500]), ("S2", [1250, 1500]), ("S3", [1000, 1250, 1500]),
            ("S4", [750, 1000, 1250, 1500]), ("S5", [500, 750, 1000, 1250, 1500]),
            ("S6", [250, 500, 750, 1000, 1250, 1500])]

    acc = {k: [] for k, _ in sets}
    per_img = []
    for idx, name in enumerate(names):
        noisy = noises[idx].to(dev)
        clean_t = clean[idx].to(dev)
        preds = {}
        for step in [250, 500, 750, 1000, 1250, 1500]:
            f = exp / "checkpoints" / f"ckpt_img{idx:03d}_step{step:05d}.pt"
            if not f.exists():
                continue
            net = build_network(cfg, 3).to(dev)
            net.load_state_dict(torch.load(f, map_location=dev, weights_only=False)["model"])
            net.eval()
            with torch.no_grad():
                preds[step] = torch.clamp(noisy - net(noisy), 0, 1)
        row = {"img": name, "per_set": {}}
        for k, steps in sets:
            use = [s for s in steps if s in preds]
            if not use:
                continue
            out = torch.stack([preds[s] for s in use]).mean(0)
            v = psnr(clean_t, out)
            acc[k].append(v)
            row["per_set"][k] = round(v, 4)
        base = row["per_set"].get("S1")
        print(f"{name:12} " + " ".join(
            f"{k}={row['per_set'][k]:.4f}({row['per_set'][k]-base:+.4f})" for k in row["per_set"]), flush=True)
        per_img.append(row)

    print("\n[snapshot] 平均：")
    b = float(np.mean(acc["S1"]))
    summary = {}
    for k, _ in sets:
        m = float(np.mean(acc[k]))
        pos = sum(1 for r in per_img if r["per_set"].get(k, -9) > r["per_set"]["S1"])
        summary[k] = {"mean": round(m, 4), "delta": round(m - b, 4), "positive_images": pos}
        print(f"  {k}: {m:.4f} ({m-b:+.4f})  正收益 {pos}/6")
    (OUT / "summary.json").write_text(json.dumps(
        {"per_image": per_img, "summary": summary, "note": "同一 run 的快照，训练成本不变；仅推理多做前向"},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写入 {OUT/'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
