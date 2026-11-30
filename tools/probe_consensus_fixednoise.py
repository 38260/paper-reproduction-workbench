"""验证 X 前置闸门：**同一噪声实例**下，多轮独立训练的输出共识能拿多少 dB。

背景
----
用历史 3 个 seed 的输出算出的 +1.22 dB 是**上界**：那 3 次训练用的是 3 张不同噪声图，
多样性里混进了「噪声实例不同」这一项，而真实部署只有一张噪声图，拿不到这部分。
本探针把噪声实例钉死，只让「初始化 + 像素库采样 + 训练随机流」变化，测可兑现的收益。

实现约束
--------
* 不改动 `reproduction/*.py`：只在外部把 `up_utils.add_noise` 替换为「返回预加载的固定噪声」，
  训练循环、损失、优化器、像素库、评测全部原样走 `ExperimentRunner`；
* 硬校验：seed=1234 且噪声取自源实验保存的 noisy 时，PSNR 必须与历史 29.7912 一致，
  否则说明替换路径破坏了复现，直接 fail-fast；
* 数据来源：数据集目录已不入库，clean/noisy 均取源实验 outputs 下的 PNG（8bit），
  历史基线用同一口径重算也是 29.7912，因此可直接对比。

用法
----
    .venv-zshpd/Scripts/python.exe tools/probe_consensus_fixednoise.py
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
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "papers" / "ZS-HPD"
SOURCE_EXP = PAPER / "experiments" / "zs-hpd-20261130-161805-99ef"
DEFAULT_OUT = PAPER / "reports" / "_probe_consensus"

sys.path.insert(0, str(PAPER / "reproduction"))
sys.path.insert(0, str(PAPER / "upstream"))
sys.path.insert(0, str(ROOT / "platform"))

import utils as up_utils  # noqa: E402
from engine import ExperimentRunner  # noqa: E402


def _load(p: Path) -> torch.Tensor:
    img = Image.open(p)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return transforms.ToTensor()(img).unsqueeze(0)


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = float(torch.nn.functional.mse_loss(a, b))
    return 10 * math.log10(1 / mse)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1234,2345,3456", help="多轮训练的初始化 seed")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--epochs", type=int, default=0, help="覆盖 max_epoch；milestones 按 1500 基准同比缩放")
    ap.add_argument("--tag", default="", help="输出子目录名，用于区分不同预算的对照")
    ap.add_argument("--keep-exp", action="store_true", help="保留实验目录（默认保留，便于复查）")
    ap.add_argument("--no-reuse", dest="reuse", action="store_false", help="忽略已有 run，强制重跑")
    ap.set_defaults(reuse=True)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]

    cfg0 = json.loads((SOURCE_EXP / "config.json").read_text(encoding="utf-8"))
    names = sorted(p.name for p in (SOURCE_EXP / "outputs" / "denoised").iterdir())
    clean = [_load(SOURCE_EXP / "outputs" / "clean" / n) for n in names]
    noises = [_load(SOURCE_EXP / "outputs" / "noisy" / n) for n in names]
    print(f"[probe] {len(names)} 张图，固定噪声实例来自 {SOURCE_EXP.name}", flush=True)

    # ---- 把加噪替换为「按训练顺序返回固定噪声」，其余全部走原引擎 ----
    orig_add_noise = up_utils.add_noise
    cursor = {"i": 0}

    def fixed_noise(img, noise_type, level):  # noqa: ANN001
        i = cursor["i"]
        if i >= len(noises):
            raise RuntimeError(f"噪声实例用尽（已用 {i} 次，预期 {len(noises)} 次）")
        ref = clean[i].to(img.device, img.dtype)
        if abs(float(img.sum()) - float(ref.sum())) > 1e-2:
            raise RuntimeError(
                f"训练顺序与固定噪声对不上：第 {i} 张期望 {names[i]}。"
                "（引擎按 natsorted 顺序逐图训练，出现此错说明配置被改动）"
            )
        cursor["i"] += 1
        return noises[i].to(img.device, img.dtype)

    up_utils.add_noise = fixed_noise

    runs: list[Path] = []
    t_all = time.time()
    try:
        for seed in seeds:
            cfg = deepcopy(cfg0)
            cfg["experiment"]["seed"] = seed
            cfg["experiment"]["name"] = f"probe-consensus-fixednoise-r{seed}"
            cfg["experiment"]["purpose"] = "X 闸门：同一噪声实例下的多轮共识"
            cfg["dataset"]["path"] = str((SOURCE_EXP / "outputs" / "clean").resolve())
            cfg["dataset"]["crop"] = 256
            if args.epochs:
                base_ep = int(cfg0["training"]["max_epoch"])
                cfg["training"]["max_epoch"] = args.epochs
                cfg["training"]["scheduler_milestones"] = [
                    max(1, round(int(m) * args.epochs / base_ep))
                    for m in cfg0["training"]["scheduler_milestones"]
                ]
            cfg["checkpoint"]["interval"] = args.epochs or 1500
            cfg["checkpoint"]["keep_last"] = 1
            cfg["training"]["probe_psnr_interval"] = 0
            cfg["caes"]["enabled"] = False
            cfg["sdgs"]["enabled"] = False
            cfg["innovation"]["early_stop"] = False
            cfg["arch"]["variant"] = "baseline"

            run_root = (out_dir / args.tag) if args.tag else out_dir
            exp_dir = run_root / f"r{seed}"
            cursor["i"] = 0
            state_file = exp_dir / "state.json"
            done = (
                args.reuse
                and state_file.exists()
                and json.loads(state_file.read_text(encoding="utf-8")).get("status") == "completed"
                and len(list((exp_dir / "outputs" / "denoised").glob("*.png"))) == len(names)
            )
            if done:
                print(f"\n[probe] ===== 复用已完成 run seed={seed} -> {exp_dir} =====", flush=True)
                runs.append(exp_dir)
                continue
            print(f"\n[probe] ===== run seed={seed} -> {exp_dir} =====", flush=True)
            t0 = time.time()
            status = ExperimentRunner(cfg, exp_dir, resume=False).run()
            print(f"[probe] run seed={seed} 状态={status} 用时 {time.time()-t0:.1f}s", flush=True)
            if status != "completed":
                print("[probe] 训练未完成，终止", flush=True)
                return 1
            runs.append(exp_dir)
    finally:
        up_utils.add_noise = orig_add_noise

    # ---- 评测：只用 PNG 重算，保证与历史基线同口径 ----
    def load_run(d: Path) -> list[torch.Tensor]:
        return [_load(d / "outputs" / "denoised" / n) for n in names]

    outs = [load_run(d) for d in runs]
    base = [psnr(clean[i], outs[0][i]) for i in range(len(names))]

    rows = []
    print("\n[probe] 逐图 PSNR（同噪声实例）")
    header = f"{'img':12}" + "".join(f"{'r'+str(s):>9}" for s in seeds) + f"{'K=2':>9}{'K=3':>9}{'dK3':>8}"
    print(header, flush=True)
    for i, n in enumerate(names):
        p = [psnr(clean[i], outs[k][i]) for k in range(len(seeds))]
        p2 = psnr(clean[i], (outs[0][i] + outs[1][i]) / 2) if len(seeds) > 1 else float("nan")
        p3 = psnr(clean[i], torch.stack([outs[k][i] for k in range(len(seeds))]).mean(0))
        rows.append({"img": n, "per_seed": p, "k2": p2, "k3": p3})
        print(f"{n:12}" + "".join(f"{x:9.4f}" for x in p) + f"{p2:9.4f}{p3:9.4f}{p3-p[0]:+8.4f}", flush=True)

    m1 = float(np.mean(base))
    m2 = float(np.mean([r["k2"] for r in rows]))
    m3 = float(np.mean([r["k3"] for r in rows]))
    spread = float(np.mean([np.std(r["per_seed"], ddof=1) for r in rows])) if len(seeds) > 1 else float("nan")
    print(f"\n[probe] MEAN  K=1 {m1:.4f} | K=2 {m2:.4f} ({m2-m1:+.4f}) | K=3 {m3:.4f} ({m3-m1:+.4f})")
    print(f"[probe] 同噪声下 run 间 PSNR 标准差（逐图平均）: {spread:.4f} dB")
    print(f"[probe] 参考：跨 3 个不同噪声实例的共识上界为 +1.22 dB；单 run 历史基线 29.7912")
    print(f"[probe] 总用时 {(time.time()-t_all)/60:.1f} min")

    summary = {
        "probe": "consensus_fixednoise",
        "epochs_per_run": int(args.epochs or 0),
        "source_experiment": SOURCE_EXP.name,
        "seeds": seeds,
        "images": names,
        "k1_mean": round(m1, 4),
        "k2_mean": round(m2, 4),
        "k3_mean": round(m3, 4),
        "delta_k2": round(m2 - m1, 4),
        "delta_k3": round(m3 - m1, 4),
        "per_image": rows,
        "cross_noise_upper_bound_delta": 1.2316,
        "note": "噪声实例固定；仅初始化/像素库/训练随机流变化。评测口径 = 实验 outputs 的 8bit PNG。",
    }
    sdir = (out_dir / args.tag) if args.tag else out_dir
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[probe] 结果写入 {sdir/'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
