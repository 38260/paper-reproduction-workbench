"""在 Kodak24 全量 24 张上验证「多轮共识 + 高频增益」。

与 6 图的探针对齐口径：
  * 噪声实例固定（同一张 noisy 图，3 个 run 共用）——这是部署合法的前提；
  * 仅初始化 / 像素库采样流 / 训练随机流不同；
  * 3 个 run 的输出取算术平均 → 共识；再叠加 g=1.05 的高斯高频增益。

噪声缓存：首轮用 seed=1234 的逐图种子生成并落盘，后续 run 直接复用。

用法：
    python tools/run_consensus_full.py --seeds 1234,2345,3456 --limit 0
"""

from __future__ import annotations

import argparse
import csv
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
SRC = PAPER / "experiments" / "zs-hpd-20261130-161805-99ef"
sys.path.insert(0, str(PAPER / "reproduction"))
sys.path.insert(0, str(PAPER / "upstream"))
sys.path.insert(0, str(ROOT / "platform"))

import utils as up_utils  # noqa: E402
from engine import ExperimentRunner  # noqa: E402

GAIN = 1.05
HP_SIGMA = 1.5


CROP = 256


def load_t(p: Path) -> torch.Tensor:
    """与 engine._load_image 完全同口径：RGB → ToTensor → CenterCrop(256)。"""
    img = Image.open(p)
    if img.mode != "RGB":
        img = img.convert("RGB")
    t = transforms.ToTensor()(img)
    h, w = t.shape[-2:]
    if min(h, w) >= CROP:
        t = transforms.CenterCrop(size=(CROP, CROP))(t)
    return t.unsqueeze(0)


def load_np(p: Path) -> np.ndarray:
    return load_t(p)[0].numpy().astype(np.float64)


def psnr(a, b) -> float:
    mse = float(((a - b) ** 2).mean())
    return 10 * math.log10(1 / mse)


def gauss_hp(x: np.ndarray, s: float = HP_SIGMA) -> np.ndarray:
    h, w = x.shape[1:]
    f = np.fft.fft2(x, axes=(1, 2))
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    lp = np.exp(-2 * (np.pi ** 2) * (s ** 2) * (fy ** 2 + fx ** 2))[None]
    return x - np.real(np.fft.ifft2(f * lp, axes=(1, 2)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1234,2345,3456")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 张（0=全部）")
    ap.add_argument("--level", type=int, default=25, help="高斯噪声强度 σ")
    ap.add_argument("--out", default=str(PAPER / "reports" / "_consensus_full"))
    ap.add_argument("--data", default=str(PAPER / "datasets" / "kodak24"),
                    help="数据集目录（需含 *.png），默认 kodak24")
    ap.add_argument("--reuse", action="store_true", help="复用已完成的 run")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]

    cfg0 = json.loads((SRC / "config.json").read_text(encoding="utf-8"))
    data_dir = Path(args.data).resolve()
    names = sorted(p.name for p in data_dir.iterdir() if p.suffix.lower() == ".png")
    if args.limit:
        names = names[: args.limit]
    print(f"[full] {len(names)} 张图，数据目录 {data_dir}", flush=True)

    # ---- 预生成/加载固定噪声实例 ----
    cache = out / "noise_cache"
    cache.mkdir(exist_ok=True)
    clean_t, noises = [], []
    for idx, name in enumerate(names):
        clean = load_t(data_dir / name)
        cf = cache / f"{Path(name).stem}.pt"
        if cf.exists():
            noise = torch.load(cf, weights_only=False)
        else:
            # 与 engine._run_image 完全同序：先 seed，再在 GPU 上加噪（噪声流来自 cuda RNG）
            dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            with torch.random.fork_rng(devices=[dev.index or 0] if dev.type == "cuda" else []):
                torch.manual_seed(int(1234) * 1000 + idx)
                if dev.type == "cuda":
                    torch.cuda.manual_seed_all(int(1234) * 1000 + idx)
                noise = up_utils.add_noise(clean.to(dev), "gaussian", args.level).cpu()
            torch.save(noise, cf)
        clean_t.append(clean)
        noises.append(noise)
    print(f"[full] 固定噪声实例就绪（{len(noises)} 张，缓存 {cache}）", flush=True)

    orig = up_utils.add_noise
    # 噪声实例按「图片名」绑定，而不是按调用顺序。
    # 原因：resume 时引擎会跳过已完成图片、不调用 add_noise，若用递增计数器就会整体错位
    # （曾导致 kodim09 拿到 kodim01 的 noisy 图，PSNR 从 29.8 掉到 17.2）。
    cur = {"queue": [], "pos": 0}

    def fixed(img, t, lv):  # noqa: ANN001
        if cur["pos"] >= len(cur["queue"]):
            raise RuntimeError(
                f"add_noise 调用次数超出预期队列（{cur['pos']}/{len(cur['queue'])}）")
        k = cur["queue"][cur["pos"]]
        cur["pos"] += 1
        return noises[k].to(img.device, img.dtype)

    up_utils.add_noise = fixed
    runs: list[Path] = []
    try:
        for seed in seeds:
            cfg = deepcopy(cfg0)
            cfg["experiment"]["seed"] = seed
            cfg["experiment"]["name"] = f"consensus-{data_dir.name}-r{seed}"
            cfg["experiment"]["purpose"] = "创新点 X：Kodak24 全量共识验证"
            cfg["dataset"]["path"] = str(data_dir)
            cfg["dataset"]["images"] = names
            cfg["dataset"]["crop"] = 256
            cfg["noise"]["type"] = "gaussian"
            cfg["noise"]["level"] = args.level
            cfg["checkpoint"]["interval"] = 1500
            cfg["checkpoint"]["keep_last"] = 1
            cfg["training"]["probe_psnr_interval"] = 0
            cfg["caes"]["enabled"] = False
            cfg["sdgs"]["enabled"] = False
            cfg["innovation"]["early_stop"] = False
            cfg["arch"]["variant"] = "baseline"

            exp = out / f"r{seed}"
            st = exp / "state.json"
            done = (args.reuse and st.exists()
                    and json.loads(st.read_text(encoding="utf-8")).get("status") == "completed"
                    and len(list((exp / "outputs" / "denoised").glob("*.png"))) == len(names))
            if done:
                print(f"[full] 复用 run seed={seed}", flush=True)
                runs.append(exp)
                continue
            # 队列 = 本次实际会训练到的图片对应的噪声索引（跳过已完成的，保持一一对应）
            already = set()
            if st.exists():
                already = set(
                    json.loads(st.read_text(encoding="utf-8")).get("completed_images") or [])
            cur["queue"] = [k for k, nm in enumerate(names) if nm not in already]
            cur["pos"] = 0
            print(f"\n[full] ===== run seed={seed} =====", flush=True)
            t0 = time.time()
            status = ExperimentRunner(cfg, exp, resume=False).run()
            print(f"[full] run seed={seed} 状态={status} 用时 {(time.time()-t0)/60:.1f} min", flush=True)
            if status != "completed":
                return 1
            runs.append(exp)
    finally:
        up_utils.add_noise = orig

    # ---- 评测 ----
    rows = []
    for name in names:
        gt = load_np(data_dir / name)
        outs = [load_np(r / "outputs" / "denoised" / name) for r in runs]
        single = [psnr(gt, o) for o in outs]
        cons = np.mean(outs, axis=0)
        pc = psnr(gt, cons)
        cg = np.clip(cons + (GAIN - 1) * gauss_hp(cons), 0, 1)
        pg = psnr(gt, cg)
        rows.append({"img": name, "single_mean": round(float(np.mean(single)), 4),
                     "consensus": round(pc, 4), "cons_gain": round(pg, 4),
                     "d_cons": round(pc - float(np.mean(single)), 4),
                     "d_cons_gain": round(pg - float(np.mean(single)), 4)})

    with open(out / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    b = float(np.mean([r["single_mean"] for r in rows]))
    m1 = float(np.mean([r["consensus"] for r in rows]))
    m2 = float(np.mean([r["cons_gain"] for r in rows]))
    pos1 = sum(1 for r in rows if r["d_cons"] > 0)
    pos2 = sum(1 for r in rows if r["d_cons_gain"] > 0)
    summary = {
        "images": len(rows), "noise_level": args.level, "seeds": seeds, "gain": GAIN,
        "baseline": round(b, 4), "consensus": round(m1, 4), "cons_gain": round(m2, 4),
        "d_cons": round(m1 - b, 4), "d_cons_gain": round(m2 - b, 4),
        "positive_cons": pos1, "positive_cons_gain": pos2,
        "worst_cons": min(r["d_cons"] for r in rows),
        "worst_cons_gain": min(r["d_cons_gain"] for r in rows),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n[full] ==== 全量结果 ====")
    print(f"  基线 {b:.4f} | 共识 {m1:.4f} ({m1-b:+.4f}, {pos1}/{len(rows)} 正) "
          f"| 共识+增益 {m2:.4f} ({m2-b:+.4f}, {pos2}/{len(rows)} 正)")
    print(f"  最差图: 共识 {min(r['d_cons'] for r in rows):+.4f} / 加增益 {min(r['d_cons_gain'] for r in rows):+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
