"""诊断 C / C2 的 SE 门控到底在做什么（用已训练 checkpoint 实测，不做任何训练）。

问题：C（SE@7）比 baseline 高 +0.0798 dB，是「注意力真的按图像内容重标定通道」，
还是只是学了一组固定通道增益？

方法：对 arch-C / arch-C2 的最终 checkpoint，把 6 张测试图的 noisy 输入前向到 SE 层，
直接取门控向量 s（48 维），比较两种离散度：

  * 跨图 std：同一通道在 6 张图上的标准差 → 衡量「是否随图像内容变化」；
  * 跨通道 std：6 张图平均后，48 个通道之间的标准差 → 衡量「是否在挑通道」。

若 跨图 std ≪ 跨通道 std，且跨图 cos 相似度 ≈ 1，则门控≈常量，
SE 实际等价于「输出头前的静态逐通道缩放」，不是内容自适应的注意力。

用法：
  .venv-zshpd/Scripts/python.exe tools/diagnose_arch_attention.py
  .venv-zshpd/Scripts/python.exe tools/diagnose_arch_attention.py --experiment zs-hpd-20261130-162414-7f51
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "papers" / "ZS-HPD"
sys.path[:0] = [str(PAPER / "reproduction"), str(PAPER / "upstream")]

from arch import build_network  # noqa: E402

OUT = PAPER / "reports" / "arch_attention_gates.json"


def _gates(net, x) -> dict[int, torch.Tensor]:
    """按 AttentionCNN 的 forward 复现，返回每个插入位置上 SE 的门控向量。"""
    h, out = x, {}
    for layer, conv in enumerate(net.convs, start=1):
        h = net.act(conv(h))
        key = str(layer)
        if key in net.se:
            blk = net.se[key]
            s = torch.sigmoid(blk.fc2(blk.act(blk.fc1(F.adaptive_avg_pool2d(h, 1))))).flatten()
            out[layer] = s
            h = h * s.view(1, -1, 1, 1)
    return out


def diagnose(exp_dir: Path) -> dict | None:
    cfg = json.loads((exp_dir / "config.json").read_text(encoding="utf-8"))
    if (cfg.get("arch") or {}).get("variant") != "attention":
        return None
    cks = sorted((exp_dir / "checkpoints").glob("ckpt_img*_step*.pt"))
    if not cks:
        print(f"[gates] {exp_dir.name}: 没有 checkpoint（已被 gitignore 清理？），跳过")
        return None
    ck_path = cks[-1]
    payload = torch.load(ck_path, map_location="cpu", weights_only=False)
    net = build_network(cfg, 3)
    net.load_state_dict(payload["model"])
    net.eval()

    noisy_dir = exp_dir / "outputs" / "noisy"
    files = sorted(glob.glob(str(noisy_dir / "*.png")))
    if not files:
        print(f"[gates] {exp_dir.name}: 没有 outputs/noisy，跳过")
        return None

    tf = T.ToTensor()
    per_layer: dict[int, list[torch.Tensor]] = {}
    with torch.no_grad():
        for p in files:
            x = tf(Image.open(p).convert("RGB")).unsqueeze(0)
            for layer, g in _gates(net, x).items():
                per_layer.setdefault(layer, []).append(g)

    layers = {}
    for layer, gs in per_layer.items():
        G = torch.stack(gs)  # (imgs, ch)
        cos = F.cosine_similarity(G[:-1], G[1:]).mean().item()
        layers[str(layer)] = {
            "gate_mean": round(float(G.mean()), 4),
            "gate_min": round(float(G.min()), 4),
            "gate_max": round(float(G.max()), 4),
            "channel_mean_abs_dev_from_half": round(float((G - 0.5).abs().mean()), 4),
            "across_image_std": round(float(G.std(dim=0).mean()), 4),
            "across_channel_std": round(float(G.mean(dim=0).std()), 4),
            "mean_pairwise_cosine": round(float(cos), 6),
            "top_channels": [
                [int(i), round(float(v), 3)]
                for v, i in zip(*torch.topk(G.mean(0), 3))
            ],
            "bottom_channels": [
                [int(i), round(float(v), 3)]
                for v, i in zip(*torch.topk(-G.mean(0), 3))
            ],
        }

    # 第二组证据：每张图都是**独立训练**的模型。用各自的最终 checkpoint 各看自己的图，
    # 门控若随「训练图」大幅变化，说明它学到的是每次训练的随机增益，而不是图像内容规律。
    per_ckpt: dict[int, list[torch.Tensor]] = {}
    used = []
    for idx, p in enumerate(files):
        cand = sorted((exp_dir / "checkpoints").glob(f"ckpt_img{idx:03d}_step*.pt"))
        if not cand:
            continue
        pl = torch.load(cand[-1], map_location="cpu", weights_only=False)
        m = build_network(cfg, 3)
        m.load_state_dict(pl["model"])
        m.eval()
        with torch.no_grad():
            x = tf(Image.open(p).convert("RGB")).unsqueeze(0)
            for layer, g in _gates(m, x).items():
                per_ckpt.setdefault(layer, []).append(g)
        used.append(f"{cand[-1].name}→{Path(p).stem}")

    across_models = {}
    for layer, gs in per_ckpt.items():
        G = torch.stack(gs)
        across_models[str(layer)] = {
            "n_models": len(gs),
            "gate_mean": round(float(G.mean()), 4),
            "gate_min": round(float(G.min()), 4),
            "gate_max": round(float(G.max()), 4),
            "across_model_std": round(float(G.std(dim=0).mean()), 4),
            "across_channel_std": round(float(G.mean(dim=0).std()), 4),
            "mean_pairwise_cosine": round(float(F.cosine_similarity(G[:-1], G[1:]).mean()), 6),
        }

    return {
        "experiment": exp_dir.name,
        "checkpoint": ck_path.name,
        "images": [Path(p).stem for p in files],
        "positions": (cfg.get("arch") or {}).get("attention_positions"),
        "layers": layers,
        "across_models": across_models,
        "across_models_pairs": used,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", action="append", default=None, help="实验 id，可重复；默认自动找 arch-C/C2")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    if args.experiment:
        dirs = [PAPER / "experiments" / x for x in args.experiment]
    else:
        dirs = sorted(p for p in (PAPER / "experiments").iterdir() if p.is_dir())

    results, skipped = [], 0
    for d in dirs:
        try:
            r = diagnose(d)
        except Exception as exc:  # noqa: BLE001
            print(f"[gates] {d.name}: 诊断失败 {exc}")
            continue
        if r is None:
            skipped += 1
            continue
        results.append(r)
        for layer, s in r["layers"].items():
            am = r["across_models"].get(layer) or {}
            print(
                f"[gates] {r['experiment']} layer{layer}: 门控 {s['gate_min']:.3f}~{s['gate_max']:.3f}，"
                f"同一模型跨图 std {s['across_image_std']:.4f} / 跨通道 std {s['across_channel_std']:.4f}"
                + (
                    f"；6 个独立模型间 std {am['across_model_std']:.4f}"
                    f"（{am['gate_min']:.3f}~{am['gate_max']:.3f}）"
                    if am else ""
                )
            )

    if not results:
        print(f"[gates] 没有可诊断的 attention 实验（跳过 {skipped} 个）")
        return 1

    payload = {
        "generated_at": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
        "note": "门控由已训练 checkpoint 在 outputs/noisy 上前向实测；不重训、不改模型。",
        "experiments": results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[gates] 已写入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
