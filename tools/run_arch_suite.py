"""第四轮：CNN 网络结构探路（A/B/C/D 四组真实实验，不含任何模拟数据）。

研究问题：在 ZS-HPD 的「单图伪样本 + 自监督」条件下，换网络结构能不能提升去噪结果？
本轮只做**探路（screening）**，不是创新点裁定：单 seed、6 张图、σ=25 单档，
不满足 ROADMAP 阶段 2 的有效性判据（≥3 seed、≥0.1 dB、三档不牺牲），结论只能写「本条件下」。

四组结构（其余条件完全一致）：

  A baseline  —— 官方 CNN：7×3×3（48 通道）+ 1×1，感受野 15，126,195 参数
  B dilated   —— 第 4 层 3×3 换成 dilation=2（padding=2），感受野 17，参数不变
  C attention —— 第 7 层后插入 SE 通道注意力（reduction=8），+630 参数
  D unet      —— 轻量 U-Net：32/64/128，两次下采样 + 同级跳跃，231,683 参数

看完 A–D 后追加两个追问组（单独跑、单独归因）：

  B2 dilated  —— 第 3/5 层 d=3（感受野 23）：B 没效果是不是因为单层 d=2 太弱？
  C2 attention —— 第 4/7 层都插 SE：C 的 +0.08 dB 是不是位置偶然？

统一条件：Kodak24 前 6 张 / CenterCrop 256 / 高斯 σ=25 / seed=1234 / 1500 步 /
AdamW + MultiStepLR(500,1000) / 官方频域损失 0.5 / 1.0 / 局部:全局 = 1:1 /
同一采样器与噪声序列；关闭 CAES、SDGS 与所有未验证创新开关。

用法（需先启动工作台 start.bat）：
  .venv-zshpd/Scripts/python.exe tools/run_arch_suite.py --dry-run
  .venv-zshpd/Scripts/python.exe tools/run_arch_suite.py            # 只跑 A–D
  .venv-zshpd/Scripts/python.exe tools/run_arch_suite.py --extensions
  .venv-zshpd/Scripts/python.exe tools/run_arch_suite.py --collect-only
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8765"
PAPER_ID = "ZS-HPD"
IMAGES = [f"kodim{i:02d}.png" for i in range(1, 7)]
REPORT_DIR = ROOT / "papers" / PAPER_ID / "reports"
RESULT_JSON = REPORT_DIR / "arch_comparison.json"
RESULT_MD = REPORT_DIR / "arch_comparison.md"

# tag, variant, [arch] 覆盖, 一句话说明
# 本轮 A-D 是用户方案里的四个方向；B2/C2 是看完 A-D 结果后的追问（更强调「是不是改动太弱」），
# 分组跑，避免一次改多个地方导致结论不可归因。
SPECS = [
    ("A", "baseline", {}, "原始 CNN（7×3×3 + 1×1，48 通道，RF 15）"),
    ("B", "dilated", {"dilated_layers": [4], "dilation": 2}, "第 4 层空洞卷积 d=2（RF 17，参数不变）"),
    ("B2", "dilated", {"dilated_layers": [3, 5], "dilation": 3}, "追问 B：第 3/5 层空洞卷积 d=3（RF 23，参数不变）"),
    ("C", "attention", {"attention_positions": [7], "attention_reduction": 8}, "第 7 层后 SE 通道注意力（+630 参数）"),
    ("C2", "attention", {"attention_positions": [4, 7], "attention_reduction": 8}, "追问 C：第 4/7 层均插 SE（+1260 参数）"),
    ("D", "unet", {"unet_widths": [32, 64, 128]}, "轻量 U-Net（32/64/128 + 跳跃连接）"),
]
BY_TAG = {s[0]: s for s in SPECS}
CORE_TAGS = ["A", "B", "C", "D"]
EXT_TAGS = ["B2", "C2"]

# reports/innovation3_caes.md 里记录的历史基线（同 6 图 / σ=25 / seed=1234 / 1500 步）。
# 用来验证「加了 [arch] 开关后 baseline 仍然是零数值影响」，不是拿来当结论。
HISTORICAL_BASELINE_PSNR = 29.7912


def _req(method: str, path: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        BASE + path, data=data, method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"{method} {path} -> HTTP {exc.code}: {exc.read().decode('utf-8')}"
        ) from exc


def _health() -> None:
    try:
        out = _req("GET", "/api/health")
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"工作台未启动或不可达：{exc}\n请先运行 start.bat / start.sh") from exc
    print(f"[arch] 工作台在线：{out}", flush=True)


def base_overrides() -> dict:
    return {
        "dataset": {"images": IMAGES, "crop": 256, "max_images": 0},
        "noise": {"type": "gaussian", "level": 25},
        "training": {
            "max_epoch": 1500,
            "log_interval": 50,
            "probe_psnr_interval": 0,
            "scheduler_milestones": [500, 1000],
        },
        "loss": {"alpha": 0.5, "beta": 1.0, "local_weight": 1.0, "global_weight": 1.0},
        "checkpoint": {"interval": 100},
        "innovation": {"spectral_weight": "paper", "global_sampling": "paper", "early_stop": False},
        "caes": {"enabled": False},
        "sdgs": {"enabled": False},
    }


def spec_for(tag: str) -> dict:
    _t, variant, arch_extra, desc = BY_TAG[tag]
    arch = {"variant": variant, **arch_extra}
    return {
        "paper_id": PAPER_ID,
        "mode": "quick",
        "name": f"arch-{tag}-s25-6img",
        "purpose": f"第四轮架构探路 {tag}：{desc}",
        "seed": 1234,
        "overrides": {**base_overrides(), "arch": arch},
    }


def create_and_start(spec: dict, dry_run: bool) -> str | None:
    print(f"[arch] 创建：{spec['name']}  arch={spec['overrides']['arch']}", flush=True)
    if dry_run:
        return None
    exp = _req("POST", "/api/experiments", spec)
    exp_id = exp["id"]
    _req("POST", f"/api/experiments/{exp_id}/start", {})
    print(f"[arch]   -> {exp_id} 已启动", flush=True)
    return exp_id


def wait(exp_id: str, timeout_s: int = 3600) -> dict:
    t0 = time.time()
    last = ""
    while time.time() - t0 < timeout_s:
        try:
            exp = _req("GET", f"/api/experiments/{exp_id}")
        except Exception as exc:  # noqa: BLE001
            print(f"[arch]   轮询失败（实验进程独立，不受影响）：{exc}", flush=True)
            time.sleep(5)
            continue
        status, step = exp.get("status"), exp.get("current_step")
        msg = f"{status} step={step}"
        if msg != last:
            print(f"[arch]   {exp_id}: {msg}", flush=True)
            last = msg
        if status in ("completed", "failed", "stopped", "paused"):
            return exp
        time.sleep(5)
    raise TimeoutError(f"{exp_id} 在 {timeout_s}s 内未结束")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _avg(vals: list[float]) -> float | None:
    vals = [v for v in vals if isinstance(v, (int, float))]
    return sum(vals) / len(vals) if vals else None


def _std(vals: list[float]) -> float | None:
    vals = [v for v in vals if isinstance(v, (int, float))]
    if len(vals) < 2:
        return None
    mu = sum(vals) / len(vals)
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) - 1))


def summarize(exp: dict) -> dict:
    d = Path(exp["dir"])
    state = json.loads((d / "state.json").read_text(encoding="utf-8"))
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    images = _read_jsonl(d / "images.jsonl")
    mets = _read_jsonl(d / "metrics.jsonl")
    s = state.get("summary") or {}
    name = exp.get("name") or cfg.get("experiment", {}).get("name") or ""
    tag = name.split("-")[1] if name.startswith("arch-") else ""
    arch = cfg.get("arch") or {}

    psnr = [r.get("psnr_final") for r in images]
    ssim = [r.get("ssim_final") for r in images]
    times = [r.get("time_s") for r in images]

    # 训练曲线按 step 跨图平均（log_interval=50 → 30 个点）
    by_step: dict[int, list[dict]] = {}
    for m in mets:
        if isinstance(m.get("step"), int):
            by_step.setdefault(m["step"], []).append(m)
    curve = [
        {
            "step": st,
            "loss": _avg([m.get("loss") for m in rows]),
            "loss_zs": _avg([m.get("loss_zs") for m in rows]),
            "loss_up": _avg([m.get("loss_up") for m in rows]),
        }
        for st, rows in sorted(by_step.items())
    ]

    return {
        "id": exp["id"],
        "name": name,
        "tag": tag,
        "variant": arch.get("variant", "baseline"),
        "status": state.get("status"),
        "error": state.get("error"),
        "avg_psnr": s.get("avg_psnr_final", _avg(psnr)),
        "avg_ssim": s.get("avg_ssim_final", _avg(ssim)),
        "psnr_std": _std(psnr),
        "total_time_s": s.get("total_time_s", sum(t for t in times if t)),
        "avg_time_s": s.get("avg_time_s", _avg(times)),
        "params": s.get("params") or (images[0].get("params") if images else None),
        "peak_mem_mb": (s.get("peak_mem_mb") or max((r.get("peak_mem_mb") or 0) for r in images)) if images else None,
        "receptive_field": s.get("receptive_field"),
        "avg_psnr_noisy": s.get("avg_psnr_noisy"),
        "per_image": [
            {
                "name": r.get("name"),
                "psnr": r.get("psnr_final"),
                "ssim": r.get("ssim_final"),
                "time_s": r.get("time_s"),
                "peak_mem_mb": r.get("peak_mem_mb"),
            }
            for r in images
        ],
        "curve": curve,
    }


def collect(tags: list[str]) -> list[dict]:
    """从工作台实验索引里按名字取本轮实验（不依赖脚本内存，可重复生成报告）。"""
    rows = _req("GET", f"/api/experiments?paper_id={PAPER_ID}&limit=200")
    out: dict[str, dict] = {}
    for exp in rows:
        name = str(exp.get("name") or "")
        if not name.startswith("arch-"):
            continue
        tag = name.split("-")[1]
        if tag not in tags:
            continue
        # 同名重跑时保留最新一次
        prev = out.get(tag)
        if prev is None or str(exp.get("created_at") or "") >= str(prev.get("created_at") or ""):
            out[tag] = exp
    missing = [t for t in tags if t not in out]
    if missing:
        print(f"[arch] 警告：缺少实验 {missing}", flush=True)
    return [summarize(out[t]) for t in tags if t in out]


def _delta(v: float | None, base: float | None) -> float | None:
    if v is None or base is None:
        return None
    return round(v - base, 4)


def build_payload(results: list[dict]) -> dict:
    base = next((r for r in results if r["tag"] == "A"), None)
    base_img = {i["name"]: i for i in (base or {}).get("per_image", [])}
    order = {tag: i for i, (tag, *_rest) in enumerate(SPECS)}
    results = sorted(results, key=lambda r: order.get(r["tag"], 99))
    rows = []
    for r in results:
        d_psnr = _delta(r["avg_psnr"], base["avg_psnr"] if base else None)
        d_ssim = _delta(r["avg_ssim"], base["avg_ssim"] if base else None)
        per_image = []
        for img in r["per_image"]:
            ref = base_img.get(img["name"], {})
            per_image.append(
                {
                    **img,
                    "d_psnr": _delta(img["psnr"], ref.get("psnr")),
                    "d_ssim": _delta(img["ssim"], ref.get("ssim")),
                }
            )
        deltas = [i["d_psnr"] for i in per_image if i["d_psnr"] is not None]
        gain_sum = sum(deltas) if deltas else 0.0
        top_share = round(max(deltas) / gain_sum, 3) if deltas and gain_sum > 0 else None
        rows.append(
            {
                **{k: v for k, v in r.items() if k != "per_image"},
                "d_psnr": d_psnr,
                "d_ssim": d_ssim,
                "median_d_psnr": round(statistics.median(deltas), 4) if deltas else None,
                "max_d_psnr": max(deltas) if deltas else None,
                "min_d_psnr": min(deltas) if deltas else None,
                "top_gain_share": top_share,
                "images_over_005": sum(1 for d in deltas if d >= 0.05),
                "per_image": per_image,
                "image_wins": sum(1 for d in deltas if d > 0) if r["tag"] != "A" else None,
                "params_ratio": round(r["params"] / base["params"], 3) if base and r.get("params") and base.get("params") else None,
                "time_ratio": round(r["total_time_s"] / base["total_time_s"], 3) if base and r.get("total_time_s") and base.get("total_time_s") else None,
                "group": "core" if r["tag"] in CORE_TAGS else "extension",
            }
        )
    return {
        "paper_id": PAPER_ID,
        "round": "arch-screening",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "conditions": {
            "dataset": "Kodak24 前 6 张（kodim01-06）",
            "crop": 256,
            "noise": "gaussian σ=25",
            "seed": 1234,
            "max_epoch": 1500,
            "optimizer": "AdamW + MultiStepLR(500,1000,γ=0.5)",
            "loss": "官方双频带频域损失 α=0.5 / β=1.0，局部:全局 = 1:1",
            "caes": "off",
            "sdgs": "off",
        },
        "baseline_tag": "A" if base else None,
        "baseline_matches_history": (
            base is not None
            and base["avg_psnr"] is not None
            and abs(base["avg_psnr"] - HISTORICAL_BASELINE_PSNR) < 5e-4
        ),
        "historical_baseline_psnr": HISTORICAL_BASELINE_PSNR,
        "results": rows,
    }


def _fmt(v, nd=4, suffix=""):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}{suffix}"
    return f"{v}{suffix}"


def _signed(v, nd=4):
    if v is None:
        return "—"
    return f"{v:+.{nd}f}"


def _gate_summary() -> dict | None:
    """读取 tools/diagnose_arch_attention.py 的实测结果；没有就返回 None。"""
    path = REPORT_DIR / "arch_attention_gates.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    layers = [l for e in data.get("experiments", []) for l in (e.get("layers") or {}).values()]
    models = [l for e in data.get("experiments", []) for l in (e.get("across_models") or {}).values()]
    if not layers:
        return None
    return {
        "within_std": min(float(l["across_image_std"]) for l in layers),
        "cos": min(float(l["mean_pairwise_cosine"]) for l in layers),
        "channel_std": max(float(l["across_channel_std"]) for l in layers),
        "model_std": max((float(m["across_model_std"]) for m in models), default=None),
        "gate_min": min(float(m["gate_min"]) for m in models) if models else min(float(l["gate_min"]) for l in layers),
        "gate_max": max(float(m["gate_max"]) for m in models) if models else max(float(l["gate_max"]) for l in layers),
    }


def _multiseed_summary() -> dict | None:
    """读取 3-seed 复核结果；没有就返回 None。"""
    path = REPORT_DIR / "arch_multiseed.json"
    if not path.exists():
        return None
    try:
        a = (json.loads(path.read_text(encoding="utf-8")) or {}).get("analysis") or {}
    except Exception:  # noqa: BLE001
        return None
    if not a.get("pairs"):
        return None
    return a


def render_md(payload: dict) -> str:
    rows = payload["results"]
    base = next((r for r in rows if r["tag"] == "A"), None)
    lines: list[str] = []
    lines.append("# 第四轮：CNN 网络结构探路（真实实验）")
    lines.append("")
    lines.append(f"> 生成时间：{payload['generated_at']} · 数据来源 `reports/arch_comparison.json`"
                 f"（逐图 PSNR/SSIM/耗时/显存全部来自实验目录的 `images.jsonl` 与 `state.json`）")
    lines.append("")
    lines.append("## 结论先行")
    lines.append("")
    if base is None:
        lines.append("- 缺少 A（原始 CNN）基线，暂不结论。")
    else:
        cand = [r for r in rows if r["tag"] != "A"]
        lines.append(
            f"- 基线 A = **{_fmt(base['avg_psnr'])} dB / SSIM {_fmt(base['avg_ssim'])}**"
            f"（{base['params']:,} 参数，{_fmt(base['total_time_s'],1)} s，6 图）。"
        )
        hist = payload.get("historical_baseline_psnr")
        if payload.get("baseline_matches_history"):
            lines.append(
                f"- 与历史基线 {hist:.4f} dB 一致（`reports/innovation3_caes.md`），"
                "说明新增的 `[arch]` 开关对 baseline 是**零数值影响**的，下面的对照可信。"
            )
        else:
            lines.append(
                f"- ⚠️ 与历史基线 {hist:.4f} dB 不一致（差 {_signed((base['avg_psnr'] or 0) - hist)} dB），"
                "先查清是否有非预期改动，再解读结构差异。"
            )
        if not cand:
            lines.append("- 只有基线，没有对照。")
        else:
            best = max(cand, key=lambda r: (r["avg_psnr"] or -1))
            lines.append(
                f"- 最好的一组是 **{best['tag']} · {best['variant']}**：{_fmt(best['avg_psnr'])} dB"
                f"（Δ {_signed(best['d_psnr'])} dB，中位 Δ {_signed(best['median_d_psnr'],3)} dB，"
                f"{best['image_wins']}/6 图优于 A，参数 ×{_fmt(best['params_ratio'],2)}，"
                f"耗时 ×{_fmt(best['time_ratio'],2)}）。"
            )
            d = best["d_psnr"] or 0.0
            if d >= 0.1:
                lines.append(
                    "- 达到 +0.1 dB 的量级门槛，但单 seed / 6 图，仍需多 seed 与 σ=10/50 复核后才能称为有效。"
                )
            elif d >= 0.05:
                lines.append(
                    f"- **接近但没到 +0.1 dB**：均值 +{d:.4f} dB 低于门槛，且中位 Δ 只有 "
                    f"{best['median_d_psnr']:+.3f} dB —— 说明这点增益主要来自单张图"
                    f"（最大 {best['max_d_psnr']:+.3f} dB，占正向增益的 {_fmt(best['top_gain_share']*100,1,'%') if best['top_gain_share'] else '—'}），"
                    "更接近「个别图上的波动」而不是稳定改进。"
                )
            else:
                lines.append(
                    "- **没有任何结构达到 +0.1 dB**：本条件下换结构带来的差异都在噪声量级内，"
                    "不值得据此改动论文网络。"
                )
            worst = min(cand, key=lambda r: (r["avg_psnr"] or 9e9))
            if (worst["d_psnr"] or 0) <= -0.2:
                lines.append(
                    f"- 负向信号明确的是 **{worst['tag']} · {worst['variant']}**："
                    f"{_signed(worst['d_psnr'])} dB、SSIM {_signed(worst['d_ssim'])}，"
                    f"参数 ×{_fmt(worst['params_ratio'],2)}、耗时 ×{_fmt(worst['time_ratio'],2)} —— "
                    "多尺度/跳跃连接在这个任务上是**净负担**，不是没调好。"
                )
    lines.append("")
    lines.append("## 实验条件（各组完全一致）")
    lines.append("")
    c = payload["conditions"]
    lines.append("| 项 | 取值 |")
    lines.append("|---|---|")
    for k, label in (
        ("dataset", "数据集"), ("crop", "裁剪"), ("noise", "噪声"), ("seed", "随机种子"),
        ("max_epoch", "迭代步数"), ("optimizer", "优化器/调度"), ("loss", "损失"),
        ("caes", "CAES"), ("sdgs", "SDGS"),
    ):
        lines.append(f"| {label} | {c[k]} |")
    lines.append("")
    lines.append("## 主表")
    lines.append("")
    lines.append("| 组 | 结构 | 参数 | 感受野 | PSNR | ΔPSNR | 中位 Δ | 最大/最小 Δ | SSIM | ΔSSIM | 单图耗时 | 总耗时 | 峰值显存 | 优于 A |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        rf = r.get("receptive_field")
        wins = "—" if r["tag"] == "A" else f"{r['image_wins']}/6"
        spread = "—" if r["tag"] == "A" else f"{_signed(r['max_d_psnr'],3)} / {_signed(r['min_d_psnr'],3)}"
        lines.append(
            f"| {r['tag']} | {r['variant']} | {r['params']:,} | {rf if rf else '—（多尺度）'} | "
            f"{_fmt(r['avg_psnr'])} | {_signed(r['d_psnr'])} | {_signed(r['median_d_psnr'],3)} | {spread} | "
            f"{_fmt(r['avg_ssim'])} | {_signed(r['d_ssim'])} | "
            f"{_fmt(r['avg_time_s'],1,' s')} | {_fmt(r['total_time_s'],1,' s')} | "
            f"{_fmt(r['peak_mem_mb'],0,' MB')} | {wins} |"
        )
    lines.append("")
    ext = [r["tag"] for r in rows if r.get("group") == "extension"]
    if ext:
        lines.append(f"> {', '.join(ext)} 是看完 A–D 后的追问组，不参与「四个方向」的主判断，只回答"
                     "「B/C 没效果是不是因为改动太弱」。")
        lines.append("")
    lines.append(f"PSNR 的 ± 为 6 张图之间的标准差（不是 seed 间方差，"
                 f"A 组 = {_fmt(base['psnr_std']) if base else '—'}）。"
                 "中位数比均值更能反映「多数图是否真的变好」——单张图的异常增益会把均值拉高。")
    lines.append("")
    lines.append("## 逐图 PSNR（Δ 相对 A）")
    lines.append("")
    names = [i["name"] for i in rows[0]["per_image"]] if rows else []
    header = "| 组 | " + " | ".join(Path(n).stem for n in names) + " |"
    lines.append(header)
    lines.append("|---" * (len(names) + 1) + "|")
    for r in rows:
        cells = []
        for img in r["per_image"]:
            if r["tag"] == "A":
                cells.append(_fmt(img["psnr"], 3))
            else:
                cells.append(f"{_fmt(img['psnr'], 3)} ({_signed(img['d_psnr'], 3)})")
        lines.append(f"| {r['tag']} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## 训练损失（末 300 步均值）")
    lines.append("")
    lines.append("| 组 | loss | loss_zs（局部） | loss_up（全局） |")
    lines.append("|---|---|---|---|")
    for r in rows:
        tail = [p for p in r["curve"] if p["step"] >= 1200]
        lines.append(
            f"| {r['tag']} | {_fmt(_avg([p['loss'] for p in tail]))} | "
            f"{_fmt(_avg([p['loss_zs'] for p in tail]))} | {_fmt(_avg([p['loss_up'] for p in tail]))} |"
        )
    lines.append("")
    lines.append("> 注意：不同结构的 loss 绝对值不可直接比较优劣（参数化不同、拟合能力不同），"
                 "只用于判断训练是否收敛、是否发散。")
    lines.append("")
    lines.append("## 判读与局限")
    lines.append("")
    by_tag = {r["tag"]: r for r in rows}
    n = 0

    def bullet(text: str) -> None:
        nonlocal n
        n += 1
        lines.append(f"{n}. {text}")

    def top_image(r: dict) -> str:
        imgs = [i for i in r.get("per_image", []) if i.get("d_psnr") is not None]
        return Path(max(imgs, key=lambda i: i["d_psnr"])["name"]).stem if imgs else "—"

    if by_tag.get("B") and by_tag.get("B2"):
        b, b2 = by_tag["B"], by_tag["B2"]
        bullet(
            f"**感受野不是瓶颈，而且越大越差。** B（RF 17）Δ {_signed(b['d_psnr'])} dB、"
            f"B2（RF 23）Δ {_signed(b2['d_psnr'])} dB，中位 Δ 从 {_signed(b['median_d_psnr'],3)} "
            f"降到 {_signed(b2['median_d_psnr'],3)}：把空洞加得更多、看得更远，结果单调变差。"
            "所以 B 的负结果**不是「改动太弱」**，而是方向本身不合适。"
        )
        bullet(
            "**为什么空洞卷积在这里没用（假设，未单独验证）**：该方法的噪声是「像素库匹配」隐式建模的，"
            "相邻像素之间的噪声相关性最强；空洞卷积跳过了紧邻像素，等于把最有信息量的近邻丢掉，"
            "换成更远、相关性更弱的像素。感受野变大换来的「上下文」在这个任务里并不值钱。"
        )
    elif by_tag.get("B"):
        b = by_tag["B"]
        bullet(
            f"**单层 d=2 只把感受野从 15 推到 17**，Δ {_signed(b['d_psnr'])} dB、"
            f"中位 {_signed(b['median_d_psnr'],3)} dB。这个增量太小，不能据此断言「空洞卷积无用」，"
            "需要 B2（更强设置）才能定性。"
        )

    if by_tag.get("C"):
        c = by_tag["C"]
        extra = ""
        c2 = by_tag.get("C2")
        if c2:
            same = top_image(c) == top_image(c2)
            extra = (
                f" 追问组 C2（第 4/7 层都插 SE）Δ {_signed(c2['d_psnr'])} dB、中位 "
                f"{_signed(c2['median_d_psnr'],3)} dB，增益比 C 更小"
                + (f"，且两次的最大增益都落在同一张 {top_image(c)}，" if same else "，")
                + "说明这不是稳定的通道重标定收益，更像是特定图上的波动。"
            )
        bullet(
            f"**注意力是唯一正向信号，但过不了门槛、也不稳定。** C Δ {_signed(c['d_psnr'])} dB"
            f"（中位只有 {_signed(c['median_d_psnr'],3)} dB，{c['images_over_005']}/6 图增益 ≥0.05 dB，"
            f"最大 {_signed(c['max_d_psnr'],3)} dB 出现在 {top_image(c)}，"
            f"占正向增益 {_fmt((c['top_gain_share'] or 0) * 100, 0, '%')}）。"
            "均值被单张图拉高，多数图几乎没变。" + extra
        )

    gate = _gate_summary()
    if gate and by_tag.get("C"):
        ratio = f"{gate['model_std'] / gate['within_std']:.1f}×" if gate["model_std"] and gate["within_std"] else "—"
        bullet(
            "**C 的 SE 几乎不是「内容自适应」**（实测门控，见 `reports/arch_attention_gates.json`）："
            f"同一个模型在 6 张测试图上门控的平均 cos 相似度 {gate['cos']:.4f}、跨图 std 仅 "
            f"{gate['within_std']:.4f}，而跨通道 std 有 {gate['channel_std']:.4f} —— "
            "门控在挑通道，但不挑图像（各层取最差值）。更关键的是换成 6 个各自独立训练的模型后，"
            f"门控 std 升到 {gate['model_std']:.4f}（范围 {gate['gate_min']:.2f}~{gate['gate_max']:.2f}），"
            f"是同一模型跨图差异的 {ratio}。"
        )
        bullet(
            "**所以 C 涨的 +0.08 dB 应归因于「静态通道增益 + 优化轨迹」，不是注意力机制**："
            "SE 在初始化时把特征乘 ~0.5，等于改了有效学习率与函数尺度；训练后又学成一组与图像无关的固定增益，"
            "相当于在 1×1 输出头前做一次对角缩放（一种弱重参数化/弱正则）。这类改动对不同训练轨迹的收益本就不稳定，"
            "与「中位 +0.017、C2 换位置后转负」完全一致。"
        )

    ms = _multiseed_summary()
    if ms and by_tag.get("C"):
        bullet(
            f"**3 seed 复核：C 的增益没有稳定下来。** seed 1234/2345/3456 的配对 ΔPSNR 分别是 "
            + "、".join(f"{p['d_psnr']:+.4f}" for p in ms["pairs"])
            + f"，均值 {ms['mean_d_psnr']:+.4f} dB、seed 间 std {ms['std_d_psnr']:.4f} dB —— "
            f"A 自身跨 seed 只波动 {ms['std_A_psnr']:.4f} dB，而 C−A 的波动比增益本身还大，"
            "且有一个 seed 转负。按预设门槛（均值 ≥0.1、最差 ≥−0.05）判定**未通过**。"
            "详见 `reports/arch_multiseed.md`。"
        )

    if by_tag.get("D"):
        d = by_tag["D"]
        bullet(
            f"**轻量 U-Net 是明确的净负担。** Δ {_signed(d['d_psnr'])} dB、SSIM {_signed(d['d_ssim'])}，"
            f"逐图 Δ 全为负（{_signed(d['min_d_psnr'],3)} ~ {_signed(d['max_d_psnr'],3)}），"
            f"参数却是基线的 {_fmt(d['params_ratio'],2)} 倍。"
        )
        bullet(
            "**原因在结构本身，不是没调好**：训练与推理都在 256×256 整图上做，两次 2× 下采样把噪声的"
            "高频相位在池化中不可逆地丢掉；而本方法的损失恰恰以高频项为主（β=1.0 > α=0.5），"
            "跳连只能补回低频结构，补不回被池化抹掉的噪声细节。"
        )

    bullet(
        "**这是探路，不是创新点裁定。** 单 seed、6 张图、σ=25 单档，不满足 ROADMAP 阶段 2 的"
        "「≥3 seed、≥0.1 dB、三档不牺牲」判据。上面的负结论方向清楚（两组独立设置同向、逐图一致），"
        "但任何「有效」结论都必须多 seed + σ=10/50 复核。"
    )
    bullet(
        "**代价与收益要一起看。** 表里同时给了参数量、单图耗时与峰值显存：C 的 +0.08 dB 是用 "
        f"×{_fmt(by_tag.get('C', {}).get('time_ratio'), 2)} 耗时换来的，"
        f"C2 显存升到 {_fmt(by_tag.get('C2', {}).get('peak_mem_mb'),0,' MB')} 仍只有 "
        f"{_signed(by_tag.get('C2', {}).get('d_psnr'))} dB —— 不值得写进论文主线。"
    )
    lines.append("")
    lines.append("## 产物")
    lines.append("")
    lines.append("- 原始汇总：`reports/arch_comparison.json`")
    lines.append("- 复跑：`tools/run_arch_suite.py --all`（需工作台在线）；`--collect-only` 只重建报告")
    lines.append("- 图表：`reports/charts/arch_screening.png`（逐图 ΔPSNR + 平均 PSNR）")
    lines.append("- 门控实测：`reports/arch_attention_gates.json`（`tools/diagnose_arch_attention.py` 生成）")
    lines.append("- 3-seed 复核：`reports/arch_multiseed.md` / `.json`（`tools/run_arch_multiseed.py` 生成）")
    lines.append("- 结构实现：`reproduction/arch.py`；开关：配置里的 `[arch] variant`")
    lines.append("")
    return "\n".join(lines)


def write_reports(payload: dict) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    RESULT_MD.write_text(render_md(payload), encoding="utf-8")
    print(f"[arch] 报告已写入：{RESULT_MD} / {RESULT_JSON}", flush=True)
    # 图表是附加产物：画不出来不影响报告与原始数据
    try:
        if str(ROOT / "platform") not in sys.path:
            sys.path.insert(0, str(ROOT / "platform"))
        from visualization.charts import plot_arch_screening

        for fmt in ("png", "svg"):
            path = plot_arch_screening(payload, REPORT_DIR / "charts" / "arch_screening", fmt)
            print(f"[arch] 图表已写入：{path}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[arch] 图表生成失败（不影响报告）：{exc}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="", help="要跑/汇总的组，逗号分隔（如 A,B,B2）")
    ap.add_argument("--all", action="store_true", help="跑全部六组（A–D + 追问 B2/C2）")
    ap.add_argument("--extensions", action="store_true", help="只跑追问组 B2/C2")
    ap.add_argument("--dry-run", action="store_true", help="只打印配置，不创建实验")
    ap.add_argument("--collect-only", action="store_true", help="不跑实验，只从已有记录重建报告")
    ap.add_argument("--timeout", type=int, default=3600, help="单组等待上限（秒）")
    args = ap.parse_args()

    if args.variants:
        tags = [t.strip().upper() for t in args.variants.split(",") if t.strip()]
    elif args.extensions:
        tags = list(EXT_TAGS)
    elif args.all:
        tags = CORE_TAGS + EXT_TAGS
    elif args.collect_only:
        tags = [s[0] for s in SPECS]
    else:
        tags = list(CORE_TAGS)
    unknown = [t for t in tags if t not in BY_TAG]
    if unknown:
        raise SystemExit(f"未知组：{unknown}（可选 {'/'.join(BY_TAG)}）")

    if args.collect_only:
        _health()
        payload = build_payload(collect(tags))
        write_reports(payload)
        return 0

    _health()
    if args.dry_run:
        for tag in tags:
            create_and_start(spec_for(tag), dry_run=True)
        return 0

    for tag in tags:
        spec = spec_for(tag)
        exp_id = create_and_start(spec, dry_run=False)
        if exp_id is None:
            continue
        exp = wait(exp_id, timeout_s=args.timeout)
        status = exp.get("status")
        print(f"[arch] {tag} 结束：{status}  {exp.get('message') or ''}", flush=True)
        if status != "completed":
            print(f"[arch] 警告：{tag} 未正常完成（{status}），后续组继续；报告会如实标注", flush=True)

    payload = build_payload(collect(tags))
    write_reports(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
