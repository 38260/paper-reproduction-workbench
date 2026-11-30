"""训练曲线与图表导出（PNG / SVG / PDF）。

只绘制 metrics.jsonl 里真实记录的采样点；曲线断点表示实验暂停或中断后恢复，
不做插值平滑来掩盖中断。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120

COLORS = {
    "blue": "#2f6fed",
    "teal": "#0f9b8e",
    "orange": "#e8833a",
    "red": "#c0392b",
    "gray": "#7a869a",
    "purple": "#7a5af8",
}


def _finite(xs, ys):
    px, py = [], []
    for x, y in zip(xs, ys):
        if y is None:
            continue
        try:
            if y != y or y in (float("inf"), float("-inf")):
                continue
        except TypeError:
            continue
        px.append(x)
        py.append(y)
    return px, py


def _style(ax, title: str, xlabel: str, ylabel: str):
    ax.set_title(title, fontsize=11, loc="left", color="#1f2329")
    ax.set_xlabel(xlabel, fontsize=9, color="#5a6472")
    ax.set_ylabel(ylabel, fontsize=9, color="#5a6472")
    ax.grid(True, linestyle=":", linewidth=0.8, color="#dfe3e8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9cfd6")


def plot_metrics(metrics: list[dict], out: Path, fmt: str = "png") -> Path:
    if not metrics:
        raise ValueError("没有可绘制的指标")
    steps = [m["step"] for m in metrics]
    loss = [m.get("loss") for m in metrics]
    zs = [m.get("loss_zs") for m in metrics]
    up = [m.get("loss_up") for m in metrics]
    mem = [m.get("gpu_mem_alloc_mb") or m.get("gpu_mem_reserved_mb") for m in metrics]
    iter_ms = [m.get("iter_ms") for m in metrics]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)

    ax = axes[0][0]
    for ys, label, color in ((loss, "total loss", COLORS["blue"]), (zs, "cross loss", COLORS["teal"]), (up, "up loss", COLORS["orange"])):
        px, py = _finite(steps, ys)
        if px:
            ax.plot(px, py, linewidth=1.1, label=label, color=color)
    _style(ax, "损失曲线", "iteration", "loss")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[0][1]
    px, py = _finite(steps, iter_ms)
    if px:
        ax.plot(px, py, linewidth=1.0, color=COLORS["purple"])
    _style(ax, "单步训练耗时", "iteration", "ms / iter")

    ax = axes[1][0]
    px, py = _finite(steps, mem)
    if px:
        ax.plot(px, py, linewidth=1.0, color=COLORS["teal"])
    _style(ax, "显存占用（torch 已分配）", "iteration", "MB")

    ax = axes[1][1]
    fig2 = ax
    _lows = [m.get("l_low") for m in metrics]
    _highs = [m.get("l_high") for m in metrics]
    for ys, label, color in ((_lows, "LF loss", COLORS["blue"]), (_highs, "HF loss", COLORS["red"])):
        px, py = _finite(steps, ys)
        if px and any(v for v in py):
            ax.plot(px, py, linewidth=1.0, label=label, color=color)
    _style(ax, "频谱分量损失（LF / HF）", "iteration", "loss")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8, frameon=False)

    path = Path(out).with_suffix(f".{fmt}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format=fmt, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_per_image(rows: list[dict], out: Path, fmt: str = "png") -> Path:
    names = [r["name"] for r in rows]
    noisy = [r["psnr_noisy"] for r in rows]
    final = [r["psnr_final"] for r in rows]
    fig, axes = plt.subplots(2, 1, figsize=(max(8, len(names) * 0.42), 6.4), constrained_layout=True, sharex=True)
    axes[0].bar(names, final, color=COLORS["blue"], width=0.62)
    axes[0].plot(names, noisy, "o", markersize=3, color=COLORS["orange"], label="noisy PSNR")
    axes[0].legend(fontsize=8, frameon=False)
    _style(axes[0], "每张图片去噪后的 PSNR", "", "dB")
    axes[1].bar(names, [r["time_s"] for r in rows], color=COLORS["teal"], width=0.62)
    _style(axes[1], "每张图片训练耗时", "image", "s")
    axes[1].tick_params(axis="x", labelrotation=90, labelsize=7)
    path = Path(out).with_suffix(f".{fmt}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format=fmt, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_resources(samples: list[dict], out: Path, fmt: str = "png") -> Path:
    if not samples:
        raise ValueError("没有资源采样数据")
    t0 = samples[0]["ts"]
    xs = [s["ts"] - t0 for s in samples]
    util = [(s.get("gpu") or {}).get("util_percent") for s in samples]
    mem = [(s.get("gpu") or {}).get("mem_used_mb") for s in samples]
    cpu = [s.get("cpu_percent") for s in samples]
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.2), sharex=True, constrained_layout=True)
    for ax, ys, title, ylabel, color in (
        (axes[0], util, "GPU 利用率（nvidia-smi/nvml）", "%", COLORS["teal"]),
        (axes[1], mem, "GPU 显存占用（整卡）", "MB", COLORS["blue"]),
        (axes[2], cpu, "CPU 占用", "%", COLORS["orange"]),
    ):
        px, py = _finite(xs, ys)
        if px:
            ax.plot(px, py, linewidth=0.9, color=color)
        _style(ax, title, "elapsed (s)" if ax is axes[2] else "", ylabel)
    path = Path(out).with_suffix(f".{fmt}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format=fmt, bbox_inches="tight")
    plt.close(fig)
    return path


def _mean_curve(metrics: list[dict], key: str) -> list[tuple]:
    """按 step 聚合各图片的均值；None / NaN 直接跳过，不做插值。"""
    buckets: dict[int, list[float]] = {}
    for m in metrics:
        v = m.get(key)
        step = m.get("step")
        if v is None or step is None:
            continue
        try:
            f = float(v)
            if f != f:
                continue
        except (TypeError, ValueError):
            continue
        buckets.setdefault(int(step), []).append(f)
    return sorted((s, sum(vs) / len(vs)) for s, vs in buckets.items())


def plot_caes(metrics: list[dict], images: list[dict], out: Path, fmt: str = "png", thresholds: dict | None = None) -> Path:
    """CAES 单实验图：R_L / R_X 自监督变化率 + 逐图停止步数。

    阈值来自实验配置里的 [caes]；缺失时不画阈值线，不臆造数值。
    """
    if not metrics and not images:
        raise ValueError("没有可绘制的 CAES 数据")
    th = thresholds or {}
    delta_l = th.get("delta_loss")
    delta_x = th.get("delta_image")
    rl = _mean_curve(metrics, "caes_r_loss")
    rx = _mean_curve(metrics, "caes_r_image")

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), constrained_layout=True)
    for ax, curve, delta, title, ylabel, color in (
        (axes[0], rl, delta_l, "验证 loss 变化率 R_L（各图按 step 均值）", "R_L", COLORS["blue"]),
        (axes[1], rx, delta_x, "去噪输出变化率 R_X（各图按 step 均值）", "R_X", COLORS["teal"]),
    ):
        if curve:
            ax.plot([p[0] for p in curve], [p[1] for p in curve], linewidth=1.2, color=color)
        else:
            ax.text(0.5, 0.5, "该实验未记录变化率（caes 未启用）", ha="center", va="center",
                    transform=ax.transAxes, fontsize=10, color=COLORS["gray"])
        if delta is not None:
            try:
                ax.axhline(float(delta), linestyle="--", linewidth=1.0, color=COLORS["red"],
                           label=f"阈值 δ={delta}")
                ax.legend(fontsize=8, frameon=False)
            except (TypeError, ValueError):
                pass
        _style(ax, title, "iteration", ylabel)

    ax = axes[2]
    if images:
        names = [str(r.get("name", "")).replace(".png", "") for r in images]
        steps = [float(r.get("steps") or 0) for r in images]
        colors = [COLORS["blue"] if r.get("early_stopped") else COLORS["gray"] for r in images]
        ax.bar(names, steps, color=colors, width=0.62)
        ax.tick_params(axis="x", labelrotation=45, labelsize=8)
    else:
        ax.text(0.5, 0.5, "尚无完成的图片记录", ha="center", va="center",
                transform=ax.transAxes, fontsize=10, color=COLORS["gray"])
    _style(axes[2], "逐图训练步数（蓝 = CAES 提前停止，灰 = 跑满上限）", "image", "steps")

    path = Path(out).with_suffix(f".{fmt}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format=fmt, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_loss_sensitivity(analysis: dict, out: Path, fmt: str = "png") -> Path:
    """第三轮损失敏感性总览图（4 个子图）。

    数据全部来自 reports/loss_sensitivity_analysis.json，即真实实验汇总；
    缺失的档位不画点、不插值、不补模拟值。
    """
    dirs = analysis.get("directions") or {}
    levels = [str(x) for x in (analysis.get("levels_present") or [])]
    if not dirs or not levels:
        raise ValueError("没有可绘制的损失敏感性数据")

    level_colors = {"10": COLORS["blue"], "25": COLORS["teal"], "50": COLORS["orange"]}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)

    # (0,0) / (0,1)：两个方向的 PSNR vs 权重配置，每个噪声档一条线
    for ax, key, title in (
        (axes[0, 0], "spectral", "实验 A：频谱低/高频权重 → 平均 PSNR"),
        (axes[0, 1], "fusion", "实验 B：局部/全局融合权重 → 平均 PSNR"),
    ):
        d = dirs.get(key) or {}
        tag_order = d.get("tag_order") or []
        pos = {t: i for i, t in enumerate(tag_order)}
        any_line = False
        for lv in levels:
            rows = (d.get("by_level") or {}).get(lv, {}).get("rows") or []
            px = [pos[r["tag"]] for r in rows if r.get("tag") in pos and r.get("avg_psnr") is not None]
            py = [float(r["avg_psnr"]) for r in rows if r.get("tag") in pos and r.get("avg_psnr") is not None]
            if px:
                ax.plot(px, py, marker="o", markersize=3.5, linewidth=1.4,
                        color=level_colors.get(lv, COLORS["gray"]), label=f"σ={lv}")
                any_line = True
        if not any_line:
            ax.text(0.5, 0.5, "该方向暂无完成的真实实验", ha="center", va="center",
                    transform=ax.transAxes, fontsize=10, color=COLORS["gray"])
        else:
            ax.legend(fontsize=8, frameon=False)
        ax.set_xticks(range(len(tag_order)))
        ax.set_xticklabels(tag_order, fontsize=8)
        _style(ax, title, "权重配置", "平均 PSNR (dB)")

    # (1,0)：Oracle 自适应潜力，按噪声档与方向分组柱状 + 0.1 dB 门槛线
    ax = axes[1, 0]
    keys = [k for k in ("spectral", "fusion") if k in dirs]
    width = 0.34 if len(keys) > 1 else 0.5
    for j, k in enumerate(keys):
        xs, ys = [], []
        for i, lv in enumerate(levels):
            o = ((dirs[k].get("by_level") or {}).get(lv, {}).get("oracle") or {})
            v = o.get("potential_db")
            if isinstance(v, (int, float)):
                xs.append(i + (j - (len(keys) - 1) / 2) * width)
                ys.append(float(v))
        ax.bar(xs, ys, width=width * 0.9,
               color=COLORS["purple"] if k == "spectral" else COLORS["teal"],
               label=("实验 A · 频谱" if k == "spectral" else "实验 B · 融合"))
    ax.axhline(0.1, linestyle="--", linewidth=1.0, color=COLORS["red"], label="情形 C 门槛 +0.1 dB")
    ax.axhline(0, linewidth=0.8, color=COLORS["gray"])
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels([f"σ={lv}" for lv in levels], fontsize=8)
    ax.legend(fontsize=8, frameon=False)
    _style(ax, "Oracle 自适应潜力（逐图最优 − 全局最佳固定）", "噪声档", "ΔPSNR (dB)")

    # (1,1)：默认配置的局部 / 全局损失曲线（真实 metrics 跨图平均）
    ax = axes[1, 1]
    lv = "25" if "25" in levels else levels[0]
    d = dirs.get("spectral") or dirs.get("fusion") or {}
    lv_data = (d.get("by_level") or {}).get(lv) or {}
    rows = lv_data.get("rows") or []
    default_tag = d.get("default_tag")
    defrow = next((r for r in rows if r.get("tag") == default_tag), rows[0] if rows else {})
    curve = defrow.get("curve") or []
    steps = [p.get("step") for p in curve if p.get("step") is not None]
    if curve:
        ax.plot(steps, [p.get("loss_zs") for p in curve], linewidth=1.3,
                color=COLORS["blue"], label="局部 loss_zs")
        ax.plot(steps, [p.get("loss_up") for p in curve], linewidth=1.3,
                color=COLORS["orange"], label="全局 loss_up")
        ax.legend(fontsize=8, frameon=False)
    else:
        ax.text(0.5, 0.5, "默认配置暂无损失曲线", ha="center", va="center",
                transform=ax.transAxes, fontsize=10, color=COLORS["gray"])
    _style(ax, f"默认 {default_tag or '—'} 的局部 / 全局损失（σ={lv}）", "iteration", "loss")

    fig.suptitle("第三轮 · 损失函数敏感性分析（真实实验，无模拟数据）", fontsize=13,
                 color="#1f2329", fontweight="bold")
    path = Path(out).with_suffix(f".{fmt}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format=fmt, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_arch_screening(payload: dict, out: Path, fmt: str = "png") -> Path:
    """第四轮 CNN 架构探路总览（2 个子图）。

    左：逐图 ΔPSNR（相对 baseline A），看增益是否只来自个别图片；
    右：平均 PSNR + 参数量/耗时代价，避免只看分数不看成本。
    数据全部来自 reports/arch_comparison.json（真实实验汇总）。
    """
    rows = [r for r in (payload.get("results") or []) if r.get("avg_psnr") is not None]
    if not rows:
        raise ValueError("没有可绘制的架构对照数据")
    base = next((r for r in rows if r["tag"] == payload.get("baseline_tag")), None)
    cand = [r for r in rows if r is not base]
    if base is None or not cand:
        raise ValueError("缺少 baseline 或对照组")

    palette = {
        "B": COLORS["orange"], "B2": "#f0b27a",
        "C": COLORS["teal"], "C2": "#7fd1c8",
        "D": COLORS["red"],
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.45, 1]})

    # 左：逐图 ΔPSNR 分组柱状
    ax = axes[0]
    names = [Path(i["name"]).stem for i in base["per_image"]]
    n = len(cand)
    width = 0.8 / max(n, 1)
    for j, r in enumerate(cand):
        xs = [i + (j - (n - 1) / 2) * width for i in range(len(names))]
        ys = [i.get("d_psnr") or 0.0 for i in r["per_image"]]
        ax.bar(xs, ys, width=width * 0.92, color=palette.get(r["tag"], COLORS["gray"]),
               label=f"{r['tag']} · {r['variant']}")
    ax.axhline(0, linewidth=0.9, color="#5a6472")
    ax.axhline(0.1, linestyle="--", linewidth=1.0, color=COLORS["red"])
    ax.text(0.012, 0.105, "+0.1 dB 门槛", fontsize=7.5, color=COLORS["red"],
            transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.2})
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=8)
    ax.legend(fontsize=8, frameon=False, ncol=3)
    _style(ax, "逐图 ΔPSNR（相对 A，σ=25）", "Kodak24 前 6 张", "ΔPSNR (dB)")

    # 右：平均 PSNR 横向条形 + 代价注释
    ax = axes[1]
    order = [base] + sorted(cand, key=lambda r: r["avg_psnr"] or 0)
    labels, vals, colors = [], [], []
    for r in order:
        labels.append(f"{r['tag']} · {r['variant']}")
        vals.append(r["avg_psnr"])
        colors.append(COLORS["blue"] if r is base else palette.get(r["tag"], COLORS["gray"]))
    ypos = list(range(len(order)))
    ax.barh(ypos, vals, color=colors, height=0.62)
    lo = min(vals) - 0.25
    ax.set_xlim(lo, max(vals) + 0.35)
    for y, r, v in zip(ypos, order, vals):
        d = "基线" if r is base else f"Δ{r.get('d_psnr', 0):+.3f}"
        ax.text(v + 0.03, y, f"{v:.3f}  {d}", va="center", fontsize=8, color="#1f2329")
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    _style(ax, "平均 PSNR 与代价（6 图均值）", "PSNR (dB)", "")

    fig.suptitle("第四轮 · CNN 网络结构探路（真实实验，单 seed / 6 图 / σ=25，属探路非裁定）",
                 fontsize=12.5, color="#1f2329", fontweight="bold")
    path = Path(out).with_suffix(f".{fmt}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format=fmt, bbox_inches="tight")
    plt.close(fig)
    return path
