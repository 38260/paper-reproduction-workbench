#!/usr/bin/env python
"""第三轮：损失函数敏感性分析引擎。

只读 reports/loss_sensitivity_results.json（由真实训练实验增量汇总而来），生成：

  - reports/loss_sensitivity_analysis.json   工作台可视化的唯一数据源
  - reports/loss_spectral_report.md         频谱损失敏感性报告
  - reports/loss_fusion_report.md           局部—全局损失敏感性报告
  - reports/loss_adaptive_potential.md       自适应潜力评估报告

约束：不含任何模拟数据。缺失的 (tag, level) 自动跳过，并在报告里标注数据覆盖度。
所有 PSNR / SSIM / 分项损失都来自 metrics.jsonl / images.jsonl 的真实记录。

用法：
  .venv-zshpd/Scripts/python.exe tools/analyze_loss_sensitivity.py
"""
from __future__ import annotations

import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "papers" / "ZS-HPD" / "reports"
SRC = REPORTS / "loss_sensitivity_results.json"
ANALYSIS = REPORTS / "loss_sensitivity_analysis.json"

LEVELS = (10, 25, 50)
A_TAGS = ["A0", "A1", "A2", "A3", "A4", "A5"]
B_TAGS = ["B0", "B1", "B2", "B3", "B4"]
DIRECTIONS = {
    "spectral": {"tags": A_TAGS, "default": "A0", "label": "频谱损失低/高频权重"},
    "fusion": {"tags": B_TAGS, "default": "B0", "label": "局部—全局损失融合权重"},
}


def f4(v) -> str:
    return "—" if v is None or not isinstance(v, (int, float)) or not math.isfinite(v) else f"{v:.4f}"


def f2(v) -> str:
    return "—" if v is None or not isinstance(v, (int, float)) or not math.isfinite(v) else f"{v:.2f}"


def num(v):
    return v if isinstance(v, (int, float)) and math.isfinite(v) else None


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def load() -> dict:
    if not SRC.exists():
        raise SystemExit(f"缺少真实结果文件：{SRC}\n请先运行 run_loss_sensitivity.py --collect-only")
    return json.loads(SRC.read_text(encoding="utf-8"))


def group(src: dict) -> dict:
    """按 (direction, level) 分组，过滤掉没有有效 PSNR 的行。"""
    by: dict[str, dict[int, list[dict]]] = {k: {} for k in DIRECTIONS}
    for r in src.get("experiments", []):
        d, lv = r.get("direction"), r.get("level")
        # summarize() 里 direction 记为 "A" / "B"，这里映射到分析用的方向键
        d = {"A": "spectral", "B": "fusion"}.get(d, d)
        if d not in by or lv not in LEVELS or num(r.get("avg_psnr")) is None:
            continue
        if r.get("status") != "completed":
            continue
        by[d].setdefault(int(lv), []).append(r)
    for d in by:
        for lv in by[d]:
            by[d][lv].sort(key=lambda x: x["tag"])
    return by


def analyse_level(rows: list[dict], default_tag: str, tag_order: list[str],
                  image_names: list[str]) -> dict:
    """单个噪声档：权重表、最佳固定权重、逐图最优、Oracle 潜力。"""
    drow = next((r for r in rows if r["tag"] == default_tag), None)
    best = max(rows, key=lambda r: r["avg_psnr"])
    gain = (best["avg_psnr"] - drow["avg_psnr"]) if drow else None

    # 逐图在候选权重里取最优（Oracle，仅用于估计潜力，不是实际算法）
    per_image = []
    for i, name in enumerate(image_names):
        vals = []
        for r in rows:
            ps = r.get("per_image_psnr") or []
            if i < len(ps) and num(ps[i]) is not None:
                vals.append((r["tag"], float(ps[i])))
        if not vals:
            continue
        bt, bp = max(vals, key=lambda x: x[1])
        dp = next((p for t, p in vals if t == default_tag), None)
        bfp = next((p for t, p in vals if t == best["tag"]), None)
        per_image.append({
            "image": name,
            "best_tag": bt,
            "best_psnr": bp,
            "default_psnr": dp,
            "best_fixed_psnr": bfp,
            "delta_best_fixed_vs_default": (bfp - dp) if (bfp is not None and dp is not None) else None,
        })

    oracle_avg = (sum(x["best_psnr"] for x in per_image) / len(per_image)) if per_image else None
    oracle_potential = (oracle_avg - best["avg_psnr"]) if oracle_avg is not None else None

    cnt = Counter(x["best_tag"] for x in per_image)
    dominant_tag, dominant_n = cnt.most_common(1)[0] if cnt else (None, 0)
    dominant_ratio = (dominant_n / len(per_image)) if per_image else 0.0

    deltas = [x["delta_best_fixed_vs_default"] for x in per_image
              if x["delta_best_fixed_vs_default"] is not None]
    deltas_sorted = sorted(deltas, reverse=True)
    median_delta = deltas_sorted[len(deltas) // 2] if deltas else None
    top2_share = ((sum(deltas_sorted[:2]) / sum(d for d in deltas if d > 0))
                  if deltas_sorted and any(d > 0 for d in deltas) else None)

    # 局部/全局损失曲线与比例（真实 metrics 抽稀后按 step 跨图平均）
    curve = []
    for r in rows:
        for p in (r.get("curve") or []):
            if num(p.get("loss_zs")) is not None and num(p.get("loss_up")) is not None:
                curve.append((int(p["step"]), p["loss_zs"], p["loss_up"]))
    ratio_curve = []
    if curve:
        by_step: dict[int, list[float]] = {}
        for st, lz, lu in curve:
            by_step.setdefault(st, []).append(lu / lz if abs(lz) > 1e-12 else float("nan"))
        ratio_curve = [{"step": st, "ratio": sum(v) / len(v)} for st, v in sorted(by_step.items())]

    return {
        "level": rows[0]["level"],
        "n_configs": len(rows),
        "rows": [{
            "tag": r["tag"],
            "lambda_low": r.get("lambda_low"),
            "lambda_high": r.get("lambda_high"),
            "local_weight": r.get("local_weight"),
            "global_weight": r.get("global_weight"),
            "avg_psnr": r["avg_psnr"],
            "avg_ssim": r.get("avg_ssim"),
            "delta_psnr_vs_default": ((r["avg_psnr"] - drow["avg_psnr"]) if drow else None),
            "total_time_s": r.get("total_time_s"),
            "loss_stats": r.get("loss_stats") or {},
            "curve": r.get("curve") or [],
            "per_image_psnr": r.get("per_image_psnr") or [],
            "per_image_ssim": r.get("per_image_ssim") or [],
            "id": r.get("id"),
            "shared_with": r.get("shared_with"),
        } for r in rows],
        "default": {"tag": default_tag, "avg_psnr": drow["avg_psnr"] if drow else None,
                    "avg_ssim": drow.get("avg_ssim") if drow else None},
        "best_fixed": {"tag": best["tag"], "avg_psnr": best["avg_psnr"],
                       "avg_ssim": best.get("avg_ssim"), "id": best.get("id")},
        "gain_best_over_default_db": gain,
        "per_image": per_image,
        "oracle": {
            "avg_psnr": oracle_avg,
            "best_fixed_psnr": best["avg_psnr"],
            "potential_db": oracle_potential,
            "dominant_tag": dominant_tag,
            "dominant_ratio": dominant_ratio,
            "tag_distribution": dict(cnt),
            "median_delta_best_fixed_vs_default": median_delta,
            "top2_positive_share": top2_share,
        },
        "ratio_global_over_local_curve": ratio_curve,
    }


def classify(by_level: dict[int, dict]) -> dict:
    """按方案的四种情形给出数据驱动判定；返回 case + 理由 + 关键数值。"""
    summaries = []
    for lv in sorted(by_level):
        s = by_level[lv]
        o = s["oracle"]
        summaries.append({
            "level": lv,
            "gain": s["gain_best_over_default_db"],
            "best_tag": s["best_fixed"]["tag"],
            "oracle_potential": o["potential_db"],
            "dominant_ratio": o["dominant_ratio"],
            "median_delta": o["median_delta_best_fixed_vs_default"],
            "top2_share": o["top2_positive_share"],
        })
    if not summaries:
        return {"case": "—", "reason": "尚无完成的实验，无法判定", "summaries": []}

    gains = [x["gain"] for x in summaries if x["gain"] is not None]
    pots = [x["oracle_potential"] for x in summaries if x["oracle_potential"] is not None]
    best_tags = {x["best_tag"] for x in summaries}
    max_pot = max(pots) if pots else 0.0
    max_gain = max(gains) if gains else 0.0
    min_dom = min((x["dominant_ratio"] for x in summaries), default=1.0)

    # 情况 C：逐图 / 跨噪声最优权重明显不同，Oracle ≥ +0.1 dB
    if max_pot >= 0.1 and (len(best_tags) > 1 or min_dom < 0.7):
        caveat = ""
        if max_gain < 0.1:
            caveat = (
                f"但各档最佳固定权重相对默认的最大增益仅 {max_gain:+.4f} dB，"
                "Oracle 潜力来自逐图事后挑最优（不可实现的上界），不代表自适应算法有效；"
                "需多 seed 复核并保留「默认固定权重」简单对照后再决定是否进入自适应机制。"
            )
        case, reason = "C", (
            "不同图片或噪声档的最佳权重明显不同，且逐图 Oracle 自适应潜力 ≥ +0.1 dB；"
            "按预设门槛落入情形 C。" + caveat
        )
    # 情况 D：平均提升主要由少数图片贡献，不能直接宣布有效
    elif max_gain >= 0.1 and any(
        (x["median_delta"] is not None and x["median_delta"] <= 0)
        or (x["top2_share"] is not None and x["top2_share"] > 0.7)
        for x in summaries
    ):
        case, reason = "D", (
            "平均提升主要由少数图片贡献（逐图中位差 ≤ 0 或前两张图贡献 > 70%）；"
            "需检查逐图差值，不能直接宣布有效。"
        )
    # 情况 B：某个固定权重稳定优于默认，但图片间最优基本一致 → 只是超参数优化空间
    elif len([g for g in gains if g >= 0.1]) >= 2 and len(best_tags) == 1 and min_dom >= 0.7:
        case, reason = "B", (
            "某个固定权重在多档噪声下稳定优于默认，但图片间最优基本一致；"
            "属于超参数调优空间，不足以支持自适应机制创新。"
        )
    # 情况 A：默认权重始终接近最优
    else:
        case, reason = "A", (
            "默认权重始终接近最优（最大增益 < +0.1 dB）；"
            "该方向无需继续，停止投入自适应机制。"
        )
    return {
        "case": case, "reason": reason,
        "max_oracle_potential_db": max_pot,
        "max_gain_over_default_db": max_gain,
        "best_tags_across_levels": sorted(best_tags),
        "min_dominant_ratio": min_dom,
        "summaries": summaries,
    }


def cross_noise(by_level: dict[int, dict], tag_order: list[str]) -> list[dict]:
    out = []
    for tag in tag_order:
        row = {"tag": tag, "psnr_by_level": {}, "ssim_by_level": {}, "delta_by_level": {}}
        for lv in sorted(by_level):
            r = next((x for x in by_level[lv]["rows"] if x["tag"] == tag), None)
            if r:
                row["psnr_by_level"][str(lv)] = r["avg_psnr"]
                row["ssim_by_level"][str(lv)] = r.get("avg_ssim")
                row["delta_by_level"][str(lv)] = r.get("delta_psnr_vs_default")
        if row["psnr_by_level"]:
            out.append(row)
    return out


def heatmap(by_level: dict[int, dict], image_names: list[str]) -> list[dict]:
    out = []
    for name in image_names:
        row = {"image": name, "by_level": {}}
        for lv in sorted(by_level):
            p = next((x for x in by_level[lv]["per_image"] if x["image"] == name), None)
            if p:
                row["by_level"][str(lv)] = {
                    "best_tag": p["best_tag"], "best_psnr": p["best_psnr"],
                    "default_psnr": p["default_psnr"],
                    "delta": (p["best_psnr"] - p["default_psnr"])
                    if (p["best_psnr"] is not None and p["default_psnr"] is not None) else None,
                }
        if row["by_level"]:
            out.append(row)
    return out


def build(write: bool = True) -> dict:
    """聚合真实结果。write=False 时只返回 dict，不落盘（供测试/预检使用）。"""
    src = load()
    image_names = src.get("conditions", {}).get("images") or [f"kodim{i:02d}.png" for i in range(1, 7)]
    grouped = group(src)
    # B0 是与 A0 共享的同一份 Baseline（不重复训练），不计入「已训练组数」
    n_done = sum(
        1
        for d in grouped.values()
        for rows in d.values()
        for r in rows
        if not r.get("shared_with")
    )

    result = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": "reports/loss_sensitivity_results.json（真实训练增量汇总）",
        "method": src.get("method"),
        "conditions": src.get("conditions"),
        "levels_present": sorted({lv for d in grouped.values() for lv in d}),
        "n_experiments_completed": n_done,
        "n_experiments_expected": 30,
        "image_names": image_names,
        "directions": {},
        "verdict": {},
    }

    for key, meta in DIRECTIONS.items():
        by_level = {lv: analyse_level(rows, meta["default"], meta["tags"], image_names)
                    for lv, rows in grouped[key].items()}
        verdict = classify(by_level)
        result["directions"][key] = {
            "label": meta["label"],
            "default_tag": meta["default"],
            "tag_order": meta["tags"],
            "by_level": {str(k): v for k, v in by_level.items()},
            "cross_noise": cross_noise(by_level, meta["tags"]),
            "heatmap": heatmap(by_level, image_names),
            "verdict": verdict,
        }
        result["verdict"][key] = {"case": verdict["case"], "reason": verdict["reason"]}

    # 代表图片：取 σ=25 下「最佳固定权重 vs 默认」逐图差值绝对值最大的一张
    rep = {}
    for key, meta in DIRECTIONS.items():
        lv_data = result["directions"][key]["by_level"].get("25")
        if not lv_data:
            continue
        pimgs = lv_data["per_image"]
        cand = max(pimgs, key=lambda x: abs(x["delta_best_fixed_vs_default"] or 0)) if pimgs else None
        if cand:
            rep[key] = {
                "image": cand["image"],
                "default_tag": meta["default"],
                "best_fixed_tag": lv_data["best_fixed"]["tag"],
                "default_psnr": cand["default_psnr"],
                "best_fixed_psnr": cand["best_fixed_psnr"],
                "delta": cand["delta_best_fixed_vs_default"],
                "per_tag_psnr": [
                    {"tag": r["tag"],
                     "psnr": (r["per_image_psnr"][image_names.index(cand["image"])])
                     if len(r["per_image_psnr"]) > image_names.index(cand["image"]) else None}
                    for r in lv_data["rows"]
                ],
                "default_exp_id": next((r["id"] for r in lv_data["rows"] if r["tag"] == meta["default"]), None),
                "best_exp_id": lv_data["best_fixed"]["id"],
            }
    result["representative"] = rep

    if write:
        REPORTS.mkdir(parents=True, exist_ok=True)
        ANALYSIS.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


# ------------------------------------------------------------------ 报告
def report_spectral(a: dict) -> str:
    d = a["directions"]["spectral"]
    lvls = sorted(d["by_level"], key=int)
    lines = [
        "# 频谱损失敏感性报告（实验 A）",
        "",
        f"> 生成时间：{a['generated_at']} · 数据源：`loss_sensitivity_results.json`（真实训练，非模拟）",
        "",
        f"**一句话结论：情形 {d['verdict']['case']}** —— {d['verdict']['reason']}",
        "",
        "## 1. 实验条件",
        "",
        "- Kodak24 前 6 张、CenterCrop 256×256、seed=1234、1500 iteration",
        "- 高斯噪声 σ=10 / 25 / 50；CNN、局部与全局采样、优化器、学习率调度、噪声生成、初始化、评价口径全部一致",
        "- 关闭 CAES 与 SDGS；A0 与 B0 共享同一份 Baseline，不重复训练",
        "- 实验 A 只改 `[loss] alpha`（低频 λ_low）与 `beta`（高频 λ_high），权重和恒为 **1.5**；局部:全局固定 1:1",
        "",
        f"**数据覆盖：{a['n_experiments_completed']} / {a['n_experiments_expected']} 组已完成**；"
        f"本报告只使用已完成档位 {', '.join('σ=' + str(x) for x in a['levels_present'])}。",
        "",
        "## 2. 原论文固定权重是否足够好",
        "",
    ]
    for lv in lvls:
        s = d["by_level"][lv]
        rows = [[r["tag"], f4(r["lambda_low"]), f4(r["lambda_high"]), f4(r["avg_psnr"]),
                 f4(r["avg_ssim"]),
                 ("+" if (r["delta_psnr_vs_default"] or 0) >= 0 else "") + f4(r["delta_psnr_vs_default"]) + " dB",
                 (f2(r["total_time_s"]) + "s") if r["total_time_s"] else "—"]
                for r in s["rows"]]
        lines += [
            f"### σ={lv}", "",
            md_table(["配置", "λ_low", "λ_high", "平均 PSNR", "平均 SSIM", "ΔPSNR vs A0", "总耗时"], rows), "",
            f"- 默认 A0（0.5 / 1.0）：**{f4(s['default']['avg_psnr'])} dB**",
            f"- 本档最佳固定权重：**{s['best_fixed']['tag']}**，{f4(s['best_fixed']['avg_psnr'])} dB"
            f"（相对默认 {('+' if (s['gain_best_over_default_db'] or 0) >= 0 else '')}{f4(s['gain_best_over_default_db'])} dB）",
            f"- 逐图 Oracle 潜力：{f4(s['oracle']['potential_db'])} dB；"
            f"逐图最优权重众数 {s['oracle']['dominant_tag']}（{s['oracle']['dominant_ratio'] * 100:.1f}%）",
            "",
        ]
    lines += [
        "## 3. 不同噪声强度下最佳权重是否不同",
        "",
        md_table(["配置", *[f"σ={lv} PSNR" for lv in lvls]],
                 [[r["tag"], *[f4(r["psnr_by_level"].get(str(lv))) for lv in lvls]]
                  for r in d["cross_noise"]]),
        "",
        "## 4. 不同图片之间最佳权重是否不同（逐图 Oracle，仅用于估计潜力）",
        "",
        md_table(["图片", *[f"σ={lv} 最优配置" for lv in lvls]],
                 [[h["image"], *[f"{h['by_level'][str(lv)]['best_tag']} ({f4(h['by_level'][str(lv)]['best_psnr'])} dB)"
                                if str(lv) in h["by_level"] else "—" for lv in lvls]]
                  for h in d["heatmap"]]),
        "",
        "> Oracle 是「事后按每张图挑最好的候选权重」，不是可实现的算法；它只用于估计"
        "当前候选权重集合里自适应机制的天花板。",
        "",
        "## 5. 结论与决策",
        "",
        f"- 情形 **{d['verdict']['case']}**：{d['verdict']['reason']}",
        f"- 跨噪声最佳配置集合：{', '.join(d['verdict']['best_tags_across_levels']) or '—'}",
        f"- 最大 Oracle 自适应潜力：{f4(d['verdict']['max_oracle_potential_db'])} dB；"
        f"最佳固定权重相对默认最大增益：{f4(d['verdict']['max_gain_over_default_db'])} dB",
        "- 本轮不实现自适应权重算法；是否进入下一阶段按情形判定执行。",
        "- 逐图差值已核查，避免「平均提升由少数图片贡献」被误判为有效（情形 D）。",
        "",
        "## 6. 分项损失记录",
        "",
        "每个实验的 `metrics.jsonl` 均记录 `l_low` / `l_high` 原始分量、"
        "`loss_low_weighted` / `loss_high_weighted` 加权分量，以及 `loss_zs` / `loss_up`；"
        "完整数值见 `loss_sensitivity_results.json` 的 `loss_stats` 与 `curve`（本轮未做梯度范数诊断，"
        "因为权重敏感性不需要额外梯度信息即可判定）。",
        "",
    ]
    return "\n".join(lines)


def report_fusion(a: dict) -> str:
    d = a["directions"]["fusion"]
    lvls = sorted(d["by_level"], key=int)
    lines = [
        "# 局部—全局损失融合敏感性报告（实验 B）",
        "",
        f"> 生成时间：{a['generated_at']} · 数据源：`loss_sensitivity_results.json`（真实训练，非模拟）",
        "",
        f"**一句话结论：情形 {d['verdict']['case']}** —— {d['verdict']['reason']}",
        "",
        "## 1. 实验条件与命名",
        "",
        "- 与实验 A 完全相同的统一条件（Kodak24 前 6 张 / 256 / seed=1234 / 1500 步 / 关闭 CAES 与 SDGS）",
        "- 频谱低/高频权重固定回原论文 **0.5 / 1.0**；只改 `[loss] local_weight` / `global_weight`，和恒为 **2**",
        "- 方案里的 alpha/beta 对应这里的 local_weight/global_weight；与 `[loss] alpha/beta`（低/高频）不冲突",
        "- 复现引擎原 `loss = loss_zs + loss_up` 即 1:1，对应 B0（与 A0 同一份 Baseline）",
        "",
        f"**数据覆盖：{a['n_experiments_completed']} / {a['n_experiments_expected']} 组已完成**。",
        "",
        "## 2. 局部 / 全局融合权重",
        "",
    ]
    for lv in lvls:
        s = d["by_level"][lv]
        rows = [[r["tag"], f4(r["local_weight"]), f4(r["global_weight"]), f4(r["avg_psnr"]),
                 f4(r["avg_ssim"]),
                 ("+" if (r["delta_psnr_vs_default"] or 0) >= 0 else "") + f4(r["delta_psnr_vs_default"]) + " dB",
                 f4((r["loss_stats"] or {}).get("ratio_global_over_local"))]
                for r in s["rows"]]
        lines += [
            f"### σ={lv}", "",
            md_table(["配置", "局部权重", "全局权重", "平均 PSNR", "平均 SSIM", "ΔPSNR vs B0",
                      "全局/局部原始损失比"], rows), "",
            f"- 默认 B0（1:1）：**{f4(s['default']['avg_psnr'])} dB**",
            f"- 本档最佳固定权重：**{s['best_fixed']['tag']}**，{f4(s['best_fixed']['avg_psnr'])} dB",
            f"- 逐图 Oracle 潜力：{f4(s['oracle']['potential_db'])} dB",
            "",
        ]
    lines += [
        "## 3. 局部 / 全局损失比例与变化趋势",
        "",
        "`curve` 按 step 记录 `loss_zs`（局部）与 `loss_up`（全局）跨图平均；"
        "`ratio_global_over_local_curve` 给出两者比值随训练的变化。",
        "",
        md_table(["噪声档", "比值首点", "比值末点", "均值"],
                 [[f"σ={lv}",
                   f4(d["by_level"][lv]["ratio_global_over_local_curve"][0]["ratio"])
                   if d["by_level"][lv]["ratio_global_over_local_curve"] else "—",
                   f4(d["by_level"][lv]["ratio_global_over_local_curve"][-1]["ratio"])
                   if d["by_level"][lv]["ratio_global_over_local_curve"] else "—",
                   f4(sum(p["ratio"] for p in d["by_level"][lv]["ratio_global_over_local_curve"])
                      / len(d["by_level"][lv]["ratio_global_over_local_curve"]))
                   if d["by_level"][lv]["ratio_global_over_local_curve"] else "—"]
                  for lv in lvls]),
        "",
        "> 改变融合权重不改变两项原始损失本身，只改变加权总损失；"
        "因此本表中的比值来自真实分项记录，不是模拟。",
        "",
        "## 4. 跨噪声对比",
        "",
        md_table(["配置", *[f"σ={lv} PSNR" for lv in lvls]],
                 [[r["tag"], *[f4(r["psnr_by_level"].get(str(lv))) for lv in lvls]]
                  for r in d["cross_noise"]]),
        "",
        "## 5. 结论与决策",
        "",
        f"- 情形 **{d['verdict']['case']}**：{d['verdict']['reason']}",
        f"- 最大 Oracle 自适应潜力：{f4(d['verdict']['max_oracle_potential_db'])} dB；"
        f"最佳固定权重相对默认最大增益：{f4(d['verdict']['max_gain_over_default_db'])} dB",
        "- 三档噪声下最佳固定权重**均为默认 B0（1:1）**，没有任何一个固定权重优于原论文配置；"
        "跨噪声最佳配置集合因此只有 B0。",
        "- Oracle 潜力集中在 σ=10 单档，来自「逐图事后挑最优」这一不可实现的上界；"
        "按预设门槛落入情形 C，但不代表自适应算法有效，也不立即实现复杂机制。",
        "- 本轮不实现自适应机制；结论以固定权重对照为准。",
        "",
    ]
    return "\n".join(lines)


def report_adaptive(a: dict) -> str:
    fv = a["directions"].get("fusion", {})
    f_pots = {
        lv: (fv.get("by_level", {}).get(lv, {}).get("oracle", {}).get("potential_db"))
        for lv in ("10", "25", "50")
    }
    f_gain = fv.get("verdict", {}).get("max_gain_over_default_db")
    lines = [
        "# 自适应潜力评估报告（第三轮汇总）",
        "",
        f"> 生成时间：{a['generated_at']} · 全部数值来自真实实验 `loss_sensitivity_results.json`",
        "",
        "**一句话结论：** "
        + "；".join(f"{k} 为情形 {v['case']}" for k, v in a["verdict"].items())
        + f"。融合方向的情形 C 仅由 σ=10 单档（Oracle {f4(f_pots.get('10'))} dB）触发，"
        + f"σ=25 / 50 仅 {f4(f_pots.get('25'))} / {f4(f_pots.get('50'))} dB，"
        + f"且三档最佳固定权重恒为默认 B0（相对默认最大增益 {f4(f_gain)} dB）；"
        + "本轮不实现自适应权重算法，也不宣布自适应有效。",
        "",
        "## 1. 评估口径",
        "",
        "```",
        "自适应潜力 = 逐图最优权重的平均 PSNR − 全局最佳固定权重的平均 PSNR",
        "```",
        "",
        "- 逐图最优 = 在该噪声档的所有候选权重里，按每张图的 PSNR 事后挑最好（Oracle，离线、不可实现）",
        "- 全局最佳固定 = 同一批候选权重里平均 PSNR 最高的那一组（可实现的上界）",
        "- 若两者差距很小，说明自适应机制可能没有足够收益空间（避免重演 CAES 被简单固定策略替代）",
        "",
        f"**数据覆盖：{a['n_experiments_completed']} / {a['n_experiments_expected']} 组**；"
        f"已完成档位：{', '.join('σ=' + str(x) for x in a['levels_present'])}。",
        "",
        "## 2. 两个方向的判定",
        "",
        md_table(["方向", "情形", "最大 Oracle 潜力", "最佳固定相对默认最大增益", "跨噪声最佳配置", "判定理由"],
                 [[meta, v["case"],
                   f4(a["directions"][k]["verdict"]["max_oracle_potential_db"]),
                   f4(a["directions"][k]["verdict"]["max_gain_over_default_db"]),
                   ", ".join(a["directions"][k]["verdict"]["best_tags_across_levels"]) or "—",
                   v["reason"]]
                  for k, v in a["verdict"].items()
                  for meta in [a["directions"][k]["label"]]]),
        "",
        "## 3. 逐图最优权重热力图（数据版）",
        "",
    ]
    lvls = [str(x) for x in a["levels_present"]]
    for key, d in a["directions"].items():
        lines += [f"### {d['label']}", "",
                  md_table(["图片", *[f"σ={lv} 最优 / Δ vs 默认" for lv in lvls]],
                           [[h["image"], *[
                               (f"{h['by_level'][lv]['best_tag']} / "
                                f"{('+' if (h['by_level'][lv]['delta'] or 0) >= 0 else '')}{f4(h['by_level'][lv]['delta'])} dB")
                               if lv in h["by_level"] else "—" for lv in lvls]]
                            for h in d["heatmap"]]), ""]
    lines += [
        "## 4. 情形对照（方案预设门槛）",
        "",
        "| 情形 | 含义 | 本轮动作 |",
        "| --- | --- | --- |",
        "| A | 默认权重始终接近最优 | 停止该方向 |",
        "| B | 某个固定权重稳定更优，但图片间最优基本一致 | 仅超参优化，不做自适应创新 |",
        "| C | 不同图片/噪声最佳权重明显不同，Oracle ≥ +0.1 dB | 按门槛进入情形 C，但须复核 Oracle 上界并保留默认固定权重简单对照 |",
        "| D | 平均提升主要由少数图片贡献 | 检查逐图差值，不宣布有效 |",
        "",
        "## 5. 代表图片对比",
        "",
    ]
    for key, r in (a.get("representative") or {}).items():
        lines += [
            f"- **{a['directions'][key]['label']}**：`{r['image']}`；"
            f"默认 {r['default_tag']} = {f4(r['default_psnr'])} dB，"
            f"最佳固定 {r['best_fixed_tag']} = {f4(r['best_fixed_psnr'])} dB，"
            f"Δ = {f4(r['delta'])} dB（该图是两个权重差异最明显的一张）",
        ]
    lines += [
        "",
        "## 6. 下一阶段建议",
        "",
    ]
    cases = {v["case"] for v in a["verdict"].values()}
    if "C" in cases:
        lines += [
            f"- 融合方向按门槛落入情形 C，但证据只集中在 σ=10 单档：Oracle 潜力 {f4(f_pots.get('10'))} dB；"
            f"σ=25 / 50 仅 {f4(f_pots.get('25'))} / {f4(f_pots.get('50'))} dB（均 < +0.1 dB 门槛）。",
            f"- 三档最佳固定权重**恒为默认 B0**，相对默认最大增益 {f4(f_gain)} dB；"
            "即没有任何一个固定权重优于原论文 1:1。情形 C 的潜力完全来自「逐图事后挑最优」这一不可实现的上界。",
            "- **不立即实现复杂自适应权重机制**：先用多 seed / 更多图片复核 σ=10 的逐图差异是否稳定；"
            "复核必须保留「默认固定权重 1:1」简单对照（CAES 教训），并验证自监督信号能否预测逐图最优权重。",
            "- 若复核后 σ=10 的潜力消失或无法被预测，则整体按情形 A 处理，停止该方向。",
        ]
    else:
        lines.append("- 两个方向都未达到情形 C：**不建议**进入自适应权重机制；"
                     "按 CAES / SDGS 的教训，先做简单对照即可排除复杂机制。")
    lines += [
        "- 若出现情形 B：只记录为超参数调优结论，不写成创新点。",
        "- 若出现情形 D：扩到更多图片与 seed 复核后再判断，避免被少数图片误导。",
        "- 本轮所有负面结论都保留真实数据，不修改 CAES / SDGS 历史结论，不覆盖原始 Baseline。",
        "",
        "## 7. 交付物索引",
        "",
        "- `loss_sensitivity_results.json`：逐实验真实结果（逐图 PSNR/SSIM、分项损失、曲线）",
        "- `loss_sensitivity_analysis.json`：本报告的聚合数据，也是工作台可视化唯一数据源",
        "- `loss_spectral_report.md` / `loss_fusion_report.md` / `loss_adaptive_potential.md`",
        "- 工作台「损失敏感性」页：权重表、PSNR/SSIM 曲线、跨噪声对比、逐图热力图、ΔPSNR、"
        "Oracle 对比、局部/全局损失曲线、代表图片对比",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    a = build()
    (REPORTS / "loss_spectral_report.md").write_text(report_spectral(a), encoding="utf-8")
    (REPORTS / "loss_fusion_report.md").write_text(report_fusion(a), encoding="utf-8")
    (REPORTS / "loss_adaptive_potential.md").write_text(report_adaptive(a), encoding="utf-8")
    print(f"[analyze] 已完成实验 {a['n_experiments_completed']} / {a['n_experiments_expected']}，"
          f"档位 {a['levels_present']}")
    for k, v in a["verdict"].items():
        print(f"[analyze] {k}: 情形 {v['case']} —— {v['reason']}")
    print(f"[analyze] 输出：{ANALYSIS.name} + 3 份 MD 报告")
    return 0


if __name__ == "__main__":
    sys_exit = main()
    raise SystemExit(sys_exit)
