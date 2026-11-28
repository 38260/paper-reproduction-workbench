"""与原论文结果的对比、可复现性判定与报告导出。

原则：
  * 只有「同数据集、同噪声条件、同训练预算、全量图片」的实验才计算复现差距；
    快速验证模式（迭代数少、只跑 1 张图）一律标为不可比。
  * 论文没公开的指标（如作者的具体硬件、逐图结果）标记为「未公开」，不补全。
  * 差值由程序计算，判定规则写在 THRESHOLDS 里，不允许手改结论。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

THRESHOLDS = {
    "match_abs": 0.1,      # |ΔPSNR| ≤ 0.1 dB 视为达预期
    "near_low": -0.3,      # -0.3 ≤ Δ < -0.1 视为基本吻合（略低）
    "paper_epochs": 1500,
    "paper_crop": 256,
}


def load_paper_results(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _comparability(cfg: dict, entry: dict) -> list[str]:
    reasons = []
    tr = cfg["training"]
    if int(tr["max_epoch"]) != THRESHOLDS["paper_epochs"]:
        reasons.append(f"训练迭代 {tr['max_epoch']} ≠ 论文 {THRESHOLDS['paper_epochs']}")
    if int(cfg["dataset"]["crop"]) != THRESHOLDS["paper_crop"]:
        reasons.append(f"裁剪尺寸 {cfg['dataset']['crop']} ≠ 论文 {THRESHOLDS['paper_crop']}")
    if cfg["dataset"].get("images") or int(cfg["dataset"].get("max_images") or 0):
        reasons.append("只使用图片子集，非 Kodak24 全量 24 张")
    if cfg["noise"]["type"] != entry["noise"]:
        reasons.append(f"噪声类型 {cfg['noise']['type']} ≠ {entry['noise']}")
    elif int(cfg["noise"]["level"]) != int(entry["level"]):
        reasons.append(f"噪声强度 {cfg['noise']['level']} ≠ {entry['level']}")
    if (cfg["loss"].get("type") or "spectral").lower() != "spectral":
        reasons.append("损失函数被替换（非频域加权损失），属于消融而非复现")
    if cfg["loss"]["alpha"] != 0.5 or cfg["loss"]["beta"] != 1.0:
        reasons.append("频域损失权重被修改（α/β 非 0.5/1.0）")
    if cfg["innovation"]["spectral_weight"] != "paper" or cfg["innovation"].get("early_stop"):
        reasons.append("启用了未验证的创新策略")
    return reasons


def compare(exp: dict, paper: dict) -> dict:
    cfg = exp.get("config") or {}
    summary = exp.get("summary") or {}
    rows = []
    for entry in paper.get("results", []):
        if entry["dataset"] != "Kodak24":
            continue
        reasons = _comparability(cfg, entry) if cfg else ["缺少配置信息"]
        reproduced = (
            entry["noise"] == (cfg.get("noise", {}).get("type"))
            and int(cfg.get("noise", {}).get("level", -1)) == int(entry["level"])
        )
        row: dict[str, Any] = {
            "key": entry["key"],
            "condition": f"{entry['dataset']} · {entry['noise']} · level={entry['level']}",
            "paper_psnr": entry["paper_psnr"],
            "paper_ssim": entry["paper_ssim"],
            "source": entry["source"],
            "repro_psnr": None,
            "repro_ssim": None,
            "delta_psnr": None,
            "delta_ssim": None,
            "verdict": "未复现",
            "comparable": False,
            "reasons": reasons if reproduced else ["本次实验的噪声条件与该行不一致"],
        }
        if reproduced and summary:
            row["repro_psnr"] = summary.get("avg_psnr_final")
            row["repro_ssim"] = summary.get("avg_ssim_final")
            row["image_count"] = summary.get("count")
            # 只有条件可比时才计算差值：不可比的实验连 delta 都不给，
            # 从数据层杜绝「快速验证冒充复现结果」。
            if not reasons and summary.get("avg_psnr_final") is not None:
                delta = round(summary["avg_psnr_final"] - entry["paper_psnr"], 4)
                row["delta_psnr"] = delta
                if summary.get("avg_ssim_final") is not None:
                    row["delta_ssim"] = round(summary["avg_ssim_final"] - entry["paper_ssim"], 4)
            if not reasons:
                row["comparable"] = True
                d = row["delta_psnr"]
                if d is None:
                    row["verdict"] = "缺少结果"
                elif abs(d) <= THRESHOLDS["match_abs"]:
                    row["verdict"] = "达预期"
                elif d >= THRESHOLDS["near_low"]:
                    row["verdict"] = "基本吻合（略低）"
                elif d > 0:
                    row["verdict"] = "高于论文（需复核）"
                else:
                    row["verdict"] = "未达预期"
            else:
                row["verdict"] = "条件不可比"
        rows.append(row)

    eff = paper.get("efficiency", {})
    eff_rows = []
    if summary:
        eff_rows = [
            {
                "metric": "单图平均耗时",
                "paper": eff.get("inference_latency_s"),
                "repro": summary.get("avg_time_s"),
                "unit": "s",
                "note": "论文为 256×256 平均延迟，未标注硬件；本机含像素库构建与评价",
            },
            {
                "metric": "峰值显存",
                "paper": eff.get("peak_memory_mb"),
                "repro": summary.get("peak_mem_mb"),
                "unit": "MB",
                "note": "论文未说明测量口径；本机为 torch.max_memory_allocated 与整卡 nvml 采样峰值",
            },
            {
                "metric": "网络参数量",
                "paper": eff.get("params_exact_from_code") or eff.get("network_params"),
                "repro": summary.get("params"),
                "unit": "个",
                "note": "论文 Table 6 写作 126K；按官方网络逐层计算为 126195",
            },
        ]
    return {"rows": rows, "efficiency": eff_rows, "thresholds": THRESHOLDS}


def _md_table(rows: list[dict], headers: list[str], keys: list[str]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for r in rows:
        cells = []
        for k in keys:
            v = r.get(k)
            cells.append("—" if v is None else (f"{v:+.4f}" if k.startswith("delta") and isinstance(v, float) else str(v)))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def build_report_markdown(exp: dict, images: list[dict], comparison: dict, env: dict, notes: dict | None = None) -> str:
    cfg = exp.get("config") or {}
    summary = exp.get("summary") or {}
    tr = cfg.get("training", {})
    lines = []
    lines.append(f"# 实验报告 · {exp['name']}")
    lines.append("")
    lines.append(f"- **Experiment ID**：`{exp['id']}`")
    lines.append(f"- **论文**：{exp.get('paper_id')}（{cfg.get('paper', {}).get('id', '')}）")
    lines.append(f"- **模式**：{exp.get('mode')}（{'快速验证，不可作为复现结论' if exp.get('mode') == 'quick' else '标准复现'}）")
    lines.append(f"- **目的**：{exp.get('purpose') or '—'}")
    lines.append(f"- **状态**：{exp.get('status')}")
    lines.append(f"- **创建 / 开始 / 结束**：{exp.get('created_at')} / {exp.get('started_at')} / {exp.get('finished_at')}")
    lines.append(f"- **随机种子**：{cfg.get('experiment', {}).get('seed')}")
    lines.append("")
    lines.append("## 1. 运行环境")
    for k, v in env.items():
        lines.append(f"- {k}：{v}")
    lines.append("")
    lines.append("## 2. 实验配置")
    lines.append("```toml")
    for sec in ("dataset", "noise", "training", "loss", "innovation"):
        if sec in cfg:
            lines.append(f"[{sec}]")
            for k, v in cfg[sec].items():
                lines.append(f"{k} = {json.dumps(v, ensure_ascii=False)}")
    lines.append("```")
    lines.append("")
    lines.append("## 3. 结果汇总")
    if summary:
        lines.append(f"- 处理图片数：{summary.get('count')} / {summary.get('images_total')}")
        lines.append(f"- 平均噪声图 PSNR：{summary.get('avg_psnr_noisy')} dB")
        lines.append(f"- 平均去噪 PSNR：**{summary.get('avg_psnr_final')} dB**")
        lines.append(f"- 平均 SSIM：**{summary.get('avg_ssim_final')}**")
        lines.append(f"- 单图平均耗时：{summary.get('avg_time_s')} s")
        lines.append(f"- 峰值显存（整卡采样）：{summary.get('peak_mem_mb')} MB")
        lines.append(f"- 参数量：{summary.get('params')}")
    else:
        lines.append("- 尚未产生结果")
    lines.append("")
    if images:
        lines.append("### 3.1 逐图结果")
        lines.append(_md_table(images, ["图片", "噪声 PSNR", "去噪 PSNR", "SSIM", "耗时(s)", "峰值显存(MB)"], ["name", "psnr_noisy", "psnr_final", "ssim_final", "time_s", "peak_mem_mb"]))
        lines.append("")
    lines.append("## 4. 与原论文对比")
    if comparison.get("rows"):
        cmp_rows = []
        for r in comparison["rows"]:
            pp = f"{r['paper_psnr']:.2f} / {r['paper_ssim']:.4f}" if r.get("paper_psnr") is not None else "—"
            rp = (
                f"{r['repro_psnr']:.2f} / {r['repro_ssim']:.4f}"
                if r.get("repro_psnr") is not None
                else "—"
            )
            cmp_rows.append(
                {
                    "condition": r["condition"],
                    "paper": pp,
                    "repro": rp,
                    "delta_psnr": r.get("delta_psnr"),
                    "delta_ssim": r.get("delta_ssim"),
                    "verdict": r["verdict"] + ("\n(" + "；".join(r["reasons"]) + ")" if r.get("reasons") and not r.get("comparable") else ""),
                }
            )
        lines.append(_md_table(cmp_rows, ["实验条件", "原论文 PSNR/SSIM", "复现 PSNR/SSIM", "ΔPSNR", "ΔSSIM", "判定"], ["condition", "paper", "repro", "delta_psnr", "delta_ssim", "verdict"]))
        lines.append("")
        lines.append(f"> 判定阈值：|ΔPSNR| ≤ {comparison['thresholds']['match_abs']} dB 视为达预期；差值仅为统计意义，论文未公开种子与硬件，无法逐位对齐。")
    if comparison.get("efficiency"):
        lines.append("### 4.1 效率对比")
        lines.append(_md_table(comparison["efficiency"], ["指标", "论文", "复现", "单位", "口径说明"], ["metric", "paper", "repro", "unit", "note"]))
        lines.append("")
    lines.append("## 5. 差异与结论")
    if notes:
        for k, v in notes.items():
            lines.append(f"- **{k}**：{v}")
    else:
        lines.append("- 见 `documents/implementation_differences.md` 与实验事件日志")
    lines.append("")
    lines.append("## 6. 可追溯信息")
    lines.append(f"- 实验目录：`{exp['dir']}`")
    lines.append(f"- 配置快照：`config.json`（训练指纹见 `state.json` 的 `config_hash`）")
    lines.append("- 指标：`metrics.jsonl`；图片结果：`images.jsonl`；事件：`events.jsonl`；资源采样：`resource.jsonl`")
    lines.append("- checkpoint：`checkpoints/`（含 manifest 与 sha256）")
    return "\n".join(lines)
