"""跨数据集对比：创新点 X 的增益在 Kodak24 与 McMaster18 上是否一致。

外部验证的核心不是「绝对值相同」，而是「增益幅度与方向是否稳定」，
以及在**未重新调参**的前提下是否仍然成立。

用法：
    python tools/compare_cross_dataset.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "papers" / "ZS-HPD"

DATASETS = [
    ("Kodak24", PAPER / "reports" / "_consensus_full" / "per_image.csv"),
    ("McMaster18", PAPER / "reports" / "_mcmaster_full" / "per_image.csv"),
]


def summarize(p: Path) -> dict:
    with open(p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    dc = [float(r["d_cons"]) for r in rows]
    dg = [float(r["d_cons_gain"]) for r in rows]
    return {
        "n_images": n,
        "baseline": round(sum(float(r["single_mean"]) for r in rows) / n, 4),
        "consensus": round(sum(float(r["consensus"]) for r in rows) / n, 4),
        "cons_gain": round(sum(float(r["cons_gain"]) for r in rows) / n, 4),
        "d_cons": round(sum(dc) / n, 4),
        "d_cons_gain": round(sum(dg) / n, 4),
        "positive_cons": sum(1 for x in dc if x > 0),
        "positive_gain": sum(1 for x in dg if x > 0),
        "worst_cons": round(min(dc), 4),
        "worst_gain": round(min(dg), 4),
        "best_gain": round(max(dg), 4),
        "per_image_d_gain": [round(x, 4) for x in dg],
    }


def main() -> int:
    out: dict[str, dict] = {}
    for name, path in DATASETS:
        if not path.exists():
            print(f"[skip] {name}: 未找到 {path}")
            continue
        out[name] = summarize(path)

    if len(out) < 2:
        print("数据集不足两个，无法对比")
        return 1

    k, m = out["Kodak24"], out["McMaster18"]
    shift = round(m["d_cons_gain"] - k["d_cons_gain"], 4)
    rel = round(shift / k["d_cons_gain"] * 100, 1) if k["d_cons_gain"] else None
    passed = (m["d_cons_gain"] >= 0.1
              and m["positive_gain"] == m["n_images"]
              and m["worst_gain"] > 0)

    result = {
        "note": "McMaster18 全程沿用 Kodak24 确定的 g=1.05 / K=3 / 1500 步，未在新数据集上重新调参。",
        "kodak24": k,
        "mcmaster18": m,
        "delta_shift": {"abs": shift, "rel_pct": rel},
        "verdict": ("跨数据集成立：增益方向一致、幅度量级相当，且全部图片为正"
                    if passed else "未通过：McMaster18 上增益不足 0.1 dB 或存在非正收益"),
    }
    (PAPER / "reports" / "cross_dataset_compare.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{'数据集':<12}{'图片':>4}{'基线':>10}{'共识Δ':>9}{'增益Δ':>9}{'正收益':>10}{'最差':>9}")
    for name, s in out.items():
        print(f"{name:<12}{s['n_images']:>4}{s['baseline']:>10.4f}"
              f"{s['d_cons']:>+9.4f}{s['d_cons_gain']:>+9.4f}"
              f"{s['positive_gain']:>7}/{s['n_images']:<2}{s['worst_gain']:>+9.4f}")
    print(f"\n增益差（McMaster − Kodak）: {shift:+.4f} dB（{rel}%）")
    print("判定:", result["verdict"])
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
