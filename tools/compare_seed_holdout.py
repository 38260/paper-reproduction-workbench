"""对比「新种子独立复跑」与主实验种子组的增益是否一致。

新种子：4567 / 5678 / 6789（从未参与过任何调参或选参），6 图 kodim01–06，σ=25。
旧种子：1234 / 2345 / 3456，同样取前 6 图。

回答的问题：多轮共识与高频增益的**增益幅度**能否在全新种子上复现，
而不是「新种子的绝对 PSNR 是否恰好相同」（后者本就不该相同）。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "papers" / "ZS-HPD"
OLD = PAPER / "reports" / "_consensus_full" / "per_image.csv"
NEW = PAPER / "reports" / "_seeds_holdout" / "per_image.csv"


def read_rows(p: Path, limit: int | None = None) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[:limit] if limit else rows


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    d_cons = [float(r["d_cons"]) for r in rows]
    d_gain = [float(r["d_cons_gain"]) for r in rows]
    base = sum(float(r["single_mean"]) for r in rows) / n
    cons = sum(float(r["consensus"]) for r in rows) / n
    gain = sum(float(r["cons_gain"]) for r in rows) / n
    return {
        "n_images": n,
        "images": [r["img"] for r in rows],
        "baseline": round(base, 4),
        "consensus": round(cons, 4),
        "cons_gain": round(gain, 4),
        "d_cons": round(sum(d_cons) / n, 4),
        "d_cons_gain": round(sum(d_gain) / n, 4),
        "positive_cons": sum(1 for x in d_cons if x > 0),
        "positive_gain": sum(1 for x in d_gain if x > 0),
        "worst_cons": round(min(d_cons), 4),
        "worst_gain": round(min(d_gain), 4),
        "per_image_d_gain": [round(x, 4) for x in d_gain],
    }


def main() -> int:
    old = summarize(read_rows(OLD, limit=6))
    new = summarize(read_rows(NEW))

    dd_cons = round(new["d_cons"] - old["d_cons"], 4)
    dd_gain = round(new["d_cons_gain"] - old["d_cons_gain"], 4)
    # 增益幅度的相对偏差（以旧种子为参照）
    rel_cons = round(dd_cons / old["d_cons"] * 100, 1) if old["d_cons"] else None
    rel_gain = round(dd_gain / old["d_cons_gain"] * 100, 1) if old["d_cons_gain"] else None

    verdict = (
        "复现成功：新种子的增益方向、量级与旧种子一致"
        if new["d_cons_gain"] > 0.1 and abs(rel_gain) < 30
        else "需注意：新种子增益明显偏离旧种子"
    )

    result = {
        "note": "新种子 4567/5678/6789 从未参与调参；噪声实例与主实验完全相同（由 seed=1234 固定生成）。",
        "old_seeds": [1234, 2345, 3456],
        "new_seeds": [4567, 5678, 6789],
        "old": old,
        "new": new,
        "delta_of_delta": {"d_cons": dd_cons, "d_cons_gain": dd_gain},
        "relative_shift_pct": {"d_cons": rel_cons, "d_cons_gain": rel_gain},
        "verdict": verdict,
    }
    (PAPER / "reports" / "seed_holdout_compare.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("旧种子 6 图: 基线 %.4f | 共识 %+.4f (%d/6) | 共识+增益 %+.4f (%d/6)"
          % (old["baseline"], old["d_cons"], old["positive_cons"],
             old["d_cons_gain"], old["positive_gain"]))
    print("新种子 6 图: 基线 %.4f | 共识 %+.4f (%d/6) | 共识+增益 %+.4f (%d/6)"
          % (new["baseline"], new["d_cons"], new["positive_cons"],
             new["d_cons_gain"], new["positive_gain"]))
    print("增益差（新−旧）: 共识 %+.4f | 共识+增益 %+.4f" % (dd_cons, dd_gain))
    print("相对偏移: 共识 %s%% | 共识+增益 %s%%" % (rel_cons, rel_gain))
    print("判定:", verdict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
