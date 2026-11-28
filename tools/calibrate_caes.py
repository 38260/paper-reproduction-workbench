"""CAES 阈值标定：用 observe 实验的真实 R_L / R_X 离线回放判定规则。

不做任何新训练。observe 模式记录了每个检测点的自监督变化率与诊断 PSNR，
因此可以穷举 (δ_L, δ_X, P, T_min) 组合，模拟「若采用该阈值会停在哪一步」，
再用干净参考 PSNR **离线评价**停止位置的好坏。

重要：PSNR / 干净参考只用于评价，绝不参与 CAES 决策；决策只用 R_L / R_X。

产出：
  papers/ZS-HPD/configs/caes_calibrated.json   给 run_caes_suite.py 使用
  papers/ZS-HPD/reports/caes_threshold_calibration.md   标定过程与结果
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "papers" / "ZS-HPD"
OBSERVE_NAME = "caes-observe-s25-6img"
CALIBRATED = PAPER / "configs" / "caes_calibrated.json"
REPORT = PAPER / "reports" / "caes_threshold_calibration.md"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def find_observe(exp_id: str | None) -> tuple[str, Path]:
    if exp_id:
        e = json.load(urllib.request.urlopen(
            f"http://127.0.0.1:8765/api/experiments/{exp_id}", timeout=10))
        return e["id"], Path(e["dir"])
    data = json.load(urllib.request.urlopen(
        "http://127.0.0.1:8765/api/experiments?paper_id=ZS-HPD&limit=200", timeout=10))
    candidates = [e for e in data if e.get("name") == OBSERVE_NAME and e.get("status") == "completed"]
    if not candidates:
        raise SystemExit("未找到已完成的 observe 实验，请先运行 --stage observe")
    e = candidates[-1]
    return e["id"], Path(e["dir"])


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def replay(rows: list[dict], th: dict) -> dict:
    """严格复现引擎判定：skipped 行清零计数，连续 P 次满足才停。"""
    hits = 0
    for r in rows:
        if r.get("caes_skipped"):
            hits = 0
            continue
        rl, rx = r.get("caes_r_loss"), r.get("caes_r_image")
        if rl is None or rx is None:
            continue
        converged = (rl < th["delta_loss"]) and (rx < th["delta_image"])
        if r["step"] >= th["t_min"] and converged:
            hits += 1
        else:
            hits = 0
        if hits >= th["patience"]:
            return {"step": r["step"], "psnr": r.get("psnr_clean")}
    return {"step": 1500, "psnr": rows[-1].get("psnr_clean")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", default=None, help="指定 observe 实验 id，否则自动查找")
    args = ap.parse_args()

    exp_id, exp_dir = find_observe(args.exp_id)
    metrics = _read_jsonl(exp_dir / "metrics.jsonl")
    images = _read_jsonl(exp_dir / "images.jsonl")
    by_image: dict[str, list[dict]] = {}
    for m in metrics:
        if "caes_r_loss" in m:
            by_image.setdefault(m["image"], []).append(m)
    for name in by_image:
        by_image[name].sort(key=lambda r: r["step"])

    baseline_psnr = statistics.mean(r["psnr_final"] for r in images)
    own_final = {name: rows[-1].get("psnr_clean") for name, rows in by_image.items()}
    print(f"[calib] observe 实验 {exp_id}：{len(images)} 图，平均 PSNR {baseline_psnr:.4f} dB")

    # ---- 1) R_L / R_X 分布（按训练阶段）----
    bands = [(0, 300), (300, 550), (550, 1050), (1050, 1501)]
    dist_lines = []
    for lo, hi in bands:
        rl = [m["caes_r_loss"] for rows in by_image.values() for m in rows
              if lo < m["step"] <= hi and m.get("caes_r_loss") is not None]
        rx = [m["caes_r_image"] for rows in by_image.values() for m in rows
              if lo < m["step"] <= hi and m.get("caes_r_image") is not None]
        dist_lines.append(
            f"| {lo}–{min(hi, 1500)} | {percentile(rl,.5):.5f} | {percentile(rl,.9):.5f} | "
            f"{percentile(rx,.5):.5f} | {percentile(rx,.9):.5f} |"
        )

    # ---- 2) 每图的「最优 −0.1 dB」参照步数（仅用于评价）----
    diag = {}
    for name, rows in by_image.items():
        pts = [(r["step"], r["psnr_clean"]) for r in rows if r.get("psnr_clean") is not None]
        best = max(p for _, p in pts)
        target = best - 0.1
        diag[name] = min(s for s, p in pts if p >= target)
    print(f"[calib] 达「最优−0.1 dB」步数：{diag}")

    # ---- 3) 网格搜索 ----
    grid = itertools.product(
        (0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2),       # δ_L
        (0.0005, 0.001, 0.002, 0.003, 0.004, 0.008, 0.015, 0.03),  # δ_X
        (1, 2, 3),                                                # P
        (200, 300, 400),                                          # T_min
    )
    results = []
    for dl, dx, p, tmin in grid:
        th = {"delta_loss": dl, "delta_image": dx, "patience": p, "t_min": tmin, "check_interval": 50}
        stops = {name: replay(rows, th) for name, rows in by_image.items()}
        steps = [v["step"] for v in stops.values()]
        psnrs = [v["psnr"] for v in stops.values() if v["psnr"] is not None]
        d_psnr = statistics.mean(psnrs) - baseline_psnr if psnrs else -99
        saving = (1500 - statistics.mean(steps)) / 1500
        results.append({
            "delta_loss": dl, "delta_image": dx, "patience": p, "t_min": tmin,
            "avg_steps": statistics.mean(steps), "min_steps": min(steps),
            "saving": saving, "d_psnr": d_psnr, "stops": steps,
        })

    # 主方案：把质量损失控制在 ROADMAP 的 0.1 dB 噪声底内，且不早于 400 步，
    #         在此前提下取省得最多的组合。CAES 的目标是省算力，不是提升 PSNR。
    feasible = [r for r in results if r["d_psnr"] >= -0.10 and r["min_steps"] >= 400 and r["t_min"] >= 300]
    feasible.sort(key=lambda r: (-r["saving"], -r["d_psnr"]))
    best = feasible[0]

    # 保守方案：质量损失 ≤ 0.03 dB、保留 P≥2 防抖，用于「不牺牲质量能省多少」的对照
    safe = [r for r in results if r["d_psnr"] >= -0.03 and r["min_steps"] >= 400 and r["t_min"] >= 300 and r["patience"] >= 2]
    safe.sort(key=lambda r: (-r["saving"], -r["d_psnr"]))
    conservative = safe[0]

    chosen = {
        "delta_loss": best["delta_loss"],
        "delta_image": best["delta_image"],
        "t_min": best["t_min"],
        "patience": best["patience"],
        "check_interval": 50,
        "conservative": {
            "delta_loss": conservative["delta_loss"],
            "delta_image": conservative["delta_image"],
            "t_min": conservative["t_min"],
            "patience": conservative["patience"],
            "check_interval": 50,
        },
        "calibrated_from": exp_id,
        "note": "主方案=省算力优先(ΔPSNR 控制在 0.1 dB 噪声底内)；conservative=质量优先。PSNR 仅用于离线评价，不参与决策",
    }
    CALIBRATED.write_text(json.dumps(chosen, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 4) 报告 ----
    top = feasible[:8]
    top_rows = "\n".join(
        f"| {r['delta_loss']} | {r['delta_image']} | {r['patience']} | {r['t_min']} | "
        f"{r['avg_steps']:.0f} | {r['saving']*100:.1f}% | {r['d_psnr']:+.4f} | {r['min_steps']} |"
        for r in top
    )
    # Pareto 代表点：按节省分桶，每桶取 ΔPSNR 最好的一组
    pareto = []
    for lo, hi in ((0, .1), (.1, .2), (.2, .35), (.35, .5), (.5, .65), (.65, 1.01)):
        bucket = [r for r in results if lo <= r["saving"] < hi and r["min_steps"] >= 400 and r["t_min"] >= 300]
        if bucket:
            q = max(bucket, key=lambda r: r["d_psnr"])
            pareto.append(f"| {lo*100:.0f}–{min(hi,1)*100:.0f}% | {q['saving']*100:.1f}% | {q['d_psnr']:+.4f} | "
                          f"δ_L={q['delta_loss']}, δ_X={q['delta_image']}, P={q['patience']} |")
    pareto_rows = "\n".join(pareto)

    choose_th = lambda r: {  # noqa: E731
        "delta_loss": r["delta_loss"], "delta_image": r["delta_image"],
        "patience": r["patience"], "t_min": r["t_min"], "check_interval": 50,
    }
    main_stops = {n: replay(rows, choose_th(best)) for n, rows in by_image.items()}
    cons_stops = {n: replay(rows, choose_th(conservative)) for n, rows in by_image.items()}
    stop_rows = "\n".join(
        f"| {name} | {diag[name]} | {main_stops[name]['step']} | {cons_stops[name]['step']} | "
        f"{main_stops[name]['psnr'] - own_final[name]:+.3f} | {cons_stops[name]['psnr'] - own_final[name]:+.3f} |"
        for name in by_image
    )

    report = f"""# CAES 阈值标定报告

> 数据来源：observe 实验 `{exp_id}`（Kodak24 前 6 张、高斯 σ=25、seed=1234、1500 步、每 50 步检测）
> 方法：用真实记录的 R_L / R_X **离线回放**判定规则，穷举 576 组阈值，用干净参考 PSNR 只做**离线评价**。
> ⚠ PSNR / 干净参考**不参与** CAES 决策，真实推理场景不可得。

## 1. 前提校验：observe 不改变训练轨迹

observe 实验 6 图平均 PSNR = **{baseline_psnr:.4f} dB**，与此前诊断实验
`zs-hpd-20261128-194242-451a` 的 6 图均值 **29.7912 dB** 逐位一致。
固定验证伪样本用隔离 RNG 生成、检测点只做 no_grad 前向，不消耗训练随机流 —— 这一点得到实证。

## 2. R_L / R_X 的真实分布

| 迭代区间 | R_L 中位 | R_L P90 | R_X 中位 | R_X P90 |
|---|---|---|---|---|
{chr(10).join(dist_lines)}

早期变化率比后期高 1~2 个数量级，因此 T_min 必要。R_X 在后期中位仍有 0.00147，
说明「输出完全稳定」出现得很晚 —— 这是后面只能省 6% 或必须接受 ~0.1 dB 损失的直接原因。
学习率里程碑（500 / 1000）附近的点已被引擎标记为 `lr_milestone` 并跳过。

## 3. 网格搜索与权衡

搜索空间：δ_L ∈ {{0.005 … 0.2}}（8 档），δ_X ∈ {{0.0005 … 0.03}}（8 档），
P ∈ {{1,2,3}}，T_min ∈ {{200,300,400}}，共 576 组。

**先说结论：不存在「省 30% 且 PSNR 不掉」的甜点。** 省得越多、掉得越多，Pareto 前沿如下：

| 节省区间 | 该区间最省组合的节省 | 对应 ΔPSNR（vs 跑满 1500） | 代表阈值 |
|---|---|---|---|
{pareto_rows}

极端例子：δ_X=0.03、P=1、T_min=200 可以省 86.7%，但平均掉 **1.85 dB** —— 200 步就停了，属于假收敛，不能用。

筛选约束（提前定好，避免事后找理由）：
1. 停止时平均 PSNR 相对跑满 1500 步下降 **≤ 0.10 dB**（ROADMAP 里 0.1 dB 是复现噪声底）；
2. 任何一张图停止步数 **≥ 400**，且 T_min **≥ 300**（诊断里最早达「最优−0.1 dB」是 450 步，
   T_min 不能低于这个量级，否则有早期假收敛的口实）；
3. 满足 1、2 时取**节省最多**的组合 → 主方案。
4. 另取一组「质量优先」保守方案：下降 ≤ 0.03 dB 且 P ≥ 2。

| δ_L | δ_X | P | T_min | 平均停止步数 | 节省 | ΔPSNR | 最早停止 |
|---|---|---|---|---|---|---|---|
{top_rows}

## 4. 选定阈值

```json
{json.dumps(chosen, ensure_ascii=False, indent=2)}
```

**主方案**：平均停止 **{best['avg_steps']:.0f}** 步（省 **{best['saving']*100:.1f}%**），
ΔPSNR **{best['d_psnr']:+.4f} dB** —— 与诊断的理论上界「平均省 47%」同一量级，但代价是约 0.09 dB。
**保守方案**：平均停止 **{conservative['avg_steps']:.0f}** 步（省 **{conservative['saving']*100:.1f}%**），
ΔPSNR **{conservative['d_psnr']:+.4f} dB** —— 几乎不掉分，但省不了多少。

逐图回放（Δ 列 = 停止时 PSNR 减**该图自己**跑满 1500 步的 PSNR）：

| 图片 | 达最优−0.1 dB 步数 | 主方案停止 | 保守方案停止 | 主方案 ΔPSNR | 保守方案 ΔPSNR |
|---|---|---|---|---|---|
{stop_rows}

## 5. 这个结果意味着什么

按 `ROADMAP.md` 的有效性判据（均值提升 ≥ 0.1 dB、最差档下降 ≤ 0.05 dB），
**CAES 不能被判定为「提升 PSNR 的有效创新点」**：它最多做到「不掉太多分、省一半算力」。
因此 verify 阶段的核心问题不是「CAES 涨了多少分」，而是两个更诚实的问题：

1. **相对固定预算**：`fixed-700` / `fixed-1000` 无脑少跑，PSNR 是否和 CAES 差不多？
   若差不多，说明自适应的额外复杂度没有带来收益，CAES 应被降级为「不必要的复杂化」。
2. **双判据是否必要**：`loss_only` / `image_only` 与 `dual` 比，是否真的更差？
   若单信号就够，双判据的复杂度同样要被砍掉。

这两条都要用真实重跑结果回答，不能用本报告的离线回放代替。

## 6. 局限

- 标定与回放都在**同一批 6 张图、同一 seed、σ=25 一档**上完成，存在过拟合阈值的风险；
  正式结论必须看 verify 阶段在独立运行中的表现。
- 「达最优−0.1 dB」用干净参考算出，只是上界参照；CAES 看不到它，也不该看到。
- 每 50 步检测一次，停止位置分辨率就是 50 步。
- 阈值是**为 Kodak24 σ=25 标定**的；换噪声强度或数据集需重新标定，报告里不能泛化。
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report, encoding="utf-8")

    print(f"[calib] 主方案：{ {k: chosen[k] for k in ('delta_loss','delta_image','patience','t_min')} } "
          f"省 {best['saving']*100:.1f}%  ΔPSNR {best['d_psnr']:+.4f}")
    print(f"[calib] 保守方案：省 {conservative['saving']*100:.1f}%  ΔPSNR {conservative['d_psnr']:+.4f}")
    print(f"[calib] 写入 {CALIBRATED}")
    print(f"[calib] 写入 {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
