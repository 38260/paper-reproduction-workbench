"""A vs C 的 3-seed 复核（真实实验，回答「+0.08 dB 是不是稳定收益」）。

单 seed 的 +0.0798 dB 不足以判定，按 ROADMAP 阶段 2 的判据补到 3 个 seed：
A（官方 CNN）与 C（SE@7）各跑 seed = 1234 / 2345 / 3456，其余条件完全不变
（Kodak24 前 6 张 / CenterCrop 256 / σ=25 / 1500 步 / 同损失与采样器 / CAES+SDGS 关）。

seed=1234 的两组复用分支里已有的 `arch-A-s25-6img` / `arch-C-s25-6img`，
只新跑 2345 / 3456 共 4 组（每组约 3 分钟）。

判定口径（与 ROADMAP 一致，不事后改门槛）：
  * 3 seed 的配对 ΔPSNR 均值 ≥ +0.1 dB；
  * 且没有 seed 出现 > 0.05 dB 的下降；
  * 任一不满足 → 判定「本条件下无效」，C 不进论文主线。

用法（需工作台在 8765 运行）：
  .venv-zshpd/Scripts/python.exe tools/run_arch_multiseed.py --dry-run
  .venv-zshpd/Scripts/python.exe tools/run_arch_multiseed.py
  .venv-zshpd/Scripts/python.exe tools/run_arch_multiseed.py --collect-only
"""
from __future__ import annotations

import argparse
import json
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
REPORT_DIR = ROOT / "papers" / "ZS-HPD" / "reports"
OUT_JSON = REPORT_DIR / "arch_multiseed.json"
OUT_MD = REPORT_DIR / "arch_multiseed.md"

SEEDS = [1234, 2345, 3456]
VARIANTS = [
    ("A", "baseline", {}, "官方 CNN"),
    ("C", "attention", {"attention_positions": [7], "attention_reduction": 8}, "CNN + SE@7"),
]
# seed=1234 复用分支已有实验（同条件），避免重复训练
REUSE = {("A", 1234): "arch-A-s25-6img", ("C", 1234): "arch-C-s25-6img"}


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
        raise RuntimeError(f"{method} {path} -> HTTP {exc.code}: {exc.read().decode('utf-8')}") from exc


def _health() -> None:
    try:
        out = _req("GET", "/api/health")
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"工作台未启动或不可达：{exc}\n请先运行 start.bat / start.sh") from exc
    print(f"[ms] 工作台在线：{out}", flush=True)


def base_overrides(seed: int) -> dict:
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
        "checkpoint": {"interval": 100, "keep_last": 2},
        "innovation": {"spectral_weight": "paper", "global_sampling": "paper", "early_stop": False},
        "caes": {"enabled": False},
        "sdgs": {"enabled": False},
        "arch": {"variant": "baseline"},
    }


def name_of(tag: str, seed: int) -> str:
    return REUSE.get((tag, seed)) or f"archms-{tag}-seed{seed}-6img"


def spec_of(tag: str, variant: str, arch_extra: dict, seed: int, desc: str) -> dict:
    return {
        "paper_id": PAPER_ID,
        "mode": "quick",
        "name": name_of(tag, seed),
        "purpose": f"多 seed 复核 {tag}（{desc}）seed={seed}",
        "seed": seed,
        "overrides": {**base_overrides(seed), "arch": {"variant": variant, **arch_extra}},
    }


def find_experiment(name: str) -> dict | None:
    rows = _req("GET", f"/api/experiments?paper_id={PAPER_ID}&limit=300")
    hits = [e for e in rows if e.get("name") == name]
    hits.sort(key=lambda e: str(e.get("created_at") or ""))
    return hits[-1] if hits else None


def wait(exp_id: str, timeout_s: int = 1800) -> dict:
    t0, last = time.time(), ""
    while time.time() - t0 < timeout_s:
        try:
            exp = _req("GET", f"/api/experiments/{exp_id}")
        except Exception as exc:  # noqa: BLE001
            print(f"[ms]   轮询失败（进程独立，不影响）：{exc}", flush=True)
            time.sleep(5)
            continue
        msg = f"{exp.get('status')} step={exp.get('current_step')}"
        if msg != last:
            print(f"[ms]   {exp_id}: {msg}", flush=True)
            last = msg
        if exp.get("status") in ("completed", "failed", "stopped", "paused"):
            return exp
        time.sleep(5)
    raise TimeoutError(exp_id)


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def summarize(exp: dict, tag: str, seed: int) -> dict:
    d = Path(exp["dir"])
    st = json.loads((d / "state.json").read_text(encoding="utf-8"))
    images = _jsonl(d / "images.jsonl")
    s = st.get("summary") or {}
    return {
        "tag": tag,
        "seed": seed,
        "id": exp["id"],
        "name": exp.get("name"),
        "status": st.get("status"),
        "psnr": s.get("avg_psnr_final"),
        "ssim": s.get("avg_ssim_final"),
        "params": s.get("params"),
        "peak_mem_mb": s.get("peak_mem_mb"),
        "total_time_s": s.get("total_time_s"),
        "per_image": [{"name": r["name"], "psnr": r["psnr_final"], "ssim": r["ssim_final"]} for r in images],
    }


def collect() -> list[dict]:
    out = []
    for tag, variant, extra, desc in VARIANTS:
        for seed in SEEDS:
            exp = find_experiment(name_of(tag, seed))
            if not exp:
                print(f"[ms] 缺少 {tag} seed={seed}（{name_of(tag, seed)}）", flush=True)
                continue
            out.append(summarize(exp, tag, seed))
    return out


def analyze(rows: list[dict]) -> dict:
    by = {(r["tag"], r["seed"]): r for r in rows}
    pairs = []
    for seed in SEEDS:
        a, c = by.get(("A", seed)), by.get(("C", seed))
        if not (a and c and a["psnr"] and c["psnr"]):
            continue
        pairs.append({
            "seed": seed,
            "A": a["psnr"],
            "C": c["psnr"],
            "d_psnr": round(c["psnr"] - a["psnr"], 4),
            "A_ssim": a["ssim"],
            "C_ssim": c["ssim"],
            "d_ssim": round((c["ssim"] or 0) - (a["ssim"] or 0), 4),
            "C_id": c["id"],
            "A_id": a["id"],
        })
    if not pairs:
        return {"pairs": [], "n": 0}

    deltas = [p["d_psnr"] for p in pairs]
    mean_d = statistics.mean(deltas)
    std_d = statistics.stdev(deltas) if len(deltas) > 1 else 0.0
    a_psnr = [p["A"] for p in pairs]
    c_psnr = [p["C"] for p in pairs]
    # 判据：均值 ≥ +0.1，且没有 seed 掉超过 0.05
    passed = mean_d >= 0.1 and min(deltas) >= -0.05
    return {
        "pairs": pairs,
        "n": len(pairs),
        "mean_d_psnr": round(mean_d, 4),
        "std_d_psnr": round(std_d, 4),
        "min_d_psnr": round(min(deltas), 4),
        "max_d_psnr": round(max(deltas), 4),
        "mean_A_psnr": round(statistics.mean(a_psnr), 4),
        "std_A_psnr": round(statistics.stdev(a_psnr), 4) if len(a_psnr) > 1 else 0.0,
        "mean_C_psnr": round(statistics.mean(c_psnr), 4),
        "std_C_psnr": round(statistics.stdev(c_psnr), 4) if len(c_psnr) > 1 else 0.0,
        "pass_threshold": passed,
        "threshold": {"mean_min": 0.1, "worst_drop": -0.05},
    }


def render(payload: dict) -> str:
    a = payload["analysis"]
    L = []
    L.append("# A vs C 的 3-seed 复核（真实实验）")
    L.append("")
    L.append(f"> 生成时间：{payload['generated_at']} · 数据：`reports/arch_multiseed.json`；"
             "条件：Kodak24 前 6 张 / σ=25 / 1500 步 / CAES+SDGS 关；seed ∈ {1234, 2345, 3456}")
    L.append("")
    L.append("## 结论先行")
    L.append("")
    if not a["pairs"]:
        L.append("- 数据不全，暂不结论。")
    else:
        verdict = "**通过**" if a["pass_threshold"] else "**未通过**"
        L.append(
            f"- 3 seed 配对 ΔPSNR 均值 **{a['mean_d_psnr']:+.4f} dB**（seed 间 std {a['std_d_psnr']:.4f}，"
            f"范围 {a['min_d_psnr']:+.4f} ~ {a['max_d_psnr']:+.4f}）。"
        )
        L.append(
            f"- 判据：均值 ≥ +0.1 dB 且没有 seed 掉超 0.05 dB → {verdict}。"
        )
        L.append(
            f"- A 三个 seed：{a['mean_A_psnr']:.4f} ± {a['std_A_psnr']:.4f} dB；"
            f"C：{a['mean_C_psnr']:.4f} ± {a['std_C_psnr']:.4f} dB。"
        )
        L.append(
            "- 解读：seed 之间 A 自身就有 "
            f"{a['std_A_psnr']:.4f} dB 的波动，"
            f"C 相对 A 的增益是 {a['mean_d_psnr']:+.4f} dB、"
            f"波动 {a['std_d_psnr']:.4f} dB —— "
            + ("增益大于 seed 噪声，值得继续。" if (a["pass_threshold"]) else
               "增益没有稳定超过 seed 噪声，不能算改进。")
        )
    L.append("")
    L.append("## 配对明细")
    L.append("")
    L.append("| seed | A PSNR | C PSNR | ΔPSNR | A SSIM | C SSIM | ΔSSIM |")
    L.append("|---|---|---|---|---|---|---|")
    for p in a["pairs"]:
        L.append(
            f"| {p['seed']} | {p['A']:.4f} | {p['C']:.4f} | {p['d_psnr']:+.4f} | "
            f"{p['A_ssim']:.4f} | {p['C_ssim']:.4f} | {p['d_ssim']:+.4f} |"
        )
    L.append("")
    L.append("## 判读")
    L.append("")
    L.append("1. **配对比较**：同一 seed 下 A 与 C 看到完全相同的噪声序列与训练步数，"
             "Δ 可直接相减；不同 seed 的绝对 PSNR 不可横向比较。")
    L.append("2. **seed 波动是分母**：若 A 自身跨 seed 波动就有 0.03–0.05 dB，"
             "而 C 的增益只有 0.08 dB，那这个增益的可信度就取决于它能否在三个 seed 上同号。")
    L.append("3. **不改判据**：门槛（均值 ≥0.1、最差 ≥−0.05）在看结果之前定好，"
             "结果不达标就写不达标。")
    L.append("")
    L.append("## 复跑")
    L.append("")
    L.append("```bash")
    L.append(".venv-zshpd/Scripts/python.exe tools/run_arch_multiseed.py            # 跑缺的组")
    L.append(".venv-zshpd/Scripts/python.exe tools/run_arch_multiseed.py --collect-only")
    L.append("```")
    L.append("")
    return "\n".join(L)


def plot(payload: dict) -> None:
    try:
        if str(ROOT / "platform") not in sys.path:
            sys.path.insert(0, str(ROOT / "platform"))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        a = payload["analysis"]
        if not a["pairs"]:
            return
        seeds = [str(p["seed"]) for p in a["pairs"]]
        d = [p["d_psnr"] for p in a["pairs"]]
        fig, ax = plt.subplots(figsize=(6.4, 3.4), constrained_layout=True)
        ax.bar(seeds, d, color="#0f9b8e", width=0.55)
        ax.axhline(0, color="#5a6472", linewidth=0.9)
        ax.axhline(0.1, color="#c0392b", linestyle="--", linewidth=1.0)
        ax.text(len(seeds) - 0.5, 0.1, "+0.1 dB 门槛", ha="right", va="bottom", fontsize=7.5, color="#c0392b")
        ax.axhline(a["mean_d_psnr"], color="#2f6fed", linewidth=1.2, linestyle=":")
        ax.text(-0.42, a["mean_d_psnr"], f"3-seed 均值 {a['mean_d_psnr']:+.3f}", fontsize=8,
                color="#2f6fed", va="bottom", ha="left",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.0})
        for i, v in enumerate(d):
            ax.text(i, v + (0.005 if v >= 0 else -0.012), f"{v:+.3f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=9)
        ax.set_ylim(min(min(d), 0) - 0.03, max(max(d), 0.1) + 0.03)
        ax.set_xlim(-0.6, len(seeds) - 0.4)
        ax.set_xlabel("seed", fontsize=9, color="#5a6472")
        ax.set_ylabel("ΔPSNR (C − A, dB)", fontsize=9, color="#5a6472")
        ax.grid(True, axis="y", linestyle=":", linewidth=0.8, color="#dfe3e8")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title("C（SE@7）相对 A 的逐 seed 增益", fontsize=11, loc="left")
        out = REPORT_DIR / "charts" / "arch_multiseed.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"[ms] 图表：{out}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[ms] 图表失败（不影响报告）：{exc}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--collect-only", action="store_true")
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args()

    _health()
    if args.dry_run:
        for tag, variant, extra, desc in VARIANTS:
            for seed in SEEDS:
                print(f"[ms] {name_of(tag, seed)}  arch={variant} seed={seed}", flush=True)
        return 0
    if not args.collect_only:
        for tag, variant, extra, desc in VARIANTS:
            for seed in SEEDS:
                name = name_of(tag, seed)
                exp = find_experiment(name)
                if exp and exp.get("status") == "completed":
                    print(f"[ms] 复用已完成 {name}（{exp['id']}）", flush=True)
                    continue
                spec = spec_of(tag, variant, extra, seed, desc)
                print(f"[ms] 创建 {name}", flush=True)
                if exp and exp.get("status") in ("failed", "stopped", "paused"):
                    _req("POST", f"/api/experiments/{exp['id']}/resume", {})
                    exp_id = exp["id"]
                else:
                    exp_id = _req("POST", "/api/experiments", spec)["id"]
                    _req("POST", f"/api/experiments/{exp_id}/start", {})
                print(f"[ms]   -> {exp_id}", flush=True)
                fin = wait(exp_id, timeout_s=args.timeout)
                print(f"[ms]   {name} 结束：{fin.get('status')}", flush=True)

    rows = collect()
    payload = {
        "paper_id": PAPER_ID,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seeds": SEEDS,
        "conditions": {
            "dataset": "Kodak24 前 6 张",
            "crop": 256,
            "noise": "gaussian σ=25",
            "max_epoch": 1500,
            "optimizer": "AdamW + MultiStepLR(500,1000)",
            "loss": "alpha=0.5 / beta=1.0，局部:全局=1:1",
            "caes": "off",
            "sdgs": "off",
        },
        "runs": rows,
        "analysis": analyze(rows),
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_MD.write_text(render(payload), encoding="utf-8")
    print(f"[ms] 报告：{OUT_MD}", flush=True)
    plot(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
