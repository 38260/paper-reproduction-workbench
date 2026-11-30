"""生成创新点 X 的三张图（交付用，300 dpi）。"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["font.size"] = 10

OUT = Path("deliverables/x_figures")
OUT.mkdir(parents=True, exist_ok=True)

BANDS = np.arange(8)
ENERGY_RATIO = [0.999, 0.906, 0.788, 0.653, 0.539, 0.457, 0.431, 0.470]
TARGET_SNR = [499.5, 1.166, 0.2136, 0.0703, 0.0200, 0.00489, 0.000947, 0.00066]

# ---------------- 图 1：频域诊断 ----------------
fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=300)
ax.plot(BANDS, ENERGY_RATIO, "o-", color="#185FA5", lw=2, ms=5,
        label="输出高频能量保留比（denoised / clean）")
ax.set_xlabel("径向频带（0 = 最低频，7 = 最高频）")
ax.set_ylabel("能量保留比", color="#185FA5")
ax.tick_params(axis="y", labelcolor="#185FA5")
ax.set_ylim(0, 1.15)
ax.set_xticks(BANDS)
ax.axhline(1.0, color="#B4B2A9", ls=":", lw=1)

ax2 = ax.twinx()
ax2.spines["right"].set_visible(True)
ax2.semilogy(BANDS, TARGET_SNR, "s--", color="#E24B4A", lw=1.8, ms=5,
             label="伪样本目标信噪比")
ax2.set_ylabel("目标频带信噪比（对数）", color="#E24B4A")
ax2.tick_params(axis="y", labelcolor="#E24B4A")
ax2.axhline(1.0, color="#E24B4A", ls=":", lw=1)
ax2.annotate("信号主导", xy=(0.15, 200), color="#444441", fontsize=9)
ax2.annotate("噪声主导", xy=(5.2, 0.02), color="#444441", fontsize=9)

h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=False, fontsize=9)
ax.set_title("N2N 伪样本目标在频域上逐带失去信号", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "fig1_frequency_diagnosis.png", bbox_inches="tight")
plt.close(fig)

# ---------------- 图 2：各方案效果对比 ----------------
methods = [
    ("单次训练延长至 4500 步", -1.315),
    ("摊薄预算 3×500 步共识", -0.456),
    ("推理端 TTA ×8", -0.255),
    ("同一 run 内快照集成", -0.003),
    ("多轮共识 K=3", 0.183),
    ("共识 K=3 + 高频增益", 0.255),
]
fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=300)
labels = [m[0] for m in methods]
vals = [m[1] for m in methods]
colors = ["#E24B4A" if v < 0 else "#185FA5" for v in vals]
y = np.arange(len(vals))
ax.barh(y, vals, color=colors, height=0.6)
ax.set_yticks(y)
ax.set_yticklabels(labels)
ax.axvline(0, color="#2C2C2A", lw=1)
for yi, v in zip(y, vals):
    ax.text(v + (0.03 if v >= 0 else -0.03), yi, f"{v:+.3f}",
            va="center", ha="left" if v >= 0 else "right", fontsize=9)
ax.set_xlabel("ΔPSNR（Kodak24 σ=25，6 图，相对单次训练）")
ax.set_xlim(-1.55, 0.55)
ax.set_title("只有「多轮共识」与「高频增益」带来正向提升", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "fig2_method_comparison.png", bbox_inches="tight")
plt.close(fig)

# ---------------- 图 3：24 张逐图收益 ----------------
import csv as _csv

rows = list(_csv.DictReader(open("papers/ZS-HPD/reports/_consensus_full/per_image.csv", encoding="utf-8")))
names = [r["img"].replace("kodim", "").replace(".png", "") for r in rows]
cons = [float(r["d_cons"]) for r in rows]
cons_gain = [float(r["d_cons_gain"]) for r in rows]

fig, ax = plt.subplots(figsize=(7.4, 3.5), dpi=300)
x = np.arange(len(rows))
ax.plot(x, cons, "o-", color="#85B7EB", lw=1.8, ms=4, label="多轮共识 K=3")
ax.plot(x, cons_gain, "s-", color="#185FA5", lw=2, ms=4, label="共识 + 高频增益 g=1.05")
ax.axhline(0.1, color="#E24B4A", ls="--", lw=1)
ax.text(0.3, 0.115, "判据门槛 +0.1 dB", color="#E24B4A", fontsize=9)
ax.axhline(0, color="#2C2C2A", lw=1)
ax.set_xticks(x[::2])
ax.set_xticklabels(names[::2], fontsize=8)
ax.set_xlabel("Kodak24 图像编号")
ax.set_ylabel("ΔPSNR")
ax.set_ylim(0, 0.55)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title("24 张全部为正：共识最差 +0.094，加增益后最差 +0.156", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "fig3_per_image.png", bbox_inches="tight")
plt.close(fig)
print("已生成：")
for p in sorted(OUT.glob("*.png")):
    print(" ", p, f"{p.stat().st_size/1024:.0f} KB")
