# 深度学习顶会论文复现仓库

> 公开仓库：<https://github.com/38260/paper-reproduction-workbench> · 主分支 `main`

一个用于**持续引入、管理、复现**深度学习顶会论文的工作台。第一篇试验论文为 **ZS-HPD（CVPR 2026）**，
已完成从资料归档、环境配置、代码运行到实验管理与结果可视化的完整闭环。

## 设计原则

1. **一篇论文一个独立文件夹**，资料、代码、配置、数据、实验、断点互不干扰。
2. **复用通用能力**：实验管理、任务调度、断点恢复、资源监控、可视化都放在 `platform/`，与具体论文无关。
3. **官方代码只读归档**：`papers/<ID>/upstream/` 保持官方原始文件与 commit，随时可 diff；改造只发生在 `reproduction/`。
4. **只做真实闭环**：没有跑通的实验不写进结论，没有测量到的数字不填进图表，快速验证结果不得冒充复现结果。

## 目录

```
Repository/
├── papers/
│   └── ZS-HPD/                 第一篇论文（完整闭环）
│       ├── paper.yaml          元数据：链接、上游 commit、配置模板、状态
│       ├── documents/          原文 / 中文译稿 / 附录 / 阅读笔记 / 实现差异
│       ├── upstream/           官方代码（原样归档，只读）
│       ├── reproduction/       自研训练引擎（复用官方 model/tools/utils）
│       ├── configs/            快速验证 / 标准复现 / 论文数值
│       ├── datasets/           Kodak24 + 下载校验脚本
│       ├── experiments/        每次实验一个目录（事实来源）
│       ├── checkpoints/ results/ innovations/ reports/ tests/
├── platform/
│   ├── experiment_manager/     实验元数据（SQLite 索引）、生命周期编排、报告与对比规则
│   ├── task_runner/            独立进程启动与存活检测
│   ├── checkpoint_manager/     原子写、sha256 校验、损坏回退
│   ├── resource_monitor/       GPU/CPU 采样（nvml，回退 nvidia-smi）
│   └── visualization/          训练曲线（PNG/SVG/PDF）、残差图、误差热力图、局部放大
├── web/                        FastAPI 后端 + 原生 JS 工作台（无 CDN 依赖）
├── requirements.txt            通用依赖（torch 需按 CUDA 版本另装）
└── .venv-zshpd/                隔离环境（Python 3.13 + torch 2.11 cu128，本地自建，不入库）
```

## 快速开始

### 从 GitHub 克隆（新机器）

```bash
git clone https://github.com/38260/paper-reproduction-workbench.git
cd paper-reproduction-workbench
python -m venv .venv-zshpd
.venv-zshpd/Scripts/python.exe -m pip install -r requirements.txt          # Windows
# 再按 CUDA 版本安装 torch / torchvision（本机实测 cu128）：
.venv-zshpd/Scripts/python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

> 仓库内**不含** Kodak24 数据集、像素库缓存、去噪输出图、checkpoint 权重与 `.venv-zshpd`；
> 数据集按 `papers/ZS-HPD/datasets/README.md` 自行下载，实验目录只保留
> `state.json` / `config.json` / `*.jsonl` 等结构化结果。

**一键启动**（推荐）：

- Windows：双击根目录的 `start.bat`
- Git Bash / macOS / Linux：`./start.sh`

脚本会自动找到 `.venv-zshpd` 里的解释器、检查端口是否已被占用（已占用就直接开浏览器，不会启动第二个实例），然后拉起服务并自动打开 <http://127.0.0.1:8765>。

可选参数：`--port 8770`（换端口）、`--no-browser`（不自动开浏览器）、`--reload`（改前端自动重载）。

手动启动等价于：

```bash
.venv-zshpd/Scripts/python.exe -m uvicorn web.app:app --host 127.0.0.1 --port 8765
```

然后：工作台 → 实验工作台 → 选「标准复现」→ 创建并启动。

命令行跑官方 Baseline：

```bash
cd papers/ZS-HPD/upstream
../../.venv-zshpd/Scripts/python.exe denoise_syn.py --config ../configs/upstream_baseline_img01_s25.toml
```

测试：

```bash
.venv-zshpd/Scripts/python.exe -m pytest papers/ZS-HPD/tests -q
.venv-zshpd/Scripts/python.exe papers/ZS-HPD/tests/integration_resume.py --epochs 120 --ckpt 20
```

## 工作台能力

| 能力 | 实现方式 | 是否真实可用 |
|---|---|---|
| 创建/启动/暂停/恢复/停止/重试/重新运行 | 控制命令写 `control.json`，实验进程在迭代边界响应 | 是（已做真实中断测试） |
| 关闭浏览器不影响实验 | 实验是 `DETACHED_PROCESS` 独立进程，与工作台无父子依赖 | 是 |
| 状态不丢 | 事实来源是实验目录的 `state.json`，SQLite 只是索引，删库可重建 | 是 |
| 实时监控 | metrics/resource 采样 1s 一次写 JSONL，前端 2.5s 轮询 | 是（GPU 数据来自 nvml 实测） |
| 图像对比 | 真实输出的 clean/noisy/denoised + 残差 + 误差热力图 + 局部放大 | 是 |
| 论文对比 | `paper_results.json` 抄录论文表格，差值程序计算，条件不满足则标「不可比」 | 是 |
| 报告导出 | Markdown / JSON / CSV；图表导出 PNG/SVG/PDF | 是 |
| 创新实验 | `[innovation]` / `[caes]` / `[sdgs]` / `[loss]` 独立开关，会改变训练的改动全部纳入训练指纹 | CAES 与 SDGS 均已验证但**未通过有效性判据**，见下方结论表 |
| 损失敏感性可视化 | 独立页「损失敏感性」：权重表、PSNR/SSIM 曲线、跨噪声对比、逐图最优热力图、ΔPSNR、Oracle 对比、局部/全局损失曲线、代表图片对比 | 是（30 组真实实验驱动，无模拟数据） |

## 创新点验证结论（真实结果，非预期收益）

| 创新点 | 状态 | 关键证据 |
|---|---|---|
| ③ CAES 收敛感知自适应早停 | 已验证 · 未通过 | 固定 700 步对照更简单且 PSNR 不低于自适应主方案，见 `papers/ZS-HPD/reports/innovation3_caes.md` |
| ④ SDGS 相似性与多样性引导采样 | 已验证 · 未通过 | 重复率 38.11% → 0%，但 PSNR 由 29.7912 降到 29.4307 / 29.3140 dB，见 `papers/ZS-HPD/reports/sdgs_conclusion.md` |
| ⑤ 损失函数敏感性分析（第三轮） | 已完成 · 含一个待复核信号 | 30 组真实实验覆盖 σ=10/25/50；频谱方向情形 A，融合方向按门槛落入情形 C 但证据仅 σ=10 单档、最佳固定权重恒为默认，不宣布自适应有效，见 `papers/ZS-HPD/reports/loss_adaptive_potential.md` |
| — 网络结构探路（第四轮） | 已完成 · 未通过 | 六组真实实验（同 6 图 / σ=25 / 1500 步）：空洞卷积 −0.0438 → −0.1506（RF 越大越差）、SE 注意力 +0.0798（中位仅 +0.017）、轻量 U-Net −0.6173（逐图全负）；A vs C 的 3 seed 复核均值 +0.0444、std 0.0638、一个 seed 转负，判未通过。见 `arch_comparison.md` / `arch_multiseed.md` |

**编号口径（唯一权威表见 `papers/ZS-HPD/reports/innovation_index.md`）**：「动态早停」是
③ CAES 的早期命名（I3 / legacy `dynamic`），与「自适应早停」为同一项，**已合并、不单列**；
① 自适应频谱加权、② 内容自适应采样只有配置接口、无训练记录，状态是「未验证」而非「未通过」；
⑤ 与 9 组消融均不计入创新尝试统计。真正落地验证的创新尝试只有 **③ CAES** 与 **④ SDGS** 两项。

前两者均为**负面结果**，已如实归档；工作台「创新与消融」页的裁定由真实结果数据驱动，不写死结论。

**第四轮（CNN 架构探路，分支 `exp/cnn-arch`）**：不预设「更大更深更好」，而是同条件对照四个方向
（空洞卷积 / 通道注意力 / 多尺度 U-Net / 官方 CNN），另加两个追问组排除「改动太弱」的解释。
结论是**结构不是这个任务的瓶颈**：唯一正向的注意力也只 +0.08 dB 且集中在单张图，
U-Net 明确掉 0.62 dB。方法学意义大于分数——后续创新都在 baseline 结构上做，
不再把「换 backbone」当改进方向。
SDGS 第一轮按「源码诊断 → 量化 → 最小修复 → 简单对照」推进，未进入相似度加权采样与空间多样性。

**第三轮（损失函数敏感性分析）**：不先提复杂算法，而是用 30 组统一条件的真实实验回答「原论文固定权重是否够好 / 不同噪声与图片的最佳权重是否不同 / 是否存在自适应空间」。

- **频谱方向：情形 A（停止）**。默认 0.5 / 1.0 在三档噪声下均最优或并列最优（最大增益仅 +0.0051 dB）；把低频权重降到 0 会使 PSNR 崩到 11～14 dB，说明低频项不可省。
- **融合方向：按预设门槛落入情形 C，但不能宣布有效**。σ=10 的逐图 Oracle 潜力为 +0.2416 dB，σ=25 / 50 仅 +0.0505 / +0.0594 dB；三档最佳固定权重**恒为默认 B0（1:1）**、相对默认增益 0 dB。潜力完全来自「逐图事后挑最优」这一不可实现的上界。
- **结论**：本轮不实现自适应权重算法；下一阶段须先多 seed / 更多图片复核 σ=10 的逐图差异，并保留「默认固定权重 1:1」简单对照（CAES 教训），验证自监督信号能否预测逐图最优权重。

重算报告与工作台数据源：

```bash
.venv-zshpd/Scripts/python.exe tools/analyze_loss_sensitivity.py
```

三份报告位于 `papers/ZS-HPD/reports/loss_*_report.md` 与 `loss_adaptive_potential.md`；
工作台「损失敏感性」页全部数值来自 `loss_sensitivity_analysis.json`，**不含模拟数据**。

## 新增一篇论文

1. 建 `papers/<ID>/`，把原文、附录放 `documents/`，官方代码放 `upstream/`（保留 commit）。
2. 写 `paper.yaml`：id、标题、链接、`upstream.commit`、`config_templates`、`dataset_dir`、`paper_results`。
3. 在 `reproduction/` 里实现该论文的 `engine.py` + `runner.py`（可直接复用 `platform/` 的 checkpoint、采样、可视化）。
4. 把论文表格抄成 `configs/paper_results.json`，注明表号与页码。
5. 工作台会自动扫到这篇论文，不需要改前端。

## 环境与硬件（本机实测）

见工作台首页「运行环境」面板，或 `GET /api/system`。

## 已知限制

- 已复现 Kodak24 全部 6 档（高斯 σ=10/25/50、泊松 λ=50/25/10），见 `papers/ZS-HPD/reports/reproduction_report.md`；
  McMaster18 / SIDD / PolyU / FMD 按 `papers/ZS-HPD/ROADMAP.md` 明确不做，除非创新点验证通过后再做一次 σ=25 外部复核。
- 论文表 1 与表 7 的 SSIM 自相矛盾，本仓库以表 1 为对比基准（已在 `paper_results.json` 中记录）。
- 单 seed 复现，未做多 seed 方差统计，因此「差值」只代表一次运行，不能当作显著性结论。
- **泊松 λ=50 一行的口径与其余五行不同**：该行按论文 4.1 节声明的 `patch 7×7` 运行，其余沿用官方
  `config.toml` 的 `9×9`。两条完整记录都保留（patch 9 → 29.9745 dB，patch 7 → 30.0768 dB，论文 30.12），
  差额归因见 `papers/ZS-HPD/reports/patch_ab_probe.json` 与 `documents/implementation_differences.md` A2。
- 本仓库为公开研究归档；`papers/ZS-HPD/documents/` 内论文原文与补充材料版权归原作者及 CVF 所有，中文译稿与阅读笔记仅供学习研究使用。
