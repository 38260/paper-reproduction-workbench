# ZS-HPD 复现工作区

**Zero-Shot Image Denoising via Hybrid Prior-Guided Pseudo Sample Generation**（CVPR 2026, pp. 22648–22657）

| 项目 | 内容 |
|---|---|
| 论文原文 | [documents/original.pdf](documents/original.pdf) |
| 中文翻译 | [documents/translated_zh.md](documents/translated_zh.md) |
| 补充材料 | [documents/supplementary.pdf](documents/supplementary.pdf) |
| 阅读笔记 | [documents/reading_notes.md](documents/reading_notes.md) |
| 实现差异 | [documents/implementation_differences.md](documents/implementation_differences.md) |
| 官方代码 | `upstream/`（commit `e62cefb`，2026-10-30，未做任何修改） |
| 数据集 | `datasets/kodak24/`（24 张 768×512 无损 PNG） |
| 论文数值 | `configs/paper_results.json`（抄自 Table 1/2/6，逐条标注出处） |
| 研究路线 | [ROADMAP.md](ROADMAP.md)（阶段划分、创新点有效性判据、McMaster 复核触发条件） |

## 目录

```
papers/ZS-HPD/
├── documents/      论文资料：原文 / 译文 / 附录 / 阅读笔记 / 实现差异
├── upstream/       官方代码（原样归档，只读）
├── reproduction/   自研训练引擎：可配置、可暂停、可断点恢复
│   ├── configs.py       配置加载与训练指纹（含 [caes] 段）
│   ├── caes.py          CAES 判定器：固定验证集 / R_L,R_X 双判据 / 里程碑重置
│   ├── arch.py          网络结构变体：baseline / 空洞卷积 / 通道注意力 / 轻量 U-Net
│   ├── engine.py        训练循环 + checkpoint + 控制信号 + 指标落盘
│   ├── runner.py        进程入口（被工作台以独立进程启动）
│   └── innovations.py   创新点策略开关（默认全部走 paper 分支）
├── configs/        quick_validation / standard_kodak24_s{10,25,50} / paper_results.json
│                   caes_calibrated.json（阈值标定产物）
├── datasets/       Kodak24 + 下载校验脚本
├── experiments/    每次实验一个独立目录（DB 只是索引）
├── reports/        实验报告存档
└── tests/          单元测试 + 真实中断恢复测试 + CAES GPU 集成冒烟
```

## 环境

```bash
# 仓库根目录已带一个隔离环境（Python 3.13 + torch 2.11.0+cu128，适配 RTX 50 系/sm_120）
.venv-zshpd/Scripts/python.exe -c "import torch;print(torch.__version__, torch.cuda.is_available())"
```

从零重建：

```bash
python -m venv .venv-zshpd
.venv-zshpd/Scripts/python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv-zshpd/Scripts/python.exe -m pip install numpy pillow tomli natsort kornia matplotlib fastapi "uvicorn[standard]" pynvml psutil pyyaml pytest
```

8GB 显存配置：默认 `dataset.crop=256`、`training.anchor_processing_batch_size=2048` 即可运行（实测占用见 `reports/`）。
若仍 OOM，按提示依次降低 `anchor_processing_batch_size` → `num_random_candidates_per_anchor`，**不建议**为了跑通而改 `crop`，
因为那会改变评价口径。4GB 显存可参考 `configs/low_vram_4gb_kodak24_s25.toml`（实测峰值 221.4MB）。

## 三种跑法

**1) 官方 Baseline（不改一行官方代码）**

```bash
cd papers/ZS-HPD/upstream
../../.venv-zshpd/Scripts/python.exe denoise_syn.py --config ../configs/upstream_baseline_img01_s25.toml
```

**2) 自研引擎（命令行，可断点恢复）**

```bash
cd E:/Paper
.venv-zshpd/Scripts/python.exe papers/ZS-HPD/reproduction/runner.py \
  --experiment-dir papers/ZS-HPD/experiments/manual-s25 \
  --config papers/ZS-HPD/configs/standard_kodak24_s25.toml   # 需要先转成 config.json
```

实际使用时推荐走工作台（会自动生成 `config.json` 快照、写 state/control/metrics）。

**3) 工作台（推荐）**

```bash
.venv-zshpd/Scripts/python.exe -m uvicorn web.app:app --host 127.0.0.1 --port 8765
# 或双击根目录 start.bat
# 浏览器打开 http://127.0.0.1:8765
```

工作台里可以：配置实验 → 创建并启动 → 暂停/恢复/停止/重试 → 看实时日志与 GPU 曲线 → 看图像对比 → 与论文表对比 → 导出报告。

## 断点恢复机制

- **图片级**：`images.jsonl` 里已完成的图片直接跳过，恢复后从下一张开始。
- **迭代级**：`checkpoints/ckpt_imgNNN_stepMMMMM.pt` 保存 模型/优化器/调度器/全局与 CUDA RNG/像素库引用/已完成步数；
  恢复时从最近的**通过 sha256 校验**的 checkpoint 继续。
- **像素库**：`cache/bank_imgNNN_*.pt` 缓存，建一次即可复用；构建时用 `fork_rng` 隔离随机数，
  不污染训练用的 RNG 流，因此恢复后 `random_noisy` 的抽样序列能接上。
- **CAES 早停状态**：`last_val_loss` / `last_denoised` / `consecutive_hits` / `last_check_step` 一起进 checkpoint，
  断点恢复后连续计数不会丢。
- **暂停**：在迭代边界写 checkpoint 后**进程退出**，GPU 立刻释放；恢复时重新拉起进程。
- **停止**：写 checkpoint 后退出，保留已有结果；「重新运行」会新建实验目录，不覆盖历史。
- **异常**：OOM / 数据缺失 / checkpoint 损坏 / 进程被杀 都会落到 `state.json` 的 `status=failed` + 明确 `error`，
  可从断点重试（最多 3 次自动重试上限，避免死循环）。

真实中断测试：

```bash
.venv-zshpd/Scripts/python.exe papers/ZS-HPD/tests/integration_resume.py --epochs 120 --ckpt 20
```

## 与官方代码的关系（重要）

复现对象是**官方代码的实际数值行为**：patch 9、K 8/8/4、σ_G 15/10/8、AdamW、sigmoid 软掩码、非平方频域损失、CenterCrop 256。
论文文字口径（patch 7、K 10、σ_G 10、二值掩码、平方损失）作为可切换配置保留，用于归因实验。
逐条对照见 [documents/implementation_differences.md](documents/implementation_differences.md)。

## 复现结果

见 `reports/` 下的实验报告，以及工作台「结果与对比」页。快速验证结果不会被计入复现结论。

| 报告 | 内容 |
|---|---|
| `reports/reproduction_report.md` | Kodak24 六档复现汇总（`tools/build_reports.py` 自动生成） |
| `reports/ablation_report.md` | 论文 Table 7 损失消融 12 格矩阵 |
| `reports/innovation3_diagnosis.md` | 固定 1500 步冗余的前置诊断 |
| `reports/caes_threshold_calibration.md` | CAES 阈值标定（576 组离线回放） |
| `reports/innovation3_caes.md` | CAES 实现与验证结论 |
| `reports/arch_comparison.md` | 第四轮 CNN 结构探路（六组真实对照 + 图表） |

## 创新点 ③ CAES（收敛感知自适应早停）

配置在 `[caes]` 段，实现在 `reproduction/caes.py`，引擎集成在 `engine.py`。
**绝不使用 PSNR / SSIM / 干净参考图决策**；只用固定验证伪样本上的自监督量：

- `R_L = |L_t − L_(t−k)| / (|L_(t−k)| + ε)`（固定伪样本上的验证 loss 相对变化率）
- `R_X = mean(|X_t − X_(t−k)|)`（去噪输出平均绝对像素差）
- 停止条件：`R_L < δ_L 且 R_X < δ_X 且 t ≥ T_min`，连续 P 次；LR 里程碑（500/1000）后清空计数并重建基线。

固定验证伪样本用 `fork_rng` 隔离生成一次、全程复用，检测点只做 `no_grad` 前向，不消耗训练 RNG 流 ——
`observe` 模式与基线的 PSNR 逐位一致（实证 29.7912 dB）。

模式：`observe`（只记录不早停）/ `dual` / `loss_only` / `image_only` / `off`。
训练指纹只在 `dual / loss_only / image_only` 时纳入 CAES 参数，保证历史实验断点不失效。

复跑完整验证链（工作台需先在 8765 运行）：

```bash
.venv-zshpd/Scripts/python.exe tools/run_caes_suite.py --stage observe
.venv-zshpd/Scripts/python.exe tools/calibrate_caes.py
.venv-zshpd/Scripts/python.exe tools/run_caes_suite.py --stage verify
.venv-zshpd/Scripts/python.exe tools/build_reports.py
.venv-zshpd/Scripts/python.exe -m pytest papers/ZS-HPD/tests -q
.venv-zshpd/Scripts/python.exe papers/ZS-HPD/tests/integration_caes_smoke.py
```

阈值文件 `configs/caes_calibrated.json` 由标定脚本生成，不要手改后仍当作「已标定」。

## 真实图片：两种跑法，别混淆

| 目的 | 输入 | 是否加噪 | 能否报 PSNR | 入口 |
|---|---|---|---|---|
| 量化评测 / 与论文对齐 | 干净参考图 | **加** σ=25（或其他档） | 能（对干净图算） | `tools/run_arch_suite.py` / 工作台 |
| 真实去噪 | 用户的含噪照片 | **不加** | 不能（无 GT） | `tools/denoise_real_image.py` |

真实去噪对齐官方 `upstream/denoise_real.py` + `config_real.toml`：patch 7 / M 10 /
sigma 20（像素库搜索半径，不是噪声强度）/ Adam lr 5e-4 / MultiStepLR[500,1000] / 1500 步。

```bash
.venv-zshpd/Scripts/python.exe tools/denoise_real_image.py --image test/111.png --out-dir deliverables/real-denoise
```

输出 `input.png` / `denoised.png` / `diff_x6.png` / `result.json`（噪声估计与平均改动）。
**注意**：如果输入本身已经很干净，ZS-HPD 会学成近似恒等映射（实测平均改动约 0.9/255），
这不是失效，而是没有噪声可去；要看去噪能力必须输入真含噪图（高 ISO、暗光、长曝光）。

## 第四轮：CNN 结构探路（`[arch]` 段）

**问题**：原网络是 7 个连续 3×3 卷积（感受野 15）+ 1×1 输出，只靠局部卷积堆叠建模。
在「单图伪样本 + 自监督」条件下，换结构能不能提升去噪？哪些能力是它真正缺的？

**开关**：`[arch] variant = "baseline" | "dilated" | "attention" | "unet"`，实现在 `reproduction/arch.py`。

- `baseline` 直接返回官方 `upstream/model.py` 的 `network`，不复制一份代码，避免两套实现漂移；
- 四个变体都保留官方的输入输出语义（`denoised = noisy − model(noisy)`）与输入残差 `return out + res`；
- 训练指纹规则：`baseline` / 无 `[arch]` 段**不写入** payload，历史断点与 hash 逐字节不变；
  其它变体必须进指纹，禁止跨结构恢复断点。

**统一条件**：Kodak24 前 6 张 / CenterCrop 256 / 高斯 σ=25 / seed=1234 / 1500 步 / 同一采样器与频域损失；
关闭 CAES、SDGS。六组真实实验（A–D 为方案四方向，B2/C2 为追问组）：

| 组 | 结构 | 参数 | 感受野 | PSNR | ΔPSNR | 中位 Δ | SSIM |
|---|---|---|---|---|---|---|---|
| A | baseline（官方 CNN） | 126,195 | 15 | 29.7912 | — | — | 0.8431 |
| B | 第 4 层空洞 d=2 | 126,195 | 17 | 29.7474 | −0.0438 | −0.029 | 0.8419 |
| B2 | 第 3/5 层空洞 d=3 | 126,195 | 23 | 29.6406 | −0.1506 | −0.124 | 0.8400 |
| C | 第 7 层后 SE | 126,825 | 15 | 29.8710 | +0.0798 | +0.017 | 0.8448 |
| C2 | 第 4/7 层 SE | 127,455 | 15 | 29.8306 | +0.0394 | −0.013 | 0.8438 |
| D | 轻量 U-Net 32/64/128 | 231,683 | 多尺度 | 29.1739 | −0.6173 | −0.637 | 0.8161 |

**结论（探路，不是创新点裁定）**：

1. **没有结构达到 +0.1 dB 门槛**，原 CNN 在本任务上已经是「够用」的结构，不替换；
2. **感受野越大越差**（B −0.044 → B2 −0.151，单调下降），说明瓶颈不是感受野；
   单层 d=2 只把 RF 从 15 推到 17，不足以改变结果，而更强设置直接掉点；
3. **注意力的 +0.08 dB 不稳定**：中位仅 +0.017，最大增益来自 kodim05（占正向增益 79%），
   换插 SE 的位置（C2）后均值掉到 +0.039、中位转负 —— 更像个别图波动；
   实测门控（`reports/arch_attention_gates.json`）进一步显示：同一模型跨 6 张图 cos≈0.999、
   std 仅 0.003，而 6 个独立训练模型之间 std 0.071、范围 0.29–0.78 ——
   SE 学到的是**与图像无关的静态通道增益**，不是内容自适应注意力；
   3 seed 复核（`reports/arch_multiseed.md`）也判未通过：ΔPSNR 为 +0.0798 / +0.0827 / −0.0293，
   均值 +0.0444、seed 间 std 0.0638，波动比增益本身还大；
4. **U-Net 是净负担**（−0.617 dB、逐图全负、参数 ×1.84）：两次下采样把高频噪声相位不可逆丢掉，
   而本方法损失以高频项为主，跳连补不回被池化抹掉的细节；
5. 单 seed / 6 图 / 单档噪声，按 ROADMAP 判据只能算探路；负结论方向清楚，但不据此写「创新点失败」。

复跑（工作台需先在 8765 运行）：

```bash
.venv-zshpd/Scripts/python.exe tools/run_arch_suite.py            # A–D
.venv-zshpd/Scripts/python.exe tools/run_arch_suite.py --extensions   # B2/C2
.venv-zshpd/Scripts/python.exe tools/run_arch_suite.py --collect-only # 只重建报告与图表
```

单组 CLI 跑法：`configs/arch_screen_s25.toml` 改 `[arch] variant` 即可。
