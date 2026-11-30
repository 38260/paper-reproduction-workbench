# 论文描述 与 官方实现 差异记录

> 核对对象：
> - 论文正文 `documents/original.pdf`（4.1 节实现细节、3.2–3.4 方法、表 1/6/7）
> - 补充材料 `documents/supplementary.pdf`（Alg.1–3、超参敏感性表 1–4）
> - 官方代码 `upstream/`，commit `e62cefb9d2e57a02021977af8368ef749f5f2b69`（2026-10-30）
>
> 每条差异都标注了代码行号或表格编号，可以直接复核。「本仓库处理」一列说明复现时采用了哪一套口径。

## A. 已证实（代码与论文/补充材料明确不一致）

| # | 条目 | 论文正文 | 补充材料 | 官方代码 | 本仓库处理 | 影响 |
|---|---|---|---|---|---|---|
| A1 | 优化器 | 「we use the Adam [20] optimizer」(4.1) | Alg.3 第 14 行写 *AdamW* | `denoise_syn.py:304` 用 `optim.AdamW`；`denoise_real.py:292` 却用 `optim.Adam` | 跟随代码：合成噪声用 AdamW（`training.optimizer="adamw"`，可切回 adam） | AdamW 解耦权重衰减，但默认 `weight_decay=1e-2`，与 Adam 的 L2 正则并不等价 → 收敛轨迹会有差别，属可感知差异 |
| A2 | 相似度图像块尺寸 l | 7×7（4.1） | 表 2 也是 7×7（泊松） | `config.toml: patch_size = 9`；`config_real.toml: 7` | 标准复现默认用 9（跟随代码）；**泊松 λ=50 一行改用 7**（论文口径，见下 C1 的实测） | 补充材料表 2 显示 7×7 与 9×9 差 0.14~0.19 dB；2026-11-30 配对实测为 +0.13~+0.33 dB，全量 24 张换口径后 +0.1023 dB（29.9745 → 30.0768） |
| A3 | 像素库容量 K | 10（4.1） | 3.5 节 K=10 | `config.toml: M = 8`，且 `denoise_syn.py:277-285` 按噪声强度硬覆盖为 8（σ≥25）/ 4（σ<25） | 跟随代码：8/8/4（`auto_override_by_noise=true`，展开逻辑见 `reproduction/configs.py:resolved_params`） | K 从 10 降到 8/4，样本多样性下降，理论上会掉点。补充材料 Fig.1 显示 K 增大先升后降，K=10 附近是平台 |
| A4 | 高斯采样标准差 σ_G | 10（4.1） | 3.4 节「全场景 15」 | `denoise_syn.py:277-285` 硬覆盖为 15（σ>25）/ 10（σ=25）/ 8（σ<25）；`config.toml: sigma = 15` | 跟随代码的覆盖规则 | 补充材料表 4 显示 σ_G∈[10,30] 时 PSNR 差 0.1~0.7 dB，属弱敏感参数；影响小于 A2/A3 |
| A5 | 频谱掩码形态 | 「binarized mask M_LF，圆内为 1」 (3.4) | 同正文 | `model.py:48` 用 `sigmoid(10·(radius−dist))` 软掩码，带 10 倍陡度的过渡带 | 跟随代码（`loss.mask="soft"`），保留 `hard` 选项 | 软掩码在高频边缘有泄漏，等效频带略宽；影响量级小，但会让「HF 能量占比」与论文描述略有出入 |
| A6 | 频域损失形式 | `L = ‖ŷ⊙M − y⊙M‖₂²`（平方，3.4 式 9） | 同正文 | `model.py:76-78`：`torch.norm(..., p=2) / N` —— **非平方**，且除以像素数 | 跟随代码 | 平方 vs 非平方不是常数倍关系：对误差大的样本，代码版梯度更「温和」，等效于降低了难样本权重。这是 A 组里数值影响最实质的一条 |
| A7 | 随机种子 | 「All experiments were conducted with a fixed random seed」(4.1) | 未提 | **全仓库无任何 `manual_seed` / `np.random.seed`**（grep 结果为空） | 本仓库显式设种子（`experiment.seed`），并写入每条实验记录 | 论文数字无法逐位复现，只能比统计均值。官方脚本每次运行噪声都不同，本身就不满足论文声明的可复现条件 |
| A8 | 无用的配置项 | — | — | `config.toml` 的 `local_search_radius`、`local_sample_ratio`、`epoch.start_epocch`、`training.step_size`、`training.gamma` 全部**从未被读取**（grep 无引用）；LR 里程碑在代码里写死 `[500,1000]`、`gamma=0.5` | 本仓库把这些参数显式化（`scheduler_milestones` / `scheduler_gamma`），并在 UI 中可改；默认值与写死值一致 | 改了 config 却不生效是常见的「伪复现」陷阱，这里明确标注 |

## B. 描述不完整（论文未说明，但代码里有明确做法）

| # | 条目 | 代码行为 | 为什么重要 |
|---|---|---|---|
| B1 | 评价区域 | `denoise_syn.py:84` `CenterCrop(256,256)`；**论文 4.2 节已明确说明**：「All testing images are centrally cropped to 256×256 for standardized evaluation.」 | **两者一致，不构成差异**（早前误记为「论文未说明」，2026-11-28 核对原文后更正） |
| B2 | PSNR 定义 | `10·log10(1/MSE)`，MSE 在 [0,1] 的 RGB 三通道上算 | 与 `skimage.metrics.peak_signal_noise_ratio(data_range=1)` 等价 |
| B3 | SSIM 实现 | 自写 11×11 高斯窗（σ=1.5）、`max_val=1`、逐通道后取均值 | skimage 默认是 7×7 均匀窗，两者可差 0.001~0.01；跨工具比 SSIM 必须同实现 |
| B4 | 交叉损失 | `model.py:13`：`0.5·(SWL(pred_d1,d2) + SWL(pred_d2,d1))` —— 双向对称平均 | 论文 Alg.3 只写「随机取一对」；代码实际每步吃掉两对，梯度噪声更小 |
| B5 | 反向对的使用方式 | `tools.py:62,67` 的 D3/D4 恰好是 D1/D2 的交换；`denoise_syn.py:309` 按 epoch 奇偶交替使用 | 等价于论文说的「用反向对训练」，但不是同时用，而是交替用（每步只前向 2+1 次） |
| B6 | 结果目录行为 | `utils.py:70` `mkdir_and_rename`：同名目录自动加时间戳归档 | 与「历史结果不覆盖」的方向一致，但会无限累积目录，工作台改为每实验独立目录 |
| B7 | 异常处理 | 无 try/except、无 checkpoint、OOM 直接进程退出、CUDA 缓存清理靠 `del`+`empty_cache` | 长实验不可恢复，这是本仓库要补的核心能力 |

## C. 待验证（需要实验才能定性）

| # | 假设 | 验证方式 | 状态 |
|---|---|---|---|
| C1 | A2/A3 是复现差距的主要来源（patch 9 vs 7、K 8 vs 10） | 固定其它条件，跑 patch∈{7,9} × K∈{8,10} 的 2×2 消融 | **A2 已定量（部分完成）**：Kodak24 泊松 λ=50 上，3 张图配对探针（同图同噪声、只改 patch）ΔPSNR +0.189 / +0.131 / +0.326 dB，见 `reports/patch_ab_probe.json`；全量 24 张换 patch 7 后 29.9745 → 30.0768 dB（+0.1023），ΔPSNR 由 −0.1455 收敛到 −0.0432。**A3（K）未做** |
| C2 | A6（平方 vs 非平方）在 σ=50 时影响更大 | 用 `loss.mask`+自定义损失跑对比 | 待做 |
| C3 | A7 的种子差异带来的 PSNR 波动量级 | 同一配置跑 3 个种子，报告均值±标准差 | 待做（需要 3 倍算力） |
| C4 | 论文表 1 与表 7 的 SSIM 不一致是否源于不同评价脚本 | 无法从公开材料判定，只能记录 | 已记录，不可验证 |

## D. 本仓库的复现口径声明

1. **复现对象是官方代码的实际数值行为**，不是论文文字的理想化描述。因此标准配置（`configs/standard_*.toml`）采用官方 `config.toml` 的取值：patch 9、K 8/8/4、σ_G 15/10/8、AdamW、软掩码、非平方频域损失、CenterCrop 256。
2. 论文口径（patch 7、K 10、σ_G 10、硬掩码、平方损失）作为**可切换配置**保留，用于归因实验，不与标准复现结果混在一起报告。
3. 任何一项偏离都会让工作台的对比模块把该实验标记为「条件不可比」，避免把快速验证或改参实验冒充复现结果。
4. 本仓库不修改 `upstream/` 下的任何文件；所有改造都在 `reproduction/` 内完成，二者可以随时 `diff`。
