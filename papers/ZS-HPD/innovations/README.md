# 创新实验入口

三个候选方向（详见 `reproduction/innovations.py` 与工作台「创新与消融」页）：

| 编号 | 方向 | 配置开关 | 当前状态 |
|---|---|---|---|
| I1 → ① | 自适应频谱加权损失 | `[innovation] spectral_weight = "adaptive"` | 仅配置接口，**未跑实验 · 未验证** |
| I2 → ② | 内容自适应全局采样 | `[innovation] global_sampling = "content_adaptive"` | 接口预留（σ_G 已是逐图可配），逐像素自适应未实现 |
| I3 → ③ | 基于收敛状态的动态早停（现名 **CAES 收敛感知自适应早停**） | `[caes] enabled = true`（旧 `[innovation] early_stop` 已废弃） | **已实现并验证 · 未通过**，见 `reports/innovation3_caes.md` |

> **编号去重（2026-11-29）**：`I3 / 动态早停` 与 `③ / 自适应早停 / CAES` 是同一项工作，
> `reproduction/innovations.py` 中的 `dynamic` 分支已标注 `[legacy] ... 已被 CAES 取代`。
> 不得把二者并列为两个创新尝试，否则一次失败会被记成两次。
> 另有 **④ SDGS**（已验证 · 未通过）与「⑤ 损失函数敏感性分析」（探路，不计入创新尝试）。
> **唯一权威编号表见 `reports/innovation_index.md`**，本文件只保留早期 I1/I2/I3 的历史映射。

## 实验纪律

1. Baseline 未完成标准复现前，不开跑创新实验（工作台会提示）。
2. 创新实验与 Baseline 必须共用：同一数据子集、同一噪声强度、同一迭代预算、同一评价脚本。
3. 任何结果先看是否「条件可比」，再看指标；不可比的一律不进结论。
4. 三个创新点的消融顺序：单点 → 两两组合 → 全量，避免一次性改多处导致无法归因。

## 记录格式

每次创新实验在 `innovations/<编号>/` 下留：配置快照、与 Baseline 的对照表、结论（有效 / 无效 / 待定）。
当前为空，等 Baseline 的多噪声强度结果齐了再开始。
