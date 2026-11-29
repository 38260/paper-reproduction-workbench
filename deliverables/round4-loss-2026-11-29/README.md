# 第四轮交付 · 第三轮创新探索：损失函数敏感性分析

> 生成日期：2026-11-29 · 论文：ZS-HPD（CVPR 2026） · 公开仓库：`38260/paper-reproduction-workbench`

## 一句话结论

**不实现自适应权重算法。** 30 组真实实验表明：频谱方向默认权重已接近最优（**情形 A**）；
融合方向按预设门槛落入**情形 C**，但证据只在 σ=10 单档、且三档最佳固定权重恒为默认 B0，
Oracle 潜力是「逐图事后挑最优」的不可实现上界 —— **不宣布自适应有效**。

## 1. 本轮做了什么

按方案分四阶段执行，全程**不提前实现复杂自适应机制、不为了正向结果调整实验条件**：

1. **阶段一 · 源码核查与可配置化**
   - 核实官方 `dual_band_freq_loss()` 低/高频权重为 `0.5 / 1.0`，复现引擎原 `loss = loss_zs + loss_up` 即局部:全局 `1:1`。
   - 新增 `[loss] local_weight / global_weight`；用户方案实验 B 的 alpha/beta 与此对应，**不与已有 `alpha/beta`（低/高频）冲突**。
   - 训练指纹条件性追加 `loss_fusion`，默认 `1.0/1.0` 时历史 hash 逐字节不变（`37` 份历史配置，`0` 变化）。
   - 引擎分项记录 `l_low / l_high / loss_low_weighted / loss_high_weighted / loss_local_weighted / loss_global_weighted` 与局部/全局原始损失。
2. **阶段二 · σ=25 全部 10 组权重配置**（A0–A5 + B1–B4，B0 与 A0 共享 Baseline）
3. **阶段三 · 跨噪声 σ=10 / σ=50 各 10 组**
4. **阶段四 · 结果分析、三份报告、工作台可视化、验收与归档**

统一条件：Kodak24 前 6 张 / CenterCrop 256 / seed=1234 / 1500 iter / 关闭 CAES 与 SDGS；
CNN、采样、优化器、调度、噪声、初始化、评价口径一致；**不使用任何模拟数据**。

## 2. 真实实验结果（平均 PSNR，dB）

| 配置 | σ=10 | σ=25 | σ=50 | 说明 |
|---|---:|---:|---:|---|
| A0（默认 0.5 / 1.0） | **33.7907** | **29.7912** | **26.2877** | 与 B0 同一份 Baseline |
| A1（1.25 / 0.25） | 32.7603 | 29.2737 | 26.0724 | 偏低频 |
| A2（1.00 / 0.50） | 33.5645 | 29.6406 | 26.2122 | |
| A3（0.75 / 0.75） | 33.7958 | 29.7833 | 26.2844 | σ=10 高 0.0051 dB |
| A4（0.25 / 1.25） | 33.3175 | 29.4692 | 25.6570 | 偏高频 |
| A5（0.00 / 1.50） | 14.0867 | 14.4787 | 11.2942 | **去掉低频项后训练崩溃** |
| B0（默认 1:1） | **33.7907** | **29.7912** | **26.2877** | 共享 A0 |
| B1（局部 0 / 全局 2） | 32.9388 | 29.2595 | 25.9015 | |
| B2（0.5 / 1.5） | 33.4906 | 29.7179 | 26.2786 | |
| B3（1.5 / 0.5） | 33.2176 | 29.4661 | 25.7585 | |
| B4（局部 2 / 全局 0） | 31.5883 | 28.5060 | 24.2855 | 去掉全局项损失最大 |

## 3. 情形判定（数据驱动）

| 方向 | 情形 | 最大 Oracle 潜力 | 最佳固定相对默认最大增益 | 跨噪声最佳配置 | 结论 |
|---|---|---:|---:|---|---|
| A · 频谱低/高频权重 | **A** | +0.0620 dB | +0.0051 dB | A0 / A3 | 默认已接近最优，停止该方向 |
| B · 局部/全局融合权重 | **C** | +0.2416 dB | **0.0000 dB** | B0（三档一致） | 按门槛进入 C，但**不能宣布有效** |

**情形 C 的重要限定（已写入报告与界面裁定）**：

- 潜力只集中在 **σ=10 单档**（+0.2416 dB）；σ=25 / 50 仅 +0.0505 / +0.0594 dB，均低于 +0.1 dB 门槛。
- 三档**最佳固定权重恒为默认 B0**，没有任何一个固定权重优于原论文 1:1。
- Oracle 是「每张图事后挑最好权重」的**离线、不可实现上界**；要变成算法，必须能用自监督信号预测逐图最优权重，目前没有证据。
- 因此本轮**不实现复杂自适应机制**，也不把 C 写成「创新点有效」。

## 4. 交付目录

```
deliverables/round4-loss-2026-11-29/
├── README.md                              本说明
├── charts/
│   ├── loss_sensitivity_overview.png       四子图总览（真实数据）
│   └── loss_sensitivity_api.png           经后端图表接口导出的 PNG
└── screenshots/
    ├── loss-page-final.png                 工作台「损失敏感性」页最终首屏
    ├── loss-page-final.seg0..4.png         分段帧采样（整页）
    ├── loss-page-fusion-s10.png            切换到「融合权重 / σ=10」后的首屏
    └── loss-page-fusion-s10.seg0..4.png    切换态分段帧采样
```

仓库内对应产物：

| 类型 | 路径 |
|---|---|
| 实验编排（含断点续跑 / 自动分析同步） | `tools/run_loss_sensitivity.py` |
| 分析引擎（聚合 + 三份报告 + 情形判定） | `tools/analyze_loss_sensitivity.py` |
| 阶段一验收（历史指纹 + GPU 冒烟 + pause/resume） | `tools/verify_loss_weights.py` |
| 通用页面验收（CDP probe + frame sampling） | `tools/verify_page_cdp.mjs` |
| 三份报告 | `papers/ZS-HPD/reports/loss_spectral_report.md`<br>`loss_fusion_report.md`<br>`loss_adaptive_potential.md` |
| 真实结果 / 聚合数据 | `papers/ZS-HPD/reports/loss_sensitivity_results.json`<br>`loss_sensitivity_analysis.json` |
| 图表 | `papers/ZS-HPD/reports/charts/loss_sensitivity.png` / `.svg` |
| 工作台新增页 | `web/static/app.js` → `renderLossSensitivity()`，`web/static/index.html` 导航 |
| 后端接口 | `GET /api/papers/{id}/chart?kind=loss&fmt=png\|svg` |
| 单元测试 | `papers/ZS-HPD/tests/test_loss_weights.py`、`test_loss_analysis.py` |

## 5. 验收记录

| 项目 | 结果 |
|---|---|
| 真实训练实验 | **30 / 30 组完成**，无 failed；总耗时约 1h44m（RTX 5070 Ti Laptop，单图 ~190–230 s） |
| 历史训练指纹兼容性 | 37 份历史配置，本轮改动导致变化 **0** |
| 阶段一 GPU 冒烟 | 3 组（默认 / A5 零低频 / B1 零局部）全部 completed，含 pause → resume |
| 全量单元测试 | `pytest papers/ZS-HPD/tests -q` → **65 passed** |
| 前端语法 | `node --check web/static/app.js` → 通过 |
| Python 语法 | `py_compile` 覆盖 `web/app.py` / `charts.py` / 分析引擎 → 通过 |
| HTTP 接口 | chart png/svg + 5 个报告/结果文件，**全部 200** |
| 页面自检（默认态） | 8 表 / 18 卡 / 4 SVG 图 / 2 图；`30 / 30`、无 NaN / undefined / 占位；**js_errors = []** |
| 页面自检（切换态） | 点击「局部—全局融合权重」+「σ=10」成功；显示情形 C 与 0.2416；**js_errors = []** |
| 视觉复核 | 首屏 + 分段帧人工核对，无遮挡、无单位换行错乱、无异常空白 |

## 6. 遗留与下一步（按优先级）

1. **不进入自适应权重机制**：情形 C 的证据只在单档，且最佳固定恒为默认；直接上复杂机制会重演 CAES 被简单固定策略替代的问题。
2. **先做低成本复核**：σ=10 多 seed（≥3）+ 更多图片，确认逐图最优权重的分散是否稳定；复核必须保留「默认固定权重 1:1」简单对照。
3. **验证可预测性**：若要继续，需证明自监督信号（不使用 PSNR/SSIM/干净图）能预测逐图最优权重，否则 Oracle 上界不可达。
4. 复核失败 → 整体按**情形 A** 收尾，停止该方向。
5. 保留 CAES / SDGS 历史结论，不修改、不覆盖原始 Baseline；McMaster18 外部复核仍不触发。
