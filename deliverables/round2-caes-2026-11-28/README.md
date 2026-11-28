# 第二轮交付：CAES 创新点验证（2026-11-28）

> **一句话结论：CAES 机制完整实现并跑通，但作为创新点被自己的对照实验证伪。**
> 省 50.4% 时间、掉 0.098 dB；`fixed700` 无脑少跑反而更简单、PSNR 高 0.015 dB。
> 按 `ROADMAP.md` 有效性判据判定为「本条件下无效 / 不必要的复杂化」，不做选择性汇报。

## 本轮做了什么

| 阶段 | 产物 |
|---|---|
| 前置诊断 | `reports/innovation3_diagnosis.md`（固定 1500 步存在冗余，平均可省约 47%） |
| 机制实现 | `reproduction/caes.py` + `engine.py`：固定验证伪样本、R_L/R_X 双判据、T_min/P 防抖、LR 里程碑重置、早停状态进 checkpoint |
| 阈值标定 | `reports/caes_threshold_calibration.md` + `configs/caes_calibrated.json`（576 组离线回放） |
| 真实验证 | 7 组实验：observe + dual / dual-conservative / loss_only / image_only / fixed700 / fixed1000 |
| 最终结论 | `reports/innovation3_caes.md` |
| 附带补齐 | `reports/reproduction_report.md`、`reports/ablation_report.md`、前端 CAES 可视化、42 项单测、GPU 集成冒烟 |

## 关键数字（Kodak24 前 6 张，σ=25，seed=1234）

| 实验 | PSNR | 平均步数 | 总耗时 | ΔPSNR | 省时 |
|---|---|---|---|---|---|
| Baseline 1500 | 29.7912 | 1500 | 153.1s | — | — |
| CAES 主方案 dual | 29.6931 | 666.7 | 75.9s | −0.0981 | 50.4% |
| CAES 保守 dual | 29.7753 | 1408.3 | 177.7s | −0.0159 | −16.1%（更慢） |
| loss_only | 29.2183 | 416.7 | 49.3s | −0.5729 | 67.8% |
| image_only | 29.6931 | 666.7 | 81.9s | −0.0981 | 46.5% |
| **fixed700（证伪对照）** | **29.7081** | 700 | 83.5s | −0.0831 | 45.5% |
| fixed1000 | 29.7811 | 1000 | 118.3s | −0.0101 | 22.7% |

**最致命的发现**：CAES 逐图停止步数 `[650,650,650,650,600,800]` 几乎无差异，
而诊断的理想步数是 `[700,700,1150,950,450,850]` —— 自监督信号没有区分图像难度，
自适应退化成「统一 650 步停」，所以 `fixed700` 当然一样好。

## 目录

```
round2-caes-2026-11-28/
├── README.md                 本文件
├── charts/
│   ├── caes_observe.png      R_L / R_X 变化率 + 逐图步数（observe 实验，离线导出）
│   ├── caes_observe.svg      同图矢量版
│   └── caes_dual_api.png     由 GET /api/experiments/{id}/chart?kind=caes&fmt=png 导出的主方案图（接口验收产物）
└── screenshots/
    ├── innovation-final.png       创新与消融页首屏（最终数据状态，含「已验证 · 未通过」裁定）
    ├── innovation-final-full.png  长视口：曲线 / 逐图步数 / 散点 / 验证组结果表 / 消融计划
    ├── innovation-mid.png         验证中途状态的旧截图（保留用于对照）
    └── innovation-full-mid.png    同上，长视口版
```

正式报告与原始数据在仓库内（未复制进本目录，避免重复）：

- `papers/ZS-HPD/reports/innovation3_caes.md` — 主报告
- `papers/ZS-HPD/reports/caes_threshold_calibration.md` — 阈值标定
- `papers/ZS-HPD/reports/innovation3_diagnosis.md` — 前置诊断
- `papers/ZS-HPD/reports/reproduction_report.md` — 六档复现汇总
- `papers/ZS-HPD/reports/ablation_report.md` — 表 7 消融汇总
- `papers/ZS-HPD/reports/caes_{observe,verify}_results.json` — 实验汇总 JSON
- `papers/ZS-HPD/experiments/zs-hpd-2026*/` — 原始 `metrics.jsonl` / `images.jsonl` / `state.json`

## 最终验收（本轮收尾）

| 验收项 | 结果 |
|---|---|
| 工作台服务 | `GET /api/health` → 200（`{"ok":true}`） |
| CAES 实验 | 7 组全部 `completed`：observe + dual / dual-conservative / loss_only / image_only / fixed700 / fixed1000 |
| 新增图表接口 | `GET /api/experiments/{id}/chart?kind=caes&fmt=png\|svg` → 200，PNG 魔数与 SVG XML 头校验通过 |
| 接口回归 | overview / metrics / images / events / metrics 图 → 全部 200 |
| 语法检查 | `node --check web/static/app.js`、`py_compile` 后端模块 → 通过；`pytest` 42 项通过 |
| 页面自检 | 无 `NaN` / `undefined` / 破图；裁定「已验证 · 未通过」由 `fixed700 ≥ dual` 的真实 PSNR 动态判定，与报告一致 |

> 界面此前显示「已运行 · 待判定」，本轮已改为**数据驱动裁定**（读取 `images.jsonl` 的
> `psnr_final` 比较 fixed700 与 dual），并在结果表下补结论链接，避免界面与报告结论冲突。

## 复跑命令

```bash
.venv-zshpd/Scripts/python.exe tools/run_caes_suite.py --stage observe
.venv-zshpd/Scripts/python.exe tools/calibrate_caes.py
.venv-zshpd/Scripts/python.exe tools/run_caes_suite.py --stage verify
.venv-zshpd/Scripts/python.exe tools/build_reports.py
.venv-zshpd/Scripts/python.exe -m pytest papers/ZS-HPD/tests -q
.venv-zshpd/Scripts/python.exe papers/ZS-HPD/tests/integration_caes_smoke.py
```

## 下一步（按优先级）

1. 换 σ=10/50 与 3 seed 复核「CAES 无效」是否稳健（当前单档、单 seed）；
2. 若要救活自适应，需换掉 `R_X`，改用能反映图像内容的自监督量；
3. **最划算的现成工程结论**：直接用固定 1000 步（省 22.7% 时间、只掉 0.010 dB），零额外机制；
4. 创新点 ①② 仍未实现 / 未验证；
5. McMaster18 外部复核不触发（阶段 2 未通过）。
