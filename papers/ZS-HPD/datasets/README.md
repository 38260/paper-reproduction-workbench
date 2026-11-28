# 数据集说明

## Kodak24（优先复现数据集）

| 项目 | 内容 |
|---|---|
| 规模 | 24 张无损真彩 PNG |
| 分辨率 | 768×512 |
| 官方地址 | https://r0k.us/graphics/kodak/ （Franzen, 2010） |
| 本地路径 | `papers/ZS-HPD/datasets/kodak24/kodim01.png … kodim24.png` |
| 获取脚本 | `datasets/download_kodak24.py`（官方源不可用时自动回退镜像） |
| 实际来源 | GitHub 镜像 `MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite`，与官方 24 张无损图一致（已用 PIL 逐张校验 768×512） |

**评价口径**：官方代码 `ImageDataset` 会把每张图 `CenterCrop(256,256)`，即只评价中心 256×256 区域。
这与「整图 768×512 评价」得到的 PSNR 不同，引用外部数字时必须确认口径。本仓库所有实验均按中心裁剪 256×256。

**噪声生成**：不预先生成含噪图落盘，而是在训练脚本内按 `noise.type` 与 `noise.level` 现场生成（与官方代码一致），
因此必须记录随机种子；本仓库为每张图使用 `seed*1000 + image_index` 作为独立种子，并写入 `images.jsonl`。

## 其他数据集（当前未复现）

| 数据集 | 用途 | 状态 |
|---|---|---|
| McMaster18 | 论文表 1/2 的另一半列 | 未下载（需要时可从作者主页获取，非公开直链） |
| SIDD / SIDD-Small | 真实噪声（表 3） | 未下载；官方仓库自带 1 对样例图（`upstream/datasets/Realworld/SIDD/`） |
| PolyU40 | 真实噪声（表 3） | 未下载 |
| FMD | 真实噪声（表 3）/ 荧光显微 | 未下载 |

> 说明：本轮只复现「优先数据集」Kodak24。其余数据集上表标记为未下载，不做结果推断，也不使用任何近似替代数据。
