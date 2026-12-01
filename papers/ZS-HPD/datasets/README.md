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

## McMaster18（外部复核数据集）

| 项目 | 内容 |
|---|---|
| 规模 | 18 张无损真彩 PNG |
| 分辨率 | 500×500 |
| 官方地址 | https://www4.comp.polyu.edu.hk/~cslzhang/CDM_Dataset.htm （Zhang, Wu, Buades, Li, JEI 2011） |
| 本地路径 | `papers/ZS-HPD/datasets/mcmaster18/McM01.png … McM18.png` |
| 获取脚本 | `datasets/download_mcmaster18.py`（`--check` 可校验） |
| 实际来源 | 官方 `DATA/McM.zip`（11 MB，内含 8bit RGB TIFF，解压密码 `McM_CDM`），脚本无损转为 PNG |

> **用途**：作为 Kodak24 之外的外部复核集，检验创新点 X 的增益是否跨数据集成立。
> **铁律**：`g=1.05`、K=3、1500 步等全部沿用 Kodak24 上确定的值，**不得在 McMaster18 上重新调参**，
> 否则外部验证失去意义。评价口径同样是中心裁剪 256×256（占原图面积约 26%）。

## 其他数据集（仍未下载）

| 数据集 | 用途 | 状态 |
|---|---|---|
| SIDD / SIDD-Small | 真实噪声（表 3） | 未下载；官方仓库自带 1 对样例图（`upstream/datasets/Realworld/SIDD/`） |
| PolyU40 | 真实噪声（表 3） | 未下载 |
| FMD | 真实噪声（表 3）/ 荧光显微 | 未下载 |

> 说明：本轮只复现「优先数据集」Kodak24。其余数据集上表标记为未下载，不做结果推断，也不使用任何近似替代数据。
