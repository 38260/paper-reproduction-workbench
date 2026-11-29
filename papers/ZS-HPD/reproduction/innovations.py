"""创新点策略仓库。

只提供「开关 + 策略实现」的统一入口，Baseline 默认全部走 paper 分支，
数值上与官方实现一致。三个创新点在配置里被显式标注为未验证（validated=False），
在 Baseline 复现完成前不允许把它们的结果当成正式实验结论。

创新点 1：自适应频谱加权（spectral_weight = "adaptive"）
    原文 α/β 固定 0.5/1.0。这里按当前 LF/HF 误差比例动态调整权重，
    让高频误差占比高的阶段获得更大权重。
创新点 2：内容自适应全局采样（global_sampling = "content_adaptive"）
    原文 σ_G 是全局常数。这里按像素邻域梯度强度调节 σ_G：
    纹理区收紧搜索半径、平坦区放宽，从而在同一 M 下提升匹配质量。
创新点 3：CAES 收敛感知自适应早停（[caes] 段，见 caes.py）
    原文固定 1500 次迭代。诊断（reports/innovation3_diagnosis.md）证实固定步数
    在多数图上冗余、个别图上还会过拟合噪声。CAES 用固定验证伪样本上的
    自监督 loss 变化率 R_L 与去噪输出稳定性 R_X 双重判据决定停止位置，
    绝不使用 PSNR / SSIM / 干净参考图。
"""

from __future__ import annotations

from typing import Callable

import torch

# 官方实现（upstream/model.py）的频域损失语义：||FFT(err)·mask||_2 / N，α=0.5，β=1.0
INNOVATION_REGISTRY = {
    "spectral_weight": {
        "paper": "固定 α=0.5、β=1.0（论文 4.1 节 / 官方 dual_band_freq_loss 默认值）",
        "adaptive": "按 LF/HF 误差比动态重加权（未验证）",
    },
    "global_sampling": {
        "paper": "全局常数 σ_G（论文 4.1 节）",
        "content_adaptive": "按局部梯度强度调节 σ_G（未验证）",
    },
    "early_stop": {
        "paper": "固定迭代次数，不早停",
        "dynamic": "[legacy] 平滑损失下降速率早停，已被 CAES 取代（未验证）",
    },
    "caes": {
        "off": "关闭：固定 1500 步（论文基线）",
        "observe": "只记录 R_L / R_X 曲线，不早停（阈值标定用）",
        "dual": "完整 CAES：R_L < δ_L 且 R_X < δ_X 连续 P 次（未验证）",
        "loss_only": "消融 A：仅 R_L < δ_L（未验证）",
        "image_only": "消融 B：仅 R_X < δ_X（未验证）",
    },
}

VALIDATED = {
    "spectral_weight:adaptive": False,
    "global_sampling:content_adaptive": False,
    "early_stop:dynamic": False,
    "caes:off": True,
    "caes:observe": True,
    "caes:dual": False,
    "caes:loss_only": False,
    "caes:image_only": False,
}


# ---------------- 频谱加权损失 ----------------

def _freq_masks(shape, radius_ratio: float, device, mode: str = "soft", temperature: float = 10.0):
    """与 upstream/model.py:create_freq_mask 一致；mode='hard' 为论文描述的硬掩码（消融用）。"""
    _, _, H, W = shape
    ch, cw = H // 2, W // 2
    radius = min(H, W) * radius_ratio
    y = torch.arange(H, device=device, dtype=torch.float32)
    x = torch.arange(W, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    dist = torch.sqrt((yy - ch) ** 2 + (xx - cw) ** 2)
    if mode == "hard":
        low = (dist <= radius).float()
    else:
        low = torch.sigmoid(temperature * (radius - dist))
    low = low.unsqueeze(0).unsqueeze(0)
    return low, 1.0 - low


def spectral_loss(pred, target, alpha=0.5, beta=1.0, radius_ratio=0.2, mask="soft"):
    n = pred.shape[2] * pred.shape[3]
    fp = torch.fft.fftshift(torch.fft.fft2(pred), dim=(-2, -1))
    ft = torch.fft.fftshift(torch.fft.fft2(target), dim=(-2, -1))
    low, high = _freq_masks(pred.shape, radius_ratio, pred.device, mask)
    l_low = torch.norm(fp * low - ft * low, p=2) / n
    l_high = torch.norm(fp * high - ft * high, p=2) / n
    return l_high * beta + alpha * l_low, l_low, l_high


def make_loss_fn(cfg: dict) -> Callable:
    loss_cfg = cfg["loss"]
    pol = cfg["innovation"]["spectral_weight"]

    # 消融用：不分频的纯空间损失，即论文表 7 的「空间 MSE」。
    # 与频域损失量纲不同（MSE vs 官方实现的 L2 范数/像素数，约差 20 倍），
    # 但训练用 AdamW，对损失的常数缩放近似不变（m/√v 会约掉），
    # 所以训练动力学仍可比；只是 loss 曲线的绝对值不能和频域实验直接比。
    if (loss_cfg.get("type") or "spectral").lower() in ("mse", "spatial"):
        def fn(pred, target, state=None):
            total = torch.nn.functional.mse_loss(pred, target)
            if state is not None:
                state["l_low"], state["l_high"] = 0.0, float(total)
            return total

        return fn

    if pol == "paper":
        def fn(pred, target, state=None):
            total, low, high = spectral_loss(
                pred, target, loss_cfg["alpha"], loss_cfg["beta"], loss_cfg["radius_ratio"], loss_cfg["mask"]
            )
            if state is not None:
                state["l_low"], state["l_high"] = float(low), float(high)
            return total

        return fn

    if pol == "adaptive":
        def fn(pred, target, state=None):
            _, low, high = spectral_loss(
                pred, target, 1.0, 1.0, loss_cfg["radius_ratio"], loss_cfg["mask"]
            )
            # 高频误差占比越高，β 越大；下限 0.5 防止权重塌陷
            ratio = (high / (low + high + 1e-12)).clamp(0.05, 0.95)
            beta = 0.5 + 1.5 * float(ratio)
            alpha = max(0.1, 1.5 - beta)
            total = high * beta + low * alpha
            if state is not None:
                state["l_low"], state["l_high"] = float(low), float(high)
                state["alpha_eff"], state["beta_eff"] = alpha, beta
            return total

        return fn

    raise ValueError(f"未知 spectral_weight 策略: {pol}")


# ---------------- 局部 / 全局损失融合（第三轮敏感性分析） ----------------

def fusion_weights(cfg: dict) -> tuple[float, float]:
    """读取 [loss] 的局部/全局融合权重，默认 1.0/1.0（与历史 Baseline 逐位一致）。

    命名说明：用户方案实验 B 里的 alpha/beta 对应这里的 local_weight/global_weight；
    [loss] 里已有的 alpha/beta 是实验 A 的低频/高频权重，两者互不覆盖。
    """
    from configs import LOSS_FUSION_DEFAULTS

    loss_cfg = cfg.get("loss") or {}
    return (
        float(loss_cfg.get("local_weight", LOSS_FUSION_DEFAULTS["local_weight"])),
        float(loss_cfg.get("global_weight", LOSS_FUSION_DEFAULTS["global_weight"])),
    )


def fuse_losses(loss_local: torch.Tensor, loss_global: torch.Tensor,
                w_local: float, w_global: float) -> torch.Tensor:
    """L_total = w_local * L_local + w_global * L_global。

    权重为 0 时对应分支仍会被计算（保留原始数值用于诊断），但不产生梯度贡献。
    默认 1.0/1.0 时退化为历史的 `loss_local + loss_global`，浮点上完全等价。
    """
    return w_local * loss_local + w_global * loss_global


class EarlyStopper:
    """[legacy] 基于平滑损失下降速率的早停（默认关闭）。

    这是 CAES 之前的简化原型，只用 EMA 训练 loss，没有固定验证集、没有图像
    稳定性判据、也没有里程碑重置。保留它仅为兼容早期配置，新实验请用 [caes]。
    """

    def __init__(self, patience: int, min_delta: float, ema: float = 0.95):
        self.patience = patience
        self.min_delta = min_delta
        self.ema = ema
        self.smooth: float | None = None
        self.best = float("inf")
        self.bad = 0

    def step(self, loss: float) -> bool:
        self.smooth = loss if self.smooth is None else self.ema * self.smooth + (1 - self.ema) * loss
        if self.smooth < self.best - self.min_delta:
            self.best = self.smooth
            self.bad = 0
        else:
            self.bad += 1
        return self.bad >= self.patience


def describe(cfg: dict) -> list[dict]:
    """给 UI 用的策略说明。"""
    out = []
    for key, options in INNOVATION_REGISTRY.items():
        if key == "caes":
            from caes import describe_caes

            d = describe_caes(cfg)
            policy = d["mode"] if d["enabled"] else "off"
            out.append(
                {
                    "key": key,
                    "policy": policy,
                    "description": options.get(policy, policy),
                    "validated": VALIDATED.get(f"caes:{policy}", False),
                    "params": d["params"],
                }
            )
            continue
        pol = cfg["innovation"].get(key, "paper")
        pol = "dynamic" if key == "early_stop" and pol is True else ("paper" if pol is False else pol)
        out.append(
            {
                "key": key,
                "policy": str(pol),
                "description": options.get(str(pol), str(pol)),
                "validated": VALIDATED.get(f"{key}:{pol}", True),
            }
        )
    return out
