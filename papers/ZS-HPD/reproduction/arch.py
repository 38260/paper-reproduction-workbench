"""CNN 结构变体（第四轮：网络结构探路）。

背景：原论文与 `upstream/model.py` 的网络是 8 层全卷积（7 个 3×3 + 1 个 1×1），
隐藏通道恒为 48，LeakyReLU(0.2)，带输入到输出的残差。它只靠连续 3×3 卷积
堆叠感受野，对不同尺度的结构没有显式建模。

本模块只做一件事：在**其它条件全部不变**的前提下替换网络结构，供 A/B/C/D 对照。
四个变体的共同约束：

  1. 输入输出语义与官方完全一致：`model(noisy)` 表示「噪声 + 输入」，
     推理时 `denoised = noisy - model(noisy)`（见 `upstream/denoise_syn.py`）；
  2. 都保留输入到输出的残差 `return out + res`，不改变自监督损失的参数化；
  3. 激活函数统一 LeakyReLU(0.2, inplace)，初始化、优化器、步数、损失、采样器全部沿用原配置。

变体说明：
  * baseline  —— 直接返回官方 `network`，保证与历史实验逐位同构（不复制代码）；
  * dilated   —— 把指定层（默认第 4 层）的 3×3 换成 dilation=2 的空洞卷积，
                 padding 同步改为 2，参数量不变，感受野 15 → 17；
  * attention —— 在指定位置（默认第 7 层）后插入轻量级通道注意力（SE，reduction=8），
                 +630 参数（48 通道），只做通道重标定，不改空间尺寸；
  * unet      —— 轻量 U-Net：两次 2× 下采样 + 两次双线性上采样 + 同级跳跃连接，
                 宽度 32/64/128，约 23 万参数，用于检验「多尺度 + 跳跃连接」是否值得。

注意：训练时输入是 256×256 全图（不是 9×9 patch；9 是像素库相似度的邻域尺寸），
所以 U-Net 的下采样不会把特征图压到不可用的尺寸。
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs import ARCH_DEFAULTS

ARCH_CHOICES = ("baseline", "dilated", "attention", "unet")

ARCH_LABELS = {
    "baseline": "A · 原始 CNN（7×3×3 + 1×1，48 通道）",
    "dilated": "B · CNN + 空洞卷积（单层 dilation=2）",
    "attention": "C · CNN + 轻量通道注意力（SE）",
    "unet": "D · Lightweight U-Net（2 次下采样 + 跳跃连接）",
}


def arch_cfg(cfg: dict) -> dict:
    """取 [arch] 段并补齐默认值；老配置没有该段时返回全默认（等价 baseline）。"""
    raw = cfg.get("arch") or {}
    out = dict(ARCH_DEFAULTS)
    for k, v in raw.items():
        if k in out:
            out[k] = v
    out["dilated_layers"] = [int(x) for x in out["dilated_layers"]]
    out["attention_positions"] = [int(x) for x in out["attention_positions"]]
    out["unet_widths"] = [int(x) for x in out["unet_widths"]]
    return out


def receptive_field(layers: Sequence[tuple[int, int]]) -> int:
    """按 (kernel, dilation) 序列计算理论感受野（不含 1×1 输出层）。"""
    rf = 1
    for k, d in layers:
        rf += (k - 1) * d
    return rf


def baseline_layers() -> list[tuple[int, int]]:
    return [(3, 1)] * 7


def variant_layers(conf: dict) -> list[tuple[int, int]]:
    layers = [(3, 1)] * 7
    if conf["variant"] == "dilated":
        for idx in conf["dilated_layers"]:
            layers[int(idx) - 1] = (3, int(conf["dilation"]))
    return layers


# ---------------------------------------------------------------- 变体实现

class DilatedCNN(nn.Module):
    """与官方同构，但允许把任意一层换成空洞卷积（参数量不变）。"""

    def __init__(self, n_chan: int, chan_embed: int = 48, dilated_layers=(4,), dilation: int = 2):
        super().__init__()
        self.act = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        dil = {int(i) for i in dilated_layers}
        convs = []
        for layer in range(1, 8):
            cin = n_chan if layer == 1 else chan_embed
            if layer in dil:
                convs.append(nn.Conv2d(cin, chan_embed, 3, padding=dilation, dilation=dilation))
            else:
                convs.append(nn.Conv2d(cin, chan_embed, 3, padding=1))
        self.convs = nn.ModuleList(convs)
        self.final = nn.Conv2d(chan_embed, n_chan, 1)

    def forward(self, x):
        res = x
        for conv in self.convs:
            x = self.act(conv(x))
        return self.final(x) + res


class ChannelAttention(nn.Module):
    """SE 通道注意力：全局平均池化 → 1×1 降维 → 1×1 升维 → sigmoid 重标定。"""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(4, channels // max(1, reduction))
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)
        self.act = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        s = F.adaptive_avg_pool2d(x, 1)
        s = torch.sigmoid(self.fc2(self.act(self.fc1(s))))
        return x * s


class AttentionCNN(nn.Module):
    """官方同构 + 若干位置后插入 SE；不改通道数、不改空间尺寸。"""

    def __init__(
        self,
        n_chan: int,
        chan_embed: int = 48,
        positions=(7,),
        reduction: int = 8,
    ):
        super().__init__()
        self.act = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        self.convs = nn.ModuleList(
            [nn.Conv2d(n_chan if i == 1 else chan_embed, chan_embed, 3, padding=1) for i in range(1, 8)]
        )
        self.se = nn.ModuleDict(
            {str(int(p)): ChannelAttention(chan_embed, reduction) for p in positions}
        )
        self.final = nn.Conv2d(chan_embed, n_chan, 1)

    def forward(self, x):
        res = x
        for layer, conv in enumerate(self.convs, start=1):
            x = self.act(conv(x))
            key = str(layer)
            if key in self.se:
                x = self.se[key](x)
        return self.final(x) + res


def _conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.LeakyReLU(negative_slope=0.2, inplace=True),
    )


class LightweightUNet(nn.Module):
    """轻量 U-Net：3 级编码、2 级解码、同级跳跃连接，输出端保留输入残差。"""

    def __init__(self, n_chan: int, widths=(32, 64, 128)):
        super().__init__()
        w0, w1, w2 = (int(x) for x in widths)
        self.stem = _conv_block(n_chan, w0)
        self.down1 = _conv_block(w0, w1)
        self.down2 = _conv_block(w1, w2)
        self.up1 = _conv_block(w2 + w1, w1)
        self.up2 = _conv_block(w1 + w0, w0)
        self.head = nn.Conv2d(w0, n_chan, 1)

    def forward(self, x):
        res = x
        e0 = self.stem(x)
        e1 = self.down1(F.max_pool2d(e0, 2))
        e2 = self.down2(F.max_pool2d(e1, 2))

        d1 = F.interpolate(e2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.up1(torch.cat([d1, e1], dim=1))
        d0 = F.interpolate(d1, size=e0.shape[-2:], mode="bilinear", align_corners=False)
        d0 = self.up2(torch.cat([d0, e0], dim=1))
        return self.head(d0) + res


def build_network(cfg: dict, n_chan: int) -> nn.Module:
    """按 [arch] 配置构建网络；baseline 返回官方实现本体，避免两套代码漂移。"""
    conf = arch_cfg(cfg)
    variant = conf["variant"]
    if variant == "baseline":
        import model as up_model  # 官方实现；由 engine 在导入前注入 upstream 路径

        return up_model.network(n_chan)
    if variant == "dilated":
        return DilatedCNN(n_chan, dilated_layers=conf["dilated_layers"], dilation=conf["dilation"])
    if variant == "attention":
        return AttentionCNN(
            n_chan,
            positions=conf["attention_positions"],
            reduction=conf["attention_reduction"],
        )
    if variant == "unet":
        return LightweightUNet(n_chan, widths=conf["unet_widths"])
    raise ValueError(f"未知的网络结构变体：{variant}（可选 {', '.join(ARCH_CHOICES)}）")


def describe_arch(cfg: dict) -> dict[str, Any]:
    """给报告/日志用的结构描述：变体、感受野、关键参数。"""
    conf = arch_cfg(cfg)
    layers = variant_layers(conf)
    return {
        "variant": conf["variant"],
        "label": ARCH_LABELS.get(conf["variant"], conf["variant"]),
        "receptive_field": receptive_field(layers) if conf["variant"] != "unet" else None,
        "receptive_field_baseline": receptive_field(baseline_layers()),
        "dilated_layers": conf["dilated_layers"] if conf["variant"] == "dilated" else [],
        "dilation": conf["dilation"] if conf["variant"] == "dilated" else 1,
        "attention_positions": conf["attention_positions"] if conf["variant"] == "attention" else [],
        "attention_reduction": conf["attention_reduction"] if conf["variant"] == "attention" else None,
        "unet_widths": conf["unet_widths"] if conf["variant"] == "unet" else [],
    }


def param_count(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters() if p.requires_grad)
