"""ZS-HPD 复现配置：加载、补默认值、指纹计算。

配置用 TOML（Python 3.11+ 标准库 tomllib 解析，不引入额外依赖）。
`training_fingerprint()` 只把「影响训练数值结果」的字段纳入指纹，
这样修改日志间隔、checkpoint 间隔不会导致旧断点失效。

CAES 指纹规则（见 innovation3_caes.md）：
  * 老配置没有 [caes] 段 → payload 与旧版完全一致，已有断点不失效；
  * enabled=false 或 mode=observe → 训练轨迹不变，指纹不变；
  * dual / loss_only / image_only → 停止点会变，参数必须进指纹。

SDGS 指纹规则：
  * 无 [sdgs] 段或 enabled=false → 指纹不变，历史断点全部有效；
  * enabled=true（像素库被改写）→ 把会改变训练样本的字段纳入指纹。

损失权重指纹规则（第三轮敏感性分析）：
  * [loss] 的 alpha / beta 是「低频 / 高频」权重，本来就在 FINGERPRINT_FIELDS 里；
  * local_weight / global_weight 是「局部 / 全局」融合权重（本轮新增），
    采用条件性追加：默认 1.0 / 1.0 时 payload 与历史逐字节一致，
    只有偏离默认才写入 payload["loss_fusion"]，避免历史断点全部失效。
  * 注意命名：用户方案里实验 B 的 alpha/beta 对应这里的 local_weight/global_weight；
    现有 loss.alpha/loss.beta 是实验 A 的低/高频权重，两者互不覆盖。

网络结构指纹规则（第四轮架构探路）：
  * 无 [arch] 段或 variant=baseline → payload 与历史逐字节一致，已有断点不失效；
  * 其它变体（dilated / attention / unet）→ 参数形状或梯度路径改变，必须进指纹。
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from copy import deepcopy
from pathlib import Path
from typing import Any

# CAES 默认值（单一来源；caes.py 直接复用，避免两处漂移）。
CAES_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "mode": "dual",
    "check_interval": 50,
    "t_min": 300,
    "patience": 3,
    "delta_loss": 0.02,
    "delta_image": 0.002,
    "val_pairs": 4,
    "reset_on_lr_milestone": True,
}

# SDGS 默认值（单一来源；sdgs.py 直接复用）。
SDGS_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "exclude_self": True,
    "deduplicate": True,
    "oversample": 4,
}

# 局部 / 全局损失融合权重默认值（单一来源；innovations.py / engine.py 复用）。
# 不放进 FINGERPRINT_FIELDS，避免改动历史配置的 hash。
LOSS_FUSION_DEFAULTS: dict[str, float] = {
    "local_weight": 1.0,
    "global_weight": 1.0,
}

# 网络结构变体默认值（单一来源；arch.py 直接复用）。
# baseline = 官方网络本体，任何字段保持默认时训练轨迹与历史完全一致。
ARCH_DEFAULTS: dict[str, Any] = {
    "variant": "baseline",
    "dilated_layers": [4],
    "dilation": 2,
    "attention_positions": [7],
    "attention_reduction": 8,
    "unet_widths": [32, 64, 128],
}

DEFAULTS: dict[str, Any] = {
    "paper": {"id": "ZS-HPD"},
    "experiment": {"name": "unnamed", "mode": "quick", "purpose": "", "seed": 1234},
    "dataset": {"name": "kodak24", "path": "", "images": [], "crop": 256, "max_images": 0},
    "noise": {"type": "gaussian", "level": 25},
    "training": {
        "max_epoch": 1500,
        "lr": 0.001,
        "optimizer": "adamw",
        "patch_size": 9,
        "M": 8,
        "sigma_g": 15,
        "num_random_candidates_per_anchor": 1024,
        "anchor_processing_batch_size": 2048,
        "similarity_metric": "l1",
        "scheduler_milestones": [500, 1000],
        "scheduler_gamma": 0.5,
        "auto_override_by_noise": True,
        "log_interval": 25,
        # 诊断用：每 N 步用干净参考算一次 PSNR 并记进 metrics。
        # 仅用于「是否存在冗余迭代」的分析；合成噪声才有干净图，推理时不可用，
        # 因此绝不参与早停决策，也不进训练指纹。
        "probe_psnr_interval": 0,
    },
    "loss": {
        "type": "spectral",
        "alpha": 0.5,           # 低频权重 lambda_low（实验 A）
        "beta": 1.0,            # 高频权重 lambda_high（实验 A）
        "radius_ratio": 0.2,
        "mask": "soft",
        "local_weight": 1.0,    # 局部损失权重（实验 B，用户方案的 alpha）
        "global_weight": 1.0,   # 全局损失权重（实验 B，用户方案的 beta）
    },
    "device": {"type": "auto", "index": 0},
    "checkpoint": {"interval": 100, "keep_last": 3},
    "innovation": {
        "spectral_weight": "paper",
        "global_sampling": "paper",
        "early_stop": False,
        "early_stop_patience": 400,
        "early_stop_min_delta": 1e-5,
    },
    "arch": ARCH_DEFAULTS,
    "caes": CAES_DEFAULTS,
    "sdgs": SDGS_DEFAULTS,
}

FINGERPRINT_FIELDS = {
    "experiment": ["seed"],
    "dataset": ["name", "crop", "images", "max_images"],
    "noise": ["type", "level"],
    "training": [
        "max_epoch",
        "lr",
        "optimizer",
        "patch_size",
        "M",
        "sigma_g",
        "num_random_candidates_per_anchor",
        "similarity_metric",
        "scheduler_milestones",
        "scheduler_gamma",
        "auto_override_by_noise",
    ],
    "loss": ["type", "alpha", "beta", "radius_ratio", "mask"],
    "innovation": ["spectral_weight", "global_sampling", "early_stop"],
}

# 只有会改变停止点的 CAES 参数才进指纹；enabled 由「是否写入 payload」隐含表达。
CAES_FINGERPRINT_FIELDS = (
    "mode",
    "check_interval",
    "t_min",
    "patience",
    "delta_loss",
    "delta_image",
    "val_pairs",
    "reset_on_lr_milestone",
)
CAES_ACTIVE_MODES = ("dual", "loss_only", "image_only")

# SDGS 会改写像素库（训练样本本身），启用时这些字段必须进指纹。
SDGS_FINGERPRINT_FIELDS = ("exclude_self", "deduplicate", "oversample")

# 网络结构变体会改变参数形状/梯度路径，非 baseline 时必须进指纹。
# baseline 不写 payload —— 保证历史配置（无 [arch] 段）算出的 hash 逐字节不变，
# 已有断点不会因为新增这个字段全部失效。
ARCH_FINGERPRINT_FIELDS = (
    "variant",
    "dilated_layers",
    "dilation",
    "attention_positions",
    "attention_reduction",
    "unet_widths",
)


def _deep_merge(base: dict, override: dict) -> dict:
    out = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    cfg = _deep_merge(DEFAULTS, raw)
    cfg["_source"] = str(path.resolve())
    return cfg


# 指纹字段的兼容默认值：老配置快照里没有这些键时按此取值，
# 保证「新增指纹字段」不会让已有实验的断点全部失效。
FINGERPRINT_DEFAULTS = {("loss", "type"): "spectral"}


def training_fingerprint(cfg: dict) -> str:
    payload = {}
    for sec, keys in FINGERPRINT_FIELDS.items():
        section = cfg.get(sec) or {}
        payload[sec] = {k: section.get(k, FINGERPRINT_DEFAULTS.get((sec, k))) for k in keys}

    # 条件性追加 CAES：保证历史配置（无 caes 段 / enabled=false / observe）
    # 算出的 hash 与改动前逐字节一致，否则所有已有断点会被判定为「配置变更」。
    caes = cfg.get("caes") or {}
    mode = caes.get("mode", CAES_DEFAULTS["mode"])
    if caes.get("enabled") and mode in CAES_ACTIVE_MODES:
        payload["caes"] = {
            k: caes.get(k, CAES_DEFAULTS.get(k)) for k in CAES_FINGERPRINT_FIELDS
        }

    # 条件性追加 SDGS：enabled=false 时 payload 与历史配置逐字节一致。
    sdgs = cfg.get("sdgs") or {}
    if sdgs.get("enabled"):
        payload["sdgs"] = {
            k: sdgs.get(k, SDGS_DEFAULTS.get(k)) for k in SDGS_FINGERPRINT_FIELDS
        }

    # 条件性追加局部/全局融合权重：默认 1.0/1.0（含老配置无此段）不写入 payload，
    # 因此历史 hash 逐字节不变；只有显式偏离默认才进指纹。
    loss_cfg = cfg.get("loss") or {}
    fusion = {
        k: float(loss_cfg.get(k, LOSS_FUSION_DEFAULTS[k])) for k in LOSS_FUSION_DEFAULTS
    }
    if any(abs(fusion[k] - LOSS_FUSION_DEFAULTS[k]) > 1e-12 for k in LOSS_FUSION_DEFAULTS):
        payload["loss_fusion"] = fusion

    # 条件性追加网络结构：variant=baseline（含老配置无 [arch] 段）不写入 payload，
    # 历史 hash 逐字节不变；任何非 baseline 变体都必须进指纹，避免断点跨结构复用。
    arch = cfg.get("arch") or {}
    if str(arch.get("variant", ARCH_DEFAULTS["variant"])) != "baseline":
        payload["arch"] = {
            k: arch.get(k, ARCH_DEFAULTS[k]) for k in ARCH_FINGERPRINT_FIELDS
        }

    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def resolved_params(cfg: dict) -> dict:
    """把官方代码里写死的、按噪声强度覆盖 sigma/M 的规则显式展开，便于 UI 展示。"""
    t = cfg["training"]
    noise = cfg["noise"]
    sigma, M = t["sigma_g"], t["M"]
    source = "config"
    if t["auto_override_by_noise"] and noise["type"] == "gaussian":
        if noise["level"] > 25:
            sigma, M, source = 15, 8, "upstream_rule(level>25)"
        elif noise["level"] == 25:
            sigma, M, source = 10, 8, "upstream_rule(level==25)"
        else:
            sigma, M, source = 8, 4, "upstream_rule(level<25)"
    return {"sigma_g_effective": sigma, "M_effective": M, "override_source": source}
