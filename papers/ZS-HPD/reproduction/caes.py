"""创新点 3：CAES（Convergence-Aware Adaptive Early Stopping，收敛感知自适应早停）。

前置依据见 reports/innovation3_diagnosis.md：固定 1500 步在 6 张图上有 4 张存在冗余，
kodim05 跑满反而比自身最优低 0.476 dB。因此目标不是单纯省时间，而是
「在不过拟合噪声的位置停下」，同时拿到更低耗时和不低于基线的 PSNR。

设计约束（刻意保持简单，避免为了改而改）：

1. **绝不使用 PSNR / SSIM / 干净参考图做决策**。ZS-HPD 是零样本方法，真实推理
   场景没有干净图；用干净图早停会让方法失去意义。判定只用自监督量。
2. **固定验证伪样本**。训练时的 up/down 伪样本每步随机，直接拿训练 loss 比
   t 与 t-k 会被采样噪声淹没。这里在训练开始前用隔离 RNG 生成一批固定的
   伪样本对，所有检测点复用同一批，L_t 才可比。
3. **双判据**。只看 loss 会漏掉「loss 平了但输出还在漂」，只看图像会漏掉
   「输出稳定但伪样本拟合仍在变」。R_L 与 R_X 同时满足才算收敛。
4. **学习率里程碑必须重置观察期**。MultiStepLR 在 500/1000 步把 lr 减半，
   loss 会阶跃，此刻的变化率不代表收敛状态，不能据此判定。
5. **早停状态进 checkpoint**。断点恢复后计数不能从头来，否则会多跑或少跑。

量纲说明：
  R_L(t) = |L_t - L_{t-k}| / (|L_{t-k}| + eps)   —— 无量纲相对变化率
  R_X(t) = mean(|X_t - X_{t-k}|)                 —— 像素值域 [0,1] 上的平均绝对差

模式：
  observe    只记录 R_L / R_X，永不早停（用于标定阈值与画曲线，数值与基线一致）
  loss_only  只用 R_L < δ_L            （消融 A）
  image_only 只用 R_X < δ_X            （消融 B）
  dual       R_L < δ_L 且 R_X < δ_X    （完整方法，消融 C）
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

# 单一来源：默认值定义在 configs.py，两处不会漂移。
from configs import CAES_DEFAULTS  # noqa: E402

ACTIVE_MODES = ("dual", "loss_only", "image_only")
ALL_MODES = (*ACTIVE_MODES, "observe", "off")


@dataclass
class CAESConfig:
    enabled: bool = False
    mode: str = "dual"
    check_interval: int = 50
    t_min: int = 300
    patience: int = 3
    delta_loss: float = 0.02
    delta_image: float = 0.002
    val_pairs: int = 4
    reset_on_lr_milestone: bool = True

    @classmethod
    def from_cfg(cls, cfg: dict) -> "CAESConfig":
        raw = dict(CAES_DEFAULTS)
        raw.update(cfg.get("caes") or {})
        conf = cls(**{k: raw[k] for k in cls.__dataclass_fields__})
        conf.check_interval = max(1, int(conf.check_interval))
        conf.t_min = max(0, int(conf.t_min))
        conf.patience = max(1, int(conf.patience))
        conf.val_pairs = max(1, int(conf.val_pairs))
        conf.delta_loss = float(conf.delta_loss)
        conf.delta_image = float(conf.delta_image)
        if conf.mode not in ALL_MODES:
            raise ValueError(f"未知 caes.mode：{conf.mode}（可选 {ALL_MODES}）")
        return conf

    @property
    def evaluating(self) -> bool:
        """是否需要在检测点做额外评估（observe 也要评估，只是不早停）。"""
        return bool(self.enabled) and self.mode != "off"

    @property
    def active(self) -> bool:
        """是否可能触发早停。observe 模式只观测，不改变训练轨迹。"""
        return bool(self.enabled) and self.mode in ACTIVE_MODES

    @property
    def affects_result(self) -> bool:
        """是否改变训练数值结果（决定要不要进训练指纹）。"""
        return self.active


class ConvergenceAwareEarlyStopper:
    """双变化率 + 防抖 + 里程碑重置的早停判定器。

    用法：训练循环里每 `check_interval` 步调用一次 `observe(step, L_t, X_t)`，
    返回本次判定明细（写进 metrics.jsonl 供可视化）；`stop=True` 时结束该图训练。
    """

    def __init__(self, conf: CAESConfig, milestones: list[int] | tuple[int, ...] = ()):
        self.conf = conf
        self.milestones = sorted(int(m) for m in milestones)
        self.last_val_loss: float | None = None
        self.last_denoised: torch.Tensor | None = None  # CPU float32, [1,C,H,W]
        self.last_check_step = 0
        self.hits = 0
        self.stopped = False
        self.stop_step: int | None = None
        self.observations: list[dict] = []

    # ---------------- 状态 ----------------

    def _set_baseline(self, step: int, val_loss: float, denoised: torch.Tensor) -> None:
        self.last_val_loss = float(val_loss)
        self.last_denoised = denoised.detach().to("cpu", torch.float32).clone()
        self.last_check_step = int(step)

    def state_dict(self) -> dict:
        """随 checkpoint 落盘：恢复后连续计数与比较基线不能丢。"""
        return {
            "last_val_loss": self.last_val_loss,
            "last_denoised": self.last_denoised,
            "last_check_step": self.last_check_step,
            "hits": self.hits,
            "stopped": self.stopped,
            "stop_step": self.stop_step,
        }

    def load_state_dict(self, state: dict | None) -> None:
        if not state:
            return
        self.last_val_loss = state.get("last_val_loss")
        self.last_denoised = state.get("last_denoised")
        self.last_check_step = int(state.get("last_check_step") or 0)
        self.hits = int(state.get("hits") or 0)
        self.stopped = bool(state.get("stopped"))
        self.stop_step = state.get("stop_step")

    # ---------------- 判定 ----------------

    def observe(self, step: int, val_loss: float, denoised: torch.Tensor) -> dict:
        info: dict[str, Any] = {
            "step": int(step),
            "val_loss": round(float(val_loss), 6),
            "r_loss": None,
            "r_image": None,
            "cond_loss": None,
            "cond_image": None,
            "hits": self.hits,
            "skipped": None,
            "stop": False,
        }

        # 1) 第一个检测点只建立基线
        if self.last_val_loss is None or self.last_denoised is None:
            info["skipped"] = "baseline"
            self.hits = 0
            info["hits"] = 0
            self._set_baseline(step, val_loss, denoised)
            self.observations.append(info)
            return info

        # 2) 区间内跨过 lr 里程碑：loss 会阶跃，重建基线、清空计数、本次不判定
        crossed = self.conf.reset_on_lr_milestone and any(
            self.last_check_step < m <= step for m in self.milestones
        )
        if crossed:
            info["skipped"] = "lr_milestone"
            self.hits = 0
            info["hits"] = 0
            self._set_baseline(step, val_loss, denoised)
            self.observations.append(info)
            return info

        # 3) 两个自监督变化率
        eps = 1e-8
        cur = denoised.detach().to("cpu", torch.float32)
        r_loss = abs(float(val_loss) - self.last_val_loss) / (abs(self.last_val_loss) + eps)
        r_image = float((cur - self.last_denoised).abs().mean())
        info["r_loss"] = round(r_loss, 8)
        info["r_image"] = round(r_image, 8)

        cond_l = r_loss < self.conf.delta_loss
        cond_x = r_image < self.conf.delta_image
        info["cond_loss"] = bool(cond_l)
        info["cond_image"] = bool(cond_x)

        if self.conf.mode == "loss_only":
            converged = cond_l
        elif self.conf.mode == "image_only":
            converged = cond_x
        else:  # dual
            converged = cond_l and cond_x

        # 4) 防抖：连续 P 次满足才停；t_min 之前只记录不计数
        eligible = self.conf.active and step >= self.conf.t_min
        if eligible and converged:
            self.hits += 1
        else:
            self.hits = 0
        info["hits"] = self.hits

        if eligible and self.hits >= self.conf.patience:
            self.stopped = True
            self.stop_step = int(step)
            info["stop"] = True

        # 注意：这里只更新基线，不动 hits —— 否则连续计数会被自己清掉
        self._set_baseline(step, val_loss, denoised)
        self.observations.append(info)
        return info


def describe_caes(cfg: dict) -> dict:
    """给 UI / 报告用的策略摘要。"""
    conf = CAESConfig.from_cfg(cfg)
    return {
        "enabled": conf.enabled,
        "mode": conf.mode,
        "active": conf.active,
        "evaluating": conf.evaluating,
        "params": {
            "check_interval": conf.check_interval,
            "t_min": conf.t_min,
            "patience": conf.patience,
            "delta_loss": conf.delta_loss,
            "delta_image": conf.delta_image,
            "val_pairs": conf.val_pairs,
            "reset_on_lr_milestone": conf.reset_on_lr_milestone,
        },
        "formula": {
            "r_loss": "|L_t - L_(t-k)| / (|L_(t-k)| + eps)",
            "r_image": "mean(|X_t - X_(t-k)|)",
        },
    }
