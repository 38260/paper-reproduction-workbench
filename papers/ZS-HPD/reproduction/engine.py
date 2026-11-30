"""ZS-HPD 复现引擎：可配置、可暂停/停止、支持图片级与迭代级断点恢复。

与官方代码（papers/ZS-HPD/upstream）的关系：
  * 网络结构、伪样本采样、频域损失全部复用官方实现，不重写数学部分；
  * 训练循环由本文件重新组织，加入 checkpoint/控制/指标落盘，
    默认超参与官方 config.toml 完全一致（见 configs.py 的 DEFAULTS）。

关键设计：
  1. 实验进程只读写自己实验目录下的文件（state.json / control.json / *.jsonl），
     不碰数据库，因此工作台重启、浏览器关闭都不会影响正在跑的实验。
  2. 噪声用「每张图独立播种」的全局 RNG 生成，随机数状态随 checkpoint 一起保存，
     恢复后 noise、random_noisy 的抽样序列能够接续，不会因为恢复而错位。
  3. 像素库（pixel bank）用 fork_rng 构建并缓存为文件：
     既不消耗训练用的随机数流，恢复时也不必重新搜索相似像素。
  4. CAES 的固定验证伪样本同样用 fork_rng 隔离生成，且在检测点上只做
     no_grad 前向，不消耗训练 RNG —— 因此 observe 模式与基线数值完全一致。
"""

from __future__ import annotations

import math
import os
import random
import sys
import time
import traceback
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
import torchvision.transforms as transforms
from PIL import Image
from torch.optim.lr_scheduler import MultiStepLR
from torchvision.utils import save_image

from configs import training_fingerprint
from innovations import EarlyStopper, fusion_weights, fuse_losses, make_loss_fn, spectral_loss
from caes import CAESConfig, ConvergenceAwareEarlyStopper
from arch import build_network, describe_arch

# platform/ 作为「共享能力库」的根目录注入 sys.path。
# 注意：不能把仓库根目录下的 platform 当成顶层包导入 —— 会与标准库 platform 冲突。
REPO_ROOT = Path(__file__).resolve().parents[3]
PLATFORM_DIR = REPO_ROOT / "platform"
if str(PLATFORM_DIR) not in sys.path:
    sys.path.insert(0, str(PLATFORM_DIR))

from checkpoint_manager.store import (  # noqa: E402
    append_jsonl,
    atomic_write_json,
    read_json,
    read_jsonl,
)
from checkpoint_manager.torch_store import CheckpointError, CheckpointStore  # noqa: E402
from resource_monitor.sampler import ResourceSampler  # noqa: E402

# 官方源码以路径方式注入（不改动官方文件，也不把官方模块装成包）
UPSTREAM_DIR = Path(__file__).resolve().parent.parent / "upstream"
if str(UPSTREAM_DIR) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_DIR))

import model as up_model  # noqa: E402,F401  官方网络由 arch.build_network 按变体选择
import tools as up_tools  # noqa: E402  官方采样器
import utils as up_utils  # noqa: E402  官方加噪 / SSIM


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _psnr(mse: float) -> float:
    return 10 * math.log10(1 / mse) if mse > 1e-10 else float("inf")


class ExperimentRunner:
    def __init__(self, cfg: dict, exp_dir: Path, resume: bool = True):
        self.cfg = cfg
        self.exp_dir = Path(exp_dir)
        self.resume = resume
        self.cfg_hash = training_fingerprint(cfg)
        self.arch = describe_arch(cfg)

        self.ckpt_dir = self.exp_dir / "checkpoints"
        self.cache_dir = self.exp_dir / "cache"
        self.out_dir = self.exp_dir / "outputs"
        self.log_dir = self.exp_dir / "logs"
        for d in (self.ckpt_dir, self.cache_dir, self.out_dir, self.log_dir):
            d.mkdir(parents=True, exist_ok=True)
        for sub in ("clean", "noisy", "denoised"):
            (self.out_dir / sub).mkdir(exist_ok=True)

        self.state_path = self.exp_dir / "state.json"
        self.control_path = self.exp_dir / "control.json"
        self.metrics_path = self.exp_dir / "metrics.jsonl"
        self.images_path = self.exp_dir / "images.jsonl"
        self.resource_path = self.exp_dir / "resource.jsonl"
        self.events_path = self.exp_dir / "events.jsonl"

        self.state = read_json(self.state_path, {}) or {}
        self.store = CheckpointStore(self.ckpt_dir, keep_last=cfg["checkpoint"]["keep_last"])

        self.device = self._pick_device()
        self.loss_fn = make_loss_fn(cfg)
        self.loss_state: dict = {}

        self.iter_times: deque[float] = deque(maxlen=50)
        self.elapsed = float(self.state.get("elapsed_seconds", 0.0) or 0.0)
        self.session_start = time.time()
        self._control_mtime = 0.0
        self.sampler: ResourceSampler | None = None
        self.current_peak_mb = 0.0

    # ---------------- 基础设施 ----------------

    def _pick_device(self) -> torch.device:
        req = self.cfg["device"]["type"].lower()
        idx = int(self.cfg["device"].get("index", 0))
        if req in ("auto", "cuda") and torch.cuda.is_available():
            torch.cuda.set_device(idx)
            return torch.device(f"cuda:{idx}")
        if req == "cuda":
            self.event("warning", "配置要求 CUDA 但当前不可用，已回退 CPU")
        return torch.device("cpu")

    def event(self, kind: str, message: str) -> None:
        append_jsonl(self.events_path, {"ts": _now(), "type": kind, "message": message})

    def set_state(self, **kw) -> None:
        self.state.update(kw)
        self.state["updated_at"] = _now()
        try:
            atomic_write_json(self.state_path, self.state)
        except OSError as exc:
            # 状态文件写入失败（多为工作台正在读同一文件造成的瞬时占用）不应中断训练，
            # 下一次写会补上；DB 侧同步也会根据进程寿命兜底。
            self.stream("warning", f"state.json 写入失败（不影响训练）：{exc}")

    def stream(self, kind: str, message: str) -> None:
        line = f"[{_now()}] {message}"
        print(line, flush=True)
        with open(self.log_dir / "run.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    # ---------------- 控制信号 ----------------

    def poll_control(self) -> str | None:
        """读取 control.json；返回 'pause' / 'stop' / None，并消费掉命令。"""
        try:
            mtime = self.control_path.stat().st_mtime
        except OSError:
            return None
        if mtime == self._control_mtime:
            return None
        self._control_mtime = mtime
        data = read_json(self.control_path, {}) or {}
        cmd = data.get("command")
        if cmd in ("pause", "stop"):
            atomic_write_json(self.control_path, {"command": None, "issued_at": data.get("issued_at")})
            self.event("control", f"收到控制命令：{cmd}")
            self.stream("control", f"收到控制命令：{cmd}")
            return cmd
        return None

    # ---------------- 数据集 ----------------

    def image_list(self) -> list[Path]:
        from natsort import natsorted

        root = Path(self.cfg["dataset"]["path"])
        if not root.is_absolute():
            root = (Path(__file__).resolve().parent.parent / root).resolve()
        exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
        picked = self.cfg["dataset"].get("images") or []
        if picked:
            files = [root / p for p in picked]
        else:
            files = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in exts]
        files = natsorted(files, key=lambda p: p.name)
        limit = int(self.cfg["dataset"].get("max_images") or 0)
        return files[:limit] if limit > 0 else files

    def _load_image(self, path: Path) -> torch.Tensor:
        img = Image.open(path)
        if img.mode != "RGB":
            img = img.convert("RGB")
        t = transforms.ToTensor()(img)
        crop = int(self.cfg["dataset"]["crop"])
        h, w = t.shape[-2:]
        if crop <= 0:
            # crop=0 表示保留原尺寸（真实照片常小于 256，居中裁剪会补黑边）
            pass
        elif min(h, w) >= crop:
            t = transforms.CenterCrop(size=(crop, crop))(t)
        else:
            self.stream(
                "warning",
                f"{path.name} 尺寸 {w}x{h} 小于 crop={crop}，按原尺寸处理（不补边）",
            )
        return t.unsqueeze(0)

    # ---------------- 像素库 ----------------

    def _bank_path(self, idx: int, name: str) -> Path:
        return self.cache_dir / f"bank_img{idx:03d}_{Path(name).stem}.pt"

    def _prepare_bank(self, noisy: torch.Tensor, idx: int, name: str) -> torch.Tensor:
        """构建/加载像素库。用 fork_rng 隔离随机数，保证不干扰训练用的 RNG 流。

        SDGS 最小改进：在官方 topk **之前**按坐标去重（独立模块 build_dedup_bank），
        一次调用直接得到 M 个互异坐标，无需扩大 R、无需重试。
        sdgs.enabled=false 时仍调用官方 build_random_blank，params 与旧版逐字节一致，
        历史实验的像素库缓存与断点全部保持有效。
        """
        from sdgs import build_dedup_bank  # 局部导入，避免无 SDGS 时引入额外耦合

        tr = self.cfg["training"]
        sdgs = self.cfg.get("sdgs") or {}
        sdgs_on = bool(sdgs.get("enabled", False))
        sdgs_mode = "off" if not sdgs_on else (
            "dedup_self" if sdgs.get("exclude_self", True) else "dedup"
        )

        params = {
            "patch_size": tr["patch_size"],
            "M": self._m_effective,
            "num_random_candidates_per_anchor": tr["num_random_candidates_per_anchor"],
            "anchor_processing_batch_size": tr["anchor_processing_batch_size"],
            "similarity_metric": tr["similarity_metric"],
            "sigma": self._sigma_effective,
        }
        # 只有启用 SDGS 才追加标记，保证历史实验的缓存 key 不变。
        # sdgs_impl 隔离不同实现版本的像素库缓存（v2 = topk 前按坐标去重）。
        if sdgs_on:
            params["final_M"] = self._m_effective
            params["sdgs_mode"] = sdgs_mode
            params["sdgs_impl"] = "pre_topk_v2"

        path = self._bank_path(idx, name)
        if path.exists():
            try:
                blob = torch.load(path, map_location=self.device, weights_only=False)
                if blob.get("params") == params and blob.get("config_hash") == self.cfg_hash:
                    self.stream("bank", f"复用像素库缓存 {path.name}")
                    return blob["coords"]
            except Exception:  # noqa: BLE001
                self.event("warning", f"像素库缓存损坏，重新构建：{path.name}")

        t0 = time.time()
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        seed = int(self.cfg["experiment"]["seed"]) + 7717 * (idx + 1)
        before = after = None
        request_R = self._m_effective

        # SDGS v2：在 topk 之前按坐标去重，一次调用即可得到 M 个互异坐标。
        # 实测（tools/diagnose_sdgs_candidates.py）1024 候选中每锚点互异坐标数最少 211，
        # insufficient_ratio 应为 0；若仍 > 0 则 fail-fast，不静默用重复坐标补齐。
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            if not sdgs_on:
                coords = up_tools.build_random_blank(
                    noisy,
                    patch_size=params["patch_size"],
                    M=self._m_effective,
                    num_random_candidates_per_anchor=params["num_random_candidates_per_anchor"],
                    similarity_metric=params["similarity_metric"],
                    anchor_processing_batch_size=params["anchor_processing_batch_size"],
                    sigma=params["sigma"],
                    device=noisy.device,
                )
            else:
                coords, before, after = build_dedup_bank(
                    noisy,
                    M=self._m_effective,
                    patch_size=params["patch_size"],
                    num_random_candidates_per_anchor=params["num_random_candidates_per_anchor"],
                    similarity_metric=params["similarity_metric"],
                    anchor_processing_batch_size=params["anchor_processing_batch_size"],
                    sigma=params["sigma"],
                    exclude_self=bool(sdgs.get("exclude_self", True)),
                    deduplicate=bool(sdgs.get("deduplicate", True)),
                    device=noisy.device,
                )
                request_R = after["request_R"]
                if after["insufficient_ratio"] > 0:
                    raise RuntimeError(
                        f"SDGS topk 前去重后仍有 {after['insufficient_ratio']*100:.2f}% 锚点 "
                        f"凑不满 {self._m_effective} 个互异坐标（不静默补齐）"
                    )

        if sdgs_on:
            append_jsonl(self.exp_dir / "bank_stats.jsonl", {
                "ts": _now(), "img": name, "idx": idx, "sdgs_mode": sdgs_mode,
                "sdgs_impl": "pre_topk_v2", "request_R": request_R,
                "final_M": self._m_effective,
                "retries": 0, "oversample_used": 1,
                "before": before, "after": after,
            })
            self.stream(
                "bank",
                f"SDGS[{sdgs_mode}] {name}: 重复率 {before['dup_rate']*100:.2f}% → "
                f"{after['dup_rate']*100:.2f}%, P_same {before['p_same']*100:.2f}% → "
                f"{after['p_same']*100:.2f}%, 有效候选 {after['eff_unique']:.2f}/{self._m_effective}, "
                f"候选池 {request_R} 个，topk 前去重，无需重试",
            )
        torch.save({"params": params, "config_hash": self.cfg_hash, "coords": coords}, path)
        self.bank_build_s = time.time() - t0
        self.stream("bank", f"像素库构建完成：{path.name} 用时 {self.bank_build_s:.2f}s")
        return coords

    # ---------------- CAES：固定验证伪样本与自监督验证量 ----------------

    def _build_val_pairs(self, noisy, bank, idx: int, n_pairs: int):
        """固定验证伪样本：隔离 RNG 生成一次，所有检测点复用，保证 L_t 可比。

        训练时的 up 伪样本每步随机，直接拿训练 loss 比 t 与 t-k 会被采样噪声
        淹没；这里用独立 seed 生成固定批次，且不消耗训练 RNG 流。
        """
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        seed = int(self.cfg["experiment"]["seed"]) + 99173 * (idx + 1)
        pairs = []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            for _ in range(n_pairs):
                u1, u2 = up_tools.random_noisy(noisy, bank, M=self._m_effective)
                pairs.append((u1.detach(), u2.detach()))
        self.stream("caes", f"固定验证伪样本 {n_pairs} 对（seed={seed}，隔离 RNG，不消耗训练随机流）")
        return pairs

    def _caes_eval(self, net, noisy, val_pairs, d1, d2):
        """计算自监督验证 loss 与去噪输出。绝不使用 clean / PSNR / SSIM。

        L_t：固定全局采样对 + 固定局部下采样对，两类分别在自身量纲上取均值再平均，
             避免把不同分辨率的 loss 直接混在一起。
        X_t：clamp(noisy - net(noisy))，移到 CPU 供下一步做像素稳定性比较。
        """
        net.eval()
        with torch.no_grad():
            l_up = 0.0
            for u1, u2 in val_pairs:
                l_up += float(self.loss_fn(u1 - net(u1), u2, {}))
            l_up /= max(1, len(val_pairs))
            l_sd = 0.5 * (
                float(self.loss_fn(d1 - net(d1), d2, {}))
                + float(self.loss_fn(d2 - net(d2), d1, {}))
            )
            val_loss = 0.5 * (l_up + l_sd)
            den = torch.clamp(noisy - net(noisy), 0, 1).detach().to("cpu", torch.float32)
        net.train()
        return val_loss, den

    @staticmethod
    def _caes_extra(stopper) -> dict | None:
        """把早停状态塞进 checkpoint：断点恢复后连续计数与比较基线不能丢。"""
        return {"caes": stopper.state_dict()} if stopper is not None else None

    # ---------------- 训练 ----------------

    def _train_step(self, net, opt, d_a, d_b, up1, up2):
        net.train()
        w_local, w_global = fusion_weights(self.cfg)

        # 三次 loss_fn 各用独立 state，避免相互覆盖，才能分别记录
        # 局部两项与全局一项的低频/高频原始分量（第三轮敏感性分析）。
        s_a, s_b, s_up = {}, {}, {}
        pred_a = d_a - net(d_a)
        pred_b = d_b - net(d_b)
        l_a = self.loss_fn(pred_a, d_b, s_a)
        l_b = self.loss_fn(pred_b, d_a, s_b)
        loss_zs = 0.5 * (l_a + l_b)
        pred_up = up1 - net(up1)
        loss_up = self.loss_fn(pred_up, up2, s_up)
        # 默认 1.0/1.0 时与历史 `loss_zs + loss_up` 浮点上完全等价
        loss = fuse_losses(loss_zs, loss_up, w_local, w_global)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        st = self.loss_state
        lows = [s_a.get("l_low", 0.0), s_b.get("l_low", 0.0), s_up.get("l_low", 0.0)]
        highs = [s_a.get("l_high", 0.0), s_b.get("l_high", 0.0), s_up.get("l_high", 0.0)]
        st["l_low"] = sum(lows) / 3.0
        st["l_high"] = sum(highs) / 3.0
        st["l_low_zs"], st["l_high_zs"] = (lows[0] + lows[1]) / 2.0, (highs[0] + highs[1]) / 2.0
        st["l_low_up"], st["l_high_up"] = lows[2], highs[2]
        st["w_local"], st["w_global"] = w_local, w_global
        return float(loss.detach()), float(loss_zs.detach()), float(loss_up.detach())

    def _save_ckpt(self, net, opt, sched, idx, name, step, extra: dict | None = None) -> None:
        payload = {
            "step": step,
            "image_index": idx,
            "image_name": name,
            "image_elapsed": float(getattr(self, "_cur_image_elapsed", 0.0)),
            "model": net.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "arch": {"n_chan": self.n_chan, "variant": self.arch["variant"]},
            "config_hash": self.cfg_hash,
            "elapsed": self.elapsed,
            "rng": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else [],
                "numpy": np.random.get_state(),
                "python": random.getstate(),
            },
            "effective": {"sigma_g": self._sigma_effective, "M": self._m_effective},
            "loss_state": self.loss_state,
            "paper_id": self.cfg["paper"]["id"],
            "created_at": _now(),
        }
        if extra:
            payload.update(extra)
        path = self.store.save(payload, idx, step, self.cfg_hash)
        self.set_state(
            latest_checkpoint=str(path.relative_to(self.exp_dir)),
            checkpoints=self.store.summary(),
        )
        self.stream("ckpt", f"已保存 checkpoint {path.name}（图片 {name}，step {step}）")

    def _restore(self, net, opt, sched, idx: int):
        payload, entry = self.store.latest_valid(image_index=idx, config_hash=self.cfg_hash)
        if payload is None:
            return None
        net.load_state_dict(payload["model"])
        opt.load_state_dict(payload["optimizer"])
        sched.load_state_dict(payload["scheduler"])
        torch.set_rng_state(payload["rng"]["torch"])
        if self.device.type == "cuda" and payload["rng"].get("cuda"):
            torch.cuda.set_rng_state_all(payload["rng"]["cuda"])
        np.random.set_state(payload["rng"]["numpy"])
        random.setstate(payload["rng"]["python"])
        self.elapsed = float(payload.get("elapsed", self.elapsed))
        self.session_start = time.time()
        self.loss_state = payload.get("loss_state", {}) or {}
        self._resume_image_elapsed = float(payload.get("image_elapsed", 0.0) or 0.0)
        self.stream(
            "resume",
            f"从 {entry['name']} 恢复（图片 {payload['image_name']}，已完成 {payload['step']} 次迭代）",
        )
        self.event("resume", f"断点恢复：{entry['name']} @ step {payload['step']}")
        return payload

    # ---------------- 主流程 ----------------

    def run(self) -> str:
        images = self.image_list()
        if not images:
            raise FileNotFoundError("数据集中没有可用图片")

        completed = {r["name"] for r in read_jsonl(self.images_path)}
        prior = self.state.get("completed_images") or []
        completed |= set(prior)

        self.set_state(
            status="running",
            pid=os.getpid(),
            config_hash=self.cfg_hash,
            device=str(self.device),
            started_at=self.state.get("started_at") or _now(),
            total_images=len(images),
            completed_images=sorted(completed),
            error=None,
            message="运行中",
            attempt=self.state.get("attempt", 1),
        )
        self.event("start", f"实验启动，共 {len(images)} 张图片，设备 {self.device}")
        self.stream("start", f"device={self.device} config_hash={self.cfg_hash} images={len(images)}")

        self.sampler = ResourceSampler(self.resource_path, interval=1.0)
        self.sampler.start()

        results = []
        try:
            for idx, path in enumerate(images):
                name = path.name
                if name in completed:
                    self.stream("skip", f"跳过已完成图片 {name}")
                    continue
                status = self._run_image(idx, name, path, len(images), completed)
                if status in ("paused", "stopped"):
                    self._record_sampler_peak()
                    return status
                results.append(name)
                completed.add(name)
                self.set_state(completed_images=sorted(completed))

            summary = self._summarize(images)
            self._record_sampler_peak()
            self.set_state(
                status="completed",
                finished_at=_now(),
                progress=1.0,
                message="实验完成",
                summary=summary,
                elapsed_seconds=self.elapsed + (time.time() - self.session_start),
                pid=None,
            )
            self.event("completed", f"实验完成，平均 PSNR {summary['avg_psnr_final']:.4f} dB")
            self.stream("done", f"完成：{summary}")
            return "completed"

        except torch.cuda.OutOfMemoryError as exc:  # type: ignore[attr-defined]
            self._record_sampler_peak()
            msg = (
                "CUDA 显存不足。可尝试：降低 dataset.crop（如 128）、降低 "
                "training.anchor_processing_batch_size、或降低 training.M。"
                "注意：改动这些参数会改变复现条件，标准复现实验不建议调整。"
            )
            self.set_state(status="failed", error=f"OutOfMemoryError: {exc}", message=msg, finished_at=_now(), pid=None)
            self.event("failed", f"CUDA OOM：{exc}")
            self.stream("error", msg)
            return "failed"
        except KeyboardInterrupt:
            self.set_state(status="stopped", message="用户中断", finished_at=_now(), pid=None)
            self.event("stop", "进程收到中断信号")
            return "stopped"
        except CheckpointError as exc:
            self.set_state(status="failed", error=str(exc), message="没有可用 checkpoint", finished_at=_now(), pid=None)
            self.event("failed", f"checkpoint 不可用：{exc}")
            return "failed"
        except Exception as exc:  # noqa: BLE001
            tb = traceback.format_exc()
            self.set_state(
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                traceback=tb,
                message="执行失败，可从最近 checkpoint 重试",
                finished_at=_now(),
                pid=None,
            )
            self.event("failed", f"{type(exc).__name__}: {exc}")
            self.stream("error", tb)
            return "failed"
        finally:
            if self.sampler:
                self.sampler.stop()

    def _record_sampler_peak(self) -> None:
        """整卡采样峰值（含桌面等其他进程），与 torch 单图峰值分开记。"""
        if self.sampler and self.sampler.peak_mem_mb:
            self.set_state(peak_gpu_card_mb=round(self.sampler.peak_mem_mb, 1))

    def _run_image(self, idx: int, name: str, path: Path, total: int, completed: set[str]) -> str:
        tr = self.cfg["training"]
        self._sigma_effective = self._effective_sigma()
        self._m_effective = self._effective_m()

        torch.manual_seed(int(self.cfg["experiment"]["seed"]) * 1000 + idx)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(self.cfg["experiment"]["seed"]) * 1000 + idx)
        np.random.seed(int(self.cfg["experiment"]["seed"]) * 1000 + idx)
        random.seed(int(self.cfg["experiment"]["seed"]) * 1000 + idx)

        clean = self._load_image(path).to(self.device)
        noisy = up_utils.add_noise(clean, self.cfg["noise"]["type"], self.cfg["noise"]["level"]).to(self.device)
        self.n_chan = clean.shape[1]

        d1, d2, d3, d4 = up_tools.content_aware_downsample_larger_region(noisy)
        bank = self._prepare_bank(noisy, idx, name)

        # ---- CAES 初始化：固定验证伪样本 + 判定器 ----
        caes_conf = CAESConfig.from_cfg(self.cfg)
        val_pairs = (
            self._build_val_pairs(noisy, bank, idx, caes_conf.val_pairs)
            if caes_conf.evaluating
            else []
        )
        stopper = (
            ConvergenceAwareEarlyStopper(caes_conf, tr["scheduler_milestones"])
            if caes_conf.evaluating
            else None
        )

        net = build_network(self.cfg, self.n_chan).to(self.device)
        opt = self._make_optimizer(net)
        sched = MultiStepLR(opt, milestones=list(tr["scheduler_milestones"]), gamma=tr["scheduler_gamma"])

        start_step = 0
        payload = self._restore(net, opt, sched, idx) if self.resume else None
        if payload and payload["image_name"] == name:
            start_step = int(payload["step"])
            if stopper is not None:
                stopper.load_state_dict(payload.get("caes"))
                self.stream("caes", f"恢复早停状态：hits={stopper.hits} last_check_step={stopper.last_check_step}")
        elif payload:
            self.event("warning", f"checkpoint 图片({payload['image_name']})与当前({name})不一致，从头训练")
            net = build_network(self.cfg, self.n_chan).to(self.device)
            opt = self._make_optimizer(net)
            sched = MultiStepLR(opt, milestones=list(tr["scheduler_milestones"]), gamma=tr["scheduler_gamma"])

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        with torch.no_grad():
            psnr_noisy = _psnr(torch.nn.functional.mse_loss(clean, noisy).item())

        max_epoch = int(tr["max_epoch"])
        ckpt_interval = max(1, int(self.cfg["checkpoint"]["interval"]))
        log_interval = max(1, int(tr["log_interval"]))
        probe_interval = max(0, int(tr.get("probe_psnr_interval") or 0))
        # legacy 原型仅在 CAES 未启用时生效，避免两套早停逻辑同时触发
        legacy_stopper = (
            EarlyStopper(
                int(self.cfg["innovation"]["early_stop_patience"]),
                float(self.cfg["innovation"]["early_stop_min_delta"]),
            )
            if self.cfg["innovation"].get("early_stop") and not caes_conf.active
            else None
        )

        self.stream(
            "image",
            f"--- [{idx + 1}/{total}] {name} 开始，σ_g={self._sigma_effective} M={self._m_effective} "
            f"iters={start_step}→{max_epoch} 初始 PSNR={psnr_noisy:.4f} dB "
            f"arch={self.arch['variant']} "
            f"caes={'off' if not caes_conf.enabled else caes_conf.mode}",
        )

        step = start_step
        image_t0 = time.time()
        resume_elapsed = float(getattr(self, "_resume_image_elapsed", 0.0) or 0.0)
        self._resume_image_elapsed = 0.0

        def cur_image_elapsed() -> float:
            return resume_elapsed + (time.time() - image_t0)

        while step < max_epoch:
            cmd = self.poll_control()
            if cmd in ("pause", "stop"):
                self._cur_image_elapsed = cur_image_elapsed()
                self._save_ckpt(net, opt, sched, idx, name, step, extra=self._caes_extra(stopper))
                status = "paused" if cmd == "pause" else "stopped"
                self._record_sampler_peak()
                self.set_state(
                    status=status,
                    pid=None if status == "stopped" else os.getpid(),
                    message="已暂停，可继续" if status == "paused" else "已停止，保留已有结果",
                    current_image=name,
                    current_step=step,
                    max_step=max_epoch,
                    elapsed_seconds=self.elapsed + self._cur_image_elapsed,
                )
                self.stream("control", f"{name} 在 step {step} 处{'暂停' if status == 'paused' else '停止'}")
                return status

            t_iter = time.perf_counter()
            up1, up2 = up_tools.random_noisy(noisy, bank, M=self._m_effective)
            if step % 2 == 0:
                d_a, d_b = d1, d2
            else:
                d_a, d_b = d3, d4
            loss, loss_zs, loss_up = self._train_step(net, opt, d_a, d_b, up1, up2)
            sched.step()
            dt = time.perf_counter() - t_iter
            self.iter_times.append(dt)
            step += 1

            # CAES 检测点放在 checkpoint 之前：保证 ckpt 里存的是本次 observe 之后的状态，
            # 断点恢复后 last_check_step / hits 才能接续，不会把比较窗口拉长。
            caes_info = None
            if stopper is not None and step % caes_conf.check_interval == 0:
                val_loss, den = self._caes_eval(net, noisy, val_pairs, d1, d2)
                caes_info = stopper.observe(step, val_loss, den)
                if caes_info["skipped"] == "lr_milestone":
                    self.event("caes", f"{name} step {step} 跨过 lr 里程碑，重建观察基线")

            if step % log_interval == 0 or step == max_epoch:
                probe = None
                if probe_interval and step % probe_interval == 0:
                    # 诊断探针：用干净参考算 PSNR，仅记录，不影响训练与早停
                    with torch.no_grad():
                        den = torch.clamp(noisy - net(noisy), 0, 1)
                        probe = _psnr(torch.nn.functional.mse_loss(clean, den).item())
                self._log_metrics(idx, name, step, cur_image_elapsed(), loss, loss_zs, loss_up, opt, total, max_epoch, probe, caes_info)

            if step % ckpt_interval == 0:
                self._cur_image_elapsed = cur_image_elapsed()
                self._save_ckpt(net, opt, sched, idx, name, step, extra=self._caes_extra(stopper))

            if caes_info and caes_info["stop"]:
                self.stream(
                    "caes",
                    f"{name} 触发 CAES 早停于 step {step}（mode={caes_conf.mode}, "
                    f"R_L={caes_info['r_loss']}, R_X={caes_info['r_image']}）",
                )
                self.event("caes_stop", f"{name} CAES stop @ {step} mode={caes_conf.mode}")
                break

            if legacy_stopper and legacy_stopper.step(loss):
                self.stream("early_stop", f"{name} 触发 legacy 早停于 step {step}（未验证创新策略）")
                self.event("early_stop", f"{name} early stop @ {step}")
                break

        if self.device.type == "cuda":
            self.current_peak_mb = torch.cuda.max_memory_allocated() / 1024 / 1024

        psnr_final, ssim, denoised = self._evaluate(net, noisy, clean)
        image_time = cur_image_elapsed()

        save_image(noisy.squeeze(0), self.out_dir / "noisy" / f"{Path(name).stem}.png")
        save_image(denoised.squeeze(0), self.out_dir / "denoised" / f"{Path(name).stem}.png")
        save_image(clean.squeeze(0), self.out_dir / "clean" / f"{Path(name).stem}.png")

        params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        record = {
            "index": idx,
            "name": name,
            "psnr_noisy": round(psnr_noisy, 4),
            "psnr_final": round(psnr_final, 4),
            "ssim_final": round(float(ssim), 4),
            "time_s": round(image_time, 2),
            "params": int(params),
            "peak_mem_mb": round(self.current_peak_mb, 1),
            "steps": step,
            "early_stopped": bool(stopper and stopper.stopped),
            "caes_mode": caes_conf.mode if caes_conf.enabled else "off",
            "caes_stop_step": stopper.stop_step if stopper else None,
            "caes_checks": len(stopper.observations) if stopper else 0,
            "finished_at": _now(),
            "seed": int(self.cfg["experiment"]["seed"]) * 1000 + idx,
        }
        append_jsonl(self.images_path, record)
        self.elapsed += image_time
        self.stream(
            "image",
            f"{name} 完成：{psnr_noisy:.4f}→{psnr_final:.4f} dB, SSIM={ssim:.4f}, "
            f"steps={step}{' (CAES)' if record['early_stopped'] else ''}, "
            f"{image_time:.1f}s, 参数 {params}, 峰值显存 {self.current_peak_mb:.0f}MB",
        )
        self.set_state(
            current_image=name,
            current_step=step,
            max_step=max_epoch,
            elapsed_seconds=self.elapsed,
            progress=round((len(completed) + 1) / total, 4),
        )

        del net, opt, sched
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return "ok"

    def _make_optimizer(self, net):
        tr = self.cfg["training"]
        if tr["optimizer"].lower() == "adam":
            return optim.Adam(net.parameters(), lr=tr["lr"])
        return optim.AdamW(net.parameters(), lr=tr["lr"])

    def _effective_sigma(self) -> int:
        tr = self.cfg["training"]
        lvl = self.cfg["noise"]["level"]
        if tr["auto_override_by_noise"] and self.cfg["noise"]["type"] == "gaussian":
            if lvl > 25:
                return 15
            if lvl == 25:
                return 10
            return 8
        return int(tr["sigma_g"])

    def _effective_m(self) -> int:
        tr = self.cfg["training"]
        lvl = self.cfg["noise"]["level"]
        if tr["auto_override_by_noise"] and self.cfg["noise"]["type"] == "gaussian":
            if lvl > 25:
                return 8
            if lvl == 25:
                return 8
            return 4
        return int(tr["M"])

    def _evaluate(self, net, noisy, clean):
        net.eval()
        with torch.no_grad():
            denoised = torch.clamp(noisy - net(noisy), 0, 1)
            mse = torch.nn.functional.mse_loss(clean, denoised).item()
            psnr = _psnr(mse)
            ssim = up_utils.ssim_torch(clean, denoised).item()
        return psnr, ssim, denoised

    def _avg_iter(self) -> float:
        return sum(self.iter_times) / len(self.iter_times) if self.iter_times else 0.0

    def _log_metrics(self, idx, name, step, image_elapsed, loss, loss_zs, loss_up, opt, total, max_epoch, probe_psnr=None, caes=None) -> None:
        avg_iter = self._avg_iter()
        done_images = len(self.state.get("completed_images") or [])
        remaining_iters = (max_epoch - step) + max(0, total - done_images - 1) * max_epoch
        gpu_mem = None
        if self.device.type == "cuda":
            gpu_mem = torch.cuda.memory_allocated() / 1024 / 1024
        reserve = torch.cuda.memory_reserved() / 1024 / 1024 if self.device.type == "cuda" else None
        torch_peak = torch.cuda.max_memory_allocated() / 1024 / 1024 if self.device.type == "cuda" else None
        sample = {
            "ts": time.time(),
            "image_index": idx,
            "image": name,
            "step": step,
            "max_step": max_epoch,
            "loss": round(loss, 6),
            "loss_zs": round(loss_zs, 6),
            "loss_up": round(loss_up, 6),
            "lr": opt.param_groups[0]["lr"],
            "iter_ms": round(avg_iter * 1000, 2),
            "image_elapsed_s": round(image_elapsed, 1),
            "gpu_mem_alloc_mb": round(gpu_mem, 1) if gpu_mem is not None else None,
            "gpu_mem_reserved_mb": round(reserve, 1) if reserve is not None else None,
            "gpu_peak_alloc_mb": round(torch_peak, 1) if torch_peak is not None else None,
            "eta_s": round(avg_iter * remaining_iters + 2.0 * max(0, total - done_images - 1), 1),
            # alpha/beta = 低/高频权重（实验 A，历史字段名保持不变）
            "alpha": self.cfg["loss"]["alpha"],
            "beta": self.cfg["loss"]["beta"],
            # w_local/w_global = 局部/全局融合权重（实验 B，本轮新增）
            "w_local": self.loss_state.get("w_local", 1.0),
            "w_global": self.loss_state.get("w_global", 1.0),
            # 原始频域分量（三次调用均值）与局部/全局各自的分量
            "l_low": round(self.loss_state.get("l_low", 0.0), 6),
            "l_high": round(self.loss_state.get("l_high", 0.0), 6),
            "l_low_zs": round(self.loss_state.get("l_low_zs", 0.0), 6),
            "l_high_zs": round(self.loss_state.get("l_high_zs", 0.0), 6),
            "l_low_up": round(self.loss_state.get("l_low_up", 0.0), 6),
            "l_high_up": round(self.loss_state.get("l_high_up", 0.0), 6),
            # 实际加权后的低频/高频损失，避免只记录总 Loss
            "loss_low_weighted": round(self.loss_state.get("l_low", 0.0) * self.cfg["loss"]["alpha"], 6),
            "loss_high_weighted": round(self.loss_state.get("l_high", 0.0) * self.cfg["loss"]["beta"], 6),
            # 局部/全局原始损失各自被权重放大后的值（原始值见 loss_zs / loss_up）
            "loss_local_weighted": round(loss_zs * self.loss_state.get("w_local", 1.0), 6),
            "loss_global_weighted": round(loss_up * self.loss_state.get("w_global", 1.0), 6),
        }
        if probe_psnr is not None:
            # 诊断字段：需要干净参考，正式推理场景不存在，仅供分析使用
            sample["psnr_clean"] = round(probe_psnr, 4)
        if caes is not None:
            # CAES 自监督判定明细：可视化与阈值标定都从这里取，绝不依赖干净图
            sample["caes_val_loss"] = caes["val_loss"]
            sample["caes_r_loss"] = caes["r_loss"]
            sample["caes_r_image"] = caes["r_image"]
            sample["caes_hits"] = caes["hits"]
            sample["caes_skipped"] = caes["skipped"]
            sample["caes_stop"] = caes["stop"]
        append_jsonl(self.metrics_path, sample)
        self.set_state(
            current_image=name,
            current_step=step,
            max_step=max_epoch,
            progress=round((done_images + step / max_epoch) / total, 4),
            elapsed_seconds=round(self.elapsed + image_elapsed, 1),
            eta_seconds=sample["eta_s"],
            iter_ms=sample["iter_ms"],
            last_loss=sample["loss"],
            peak_gpu_mem_mb=sample["gpu_peak_alloc_mb"],
        )

    def _summarize(self, images: list[Path]) -> dict:
        rows = read_jsonl(self.images_path)
        if not rows:
            return {"count": 0, "avg_psnr_final": 0.0, "avg_ssim_final": 0.0, "avg_time_s": 0.0}
        psnr = [r["psnr_final"] for r in rows]
        ssim = [r["ssim_final"] for r in rows]
        times = [r["time_s"] for r in rows]
        steps = [r["steps"] for r in rows]
        return {
            "count": len(rows),
            "avg_psnr_final": round(float(np.mean(psnr)), 4),
            "avg_psnr_noisy": round(float(np.mean([r["psnr_noisy"] for r in rows])), 4),
            "avg_ssim_final": round(float(np.mean(ssim)), 4),
            "avg_time_s": round(float(np.mean(times)), 2),
            "total_time_s": round(float(np.sum(times)), 1),
            "avg_steps": round(float(np.mean(steps)), 1),
            "early_stopped_count": sum(1 for r in rows if r.get("early_stopped")),
            "peak_mem_mb": round(float(np.max([r.get("peak_mem_mb") or 0 for r in rows])), 1),
            "params": rows[0].get("params"),
            "arch_variant": self.arch["variant"],
            "arch_label": self.arch["label"],
            "receptive_field": self.arch["receptive_field"],
            "images_total": len(images),
        }
