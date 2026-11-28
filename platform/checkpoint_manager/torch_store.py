"""实验状态量（模型/优化器/RNG/采样器）的落盘、校验与回退。

一个 checkpoint 由两部分组成：
  ckpt_img{ii}_step{ssss}.pt   —— torch.save 的载荷
  manifest.json                —— 每个 checkpoint 的 sha256、时间、步数、配置指纹

写入顺序固定为「先载荷、后 manifest」，因此任何时刻被强杀都不会产生
「manifest 声称存在但载荷损坏」的错位；读取时再用 sha256 复核一遍。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from .store import atomic_write_json, prune_old, read_json, sha256_file


class CheckpointError(RuntimeError):
    pass


class CheckpointStore:
    def __init__(self, root: Path, keep_last: int = 3):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "manifest.json"
        self.keep_last = keep_last
        self.manifest: dict[str, Any] = read_json(self.manifest_path, {"entries": {}}) or {"entries": {}}

    # ---------- 写 ----------
    def save(self, payload: dict, image_index: int, step: int, config_hash: str) -> Path:
        import torch  # 局部导入，便于没有 torch 的机器上仍可做纯校验

        name = f"ckpt_img{image_index:03d}_step{step:05d}.pt"
        path = self.root / name
        tmp = path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        with open(tmp, "rb+") as f:  # rb+ 才能拿到可 fsync 的写句柄（Windows 上 rb 会 EBADF）
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

        entry = {
            "name": name,
            "image_index": int(image_index),
            "step": int(step),
            "config_hash": config_hash,
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.manifest["entries"][name] = entry
        self.manifest["latest"] = name
        atomic_write_json(self.manifest_path, self.manifest)

        self._prune(image_index)
        return path

    def _prune(self, current_image_index: int) -> None:
        """同一张图只保留最近 keep_last 个；更早的图只保留最后一个（用于图片级恢复）。"""
        entries = self.manifest["entries"]
        by_image: dict[int, list[dict]] = {}
        for e in entries.values():
            by_image.setdefault(e["image_index"], []).append(e)

        to_remove: list[dict] = []
        for img_idx, items in by_image.items():
            items.sort(key=lambda e: e["step"], reverse=True)
            keep = items[: self.keep_last] if img_idx == current_image_index else items[:1]
            to_remove.extend(items[len(keep):])

        if not to_remove:
            return
        for e in to_remove:
            try:
                (self.root / e["name"]).unlink()
            except OSError:
                pass
            entries.pop(e["name"], None)
        atomic_write_json(self.manifest_path, self.manifest)
        prune_old([], 0)  # no-op，保持导入一致性

    # ---------- 读 ----------
    def list_entries(self) -> list[dict]:
        return sorted(
            self.manifest.get("entries", {}).values(),
            key=lambda e: (e["image_index"], e["step"]),
        )

    def latest_valid(self, image_index: int | None = None, config_hash: str | None = None):
        """返回 (payload, entry)；按 step 倒序尝试。

        语义区分（重要）：
          * 指纹不符 → 说明配置变了，返回 (None, None)，让调用方从头训练；
          * 指纹相符但文件损坏/校验失败 → 抛 CheckpointError，避免「静默地从 0 重跑」
            把已有的真实进度丢掉，同时把损坏原因告诉用户。
        """
        import torch

        candidates = self.list_entries()
        if image_index is not None:
            candidates = [e for e in candidates if e["image_index"] == image_index]
        candidates.sort(key=lambda e: (e["image_index"], e["step"]), reverse=True)

        problems: list[str] = []
        mismatched = 0
        for entry in candidates:
            if config_hash is not None and entry.get("config_hash") != config_hash:
                mismatched += 1
                problems.append(f"{entry['name']}: 配置指纹不匹配（{entry.get('config_hash')} != {config_hash}）")
                continue
            path = self.root / entry["name"]
            if not path.exists():
                problems.append(f"{entry['name']}: 文件缺失")
                continue
            if sha256_file(path) != entry.get("sha256"):
                problems.append(f"{entry['name']}: sha256 校验失败")
                continue
            try:
                payload = torch.load(path, map_location="cpu", weights_only=False)
            except Exception as exc:  # noqa: BLE001
                problems.append(f"{entry['name']}: 反序列化失败 {exc}")
                continue
            if config_hash is not None and payload.get("config_hash") not in (None, config_hash):
                mismatched += 1
                problems.append(f"{entry['name']}: 载荷内配置指纹不匹配")
                continue
            return payload, entry

        if problems and mismatched < len(candidates):
            raise CheckpointError("没有可用的 checkpoint：\n  " + "\n  ".join(problems))
        return None, None

    def summary(self) -> dict:
        entries = self.list_entries()
        return {
            "count": len(entries),
            "latest": self.manifest.get("latest"),
            "total_bytes": sum(e.get("bytes", 0) for e in entries),
            "entries": entries[-8:],
        }
