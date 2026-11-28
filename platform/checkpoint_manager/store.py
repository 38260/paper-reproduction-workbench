"""通用原子写与校验工具：供 checkpoint、状态文件、配置快照共用。

设计目标：
1. 写入要么完整成功，要么保持原文件不变（写临时文件 + fsync + os.replace）。
2. 读取时能识别损坏文件（sha256 校验 + 解析异常），并支持回退到上一个有效版本。
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable


def atomic_write_bytes(path: Path, data: bytes, retries: int = 8) -> None:
    """原子替换写入。

    Windows 上若目标文件正被其他进程以不带 FILE_SHARE_DELETE 的方式打开（例如工作台
    正在读 state.json），`os.replace` 会抛 PermissionError(WinError 5)。这里做短暂重试，
    避免一次读竞争就把长实验判成失败。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        last_exc: OSError | None = None
        for attempt in range(retries):
            try:
                os.replace(tmp_name, path)
                return
            except PermissionError as exc:  # 目标被占用
                last_exc = exc
                time.sleep(0.03 * (attempt + 1))
        raise last_exc  # type: ignore[misc]
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2))


def read_json(path: Path, default: Any = None, retries: int = 3) -> Any:
    """读 JSON；对「正在被原子替换」造成的瞬时解析失败做少量重试。"""
    path = Path(path)
    if not path.exists():
        return default
    for attempt in range(retries):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            if attempt == retries - 1:
                return default
            time.sleep(0.03)
    return default


def append_jsonl(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    out: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                # 进程被强杀时最后一行可能写一半，跳过即可
                continue
    return out


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prune_old(files: Iterable[Path], keep: int) -> list[Path]:
    """按修改时间保留最新的 keep 个，返回被删除的文件列表。"""
    files = sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)
    removed = []
    for p in files[keep:]:
        try:
            p.unlink()
            removed.append(p)
        except OSError:
            pass
    return removed


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:.1f}{unit}"
        n /= 1024.0
    return f"{n:.1f}PB"


def human_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or seconds != seconds:
        return "--"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"
