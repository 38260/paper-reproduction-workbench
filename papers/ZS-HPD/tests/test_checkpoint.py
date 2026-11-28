"""checkpoint 原子写与损坏回退的单元测试。

要点：
  * 写 checkpoint 前后 manifest 必须自洽；
  * 载荷被外部截断/篡改时，`latest_valid` 必须报错而不是静默返回坏数据；
  * 存在多个历史 checkpoint 时，应回退到上一个有效版本。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "platform"))

torch = pytest.importorskip("torch")

from checkpoint_manager.store import atomic_write_json, read_json  # noqa: E402
from checkpoint_manager.torch_store import CheckpointError, CheckpointStore  # noqa: E402


def _payload(step: int, fp: str = "abc123"):
    return {"step": step, "model": {"w": torch.zeros(2)}, "config_hash": fp}


def test_save_and_load(tmp_path):
    store = CheckpointStore(tmp_path, keep_last=3)
    store.save(_payload(100), image_index=0, step=100, config_hash="abc123")
    payload, entry = store.latest_valid(image_index=0, config_hash="abc123")
    assert payload["step"] == 100
    assert entry["sha256"]


def test_manifest_persisted(tmp_path):
    store = CheckpointStore(tmp_path, keep_last=3)
    store.save(_payload(100), 0, 100, "abc123")
    manifest = read_json(tmp_path / "manifest.json")
    assert manifest["latest"].startswith("ckpt_img000_step00100")
    assert len(manifest["entries"]) == 1


def test_corrupt_latest_falls_back(tmp_path):
    store = CheckpointStore(tmp_path, keep_last=5)
    store.save(_payload(100), 0, 100, "abc123")
    path = store.save(_payload(200), 0, 200, "abc123")
    # 模拟写入中途断电：文件被截断
    path.write_bytes(b"partial")
    payload, entry = store.latest_valid(image_index=0, config_hash="abc123")
    assert payload["step"] == 100
    assert entry["step"] == 100


def test_all_corrupt_raises(tmp_path):
    store = CheckpointStore(tmp_path, keep_last=5)
    p = store.save(_payload(100), 0, 100, "abc123")
    p.write_bytes(b"x")
    with pytest.raises(CheckpointError):
        store.latest_valid(image_index=0, config_hash="abc123")


def test_fingerprint_mismatch_skipped(tmp_path):
    store = CheckpointStore(tmp_path, keep_last=5)
    store.save(_payload(100, fp="other"), 0, 100, "other")
    payload, entry = store.latest_valid(image_index=0, config_hash="abc123")
    assert payload is None and entry is None


def test_prune_keeps_one_per_old_image(tmp_path):
    store = CheckpointStore(tmp_path, keep_last=2)
    for s in (100, 200):
        store.save(_payload(s), 0, s, "abc123")
    store.save(_payload(100), 1, 100, "abc123")
    store.save(_payload(200), 1, 200, "abc123")
    entries = store.list_entries()
    img0 = [e for e in entries if e["image_index"] == 0]
    img1 = [e for e in entries if e["image_index"] == 1]
    assert len(img1) == 2          # 当前图片保留 keep_last 个
    assert len(img0) == 1          # 旧图片只保留最后一个


def test_atomic_json_write_is_complete(tmp_path):
    target = tmp_path / "state.json"
    atomic_write_json(target, {"a": 1})
    atomic_write_json(target, {"a": 2, "b": [1, 2, 3]})
    assert read_json(target) == {"a": 2, "b": [1, 2, 3]}
    assert not list(tmp_path.glob("*.tmp"))
