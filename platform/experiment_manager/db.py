"""实验元数据的 SQLite 存储。

只存「索引信息」（谁、什么时候、什么配置、什么状态）；
真正的过程数据（metrics / events / 图片结果 / checkpoint）都在实验目录下的文件里，
因此数据库损坏不会丢实验，删库也能通过扫描 experiments/ 目录重建。
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "experiments.db"
LOCK = threading.RLock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id            TEXT PRIMARY KEY,
    paper_id      TEXT NOT NULL,
    name          TEXT,
    mode          TEXT,
    purpose       TEXT,
    status        TEXT NOT NULL,
    dir           TEXT NOT NULL,
    config_path   TEXT,
    config_json   TEXT,
    seed          INTEGER,
    created_at    TEXT,
    updated_at    TEXT,
    started_at    TEXT,
    finished_at   TEXT,
    pid           INTEGER,
    attempts      INTEGER DEFAULT 0,
    error         TEXT,
    message       TEXT,
    progress      REAL DEFAULT 0,
    summary_json  TEXT,
    elapsed_seconds REAL,
    eta_seconds     REAL,
    current_image   TEXT,
    current_step    INTEGER,
    max_step        INTEGER,
    iter_ms         REAL,
    last_loss       REAL,
    peak_gpu_mem_mb REAL
);
CREATE INDEX IF NOT EXISTS idx_exp_paper ON experiments(paper_id, created_at DESC);
"""

# 运行期展示字段：老库升级时按需补列（SQLite 不支持 IF NOT EXISTS 加列）
RUNTIME_COLUMNS = {
    "elapsed_seconds": "REAL",
    "eta_seconds": "REAL",
    "current_image": "TEXT",
    "current_step": "INTEGER",
    "max_step": "INTEGER",
    "iter_ms": "REAL",
    "last_loss": "REAL",
    "peak_gpu_mem_mb": "REAL",
}


def _migrate(conn: sqlite3.Connection) -> None:
    existing = {r["name"] for r in conn.execute("PRAGMA table_info(experiments)").fetchall()}
    for name, typ in RUNTIME_COLUMNS.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE experiments ADD COLUMN {name} {typ}")
    conn.commit()


class ResilientConnection:
    """sqlite3 连接的轻量代理，遇到 WAL 被外部进程回收等 I/O 故障时自动重连一次。

    背景：工作台是长驻进程，而外部工具（sqlite 命令行、我自己的调试脚本）打开同一个库后
    正常关闭会把 -wal/-shm 删掉，长驻连接随即报 "disk I/O error"。这类故障是暂时的，
    重连即可恢复；真正的结构损坏（malformed）仍然会抛出去。
    """

    def __init__(self, db_path: Path | str = DB_PATH):
        self._path = str(db_path)
        self._lock = threading.RLock()
        self._conn = self._open()
        self.reconnects = 0

    def _open(self) -> sqlite3.Connection:
        Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        c = sqlite3.connect(self._path, timeout=10, check_same_thread=False)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=NORMAL")
        return c

    def _heal(self) -> None:
        try:
            self._conn.close()
        except Exception:  # noqa: BLE001
            pass
        self._conn = self._open()
        self._migrate()
        self.reconnects += 1

    def _migrate(self) -> None:
        self._conn.executescript(SCHEMA)
        _migrate(self._conn)

    def execute(self, sql, params=()):
        with self._lock:
            try:
                return self._conn.execute(sql, params)
            except sqlite3.OperationalError as exc:
                if "disk I/O" in str(exc) or "malformed" in str(exc):
                    self._heal()
                    return self._conn.execute(sql, params)
                raise

    def executemany(self, sql, seq):
        with self._lock:
            return self._conn.executemany(sql, seq)

    def executescript(self, script):
        with self._lock:
            return self._conn.executescript(script)

    def commit(self):
        with self._lock:
            return self._conn.commit()

    def rollback(self):
        with self._lock:
            return self._conn.rollback()

    def close(self):
        with self._lock:
            return self._conn.close()


def connect(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    # 工作台的 API 请求跑在线程池里，后台同步线程也要读同一个连接，
    # 因此关闭线程检查，写操作由 db.LOCK 串行化（SQLite 单写者）。
    conn = sqlite3.connect(str(db_path), timeout=10, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    _migrate(conn)
    return conn


def row_to_dict(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    d = dict(row)
    if d.get("summary_json"):
        try:
            d["summary"] = json.loads(d["summary_json"])
        except json.JSONDecodeError:
            d["summary"] = None
    d.pop("summary_json", None)
    if d.get("config_json"):
        try:
            d["config"] = json.loads(d["config_json"])
        except json.JSONDecodeError:
            d["config"] = None
    d.pop("config_json", None)
    return d


def upsert(conn: sqlite3.Connection, data: dict[str, Any]) -> None:
    cols = list(data.keys())
    placeholders = ",".join("?" for _ in cols)
    updates = ",".join(f"{c}=excluded.{c}" for c in cols if c != "id")
    sql = f"INSERT INTO experiments ({','.join(cols)}) VALUES ({placeholders}) ON CONFLICT(id) DO UPDATE SET {updates}"
    with LOCK:
        conn.execute(sql, [data[c] for c in cols])
        conn.commit()


def update(conn: sqlite3.Connection, exp_id: str, **fields) -> None:
    if not fields:
        return
    sets = ",".join(f"{k}=?" for k in fields)
    with LOCK:
        conn.execute(f"UPDATE experiments SET {sets} WHERE id=?", [*fields.values(), exp_id])
        conn.commit()


def get(conn: sqlite3.Connection, exp_id: str) -> dict | None:
    # 读也要串行：sqlite3 连接对象不是线程安全的，多线程并发 execute 会抛
    # "bad parameter or other API misuse"，表现为接口偶发 500。
    with LOCK:
        row = conn.execute("SELECT * FROM experiments WHERE id=?", (exp_id,)).fetchone()
    return row_to_dict(row)


def list_experiments(conn: sqlite3.Connection, paper_id: str | None = None, limit: int = 100) -> list[dict]:
    with LOCK:
        if paper_id:
            rows = conn.execute(
                "SELECT * FROM experiments WHERE paper_id=? ORDER BY created_at DESC LIMIT ?", (paper_id, limit)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM experiments ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    return [row_to_dict(r) for r in rows]
