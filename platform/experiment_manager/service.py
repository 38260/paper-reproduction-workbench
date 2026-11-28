"""实验生命周期编排：创建 / 启动 / 暂停 / 恢复 / 停止 / 重试 / 同步状态 / 导出报告。

状态机（DB 侧）：
    pending ──start──> running ──(pause 信号)──> pausing ──(进程退出)──> paused
       │                  │                                        │
       │                  ├──(stop 信号)──> stopping ──> stopped   │
       │                  ├──(正常结束)──> completed                │
       │                  └──(异常退出)──> failed ──retry──> running
       └──────────────────── resume(start) ───────────────────────┘
真正的事实来源是实验目录里的 state.json，DB 只是它的一份索引。
"""

from __future__ import annotations

import json
import random

import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from checkpoint_manager.store import atomic_write_json, read_json, read_jsonl
from experiment_manager import db as dbm
from task_runner.launcher import default_python, pid_alive, spawn

ROOT = Path(__file__).resolve().parents[2]
PAPERS_DIR = ROOT / "papers"
ACTIVE_STATUSES = {"running", "pausing", "stopping"}
MAX_AUTO_ATTEMPTS = 3


# ---------------------------------------------------------------- 论文注册表

def list_papers() -> list[dict]:
    papers = []
    for meta in sorted(PAPERS_DIR.glob("*/paper.yaml")):
        data = yaml.safe_load(meta.read_text(encoding="utf-8"))
        data.setdefault("id", meta.parent.name)
        data["_dir"] = str(meta.parent)
        papers.append(data)
    return papers


def get_paper(paper_id: str) -> dict:
    for p in list_papers():
        if p["id"].lower() == paper_id.lower():
            return p
    # 兜底：直接按目录名找一次，避免目录扫描瞬时失败导致「论文未登记」
    direct = PAPERS_DIR / paper_id / "paper.yaml"
    if direct.exists():
        data = yaml.safe_load(direct.read_text(encoding="utf-8")) or {}
        data.setdefault("id", paper_id)
        data["_dir"] = str(direct.parent)
        return data
    raise KeyError(f"未登记的论文：{paper_id}")


# ---------------------------------------------------------------- 配置组装

def _load_toml(path: Path) -> dict:
    import tomllib

    with open(path, "rb") as f:
        return tomllib.load(f)


def build_config(paper: dict, mode: str, overrides: dict | None = None) -> dict:
    templates = paper.get("config_templates", {})
    tpl_name = templates.get(mode) or templates.get("quick")
    tpl_path = (Path(paper["_dir"]) / tpl_name).resolve()
    cfg = _load_toml(tpl_path)
    cfg.setdefault("paper", {})["id"] = paper["id"]
    cfg.setdefault("experiment", {})["mode"] = mode

    if overrides:
        for section, values in overrides.items():
            if not isinstance(values, dict):
                cfg[section] = values
                continue
            cfg.setdefault(section, {})
            cfg[section].update({k: v for k, v in values.items() if v is not None})

    ds = cfg.setdefault("dataset", {})
    if not ds.get("path"):
        ds["path"] = paper["dataset_dir"]
    return cfg


def _exp_id(paper_id: str) -> str:
    ts = time.strftime("%Y%m%d-%H%M%S")
    return f"{paper_id.lower()}-{ts}-{random.randint(0x1000, 0xFFFF):04x}"


def create_experiment(
    conn,
    paper_id: str,
    mode: str = "quick",
    name: str | None = None,
    purpose: str = "",
    overrides: dict | None = None,
    seed: int | None = None,
) -> dict:
    paper = get_paper(paper_id)
    cfg = build_config(paper, mode, overrides)
    exp_id = _exp_id(paper["id"])
    exp_dir = Path(paper["_dir"]) / "experiments" / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    if seed is None:
        seed = random.randint(1000, 9999)
    cfg["experiment"]["seed"] = int(seed)
    cfg["experiment"]["name"] = name or f"{mode}-{paper['id']}-σ{cfg['noise']['level']}"
    cfg["experiment"]["purpose"] = purpose

    config_path = exp_dir / "config.json"
    atomic_write_json(config_path, cfg)
    atomic_write_json(exp_dir / "state.json", {"status": "pending", "created_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    atomic_write_json(exp_dir / "control.json", {"command": None})

    row = {
        "id": exp_id,
        "paper_id": paper["id"],
        "name": cfg["experiment"]["name"],
        "mode": mode,
        "purpose": purpose,
        "status": "pending",
        "dir": str(exp_dir),
        "config_path": str(config_path),
        "config_json": json.dumps(cfg, ensure_ascii=False),
        "seed": int(seed),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "attempts": 0,
        "progress": 0.0,
        "message": "已创建，等待启动",
    }
    dbm.upsert(conn, row)
    return dbm.get(conn, exp_id)


# ---------------------------------------------------------------- 启动与控制

def _spawn(conn, exp: dict) -> dict:
    paper = get_paper(exp["paper_id"])
    runner = (Path(paper["_dir"]) / paper["runner"]).resolve()
    exp_dir = Path(exp["dir"])
    pid = spawn(default_python(), runner, exp_dir, Path(exp["config_path"]), cwd=ROOT)
    atomic_write_json(exp_dir / "control.json", {"command": None, "issued_at": time.time()})
    dbm.update(
        conn,
        exp["id"],
        status="running",
        pid=pid,
        attempts=(exp.get("attempts") or 0) + 1,
        started_at=exp.get("started_at") or time.strftime("%Y-%m-%d %H:%M:%S"),
        updated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        message="运行中",
        error=None,
    )
    return dbm.get(conn, exp["id"])


def start(conn, exp_id: str) -> dict:
    exp = dbm.get(conn, exp_id)
    if exp["status"] in ACTIVE_STATUSES:
        raise RuntimeError("实验已在运行中")
    return _spawn(conn, exp)


def pause(conn, exp_id: str) -> dict:
    exp = dbm.get(conn, exp_id)
    if exp["status"] != "running":
        raise RuntimeError(f"当前状态 {exp['status']} 不能暂停")
    atomic_write_json(Path(exp["dir"]) / "control.json", {"command": "pause", "issued_at": time.time()})
    dbm.update(conn, exp_id, status="pausing", message="已请求暂停，将在下一个迭代边界保存断点", updated_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    return dbm.get(conn, exp_id)


def stop(conn, exp_id: str) -> dict:
    exp = dbm.get(conn, exp_id)
    if exp["status"] not in ("running", "pausing"):
        raise RuntimeError(f"当前状态 {exp['status']} 不能停止")
    atomic_write_json(Path(exp["dir"]) / "control.json", {"command": "stop", "issued_at": time.time()})
    dbm.update(conn, exp_id, status="stopping", message="已请求停止，将保存断点后退出", updated_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    return dbm.get(conn, exp_id)


def resume(conn, exp_id: str) -> dict:
    exp = dbm.get(conn, exp_id)
    if exp["status"] not in ("paused", "stopped", "failed"):
        raise RuntimeError(f"当前状态 {exp['status']} 不能恢复")
    if pid_alive(exp.get("pid"), marker=exp_id):
        raise RuntimeError("检测到旧进程仍在运行，请先停止")
    return _spawn(conn, exp)


def retry(conn, exp_id: str, allow_same_attempts: bool = False) -> dict:
    exp = dbm.get(conn, exp_id)
    if exp["status"] not in ("failed", "stopped", "paused"):
        raise RuntimeError(f"当前状态 {exp['status']} 不能重试")
    if not allow_same_attempts and (exp.get("attempts") or 0) >= MAX_AUTO_ATTEMPTS:
        raise RuntimeError(f"已重试 {exp['attempts']} 次，达到上限（{MAX_AUTO_ATTEMPTS}），请检查日志后再手动重试")
    return _spawn(conn, exp)


def rerun(conn, exp_id: str, name_suffix: str = "rerun") -> dict:
    """创建新实验记录，复用配置但清空产物，不覆盖历史结果。"""
    src = dbm.get(conn, exp_id)
    cfg = deepcopy(src.get("config") or {})
    new = create_experiment(
        conn,
        src["paper_id"],
        mode=src["mode"],
        name=f"{src['name']} ({name_suffix})",
        purpose=src.get("purpose") or "",
        overrides={k: v for k, v in cfg.items() if isinstance(v, dict) and k != "experiment"},
        seed=cfg.get("experiment", {}).get("seed"),
    )
    return new


# ---------------------------------------------------------------- 状态同步

def sync(conn, exp_id: str) -> dict:
    exp = dbm.get(conn, exp_id)
    if not exp:
        raise KeyError(exp_id)
    exp_dir = Path(exp["dir"])
    st = read_json(exp_dir / "state.json", {}) or {}
    if not st:
        return exp

    db_status = exp["status"]
    st_status = st.get("status")
    pid = st.get("pid") or exp.get("pid")
    alive = pid_alive(pid, marker=exp_id)
    db_status_now = db_status

    patch: dict[str, Any] = {"updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    for key in ("progress", "message", "elapsed_seconds", "eta_seconds", "current_image", "current_step", "max_step", "iter_ms", "last_loss"):
        if st.get(key) is not None:
            patch[key] = st[key]
    patch["pid"] = pid if alive else (None if st_status in ("completed", "paused", "stopped", "failed") else exp.get("pid"))

    # 以 state.json 为准：进程活着就是 running（哪怕 DB 之前误判成 failed），
    # 进程没了才按 state.json 的终态落库；进程没了但 state 还停在 running 才是真崩溃。
    if alive:
        patch["status"] = "running" if st_status in (None, "running", "pending") else st_status
        if db_status_now == "failed" and patch["status"] == "running":
            patch["error"] = None
            patch["message"] = "检测到实验进程仍在运行，已自动恢复状态"
    elif st_status in ("completed", "paused", "stopped", "failed"):
        patch["status"] = st_status
        if st_status == "completed":
            patch["finished_at"] = st.get("finished_at") or time.strftime("%Y-%m-%d %H:%M:%S")
            patch["progress"] = 1.0
            patch["message"] = "实验完成"
            patch["error"] = None
            patch["summary_json"] = json.dumps(st.get("summary") or {}, ensure_ascii=False)
        elif st_status == "failed":
            patch["error"] = st.get("error")
            patch["message"] = st.get("message") or "执行失败"
        else:
            patch["message"] = "已暂停，可继续" if st_status == "paused" else "已停止，保留已有结果"
    elif db_status_now in ACTIVE_STATUSES:
        patch["status"] = "failed"
        patch["error"] = "进程意外退出（未写入终态），可从最近 checkpoint 恢复"
        patch["message"] = "进程意外退出"

    if st.get("summary") and "summary_json" not in patch:
        patch["summary_json"] = json.dumps(st["summary"], ensure_ascii=False)

    dbm.update(conn, exp_id, **patch)
    return dbm.get(conn, exp_id)


def _epoch(ts: str | None) -> float:
    if not ts:
        return 0.0
    try:
        return time.mktime(time.strptime(ts, "%Y-%m-%d %H:%M:%S"))
    except ValueError:
        return 0.0


def sync_all(conn, paper_id: str | None = None, fail_recheck_seconds: int = 7200) -> list[dict]:
    """同步运行中的实验。

    另外对「最近 2 小时内被判失败」的实验也复查一次：启动瞬间存在
    「DB 里还是旧 pid、新进程尚未写 state.json」的窗口，会被误判为进程退出；
    不复查的话这个 failed 就会永久粘住（曾把已完成的 λ=25 卡成待复现）。
    """
    out = []
    cutoff = time.time() - fail_recheck_seconds
    for exp in dbm.list_experiments(conn, paper_id=paper_id, limit=200):
        status = exp["status"]
        recent_fail = status == "failed" and _epoch(exp.get("updated_at")) > cutoff
        if status in ACTIVE_STATUSES or status == "pending" or recent_fail:
            out.append(sync(conn, exp["id"]))
    return out


# ---------------------------------------------------------------- 读取

def experiment_dir(exp: dict) -> Path:
    return Path(exp["dir"])


def read_metrics(exp: dict, tail: int | None = None) -> list[dict]:
    rows = read_jsonl(experiment_dir(exp) / "metrics.jsonl")
    return rows[-tail:] if tail else rows


def read_images(exp: dict) -> list[dict]:
    return read_jsonl(experiment_dir(exp) / "images.jsonl")


def read_events(exp: dict, tail: int = 200) -> list[dict]:
    rows = read_jsonl(experiment_dir(exp) / "events.jsonl")
    return rows[-tail:]


def read_resources(exp: dict, tail: int = 600) -> list[dict]:
    return read_jsonl(experiment_dir(exp) / "resource.jsonl")[-tail:]


def read_log(exp: dict, tail_lines: int = 200) -> str:
    log = experiment_dir(exp) / "logs" / "run.log"
    if not log.exists():
        alt = experiment_dir(exp) / "logs" / "stdout.log"
        log = alt if alt.exists() else log
    if not log.exists():
        return ""
    with open(log, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    return "".join(lines[-tail_lines:])


def disk_usage(exp: dict) -> dict:
    d = experiment_dir(exp)
    total = 0
    for p in d.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return {"bytes": total}


def delete_experiment(conn, exp_id: str) -> None:
    """只删除数据库索引，不删除磁盘文件（实验产物属于用户数据，需人工确认后再清理）。"""
    exp = dbm.get(conn, exp_id)
    if not exp:
        return
    if exp["status"] in ACTIVE_STATUSES:
        raise RuntimeError("运行中的实验不能删除索引")
    with dbm.LOCK:
        conn.execute("DELETE FROM experiments WHERE id=?", (exp_id,))
        conn.commit()
