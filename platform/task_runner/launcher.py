"""把实验进程从工作台进程里「摘出去」的启动器。

必须做到：关闭浏览器、刷新页面、甚至工作台服务重启，实验都不受影响。
因此用脱离控制台的独立进程启动，并把 stdout/stderr 直接写进实验目录的日志文件；
工作台只通过 state.json / control.json / *.jsonl 与它通信。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _windows_flags() -> int:
    if os.name != "nt":
        return 0
    DETACHED_PROCESS = 0x00000008
    CREATE_NEW_PROCESS_GROUP = 0x00000200
    return DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP


CREATE_BREAKAWAY_FROM_JOB = 0x01000000


def spawn(python_exe: Path, runner: Path, exp_dir: Path, config_path: Path, cwd: Path) -> int:
    exp_dir = Path(exp_dir)
    log_dir = exp_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout = open(log_dir / "stdout.log", "a", encoding="utf-8")
    cmd = [
        str(python_exe),
        "-u",
        str(runner),
        "--experiment-dir",
        str(exp_dir),
        "--config",
        str(config_path),
    ]
    kwargs: dict = {
        "cwd": str(cwd),
        "stdout": stdout,
        "stderr": subprocess.STDOUT,
        "stdin": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        kwargs["startupinfo"] = startupinfo
        kwargs["creationflags"] = _windows_flags()
        try:
            # 尝试脱离宿主所在的 Job Object：宿主进程被强杀时实验不会被连带杀掉。
            # 需要 Job 允许 breakaway，否则 CreateProcess 会直接失败，此时回退。
            kwargs["creationflags"] = _windows_flags() | CREATE_BREAKAWAY_FROM_JOB
            proc = subprocess.Popen(cmd, **kwargs)
        except OSError:
            kwargs["creationflags"] = _windows_flags()
            proc = subprocess.Popen(cmd, **kwargs)
    else:
        proc = subprocess.Popen(cmd, **kwargs)
    stdout.close()
    return proc.pid


def pid_alive(pid: int | None, marker: str | None = None) -> bool:
    """判断进程是否还活着；marker 用于确认这个 pid 确实是本实验的 runner（避免 pid 复用误判）。"""
    if not pid:
        return False
    try:
        import psutil

        p = psutil.Process(int(pid))
        if not p.is_running() or p.status() == psutil.STATUS_ZOMBIE:
            return False
        if marker:
            cmdline = " ".join(p.cmdline())
            if marker not in cmdline and "runner.py" not in cmdline:
                return False
        return True
    except Exception:  # noqa: BLE001
        return False


def terminate(pid: int | None, timeout: float = 5.0) -> bool:
    """硬终止（仅在控制信号无效时兜底使用）。"""
    if not pid:
        return False
    try:
        import psutil

        p = psutil.Process(int(pid))
        p.terminate()
        try:
            p.wait(timeout=timeout)
        except psutil.TimeoutExpired:
            p.kill()
        return True
    except Exception:  # noqa: BLE001
        return False


def default_python() -> Path:
    root = Path(__file__).resolve().parent.parent.parent
    cand = root / ".venv-zshpd" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return cand if cand.exists() else Path(sys.executable)
