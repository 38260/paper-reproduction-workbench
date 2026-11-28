#!/usr/bin/env python
"""一键启动复现工作台。

用法：
    start.bat                      # Windows 双击
    ./start.sh                     # Git Bash
    python tools/launch.py --port 8799 --no-browser

做的事：
1. 找到项目自带虚拟环境的解释器（找不到就用当前解释器）；
2. 端口已被占用时直接打开浏览器，不重复启动；
3. 否则启动 uvicorn，并在 1.6 秒后自动打开浏览器。
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def venv_python() -> Path:
    win = ROOT / ".venv-zshpd" / "Scripts" / "python.exe"
    nix = ROOT / ".venv-zshpd" / "bin" / "python"
    if win.exists():
        return win
    if nix.exists():
        return nix
    return Path(sys.executable)


def port_busy(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def banner(host: str, port: int) -> None:
    url = f"http://{host}:{port}"
    line = "─" * 52
    print(line)
    print("  论文复现工作台")
    print(f"  地址    {url}")
    print(f"  论文目录 {ROOT / 'papers'}")
    print(line)
    print("  · 实验跑在独立进程里，本窗口只负责界面与控制")
    print("  · 关闭本窗口会停止工作台；正在跑的实验可能一并结束，")
    print("    需要保留请先在工作台点「暂停」，之后可断点恢复")
    print("  · Ctrl+C 退出")
    print(line)
    print()


def main() -> int:
    ap = argparse.ArgumentParser(description="启动论文复现工作台")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("RP_PORT", 8765)))
    ap.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    ap.add_argument("--reload", action="store_true", help="改前端代码自动重载（开发用）")
    args = ap.parse_args()

    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    url = f"http://{args.host}:{args.port}"

    if port_busy(args.host, args.port):
        print(f"工作台已在运行：{url}")
        if not args.no_browser:
            webbrowser.open(url)
        return 0

    banner(args.host, args.port)
    if not args.no_browser:
        threading.Timer(1.6, lambda: webbrowser.open(url)).start()

    try:
        import uvicorn
    except ImportError:
        print("缺少 uvicorn。请先执行：")
        print(f'  "{venv_python()}" -m pip install fastapi "uvicorn[standard]"')
        return 2

    try:
        uvicorn.run(
            "web.app:app",
            host=args.host,
            port=args.port,
            log_level="info",
            reload=args.reload,
        )
    except KeyboardInterrupt:
        print("\n已退出工作台。")
    except OSError as exc:
        print(f"启动失败：{exc}")
        print("端口被占用时可以换一个：python tools/launch.py --port 8770")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
