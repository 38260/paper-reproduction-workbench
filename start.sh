#!/usr/bin/env bash
# 一键启动复现工作台（Git Bash / macOS / Linux）
set -e
cd "$(dirname "$0")"
if [ -x ".venv-zshpd/Scripts/python.exe" ]; then
  PY=".venv-zshpd/Scripts/python.exe"
elif [ -x ".venv-zshpd/bin/python" ]; then
  PY=".venv-zshpd/bin/python"
else
  PY="python"
fi
exec "$PY" tools/launch.py "$@"
