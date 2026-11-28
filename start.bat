@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title 论文复现工作台
if exist ".venv-zshpd\Scripts\python.exe" (
  ".venv-zshpd\Scripts\python.exe" "tools\launch.py" %*
) else (
  python "tools\launch.py" %*
)
if errorlevel 1 pause
