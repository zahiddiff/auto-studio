@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Auto Studio is not installed yet. Running install.bat first...
  call install.bat
)
.venv\Scripts\python -m autostudio %*
pause
