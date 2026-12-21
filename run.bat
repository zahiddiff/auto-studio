@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe -c "import fastapi, uvicorn, PIL.Image, onnxruntime" >nul 2>nul
if errorlevel 1 (
  echo Auto Studio is not fully installed yet. Running install.bat first...
  call "%~dp0install.bat"
  if errorlevel 1 exit /b 1
)
.venv\Scripts\python -m autostudio %*
pause
