@echo off
REM Auto Studio installer for Windows: creates a private Python environment.
REM Safe to run again at any time: it repairs an unfinished or damaged installation.
setlocal
cd /d "%~dp0"
set "VPY=.venv\Scripts\python.exe"

REM --- find a Python that is new enough and is the normal Windows build (MSYS2 / Cygwin Pythons cannot run the app)
set "PY="
call :try_python py -3
for /f "delims=" %%P in ('where python python3 2^>nul') do if not defined PY call :try_python "%%P"
if not defined PY (
  echo Python 3.10 or newer is required. Install it from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" during setup, then run this file again.
  goto :failed
)

REM --- Windows cannot load the app's files from a very long folder path
set LIMIT=90
reg query "HKLM\SYSTEM\CurrentControlSet\Control\FileSystem" /v LongPathsEnabled 2>nul | find "0x1" >nul && set LIMIT=180
%PY% -c "import os, sys; sys.exit(len(os.getcwd()) > int(sys.argv[1]))" %LIMIT%
if errorlevel 1 (
  echo The path of this folder is too long for Windows ^(more than %LIMIT% characters^):
  cd
  echo Move the Auto Studio folder somewhere shorter, for example C:\AutoStudio,
  echo then run install.bat there.
  goto :failed
)

REM --- private environment: use it if it is healthy, else repair it, else make it again
call :pip_ok || call :add_pip || call :new_env
if errorlevel 1 (
  echo Python could not set up pip, its package installer. Your internet connection is not the problem.
  echo Close Auto Studio if it is running, then run this file again. If that does not help,
  echo reinstall Python from https://www.python.org/downloads/ with "pip" ticked.
  goto :failed
)

"%VPY%" -m pip install --upgrade pip
"%VPY%" -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo Installation failed: some packages could not be installed. The reason is shown above.
  echo If it is a connection problem, check your internet and run this file again.
  goto :failed
)

REM --- the cut-out library (onnxruntime) needs an up-to-date Microsoft Visual C++ Redistributable;
REM     with an old one Windows stops it with "access violation" as soon as it loads
call :ort_ok || call :vc_redist
if errorlevel 2 (
  echo.
  echo Restart the PC to finish installing the Microsoft Visual C++ files, then run this file again.
  goto :failed
)
if errorlevel 1 (
  echo.
  echo The cut-out library still cannot start. Install the Microsoft Visual C++ Redistributable
  echo by hand from https://aka.ms/vs/17/release/vc_redist.x64.exe, restart the PC,
  echo then run this file again.
  goto :failed
)
echo.
echo Done! Start the app with run.bat
pause
exit /b 0

:failed
pause
exit /b 1

:try_python
%* -c "import sys, sysconfig, venv, ensurepip; sys.exit(sys.version_info < (3, 10) or not sysconfig.get_platform().startswith('win'))" >nul 2>nul
if not errorlevel 1 set PY=%*
exit /b 0

:ort_ok
"%VPY%" -c "import onnxruntime" >nul 2>nul
exit /b %errorlevel%

:vc_redist
set "ARCH=x64"
if /i "%PROCESSOR_ARCHITECTURE%"=="ARM64" set "ARCH=arm64"
set "VCR=%TEMP%\vc_redist.%ARCH%.exe"
echo.
echo The cut-out library cannot start: this PC needs the latest Microsoft Visual C++ Redistributable.
echo Downloading it from Microsoft...
del "%VCR%" >nul 2>nul
curl.exe -L -s -f -o "%VCR%" "https://aka.ms/vs/17/release/vc_redist.%ARCH%.exe" >nul 2>nul
if not exist "%VCR%" powershell -NoProfile -Command "Invoke-WebRequest -UseBasicParsing 'https://aka.ms/vs/17/release/vc_redist.%ARCH%.exe' -OutFile '%VCR%'" >nul 2>nul
REM (a page instead of the installer, e.g. from a captive Wi-Fi login, is not run)
if exist "%VCR%" for %%A in ("%VCR%") do if %%~zA LSS 1000000 del "%VCR%"
if not exist "%VCR%" exit /b 1
echo Installing it. Click Yes if Windows asks for permission.
"%VCR%" /install /passive /norestart
set "RC=%errorlevel%"
del "%VCR%" >nul 2>nul
call :ort_ok && exit /b 0
REM 3010 and 1641: installed, Windows needs a restart before it is used
if "%RC%"=="3010" exit /b 2
if "%RC%"=="1641" exit /b 2
exit /b 1

:pip_ok
if not exist "%VPY%" exit /b 1
"%VPY%" -m pip --version >nul 2>nul
exit /b %errorlevel%

:add_pip
if not exist "%VPY%" exit /b 1
echo pip is missing from the app's Python environment. Repairing it...
"%VPY%" -m ensurepip --upgrade --default-pip
call :pip_ok
exit /b %errorlevel%

:new_env
if exist .venv (
  echo The app's Python environment is damaged. Making it again...
  rmdir /s /q .venv
)
%PY% -m venv .venv
call :pip_ok || call :add_pip
exit /b %errorlevel%
