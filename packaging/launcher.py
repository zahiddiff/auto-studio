"""AutoStudio.exe: Auto Studio in one file for Windows.

The exe carries its own Python with the app and its basic libraries (payload.zip). On the first
start, and after an update, it unpacks them into %LOCALAPPDATA%\\Programs\\AutoStudio, makes sure
the Microsoft Visual C++ files the cut-out library needs are there, copies itself there and puts
an "Auto Studio" shortcut on the desktop and in the Start menu. Then it starts the app, which
opens in the browser. The AI models are downloaded inside the app (Download Library).

Only the standard library is used here: this runs before anything is installed.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

VERSION = "dev"   # replaced by build_exe.py
APP_NAME = "Auto Studio"
HOME = Path(os.environ.get("AUTOSTUDIO_HOME") or Path(os.environ["LOCALAPPDATA"]) / "Programs" / "AutoStudio")
PY = HOME / "python" / "python.exe"
VC_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"


def say(msg: str = "") -> None:
    print(msg, flush=True)


def stop(msg: str) -> None:
    say()
    say(msg)
    input("\nPress Enter to close this window.")
    sys.exit(1)


def bundled(name: str) -> Path:
    return Path(getattr(sys, "_MEIPASS", Path(__file__).parent)) / name


def unpack() -> None:
    """Put the app and its Python in HOME. The data folder (photos, models) is kept.

    An update with the same Python version replaces only the app's code: the Python folder holds
    the libraries the app installed later (PyTorch, the graphics-card build of onnxruntime), and
    unpacking the basic libraries over them would mix two builds of onnxruntime in one folder."""
    say(f"Setting up {APP_NAME} {VERSION} in {HOME} ...")
    HOME.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(HOME / "app", ignore_errors=True)   # old app files must not linger
    with zipfile.ZipFile(bundled("payload.zip")) as z:
        names = z.namelist()
        dlls = [n for n in names if n.startswith("python/python3") and n.endswith(".dll")]
        same_python = PY.exists() and all((HOME / n).exists() for n in dlls)
        if same_python:
            z.extractall(HOME, [n for n in names if not n.startswith("python/")])
            if not basics_ok():   # this version needs a library the old Python lacks
                z.extractall(HOME, [n for n in names if n.startswith("python/")])
        else:
            z.extractall(HOME)
    exe = Path(sys.executable)
    if getattr(sys, "frozen", False) and exe.resolve() != (HOME / "AutoStudio.exe").resolve():
        shutil.copy2(exe, HOME / "AutoStudio.exe")
    (HOME / "version.txt").write_text(VERSION, encoding="utf-8")


def basics_ok() -> bool:
    r = subprocess.run([str(PY), "-c", "import fastapi, uvicorn, multipart, PIL.Image, numpy, regex"],
                       capture_output=True)
    return r.returncode == 0


def libraries_ok() -> bool:
    """The cut-out library crashes Windows-style ("access violation") with an old Microsoft Visual
    C++ Redistributable, so it is loaded once in a separate process."""
    r = subprocess.run([str(PY), "-c", "import onnxruntime"], capture_output=True)
    return r.returncode == 0


def install_vc_redist() -> None:
    say()
    say("This PC needs the latest Microsoft Visual C++ files. Downloading them from Microsoft...")
    f = Path(tempfile.gettempdir()) / "vc_redist.x64.exe"
    try:
        urllib.request.urlretrieve(VC_URL, f)
    except Exception as e:  # noqa: BLE001
        stop(f"The download failed ({e}).\nInstall them by hand from {VC_URL}, restart the PC, then start "
             f"{APP_NAME} again.")
    if f.stat().st_size < 1_000_000:   # a Wi-Fi login page or similar, not the installer
        stop(f"The download did not work.\nInstall them by hand from {VC_URL}, restart the PC, then start "
             f"{APP_NAME} again.")
    say("Installing them. Click Yes if Windows asks for permission.")
    rc = subprocess.run([str(f), "/install", "/passive", "/norestart"]).returncode
    f.unlink(missing_ok=True)
    if libraries_ok():
        return
    if rc in (3010, 1641):
        stop(f"Restart the PC to finish installing the Microsoft Visual C++ files, then start {APP_NAME} again.")
    stop(f"The cut-out library still cannot start.\nInstall the Microsoft Visual C++ files by hand from "
         f"{VC_URL}, restart the PC, then start {APP_NAME} again.")


def shortcuts() -> None:
    """Desktop and Start-menu shortcuts to the installed exe (made with Windows' own scripting)."""
    target = HOME / "AutoStudio.exe"
    if not target.exists():
        return
    script = (
        "$s = New-Object -ComObject WScript.Shell; "
        "foreach ($d in @([Environment]::GetFolderPath('Desktop'), "
        "[Environment]::GetFolderPath('Programs'))) { "
        f"$l = $s.CreateShortcut((Join-Path $d '{APP_NAME}.lnk')); "
        f"$l.TargetPath = '{target}'; $l.WorkingDirectory = '{HOME}'; "
        f"$l.Description = '{APP_NAME}: car photos to showroom studio pictures'; $l.Save() }}")
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                   capture_output=True)


def main() -> None:
    os.system("")   # let the console show colours from the app
    if os.environ.get("PROCESSOR_ARCHITECTURE", "").upper() == "ARM64":
        say("Note: this is a Windows on ARM PC; the AI features need an x64 PC with an NVIDIA card.")
    new_install = not PY.exists()
    first = not (HOME / "version.txt").exists() or (HOME / "version.txt").read_text(encoding="utf-8") != VERSION
    if first or new_install:
        unpack()
        if "AUTOSTUDIO_HOME" not in os.environ:   # a test or portable copy gets no shortcuts
            shortcuts()
    if not libraries_ok():
        install_vc_redist()
    if new_install:
        free = shutil.disk_usage(HOME).free / 2**30
        if free < 20:
            say(f"Note: only {free:.0f} GB is free on this drive. The AI models and libraries need about 20 GB:")
            say("      free up space (Recycle Bin, old downloads) before 'Download everything'.")
        say(f"Done. Next time, start {APP_NAME} from the shortcut on the desktop.")
        say("In the app, open Download Library and click 'Download everything' to get the AI models.")
    elif first:
        say(f"Updated to {APP_NAME} {VERSION}. Your photos, models and AI libraries are kept.")
    env = dict(os.environ, AUTOSTUDIO_DATA=str(HOME / "data"))
    args = [str(PY), "-X", "faulthandler", "-m", "autostudio", *sys.argv[1:]]
    rc = subprocess.run(args, cwd=HOME, env=env).returncode
    if rc not in (0, 3221225786):   # 3221225786: the window was closed with Ctrl+C
        input(f"\n{APP_NAME} stopped (code {rc}). The reason is shown above. Press Enter to close this window.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
