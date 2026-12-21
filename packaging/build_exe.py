"""Build dist/AutoStudio.exe: Auto Studio in one file for Windows (x64).

    py -3 packaging/build_exe.py [version]

Needs Windows, internet and PyInstaller (py -3 -m pip install pyinstaller). It downloads the
official embeddable Python from python.org (the same version as the Python running this script),
installs pip and requirements.txt into it, adds the app, zips that as payload.zip and wraps it
with packaging/launcher.py into one exe. The AI models and AI libraries are not inside: the app
downloads them (Download Library), as GitHub release files are limited to 2 GB.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
PAYLOAD = BUILD / "payload"
VERSION = sys.argv[1] if len(sys.argv) > 1 else "dev"
PYVER = "{}.{}.{}".format(*sys.version_info[:3])
TAG = "{}{}".format(*sys.version_info[:2])


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        print("downloading", url, flush=True)
        urllib.request.urlretrieve(url, dest)
    return dest


def main() -> None:
    if sys.platform != "win32":
        raise SystemExit("Build the Windows exe on Windows.")
    BUILD.mkdir(exist_ok=True)
    shutil.rmtree(PAYLOAD, ignore_errors=True)
    py_dir = PAYLOAD / "python"
    py_dir.mkdir(parents=True)

    # 1. the embeddable Python, set up to find its site-packages and the app
    embed = fetch(f"https://www.python.org/ftp/python/{PYVER}/python-{PYVER}-embed-amd64.zip",
                  BUILD / f"python-{PYVER}-embed-amd64.zip")
    with zipfile.ZipFile(embed) as z:
        z.extractall(py_dir)
    (py_dir / f"python{TAG}._pth").write_text(
        f"python{TAG}.zip\n.\nLib\\site-packages\n..\\app\nimport site\n", encoding="utf-8")
    py = py_dir / "python.exe"

    # 2. pip and the app's basic libraries (the app installs the AI ones itself, with this pip)
    get_pip = fetch("https://bootstrap.pypa.io/get-pip.py", BUILD / "get-pip.py")
    subprocess.run([str(py), str(get_pip), "--no-warn-script-location"], check=True)
    subprocess.run([str(py), "-m", "pip", "install", "--no-warn-script-location", "-r",
                    str(ROOT / "requirements.txt")], check=True)
    subprocess.run([str(py), "-c", "import fastapi, uvicorn, PIL.Image, numpy, onnxruntime"], check=True)

    # 3. the app
    shutil.copytree(ROOT / "autostudio", PAYLOAD / "app" / "autostudio",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(ROOT / "README.md", PAYLOAD / "app" / "README.md")

    # 4. payload.zip and the exe
    zpath = BUILD / "payload.zip"
    zpath.unlink(missing_ok=True)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(PAYLOAD.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                z.write(f, f.relative_to(PAYLOAD))
    launcher = BUILD / "launcher.py"
    launcher.write_text((ROOT / "packaging" / "launcher.py").read_text(encoding="utf-8")
                        .replace('VERSION = "dev"', f'VERSION = "{VERSION}"'), encoding="utf-8")
    icon = _icon()
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--onefile", "--console",
           "--name", "AutoStudio", "--distpath", str(ROOT / "dist"), "--workpath", str(BUILD / "pyi"),
           "--specpath", str(BUILD), "--add-data", f"{zpath};."]
    if icon:
        cmd += ["--icon", str(icon)]
    subprocess.run(cmd + [str(launcher)], check=True)
    exe = ROOT / "dist" / "AutoStudio.exe"
    print(f"\nBuilt {exe} ({exe.stat().st_size / 1e6:.0f} MB), version {VERSION}, Python {PYVER}")


def _icon() -> Path | None:
    """The app's red diamond as an .ico (needs Pillow in the Python running this script)."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None
    im = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(im).polygon([(128, 12), (244, 128), (128, 244), (12, 128)], fill=(226, 35, 48, 255))
    f = BUILD / "autostudio.ico"
    im.save(f, sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    return f


if __name__ == "__main__":
    main()
