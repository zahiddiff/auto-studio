"""Build dist/AutoStudio-Setup.exe: the Auto Studio installer for Windows (x64).

    py -3 packaging/build_installer.py [version]

Needs Windows, internet and Pillow; nothing gets installed on this PC. It downloads the official
embeddable Python (the version of the Python running this script) and installs requirements.txt into
it, compiles the app window (packaging/desktop) with the C# compiler that comes with Windows, and
packs everything with Inno Setup (packaging/installer.iss). The AI models and AI libraries are not
inside: the app downloads them (Download Library), as GitHub release files are limited to 2 GB.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
PAYLOAD = BUILD / "payload"
VERSION = sys.argv[1] if len(sys.argv) > 1 else "0.0.0-dev"
PYVER = "{}.{}.{}".format(*sys.version_info[:3])
TAG = "{}{}".format(*sys.version_info[:2])
NUGET = "https://api.nuget.org/v3-flatcontainer"
WEBVIEW2 = "1.0.4402.50"
INNO = "7.1.1"


def fetch(url: str, name: str) -> Path:
    dest = BUILD / name
    if not dest.exists():
        print("downloading", url, flush=True)
        part = dest.with_name(dest.name + ".part")
        urllib.request.urlretrieve(url, part)
        part.replace(dest)
    return dest


def signed_by(f: Path, publisher: str) -> Path:
    """These two are run on the user's PC, and their links have no fixed version to check against."""
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        f"$s = Get-AuthenticodeSignature '{f}'; $s.Status; $s.SignerCertificate.Subject"],
                       capture_output=True, text=True, check=True).stdout
    if not r.startswith("Valid") or f"CN={publisher}," not in r:
        raise SystemExit(f"{f.name} is not signed by {publisher}: {r}")
    return f


def build_python() -> None:
    py_dir = PAYLOAD / "python"
    py_dir.mkdir(parents=True)
    with zipfile.ZipFile(fetch(f"https://www.python.org/ftp/python/{PYVER}/python-{PYVER}-embed-amd64.zip",
                               f"python-{PYVER}-embed-amd64.zip")) as z:
        z.extractall(py_dir)
    (py_dir / f"python{TAG}._pth").write_text(
        f"python{TAG}.zip\n.\nLib\\site-packages\n..\\app\nimport site\n", encoding="utf-8")
    py = str(py_dir / "python.exe")
    subprocess.run([py, str(fetch("https://bootstrap.pypa.io/get-pip.py", "get-pip.py")), "--no-warn-script-location"], check=True)
    subprocess.run([py, "-m", "pip", "install", "--no-warn-script-location", "-r", str(ROOT / "requirements.txt")], check=True)
    subprocess.run([py, "-c", "import fastapi, uvicorn, multipart, PIL.Image, numpy, regex, onnxruntime"], check=True)
    for d in list(py_dir.rglob("__pycache__")):
        shutil.rmtree(d, ignore_errors=True)


def build_window(icon: Path) -> None:
    out = PAYLOAD / "window"
    out.mkdir()
    with zipfile.ZipFile(fetch(f"{NUGET}/microsoft.web.webview2/{WEBVIEW2}/microsoft.web.webview2.{WEBVIEW2}.nupkg", "webview2.zip")) as z:
        for n in ("lib/net462/Microsoft.Web.WebView2.Core.dll", "lib/net462/Microsoft.Web.WebView2.WinForms.dll",
                  "runtimes/win-x64/native/WebView2Loader.dll"):
            (out / Path(n).name).write_bytes(z.read(n))
    desktop = ROOT / "packaging" / "desktop"
    nums = (re.findall(r"\d+", VERSION) + ["0"] * 4)[:4]
    info = BUILD / "version.cs"
    info.write_text(f'[assembly: System.Reflection.AssemblyVersion("{".".join(nums)}")]\n'
                    '[assembly: System.Reflection.AssemblyTitle("Auto Studio")]\n'
                    '[assembly: System.Reflection.AssemblyProduct("Auto Studio")]\n'
                    f'[assembly: System.Reflection.AssemblyInformationalVersion("{VERSION}")]\n', encoding="utf-8")
    csc = Path(os.environ["WINDIR"]) / "Microsoft.NET" / "Framework64" / "v4.0.30319" / "csc.exe"
    subprocess.run([str(csc), "/nologo", "/target:winexe", "/platform:x64", "/optimize+", "/codepage:65001",
                    f"/out:{out / 'AutoStudio.exe'}", f"/win32icon:{icon}", f"/win32manifest:{desktop / 'app.manifest'}",
                    f"/r:{out / 'Microsoft.Web.WebView2.Core.dll'}", f"/r:{out / 'Microsoft.Web.WebView2.WinForms.dll'}",
                    "/r:System.dll", "/r:System.Drawing.dll", "/r:System.Windows.Forms.dll",
                    str(desktop / "AutoStudio.cs"), str(info)], check=True)


def main() -> None:
    if sys.platform != "win32":
        raise SystemExit("Build the Windows installer on Windows.")
    BUILD.mkdir(exist_ok=True)
    shutil.rmtree(PAYLOAD, ignore_errors=True)
    PAYLOAD.mkdir()
    build_python()
    shutil.copytree(ROOT / "autostudio", PAYLOAD / "app" / "autostudio",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(ROOT / "README.md", PAYLOAD / "app" / "README.md")
    (PAYLOAD / "app" / "version.txt").write_text(VERSION, encoding="utf-8")
    build_window(_icon())
    (PAYLOAD / "redist").mkdir()
    for url, name in (("https://aka.ms/vs/17/release/vc_redist.x64.exe", "vc_redist.x64.exe"),
                      ("https://go.microsoft.com/fwlink/p/?LinkId=2124703", "MicrosoftEdgeWebview2Setup.exe")):
        shutil.copy2(signed_by(fetch(url, name), "Microsoft Corporation"), PAYLOAD / "redist" / name)

    inno = BUILD / f"inno-{INNO}"
    if not inno.exists():
        with zipfile.ZipFile(fetch(f"{NUGET}/tools.innosetup/{INNO}/tools.innosetup.{INNO}.nupkg", "inno.zip")) as z:
            z.extractall(inno)
    subprocess.run([str(inno / "tools" / "ISCC.exe"), "/Qp", f"/DVersion={VERSION}", f"/DPayload={PAYLOAD}",
                    f"/DPyDll=python{TAG}.dll", f"/O{ROOT / 'dist'}", str(ROOT / "packaging" / "installer.iss")], check=True)
    exe = ROOT / "dist" / "AutoStudio-Setup.exe"
    print(f"\nBuilt {exe} ({exe.stat().st_size / 1e6:.0f} MB), version {VERSION}, Python {PYVER}")


def _icon() -> Path:
    """The app's red diamond as an .ico."""
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(im).polygon([(128, 12), (244, 128), (128, 244), (12, 128)], fill=(226, 35, 48, 255))
    f = PAYLOAD / "autostudio.ico"
    im.save(f, sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    return f


if __name__ == "__main__":
    main()
