"""Paths and small helpers shared by the whole app."""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

APP_NAME = "Auto Studio"
GITHUB_URL = "https://github.com/zahiddiff/auto-studio"
AUTHOR_NAME = "zahiddiff"                      # shown with the GitHub logo in the sidebar
AUTHOR_URL = "https://github.com/zahiddiff"

PACKAGE_DIR = Path(__file__).resolve().parent
try:   # written by packaging/build_installer.py
    APP_VERSION = (PACKAGE_DIR.parent / "version.txt").read_text(encoding="utf-8").strip()
except OSError:
    APP_VERSION = "dev"
ASSETS_DIR = PACKAGE_DIR / "assets"
STATIC_DIR = PACKAGE_DIR / "static"

# Everything the app writes lives in one data folder (models, photos, outputs).
# Override with the AUTOSTUDIO_DATA environment variable.
DATA_DIR = Path(os.environ.get("AUTOSTUDIO_DATA", PACKAGE_DIR.parent / "data")).resolve()
MODELS_DIR = DATA_DIR / "models"
WORKSPACE_DIR = DATA_DIR / "workspace"
ORIGINALS_DIR = WORKSPACE_DIR / "originals"
MASKS_DIR = WORKSPACE_DIR / "masks"
OUTPUTS_DIR = WORKSPACE_DIR / "outputs"
THUMBS_DIR = WORKSPACE_DIR / "thumbs"
BRAND_DIR = DATA_DIR / "brand"
EXPORTS_DIR = DATA_DIR / "exports"
CACHE_DIR = DATA_DIR / "cache"

for _d in (MODELS_DIR, ORIGINALS_DIR, MASKS_DIR, OUTPUTS_DIR, THUMBS_DIR, BRAND_DIR, EXPORTS_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

_json_lock = threading.Lock()


def read_json(path: Path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(path: Path, data) -> None:
    """Atomic JSON write (write to temp file, then rename)."""
    with _json_lock:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)


def safe_filename(name: str, fallback: str = "car") -> str:
    name = re.sub(r"[\\/:*?\"<>|\x00-\x1f]+", " ", name or "").strip()
    name = re.sub(r"\s+", "_", name)
    return name[:80] or fallback
