"""Download Library: fetches the AI models and plugins the app needs.

Each manifest item is either a *model* (files downloaded into data/models with
resume support and an MD5 check) or a *plugin* (a pip package installed into
the app's own Python environment).
"""
from __future__ import annotations

import errno
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from .config import MODELS_DIR, PACKAGE_DIR

MANIFEST = json.loads((PACKAGE_DIR / "manifest.json").read_text(encoding="utf-8"))
CHUNK = 1024 * 1024

# Disk space a plugin takes once installed, plus pip's temporary files while installing.
PLUGIN_DISK = {"ai-lighting": 6 * 2**30, "gpu-acceleration": 600 * 2**20}
SPACE_MARGIN = 2**30   # keep 1 GB free so Windows and the app can still work

_lock = threading.Lock()
_state: dict[str, dict] = {}  # id -> {"status","done","total","speed","error","log"}


def _items():
    return MANIFEST["items"]


def get_item(item_id: str) -> dict:
    for it in _items():
        if it["id"] == item_id:
            return it
    raise KeyError(item_id)


def model_path(item_id: str, filename: str | None = None) -> Path:
    item = get_item(item_id)
    rel = filename or item["files"][0]["path"]
    return MODELS_DIR / rel


def _os_key() -> str:
    s = platform.system().lower()
    return "windows" if s.startswith("win") else ("darwin" if s == "darwin" else "linux")


def gpu_providers() -> list[str]:
    try:
        import onnxruntime as ort
        avail = ort.get_available_providers()
    except Exception:
        return []
    return [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider") if p in avail]


def onnx_providers() -> list[str]:
    """Graphics-card providers for the small models (cut-out, car identification and colour).

    On an NVIDIA card with less than 12 GB, DirectML is left out once the AI engine (PyTorch on
    CUDA) is installed: the AI engine takes most of the card, and DirectML then crashes the whole
    app ("access violation") instead of reporting that it ran out of memory. The small models take
    1-2 seconds on the CPU, next to about 40 seconds for an AI picture."""
    gpu = gpu_providers()
    if "DmlExecutionProvider" in gpu and ai_engine_shares_card():
        gpu = [p for p in gpu if p != "DmlExecutionProvider"]
    return gpu


def ai_engine_shares_card() -> bool:
    return bool(nvidia_gpu()) and gpu_memory_gb() < 12 and is_installed(get_item("ai-lighting"))


def is_installed(item: dict) -> bool:
    if item["kind"] == "model":
        for f in item["files"]:
            p = MODELS_DIR / f["path"]
            if not p.exists() or p.stat().st_size != f["size"]:
                return False
        return True
    if item["id"] == "gpu-acceleration":
        return bool(gpu_providers())
    if item["id"] == "ai-lighting":
        import importlib.util
        return all(importlib.util.find_spec(m) is not None for m in ("torch", "diffusers", "transformers"))
    return False


def status() -> dict:
    out = []
    for it in _items():
        st = dict(_state.get(it["id"], {}))
        installed = is_installed(it)
        if st.get("status") != "working":
            if installed:
                st["status"] = "installed"
            elif st.get("restart_needed"):
                st["status"] = "restart"
            elif st.get("status") != "error":
                st["status"] = "missing"
        size = sum(f["size"] for f in it.get("files", []))
        entry = {
            "id": it["id"], "kind": it["kind"], "name": it["name"], "description": it["description"],
            "required": it["required"], "size": size, **st,
        }
        if it["kind"] == "plugin":
            pkg = it["packages"].get(_os_key(), "")
            entry["package"] = pkg
            entry["available"] = bool(pkg)
            if not pkg and _os_key() == "darwin":
                entry["note"] = "Not needed on Mac: Apple's built-in CoreML acceleration is used automatically."
            entry["restart_needed"] = st.get("restart_needed", False)
        out.append(entry)
    ready = all(e["status"] == "installed" for e in out if e["required"])
    return {"items": out, "ready": ready, "gpu": gpu_providers(), "recommended": recommended_ids(),
            "disk_free": free_bytes()}


def _set(item_id: str, **kw) -> None:
    with _lock:
        _state.setdefault(item_id, {}).update(kw)


def _hash(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK * 4), b""):
            h.update(chunk)
    return h.hexdigest()


def free_bytes() -> int:
    """Free space on the drive that holds the models (and, normally, the app's Python)."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(MODELS_DIR).free


def need_bytes(item: dict) -> int:
    """Disk space installing this item still takes (a resumed download only needs the rest)."""
    if item["kind"] == "plugin":
        return PLUGIN_DISK.get(item["id"], 600 * 2**20)
    need = 0
    for f in item.get("files", []):
        dest = MODELS_DIR / f["path"]
        if dest.exists() and dest.stat().st_size == f["size"]:
            continue
        part = dest.with_name(dest.name + ".part")
        have = part.stat().st_size if part.exists() else 0
        need += f["size"] - (have if have <= f["size"] else 0)
    return need


def _gb(n: int) -> str:
    return f"{n / 2**30:.1f} GB"


def space_error(need: int, free: int, what: str = "This download") -> str:
    drive = MODELS_DIR.anchor or str(MODELS_DIR)
    return (f"Not enough free disk space on {drive.rstrip(chr(92))}. {what} needs about {_gb(need + SPACE_MARGIN)}, but only "
            f"{_gb(free)} is free. Free up space (empty the Recycle Bin, delete old downloads or videos), "
            "then press Download again.")


def _download_file(item_id: str, f: dict, done_before: int, total: int) -> None:
    dest = MODELS_DIR / f["path"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == f["size"]:
        return
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > f["size"]:
        part.unlink()
        have = 0
    req = urllib.request.Request(f["url"], headers={"User-Agent": "AutoStudio/1.0"})
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=60) as resp:
        if have and resp.status != 206:  # server ignored Range: start over
            have = 0
        mode = "ab" if have else "wb"
        t0, got0 = time.time(), have
        with open(part, mode) as out:
            got = have
            while True:
                chunk = resp.read(CHUNK)
                if not chunk:
                    break
                out.write(chunk)
                got += len(chunk)
                dt = max(time.time() - t0, 1e-3)
                _set(item_id, done=done_before + got, total=total, speed=(got - got0) / dt)
    if part.stat().st_size != f["size"]:
        raise IOError(f"Download incomplete for {f['path']} ({part.stat().st_size} of {f['size']} bytes). Press Download to resume.")
    _set(item_id, status="working", stage="verifying")
    if (f.get("md5") and _hash(part, "md5") != f["md5"]) or (f.get("sha256") and _hash(part, "sha256") != f["sha256"]):
        part.unlink(missing_ok=True)
        raise IOError(f"Checksum mismatch for {f['path']}; the file was deleted, please download again.")
    part.replace(dest)


def _install_model(item: dict) -> None:
    total = sum(f["size"] for f in item["files"])
    done = 0
    for f in item["files"]:
        _set(item["id"], stage="downloading")
        for attempt in range(4):
            try:
                _download_file(item["id"], f, done, total)
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))  # retry, resuming from the .part file
        done += f["size"]
        _set(item["id"], done=done, total=total)


def _pip(args: list[str], item_id: str) -> None:
    cmd = [sys.executable, "-m", "pip", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    log = (_state.get(item_id, {}).get("log", "") + f"$ pip {' '.join(args)}\n" + proc.stdout[-2000:] + proc.stderr[-2000:])
    _set(item_id, log=log)
    if proc.returncode != 0:
        if "No space left on device" in proc.stdout + proc.stderr or "[Errno 28]" in proc.stdout + proc.stderr:
            raise OSError(errno.ENOSPC, "No space left on device")
        raise RuntimeError(f"pip {' '.join(args)} failed (see log)")


def nvidia_gpu() -> str:
    """Name of the NVIDIA graphics card, or '' if none (uses nvidia-smi, installed with the driver)."""
    global _nvidia
    if _nvidia is None:
        _nvidia = _nvidia_name()
    return _nvidia


_nvidia: str | None = None


def _nvidia_name() -> str:
    import shutil
    exe = shutil.which("nvidia-smi")
    if not exe:
        return ""
    try:
        out = subprocess.run([exe, "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=10)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else ""
    except Exception:
        return ""


def gpu_memory_gb() -> float:
    """Memory of the NVIDIA graphics card in GB, or 0 if unknown (no NVIDIA card or no nvidia-smi)."""
    global _vram
    if _vram is None:
        import shutil
        _vram = 0.0
        exe = shutil.which("nvidia-smi")
        if exe:
            try:
                out = subprocess.run([exe, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10)
                if out.returncode == 0 and out.stdout.strip():
                    _vram = float(out.stdout.strip().splitlines()[0]) / 1024
            except Exception:  # noqa: BLE001
                pass
    return _vram


_vram: float | None = None


def _torch_index() -> str | None:
    """Pick the PyTorch build: CUDA for NVIDIA cards, CPU otherwise (Mac: default build with Metal)."""
    if _os_key() == "darwin":
        return None
    gpu = nvidia_gpu()
    if not gpu:
        return "https://download.pytorch.org/whl/cpu"
    if "RTX 50" in gpu.upper() or "BLACKWELL" in gpu.upper():
        return "https://download.pytorch.org/whl/cu128"  # RTX 50 series needs CUDA 12.8
    return "https://download.pytorch.org/whl/cu126"


def _install_plugin(item: dict) -> None:
    if item["id"] == "ai-lighting":
        idx = _torch_index()
        _set(item["id"], stage="installing PyTorch" + (f" ({nvidia_gpu()})" if nvidia_gpu() else ""))
        _pip(["install", "--upgrade", "torch"] + (["--index-url", idx] if idx else []), item["id"])
        _set(item["id"], stage="installing diffusers")
        _pip(["install", "--upgrade", "diffusers>=0.30", "transformers>=4.44", "accelerate", "safetensors"],
             item["id"])
        _set(item["id"], restart_needed=True)
        return
    pkg = item["packages"].get(_os_key(), "")
    if not pkg:
        raise RuntimeError("This plugin is not available on this operating system.")
    _set(item["id"], stage="installing " + pkg)
    # onnxruntime and its GPU builds share one module folder: remove every build first (a half-
    # overwritten folder would otherwise look installed to pip), then install the wanted one.
    _pip(["uninstall", "-y", "onnxruntime", "onnxruntime-directml", "onnxruntime-gpu"], item["id"])
    try:
        _pip(["install", "--upgrade", "--force-reinstall", "--no-deps", pkg], item["id"])
        _pip(["install", pkg], item["id"])   # its dependencies, if any are missing
    except Exception:
        _pip(["install", "onnxruntime"], item["id"])  # put the CPU build back
        raise
    _set(item["id"], restart_needed=True)


def _worker(item_id: str) -> None:
    item = get_item(item_id)
    try:
        _set(item_id, status="working", error=None, done=0, total=sum(f["size"] for f in item.get("files", [])))
        need, free = need_bytes(item), free_bytes()
        if need and free < need + SPACE_MARGIN:
            raise OSError(errno.ENOSPC, space_error(need, free))
        if item["kind"] == "model":
            _install_model(item)
        else:
            _install_plugin(item)
        _set(item_id, status="done", stage="")
    except Exception as e:  # surfaced in the UI
        msg = str(e)
        if isinstance(e, OSError) and e.errno == errno.ENOSPC and "Not enough free disk space" not in msg:
            msg = space_error(need_bytes(item), free_bytes())
        elif isinstance(e, OSError) and e.errno == errno.ENOSPC:
            msg = e.strerror or msg
        _set(item_id, status="error", error=msg, stage="")


def start(item_id: str) -> None:
    get_item(item_id)  # validate
    with _lock:
        if _state.get(item_id, {}).get("status") == "working":
            return
        _state.setdefault(item_id, {})["status"] = "working"
    threading.Thread(target=_worker, args=(item_id,), daemon=True).start()


def start_required() -> None:
    def run_all():
        for it in _items():
            if it["required"] and not is_installed(it):
                start(it["id"])
                while _state.get(it["id"], {}).get("status") == "working":
                    time.sleep(0.5)
    threading.Thread(target=run_all, daemon=True).start()


def recommended_ids() -> list[str]:
    """Everything for the best pictures ("Full AI"): required items, the AI engine and models,
    the best cut-out model and the more accurate car identification. The graphics-card plugin
    only where it can help (Windows DirectX 12, or an NVIDIA card)."""
    ids = [it["id"] for it in _items() if it["required"]]
    ids += ["ai-lighting", "iclight", "inpaint", "controlnet-canny", "ip-adapter", "birefnet-general", "clip-vit-l14"]
    if platform.system() == "Windows" or nvidia_gpu():
        ids.append("gpu-acceleration")
    known = {it["id"] for it in _items()}
    return [i for i in dict.fromkeys(ids) if i in known]


def start_recommended() -> None:
    pending = [get_item(i) for i in recommended_ids() if not is_installed(get_item(i))]
    need, free = sum(need_bytes(it) for it in pending), free_bytes()
    if free < need + SPACE_MARGIN:   # say so before anything is downloaded, not when the disk is full
        msg = space_error(need, free, "Download everything")
        for it in pending:
            _set(it["id"], status="error", error=msg, stage="")
        return

    def run_all():
        for iid in recommended_ids():
            it = get_item(iid)
            if not is_installed(it):
                start(iid)
                while _state.get(iid, {}).get("status") == "working":
                    time.sleep(0.5)
    threading.Thread(target=run_all, daemon=True).start()


def remove(item_id: str) -> None:
    item = get_item(item_id)
    if item["kind"] != "model":
        raise ValueError("Plugins are removed with pip.")
    for f in item["files"]:
        for p in (MODELS_DIR / f["path"], MODELS_DIR / (f["path"] + ".part")):
            p.unlink(missing_ok=True)
    _state.pop(item_id, None)
