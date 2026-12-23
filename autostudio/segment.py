"""Car cut-out with BiRefNet (ONNX)."""
from __future__ import annotations

import gc
import os
import threading
from collections import deque

import numpy as np
from PIL import Image, ImageFilter

from . import library

_sessions: dict[str, object] = {}
_lock = threading.Lock()

SIZE = 1024
# per-model input normalisation and whether the output still needs a sigmoid
MODELS = {
    "birefnet-general": {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225), "sigmoid": True},
    "birefnet-lite": {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225), "sigmoid": True},
    "isnet-general": {"mean": (0.5, 0.5, 0.5), "std": (1.0, 1.0, 1.0), "sigmoid": False},
}


def total_ram_gb() -> float:
    try:
        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3
        import ctypes  # Windows

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return st.ullTotalPhys / 1024 ** 3
    except Exception:
        return 8.0


_gpu_failed = False   # a model failed on the graphics card: the rest of this session runs on the CPU


def make_session(path, low_memory: bool = False):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    if low_memory:
        opts.enable_cpu_mem_arena = False  # ~1 GB less peak RAM, a little slower
    providers = ([] if _gpu_failed else library.onnx_providers()) + ["CPUExecutionProvider"]
    return ort.InferenceSession(str(path), sess_options=opts, providers=providers)


def _session(model_id: str):
    with _lock:
        if model_id not in _sessions:
            item = library.get_item(model_id)
            if not library.is_installed(item):
                raise RuntimeError(f"Model '{item['name']}' is not downloaded. Open the Download Library.")
            _sessions.clear()  # keep only one big model in memory
            gc.collect()
            _sessions[model_id] = make_session(library.model_path(model_id),
                                               low_memory=model_id.startswith("birefnet") and not library.onnx_providers())
        return _sessions[model_id]


def unload() -> None:
    with _lock:
        _sessions.clear()
    gc.collect()


def auto_model() -> str:
    """Best model this PC can run: BiRefNet with a GPU or 16 GB RAM, else ISNet. With DirectML
    (the Windows graphics-card plugin) BiRefNet needs more than 8 GB of graphics memory: on smaller
    or unknown cards ISNet, as running out of memory there can leave the card unusable. Next to the AI
    engine the cut-out runs on the processor (library.onnx_providers), so there the RAM decides."""
    gpu = library.onnx_providers()
    if gpu:
        strong = not ("DmlExecutionProvider" in gpu and library.gpu_memory_gb() < 10)
    else:
        strong = total_ram_gb() >= 15
    order = ["birefnet-general", "birefnet-lite", "isnet-general"] if strong else ["isnet-general", "birefnet-lite"]
    for mid in order:
        if library.is_installed(library.get_item(mid)):
            return mid
    raise RuntimeError("No background-removal model is downloaded. Open the Download Library.")


_too_big: set[str] = set()   # models that ran out of memory on this PC (until the app restarts)


def pick_model(preferred: str) -> str:
    """Use the preferred segmentation model if downloaded, else the best available one."""
    if preferred in MODELS and preferred not in _too_big and library.is_installed(library.get_item(preferred)):
        return preferred
    mid = auto_model()
    if mid in _too_big and library.is_installed(library.get_item("isnet-general")):
        return "isnet-general"
    return mid


def _keep_main_object(alpha: np.ndarray) -> np.ndarray:
    """Remove separate blobs (other cars, people) and keep the biggest object."""
    h, w = alpha.shape
    scale = 256 / max(h, w)
    sw, sh = max(1, int(w * scale)), max(1, int(h * scale))
    small = Image.fromarray((alpha * 255).astype(np.uint8)).resize((sw, sh), Image.BILINEAR)
    # dilate so thin parts (antenna, mirrors) stay connected to the body
    binm = np.asarray(small.filter(ImageFilter.MaxFilter(5))) > 100
    labels = np.zeros(binm.shape, dtype=np.int32)
    sizes = [0]
    cur = 0
    for y in range(sh):
        for x in range(sw):
            if binm[y, x] and not labels[y, x]:
                cur += 1
                n = 0
                q = deque([(y, x)])
                labels[y, x] = cur
                while q:
                    cy, cx = q.popleft()
                    n += 1
                    for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                        if 0 <= ny < sh and 0 <= nx < sw and binm[ny, nx] and not labels[ny, nx]:
                            labels[ny, nx] = cur
                            q.append((ny, nx))
                sizes.append(n)
    if cur <= 1:
        return alpha
    biggest = int(np.argmax(sizes))
    keep = Image.fromarray(((labels == biggest) * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))
    keep = np.asarray(keep.resize((w, h), Image.BILINEAR)).astype(np.float32) / 255.0
    return alpha * np.clip(keep * 1.5, 0, 1)


def cutout_mask(img: Image.Image, model_id: str = "birefnet-general") -> Image.Image:
    """Return an 'L' alpha mask (same size as img) for the main car."""
    mid = pick_model(model_id)
    cfg = MODELS[mid]
    sess = _session(mid)
    rgb = img.convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
    x = (np.asarray(rgb, dtype=np.float32) / 255.0 - np.array(cfg["mean"], np.float32)) / np.array(cfg["std"], np.float32)
    x = x.transpose(2, 0, 1)[None].astype(np.float32)
    try:
        out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]
    except Exception as e:  # noqa: BLE001
        # BiRefNet needs more graphics memory than 8 GB cards have with DirectML ("Not enough memory
        # resources"): use the smaller ISNet for the rest of this session
        if mid == "isnet-general" or not library.is_installed(library.get_item("isnet-general")):
            raise
        print(f"[cut-out] {mid} failed ({str(e).splitlines()[0][:120]}); using ISNet instead, "
              "and the CPU for the rest of this session", flush=True)
        global _gpu_failed
        _too_big.add(mid)
        _gpu_failed = True   # after running out of memory, more work on the card can crash the app
        unload()
        from . import identify
        identify.unload()
        return cutout_mask(img, "isnet-general")
    pred = 1.0 / (1.0 + np.exp(-out)) if cfg["sigmoid"] else out
    lo, hi = float(pred.min()), float(pred.max())
    pred = (pred - lo) / max(hi - lo, 1e-6)
    mask = Image.fromarray((np.clip(pred, 0, 1) * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)
    alpha = np.asarray(mask).astype(np.float32) / 255.0
    alpha = _keep_main_object(alpha)
    # firm up the matte: push near-opaque to opaque, drop faint haze
    alpha = np.clip((alpha - 0.04) / 0.9, 0, 1)
    return Image.fromarray((alpha * 255).astype(np.uint8), "L")
