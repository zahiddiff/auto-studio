"""Photo workspace: the list of imported photos and a background job queue."""
from __future__ import annotations

import os
import queue
import shutil
import threading
import time
import traceback
import uuid
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from . import identify, segment, studio
from .config import (DATA_DIR, EXPORTS_DIR, MASKS_DIR, ORIGINALS_DIR, OUTPUTS_DIR, THUMBS_DIR, WORKSPACE_DIR,
                     read_json, safe_filename, write_json)

DB_FILE = WORKSPACE_DIR / "items.json"
SETTINGS_FILE = DATA_DIR / "settings.json"
EMB_DIR = WORKSPACE_DIR / "embeddings"
EMB_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

_lock = threading.RLock()
_items: dict[str, dict] = {i["id"]: i for i in read_json(DB_FILE, [])}
_jobs: "queue.Queue[tuple[str, str, dict]]" = queue.Queue()
_current: dict = {}


# ---------------------------------------------------------------- settings

def get_settings() -> studio.StudioSettings:
    return studio.StudioSettings.from_dict(read_json(SETTINGS_FILE, {}))


def save_settings(d: dict) -> studio.StudioSettings:
    merged = get_settings().to_dict()
    merged.update({k: v for k, v in d.items() if k in merged})
    s = studio.StudioSettings.from_dict(merged)
    write_json(SETTINGS_FILE, s.to_dict())
    return s


# ---------------------------------------------------------------- items

def _save() -> None:
    with _lock:
        write_json(DB_FILE, sorted(_items.values(), key=lambda i: i["created"]))


def list_items() -> list[dict]:
    with _lock:
        return sorted((dict(i) for i in _items.values()), key=lambda i: i["created"])


def get(item_id: str) -> dict:
    with _lock:
        if item_id not in _items:
            raise KeyError(item_id)
        return _items[item_id]


def update(item_id: str, **kw) -> dict:
    with _lock:
        it = get(item_id)
        it.update(kw)
        it["updated"] = time.time()
        _save()
        return dict(it)


def add_photo(src_name: str, data: bytes | None = None, src_path: Path | None = None) -> dict:
    ext = Path(src_name).suffix.lower()
    if ext not in IMAGE_EXT:
        raise ValueError(f"{src_name}: not a supported image type")
    iid = uuid.uuid4().hex[:12]
    dest = ORIGINALS_DIR / f"{iid}{ext}"
    if data is not None:
        dest.write_bytes(data)
    else:
        shutil.copyfile(src_path, dest)
    try:
        with Image.open(dest) as im:
            im.verify()
    except Exception:
        dest.unlink(missing_ok=True)
        raise ValueError(f"{src_name}: file is not a readable image")
    it = {"id": iid, "file": dest.name, "source_name": src_name, "name": "", "status": "queued", "error": "",
          "adj": studio.ItemAdjust().__dict__, "ident": None, "created": time.time(), "updated": time.time(),
          "output": "", "version": 0}
    with _lock:
        _items[iid] = it
        _save()
    enqueue("process", iid)
    return dict(it)


def import_folder(folder: str) -> dict:
    p = Path(folder).expanduser()
    if not p.is_dir():
        raise ValueError(f"Folder not found: {folder}")
    added, skipped = 0, 0
    for f in sorted(p.rglob("*")):
        if f.is_file() and f.suffix.lower() in IMAGE_EXT:
            try:
                add_photo(f.name, src_path=f)
                added += 1
            except ValueError:
                skipped += 1
    return {"added": added, "skipped": skipped}


def delete(item_id: str) -> None:
    with _lock:
        it = _items.pop(item_id, None)
        _save()
    if it:
        for p in (ORIGINALS_DIR / it["file"], MASKS_DIR / f"{item_id}.png", OUTPUTS_DIR / f"{item_id}.jpg",
                  THUMBS_DIR / f"{item_id}.jpg", THUMBS_DIR / f"{item_id}_src.jpg", EMB_DIR / f"{item_id}.npy"):
            p.unlink(missing_ok=True)


def original_path(it: dict) -> Path:
    return ORIGINALS_DIR / it["file"]


def output_path(item_id: str) -> Path:
    return OUTPUTS_DIR / f"{item_id}.jpg"


def thumb_path(item_id: str, src: bool = False) -> Path:
    return THUMBS_DIR / f"{item_id}{'_src' if src else ''}.jpg"


# ---------------------------------------------------------------- jobs

def enqueue(kind: str, item_id: str, extra: dict | None = None) -> None:
    if kind in ("process", "render"):
        with _lock:
            if item_id in _items:
                _items[item_id]["status"] = "queued"
    _jobs.put((kind, item_id, extra or {}))


def enqueue_identify(ids: list[str], as_one_car: bool) -> None:
    _jobs.put(("identify", ids[0] if ids else "", {"ids": ids, "as_one_car": as_one_car}))


def queue_status() -> dict:
    with _lock:
        counts: dict[str, int] = {}
        for it in _items.values():
            counts[it["status"]] = counts.get(it["status"], 0) + 1
    return {"pending_jobs": _jobs.qsize(), "current": dict(_current), "counts": counts, "total": len(_items)}


def _load_mask(it: dict, photo: Image.Image, settings: studio.StudioSettings) -> Image.Image:
    mp = MASKS_DIR / f"{it['id']}.png"
    if mp.exists():
        m = Image.open(mp)
        m.load()
        if m.size == photo.size:
            return m
    update(it["id"], status="cutting")
    m = segment.cutout_mask(photo, settings.seg_model)
    m.save(mp)
    return m


def _render(item_id: str) -> None:
    it = get(item_id)
    s = get_settings()
    photo = studio.load_photo(original_path(it))
    thumb_src = thumb_path(item_id, src=True)
    if not thumb_src.exists():
        t = photo.copy()
        t.thumbnail((480, 480))
        t.save(thumb_src, quality=85)
    mask = _load_mask(it, photo, s)
    update(item_id, status="rendering")
    out = studio.render(photo, mask, s, studio.ItemAdjust.from_dict(it.get("adj")))
    out.save(output_path(item_id), quality=s.jpeg_quality, optimize=True)
    t = out.copy()
    t.thumbnail((480, 480))
    t.save(thumb_path(item_id), quality=85)
    update(item_id, status="done", error="", output=output_path(item_id).name, version=it.get("version", 0) + 1)


def embedding(item_id: str) -> np.ndarray:
    f = EMB_DIR / f"{item_id}.npy"
    if f.exists():
        return np.load(f)
    it = get(item_id)
    photo = studio.load_photo(original_path(it))
    mask = _load_mask(it, photo, get_settings())
    e = identify.image_embedding(studio.prepare_cutout(photo, mask))
    np.save(f, e)
    if it.get("status") == "cutting":
        update(item_id, status="done" if output_path(item_id).exists() else "queued")
    return e


def _identify(ids: list[str], as_one_car: bool) -> None:
    ids = [i for i in ids if i in _items]
    embs = {}
    for i in ids:
        update(i, ident={"status": "working"})
        embs[i] = embedding(i)
    if as_one_car and ids:
        res = identify.classify(list(embs.values()))
        res["group"] = len(ids)
        for i in ids:
            update(i, ident={"status": "done", **res})
    else:
        for i in ids:
            update(i, ident={"status": "done", **identify.classify([embs[i]])})


def rename(ids: list[str], name: str, remember: bool = True) -> None:
    name = name.strip()
    for i in ids:
        update(i, name=name)
    if remember and name:
        embs = [np.load(EMB_DIR / f"{i}.npy") for i in ids if (EMB_DIR / f"{i}.npy").exists()]
        if embs:
            identify.remember(name, embs)


def _worker() -> None:
    while True:
        kind, item_id, extra = _jobs.get()
        _current.clear()
        _current.update(kind=kind, item=item_id, started=time.time())
        try:
            if kind in ("process", "render"):
                if item_id in _items:
                    _render(item_id)
            elif kind == "identify":
                _identify(extra["ids"], extra["as_one_car"])
        except Exception as e:  # keep the worker alive, show the error on the item
            traceback.print_exc()
            ids = extra.get("ids") or [item_id]
            for i in ids:
                if i in _items:
                    if kind == "identify":
                        update(i, ident={"status": "error", "error": str(e)})
                        if get(i).get("status") == "cutting":
                            update(i, status="queued")
                    else:
                        update(i, status="error", error=str(e))
        finally:
            _current.clear()
            _jobs.task_done()


def start_worker() -> None:
    # resume anything that was unfinished when the app was closed
    with _lock:
        pending = [i["id"] for i in _items.values() if i["status"] in ("queued", "cutting", "rendering")]
    for iid in pending:
        enqueue("process", iid)
    threading.Thread(target=_worker, daemon=True).start()


def rerender_all() -> int:
    ids = [i["id"] for i in list_items()]
    for iid in ids:
        enqueue("render", iid)
    return len(ids)


def reset_masks(ids: list[str]) -> None:
    """Throw away cached cut-outs (e.g. after switching segmentation model) and redo."""
    for i in ids:
        (MASKS_DIR / f"{i}.png").unlink(missing_ok=True)
        (EMB_DIR / f"{i}.npy").unlink(missing_ok=True)
        enqueue("process", i)


# ---------------------------------------------------------------- export

def export(ids: list[str] | None = None) -> dict:
    items = [i for i in list_items() if i["status"] == "done" and (ids is None or i["id"] in ids)]
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    folder = EXPORTS_DIR / stamp
    folder.mkdir(parents=True, exist_ok=True)
    counters: dict[str, int] = {}
    files = []
    for it in items:
        base = safe_filename(it["name"]) if it["name"] else safe_filename(Path(it["source_name"]).stem, "photo")
        counters[base] = counters.get(base, 0) + 1
        fname = f"{base}_{counters[base]:02d}.jpg"
        shutil.copyfile(output_path(it["id"]), folder / fname)
        files.append(fname)
    zpath = EXPORTS_DIR / f"{stamp}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:  # JPEGs are already compressed
        for f in files:
            z.write(folder / f, f)
    return {"folder": str(folder), "zip": zpath.name, "count": len(files)}


def open_in_explorer(path: Path) -> None:
    import platform
    import subprocess
    if platform.system() == "Windows":
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif platform.system() == "Darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])
