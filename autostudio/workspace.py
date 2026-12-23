"""Photo workspace: the list of imported photos and a background job queue."""
from __future__ import annotations

import json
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
BUSY_FILE = WORKSPACE_DIR / "busy.json"   # the photos being worked on; left behind if the app crashes
EMB_DIR = WORKSPACE_DIR / "embeddings"
EMB_DIR.mkdir(parents=True, exist_ok=True)
RELIT_DIR = WORKSPACE_DIR / "relit"
COMPLETED_DIR = WORKSPACE_DIR / "completed"   # photos with the cut-off part of the car drawn by AI
GENERATED_DIR = WORKSPACE_DIR / "generated"   # AI Generate: the picture as the AI painted it
RELIT_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

_lock = threading.RLock()
_items: dict[str, dict] = {i["id"]: i for i in read_json(DB_FILE, [])}
_jobs: "queue.Queue[tuple[str, str, dict]]" = queue.Queue()
_current: dict = {}
_batch: dict = {}  # bulk "Generate all" progress: ids, started, done


# ---------------------------------------------------------------- settings

def get_settings() -> studio.StudioSettings:
    d = read_json(SETTINGS_FILE, {})
    if d.get("car_height") == 0.5 and "layout" not in d:
        d["car_height"] = 0.6   # old default: cars are now placed centred on the turntable and larger
    d.setdefault("layout", 2)
    return studio.StudioSettings.from_dict(d)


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


def add_photo(src_name: str, data: bytes | None = None, src_path: Path | None = None, queue_it: bool = True) -> dict:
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
    if queue_it:
        start_new([iid])
    return dict(it)


def names_first() -> bool:
    """A new AI car is drawn from its name, so the user keeps or changes the names before drawing."""
    from . import generate
    s = get_settings()
    return bool(s.gen_scene == "new" and s.ai_generate and generate.installed())


def start_new(ids: list[str]) -> bool:
    """Start work on photos just added. True when they now wait for their names (generate_all
    draws them), False when they are being made right away."""
    if not names_first():
        generate_all(ids)
        return False
    for i in ids:
        update(i, await_name=True)
        enqueue_identify([i], False)   # one by one: each suggestion shows as soon as it is ready
    return True


def import_folder(folder: str) -> dict:
    p = Path(folder).expanduser()
    if not p.is_dir():
        raise ValueError(f"Folder not found: {folder}")
    added, skipped = [], 0
    for f in sorted(p.rglob("*")):
        if f.is_file() and f.suffix.lower() in IMAGE_EXT:
            try:
                added.append(add_photo(f.name, src_path=f, queue_it=False)["id"])
            except ValueError:
                skipped += 1
    naming = start_new(added) if added else False
    return {"added": len(added), "skipped": skipped, "ids": added, "naming": naming}


def delete(item_id: str) -> None:
    with _lock:
        it = _items.pop(item_id, None)
        _save()
    if it:
        for p in (ORIGINALS_DIR / it["file"], MASKS_DIR / f"{item_id}.png", OUTPUTS_DIR / f"{item_id}.jpg",
                  THUMBS_DIR / f"{item_id}.jpg", THUMBS_DIR / f"{item_id}_src.jpg", EMB_DIR / f"{item_id}.npy",
                  RELIT_DIR / f"{item_id}.jpg", RELIT_DIR / f"{item_id}_raw.png", GENERATED_DIR / f"{item_id}.png",
                  *_completed_files(item_id)):
            p.unlink(missing_ok=True)


def original_path(it: dict) -> Path:
    return ORIGINALS_DIR / it["file"]


def output_path(item_id: str) -> Path:
    return OUTPUTS_DIR / f"{item_id}.jpg"


def thumb_path(item_id: str, src: bool = False) -> Path:
    return THUMBS_DIR / f"{item_id}{'_src' if src else ''}.jpg"


# ---------------------------------------------------------------- jobs

def enqueue(kind: str, item_id: str, extra: dict | None = None) -> None:
    if kind in ("process", "render", "cut"):
        with _lock:
            # the photo being worked on right now keeps showing its live step
            if item_id in _items and _current.get("item") != item_id:
                _items[item_id]["status"] = "queued"
            if item_id in _items and kind != "cut":
                _items[item_id]["await_name"] = False
    _jobs.put((kind, item_id, extra or {}))


def enqueue_identify(ids: list[str], as_one_car: bool) -> None:
    _jobs.put(("identify", ids[0] if ids else "", {"ids": ids, "as_one_car": as_one_car}))


def queue_status() -> dict:
    with _lock:
        counts: dict[str, int] = {}
        for it in _items.values():
            counts[it["status"]] = counts.get(it["status"], 0) + 1
    return {"pending_jobs": _jobs.qsize(), "current": dict(_current), "counts": counts, "total": len(_items),
            "batch": batch_status()}


def _load_mask(it: dict, photo: Image.Image, settings: studio.StudioSettings) -> Image.Image:
    mp = MASKS_DIR / f"{it['id']}.png"
    if mp.exists():
        m = Image.open(mp)
        m.load()
        if m.size == photo.size:
            return m
    update(it["id"], status="cutting")
    _free_for("cut")
    m = segment.cutout_mask(photo, settings.seg_model)
    m.save(mp)
    return m


def _free_for(stage: str) -> None:
    """On PCs without a graphics card both big models don't fit in RAM together: swap them. The same goes
    for BiRefNet (up to 7 GB) next to the AI engine on a PC with 16 GB, when it runs on the processor."""
    from . import library, relight
    if relight.device_name() in ("cuda", "mps") and not (
            segment.pick_model(get_settings().seg_model).startswith("birefnet")
            and not library.onnx_providers() and segment.total_ram_gb() < 24):
        return
    from . import complete, generate
    keep = {"cut": segment, "complete": complete, "relight": relight, "generate": generate}.get(stage, relight)
    for m in (segment, complete, relight, generate):
        if m is not keep:
            m.unload()


def wants_ai(it: dict, s: studio.StudioSettings) -> bool:
    """Should this photo get AI lighting? Per-photo choice first, then the studio setting.
    In 'auto' scope only photos whose lighting report found a problem are relit."""
    mode = (it.get("adj") or {}).get("ai", "default")
    if mode in ("on", "off"):
        return mode == "on"
    if not s.ai_light:
        return False
    if s.ai_scope == "all":
        return True
    rep = it.get("light_report") or {}
    return bool(rep.get("reasons"))


def wants_complete(it: dict, s: studio.StudioSettings) -> bool:
    mode = (it.get("adj") or {}).get("complete", "default")
    if mode in ("on", "off"):
        return mode == "on"
    return bool(s.ai_complete)


def wants_generate(it: dict, s: studio.StudioSettings) -> bool:
    mode = (it.get("adj") or {}).get("generate", "default")
    if mode in ("on", "off"):
        return mode == "on"
    return bool(s.ai_generate)


def _variant(it: dict) -> int:
    try:
        return int((it.get("adj") or {}).get("variant", 0))
    except (TypeError, ValueError):
        return 0


def _completed_files(item_id: str) -> tuple[Path, Path]:
    return COMPLETED_DIR / f"{item_id}.jpg", MASKS_DIR / f"{item_id}_full.png"


def render_inputs(it: dict, s: studio.StudioSettings) -> tuple[Image.Image, Image.Image, Path, bool]:
    """Photo + mask to render from cached files only (for quick previews): the AI-completed
    version when there is one, and the AI-lit version when available."""
    cf, cm = _completed_files(it["id"])
    if it.get("ai_completed") and wants_complete(it, s) and cf.exists() and cm.exists():
        photo, mask_file = Image.open(cf).convert("RGB"), cm
    else:
        photo, mask_file = studio.load_photo(original_path(it)), MASKS_DIR / f"{it['id']}.png"
    mask = Image.open(mask_file).convert("L")
    relit_f = RELIT_DIR / f"{it['id']}.jpg"
    relit = wants_ai(it, s) and relit_f.exists() and it.get("relit_mask") == mask_file.name
    if relit:
        im = Image.open(relit_f).convert("RGB")
        if im.size == photo.size:
            photo = im
        else:
            relit = False
    return photo, mask, mask_file, relit


def _complete_car(it: dict, photo: Image.Image, mask: Image.Image, s: studio.StudioSettings):
    """If the car is cut off by the photo edge, let the AI draw the missing part (cached).
    Returns (photo, mask, mask_file) to use from here on."""
    mask_file = MASKS_DIR / f"{it['id']}.png"
    sides = studio.cut_sides(np.asarray(mask, np.float32) / 255.0)
    from . import complete
    if not sides or not wants_complete(it, s) or not complete.status()["ready"]:
        if it.get("ai_completed"):
            update(it["id"], ai_completed=False)
        return photo, mask, mask_file
    cf, cm = _completed_files(it["id"])
    v = _variant(it)
    key = f"{sides}|{s.ai_prompt}|{mask_file.stat().st_mtime:.0f}" + (f"|v{v}" if v else "")
    if cf.exists() and cm.exists() and it.get("complete_key") == key:
        out, cmask = Image.open(cf).convert("RGB"), Image.open(cm).convert("L")
    else:
        update(it["id"], status="completing", progress=0.0)
        _free_for("complete")
        out = complete.complete(photo, mask, sides, prompt=s.ai_prompt, seed=7 + 1000 * v,
                                progress=lambda x: update(it["id"], progress=round(x, 2)))
        if out is None:
            return photo, mask, mask_file
        COMPLETED_DIR.mkdir(parents=True, exist_ok=True)
        out.save(cf, quality=95)
        update(it["id"], status="cutting")
        _free_for("cut")
        cmask = segment.cutout_mask(out, s.seg_model)
        cmask.save(cm)
        update(it["id"], complete_key=key)
    update(it["id"], ai_completed=True, cut_sides=sides)
    return out, cmask, cm


def _relit_photo(it: dict, photo: Image.Image, mask: Image.Image, s: studio.StudioSettings,
                 mask_file: Path | None = None) -> Image.Image | None:
    """Studio-lit version of the photo (cached), or None when AI lighting is off/unavailable."""
    if "light_report" not in it:
        from .lightfix import lighting_report
        rep = lighting_report(photo, mask)
        update(it["id"], light_report={"score": rep["score"], "reasons": rep["reasons"]})
        it = get(it["id"])
    if not wants_ai(it, s):
        return None
    from . import relight
    if not relight.status()["ready"]:
        return None
    mask_file = mask_file or MASKS_DIR / f"{it['id']}.png"
    v = _variant(it)
    key = f"{relight.METHOD}-{s.ai_quality}-{s.ai_detail}-{mask_file.name}-{mask_file.stat().st_mtime:.0f}" + (f"-v{v}" if v else "")
    f = RELIT_DIR / f"{it['id']}.jpg"
    if f.exists() and it.get("relit_key") == key:
        im = Image.open(f)
        im.load()
        if im.size == photo.size:
            return im.convert("RGB")
    raw = RELIT_DIR / f"{it['id']}_raw.png"
    raw_key = f"{relight.METHOD}-{s.ai_quality}-{mask_file.name}-{mask_file.stat().st_mtime:.0f}" + (f"-v{v}" if v else "")
    if it.get("relit_raw_key") != raw_key:
        raw.unlink(missing_ok=True)
    if not raw.exists():
        update(it["id"], status="relighting", progress=0.0)
        _free_for("relight")
    out = relight.relight(photo, mask, quality=s.ai_quality, detail=s.ai_detail, seed=12345 + 1000 * v,
                          progress=lambda x: update(it["id"], progress=round(x, 2)), raw_cache=raw)
    update(it["id"], relit_raw_key=raw_key)
    out.save(f, quality=95)
    update(it["id"], relit_key=key, relit_mask=mask_file.name)
    return out


def _generated(it: dict, photo: Image.Image, mask: Image.Image, s: studio.StudioSettings) -> Image.Image | None:
    """AI Generate: the whole studio picture painted by the AI (cached), or None when off."""
    from . import generate
    if not wants_generate(it, s) or not generate.status()["ready"]:
        if it.get("ai_generated"):
            update(it["id"], ai_generated=False)
        return None
    import hashlib
    from dataclasses import replace
    adj = studio.ItemAdjust.from_dict(it.get("adj"))
    clean = replace(s, logo_mode="none", watermark=False)
    new_car = s.gen_scene == "new"
    prompt = s.gen_prompt
    reference = marked = None
    follow = new_car and follows_photo(it, photo, mask, s)
    if new_car:
        reference = _reference(photo, mask, clean, adj)   # the real car, for the AI to look at
        # a guessed name the AI itself is unsure of would put another model's lights on the car in the photo
        named = {**it, "name": ""} if follow and _unsure_name(it) else it
        desc, body, rgb = car_description(named, photo, mask, s)
        prompt = (s.gen_prompt or generate.NEW_PROMPT).replace("{desc}", desc).replace("{room}", generate.room_words(s)).replace("{light}", generate.light_words(s))
        update(it["id"], ai_desc=desc, ai_body=body, ai_follow=follow)
    if follow:
        # a new picture of the car in the photo: the AI paints over the real car, so its shape, lights
        # and grille are right even when the name is not
        quad = _photo_plate(it, photo, mask) if s.gen_plate_badge and not adj.plates else None
        if quad:
            from PIL import ImageDraw
            from . import clay
            marked = photo.copy()
            ImageDraw.Draw(marked).polygon([tuple(p) for p in quad], fill=clay.PLATE_MARK)
    elif new_car:
        # a new picture of the same model and colour at the Encar angle: the AI paints over a
        # clay model of the right body shape, placed like every other car
        from . import clay
        c = clay.render(body, rgb, 1400)
        marked = clay.render(body, rgb, 1400, plate_colour=clay.PLATE_MARK).convert("RGB")
        photo, mask = c.convert("RGB"), c.getchannel("A")
        clean, s = replace(clean, auto_tone=False), replace(s, auto_tone=False)
        # plate covers etc. were for the photo; a little smaller, as the AI tends to draw the car larger
        adj = studio.ItemAdjust(scale=adj.scale * 0.9, dx=adj.dx, dy=adj.dy)
    # the layout: the car placed in the empty studio, without logo, watermark or plate badges
    layout = studio.render(photo, mask, clean, replace(adj, plates=[]))
    final = studio.render(photo, mask, s, adj)
    if marked is not None and s.gen_plate_badge:
        # the dealer's badge on the number plate, in perspective, where the photo or the clay model has
        # its plate (the AI paints its own plate there, with made-up letters)
        quad = _plate_quad(studio.render(marked, mask, replace(clean, auto_tone=False), replace(adj, plates=[], exposure=0.0)),
                           layout.info["car_alpha"])
        if quad is not None:
            final = studio.draw_plate_quad(final, quad, s)
    v = _variant(it)
    h = hashlib.sha1(layout.resize((200, 120)).tobytes())
    ref = f"|ref{generate.IPA_SCALE}" if reference is not None and generate.uses_reference() else ""
    if follow:
        ref = f"|follow{generate.FOLLOW_STRENGTH}/{generate.FOLLOW_CONTROL}/{generate.FOLLOW_REFERENCE if generate.uses_reference() else 0}"
    h.update(f"{generate.METHOD}|{s.ai_quality}|{prompt}|{s.gen_scene}|{v}{ref}".encode())
    key = h.hexdigest()
    f = GENERATED_DIR / f"{it['id']}.png"
    if f.exists() and it.get("gen_key") == key:
        gen = Image.open(f).convert("RGB")
    else:
        update(it["id"], status="generating", progress=0.0)
        _free_for("generate")
        ai_room = s.gen_scene in ("ai", "new")
        guide = (generate.turntable_guide(layout.size, studio.floor_geometry(s, *layout.size))
                 if ai_room and s.turntable else None)
        gen = generate.generate(layout, prompt=prompt, quality=s.ai_quality, seed=2024 + 1000 * v,
                                strength=generate.FOLLOW_STRENGTH if follow else generate.NEW_STRENGTH if new_car else 0.75 if ai_room else 0.6,
                                control=generate.FOLLOW_CONTROL if follow else generate.NEW_CONTROL if new_car else 0.8, guide=guide,
                                loose_outline=layout.info["car_alpha"] if new_car and not follow else None,
                                reference=reference,
                                reference_scale=generate.FOLLOW_REFERENCE if follow else generate.IPA_SCALE,
                                progress=lambda x: update(it["id"], progress=round(x, 2)))
        if new_car:
            try:   # no roof aerial: paint out anything thin the AI put above the roof
                from . import segment
                # again on the cleaned picture: once the tall part is gone, its foot on the roof
                # shows as a small bump and is painted out too
                for _ in range(3):
                    before = gen
                    gen = generate.remove_roof_aerial(gen, segment.cutout_mask(gen, "isnet-general"))
                    if gen is before:
                        break
            except Exception as e:  # noqa: BLE001 - a clean-up step: keep the picture as it is
                print(f"[generate] aerial clean-up skipped: {e}", flush=True)
        GENERATED_DIR.mkdir(parents=True, exist_ok=True)
        gen.save(f)
        update(it["id"], gen_key=key)
    update(it["id"], ai_generated=True, ai_new=new_car, status="rendering")
    return generate.finish(gen, layout, final, layout.info["car_alpha"], colour=0.5 if follow else 0.0 if new_car else 0.85,
                           scene=_finish_scene(s))


def follows_photo(it: dict, photo: Image.Image, mask: Image.Image, s: studio.StudioSettings) -> bool:
    """Whether "New AI car" can draw over the car in the photo: its front must be visible, whole and large
    enough. A car seen from behind, from the side or cut off is drawn on the clay model instead, and so
    is one whose body shape the user picked by hand."""
    if not s.gen_follow or ((it.get("adj") or {}).get("body") or "auto") != "auto":
        return False
    a = np.asarray(mask, np.float32) / 255.0
    ys, xs = np.where(a > 0.5)
    if not len(xs) or studio.cut_sides(a):
        return False
    w, h = np.ptp(xs) + 1, np.ptp(ys) + 1
    if w < 350 or w / h > 2.75:
        return False
    try:
        return identify.front_view(embedding(it["id"]))
    except Exception as e:  # noqa: BLE001 - identification model missing or failing
        print(f"[follow] photo angle skipped: {e}", flush=True)
        return False


def _unsure_name(it: dict) -> bool:
    """Whether the car's name is the AI's own suggestion, kept unchanged, that it was not sure about."""
    best = ((it.get("ident") or {}).get("candidates") or [None])[0]
    return bool(best and best["name"] == it.get("name") and not it.get("name_sure")
                and best.get("source") != "memory" and best["score"] < identify.SURE)


def _photo_plate(it: dict, photo: Image.Image, mask: Image.Image) -> list | None:
    """Corners of the number plate in the photo (found once per cut-out), or None."""
    key = f"{(MASKS_DIR / (it['id'] + '.png')).stat().st_mtime:.0f}"
    known = get(it["id"]).get("plate") or {}
    if known.get("key") == key:
        return known["quad"]
    from . import plate
    try:
        quad = plate.find(photo, mask)
    except Exception as e:  # noqa: BLE001 - no badge then: the user can draw one
        print(f"[plate] skipped: {e}", flush=True)
        return None
    quad = [[round(float(v), 1) for v in p] for p in quad] if quad else None
    update(it["id"], plate={"key": key, "quad": quad})
    return quad


def _reference(photo: Image.Image, mask: Image.Image, clean: studio.StudioSettings,
               adj: studio.ItemAdjust) -> Image.Image:
    """The real car standing in the studio, cropped around it: what "New AI car" shows the AI.
    In the studio, not on a plain background, as the AI copies the background too."""
    from dataclasses import replace
    look = studio.render(photo, mask, clean, replace(adj, plates=[]))
    box = look.info["car_alpha"].getbbox()
    if not box:
        return look
    x0, y0, x1, y1 = box
    m = 0.06 * (x1 - x0)
    half = (x1 - x0) / 2 + m              # a square around the car, as far as the picture goes
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return look.crop((int(max(0, cx - half)), int(max(0, cy - half)),
                      int(min(look.width, cx + half)), int(min(look.height, cy + half))))


def _finish_scene(s) -> str:
    """Whose room is around the car: the AI's own ("ai"), or the app's fixed studio ("studio")."""
    return "studio" if s.gen_scene == "studio" else "ai"


def _plate_quad(marked: Image.Image, car_alpha: Image.Image):
    """Corners (top-left, top-right, bottom-right, bottom-left) of the clay model's number plate in
    the placed picture, found by its marker colour; None when it is not visible."""
    a = np.asarray(marked.convert("RGB"), np.int16)
    on = (a[..., 0] > 200) & (a[..., 1] < 90) & (a[..., 2] > 200) & (np.asarray(car_alpha) > 200)
    ys, xs = np.where(on)
    if len(xs) < 30:
        return None
    xl, xr = xs.min(), xs.max()
    left, right = ys[xs <= xl + 1], ys[xs >= xr - 1]
    return [(xl, left.min()), (xr + 1, right.min()), (xr + 1, right.max() + 1), (xl, left.max() + 1)]


def car_description(it: dict, photo: Image.Image, mask: Image.Image, s: studio.StudioSettings) -> tuple[str, str, tuple]:
    """(description for the AI, body shape, paint colour) of a photo's car: what the user typed in
    the editor, else its colour (see paint_name) and its name."""
    from dataclasses import replace
    from . import clay, generate
    adj = it.get("adj") or {}
    look = studio.render(photo, mask, replace(s, logo_mode="none", watermark=False), studio.ItemAdjust())
    pixel_colour = generate.paint_colour(look, look.info["car_alpha"])
    colour = paint_name(it["id"], pixel_colour)
    a = np.asarray(look.info["car_alpha"]) > 230
    px = np.asarray(look, np.float32)[a]
    lum = px.mean(1)
    body_px = px[(lum > 30) & (px.max(1) < 245)]
    rgb = tuple(int(v) for v in np.median(body_px, 0)) if len(body_px) else (170, 172, 176)
    name = (it.get("name") or "").strip()
    desc = (adj.get("desc") or "").strip()
    # the clay model is painted in the colour the AI is told: the one typed in the editor, else the
    # one read from the photo (its own median paint when the pixel reading agrees, it is more exact)
    wanted = identify.colour_in_text(desc) or ("" if desc else colour)
    if wanted and wanted != pixel_colour:
        rgb = identify.PAINT_RGB.get(wanted, rgb)
    body = adj.get("body") or "auto"
    if body == "auto":
        body = clay.body_from_name(f"{desc} {name}") or _body_in_photo(it["id"])
    if not desc:
        words = {"city": "city car", "suv": "SUV"}.get(body, body)
        desc = " ".join(w for w in (colour, name) if w)
        if words.lower() not in desc.lower():
            desc += f" {words}"
        desc = desc.strip()
    return desc, body, rgb


def _body_in_photo(item_id: str) -> str:
    try:
        return identify.body_shape(embedding(item_id))
    except Exception as e:  # noqa: BLE001 - identification model missing or failing
        print(f"[shape] body shape skipped: {e}", flush=True)
        return "sedan"


def paint_name(item_id: str, pixel_colour: str) -> str:
    """Paint colour for the AI. CLIP sees past reflections and shade (white cars read as silver,
    shaded red as purple from the pixels alone); when it is unsure, the pixel reading wins if CLIP
    finds it at least half as likely as its own pick. Pixels only when CLIP is not available."""
    try:
        c = identify.paint_colour(embedding(item_id))
    except Exception as e:  # noqa: BLE001 - identification model missing or failing: keep the old way
        print(f"[colour] CLIP colour skipped: {e}", flush=True)
        return pixel_colour
    if c["score"] >= 0.4 or not pixel_colour:
        return c["colour"]
    return pixel_colour if c["scores"].get(pixel_colour, 0.0) >= 0.5 * c["score"] else c["colour"]


def _cut_only(item_id: str) -> None:
    it = get(item_id)
    photo = studio.load_photo(original_path(it))
    _load_mask(it, photo, get_settings())
    if get(item_id)["status"] == "cutting":
        update(item_id, status="queued")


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
    from . import generate
    if not (s.gen_scene == "new" and wants_generate(it, s) and generate.status()["ready"]):
        # a new AI car is drawn whole from a clay model: nothing to complete
        photo, mask, mask_file = _complete_car(get(item_id), photo, mask, s)
    else:
        mask_file = MASKS_DIR / f"{item_id}.png"
    out = _generated(get(item_id), photo, mask, s)
    if out is None:
        relit = _relit_photo(get(item_id), photo, mask, s, mask_file)
        update(item_id, status="rendering")
        out = studio.render(relit or photo, mask, s, studio.ItemAdjust.from_dict(it.get("adj")), relit=relit is not None)
    out.save(output_path(item_id), quality=s.jpeg_quality, optimize=True)
    t = out.copy()
    t.thumbnail((480, 480))
    t.save(thumb_path(item_id), quality=85)
    update(item_id, status="done", error="", output=output_path(item_id).name, version=it.get("version", 0) + 1)
    if _batch and item_id in _batch["ids"]:
        _batch["done"] += 1


def generate_all(ids: list[str] | None = None, force_relight: bool = False) -> dict:
    """Bulk: cut out every photo first, then light + render them (one model swap on CPU-only PCs)."""
    items = [i for i in list_items() if ids is None or i["id"] in ids]
    if force_relight:
        for i in items:
            (RELIT_DIR / f"{i['id']}.jpg").unlink(missing_ok=True)
    new_ids = {i["id"] for i in items}
    if _batch and not batch_status().get("finished"):  # a batch is running: add to it
        added = new_ids - _batch["ids"]
        _batch["ids"] |= added
        _batch["total"] += len(added)
    else:
        _batch.clear()
        _batch.update(ids=new_ids, started=time.time(), done=0, total=len(items))
    for i in items:
        if not (MASKS_DIR / f"{i['id']}.png").exists():
            enqueue("cut", i["id"])
    for i in items:
        enqueue("render", i["id"])
    return {"count": len(items)}


def batch_status() -> dict:
    if not _batch:
        return {}
    done, total = _batch["done"], _batch["total"]
    elapsed = time.time() - _batch["started"]
    eta = elapsed / done * (total - done) if done else None
    return {"done": done, "total": total, "elapsed": round(elapsed), "eta": round(eta) if eta else None,
            "finished": done >= total}


def embedding(item_id: str) -> np.ndarray:
    f = EMB_DIR / f"{item_id}.npy"
    if f.exists():
        e = np.load(f)
        if e.shape[-1] == identify.embedding_dim():
            return e
        # made by the other identification model (e.g. before ViT-L/14 was downloaded): make it again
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
    _wait_for_name(ids)


def _wait_for_name(ids: list[str]) -> None:
    for i in ids:
        if i in _items and get(i).get("await_name"):
            update(i, status="naming")


def rename(ids: list[str], name: str, remember: bool = True) -> None:
    name = name.strip()
    for i in ids:
        update(i, name=name, name_sure=remember and bool(name))
    if remember and name:
        embs = [embedding(i) for i in ids if (EMB_DIR / f"{i}.npy").exists()]
        if embs:
            identify.remember(name, embs)


def _worker() -> None:
    while True:
        kind, item_id, extra = _jobs.get()
        _current.clear()
        _current.update(kind=kind, item=item_id, started=time.time())
        try:
            BUSY_FILE.write_text(json.dumps((extra or {}).get("ids") or [item_id]), encoding="utf-8")
            if kind in ("process", "render"):
                if item_id in _items:
                    _render(item_id)
            elif kind == "cut":
                if item_id in _items:
                    _cut_only(item_id)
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
                        _wait_for_name([i])
                    else:
                        update(i, status="error", error=str(e))
        finally:
            BUSY_FILE.unlink(missing_ok=True)
            _current.clear()
            _jobs.task_done()


def start_worker() -> None:
    # the photo the app was working on when it crashed last time is not tried again by itself
    # (it would crash it again at every start); the user can retry it
    crashed = []
    if BUSY_FILE.exists():
        try:
            crashed = [i for i in json.loads(BUSY_FILE.read_text(encoding="utf-8")) if i in _items]
        except Exception:  # noqa: BLE001
            pass
        BUSY_FILE.unlink(missing_ok=True)
    for i in crashed:
        print(f"[start] Auto Studio closed while working on {get(i).get('source_name', i)}: not resumed", flush=True)
        update(i, status="error", error="Auto Studio closed while working on this photo. Try again; if it "
               "closes again, choose ISNet as the cut-out model in Studio settings.")
    # resume anything that was unfinished when the app was closed
    with _lock:
        pending = [i["id"] for i in _items.values() if i["status"] in ("queued", "cutting", "completing", "generating", "relighting", "rendering")]
        for i in _items.values():   # closed while a name was being looked up: look it up again when needed
            if (i.get("ident") or {}).get("status") == "working":
                i["ident"] = None
    for iid in pending:
        if get(iid).get("await_name"):
            enqueue_identify([iid], False)
        else:
            enqueue("process", iid)
    threading.Thread(target=_worker, daemon=True).start()
    threading.Thread(target=_warm_up, daemon=True).start()


def _warm_up() -> None:
    """Load the AI libraries while the user looks around: the first use takes up to a minute."""
    from . import generate
    generate.status()


def rerender_all() -> int:
    ids = [i["id"] for i in list_items() if not i.get("await_name")]
    for iid in ids:
        enqueue("render", iid)
    return len(ids)


def reset_masks(ids: list[str]) -> None:
    """Throw away cached cut-outs (e.g. after switching segmentation model) and redo."""
    for i in ids:
        (MASKS_DIR / f"{i}.png").unlink(missing_ok=True)
        (EMB_DIR / f"{i}.npy").unlink(missing_ok=True)
        (RELIT_DIR / f"{i}.jpg").unlink(missing_ok=True)
        (RELIT_DIR / f"{i}_raw.png").unlink(missing_ok=True)
        for f in _completed_files(i):
            f.unlink(missing_ok=True)
        with _lock:
            if i in _items:
                _items[i].pop("light_report", None)
        if i in _items and get(i).get("await_name"):
            enqueue_identify([i], False)
        else:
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
