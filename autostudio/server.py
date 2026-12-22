"""Local web server: the app's UI talks to these endpoints on 127.0.0.1."""
from __future__ import annotations

import io

import numpy as np
import platform
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from PIL import Image

from . import identify, library, logos, segment, studio, workspace
from .config import APP_NAME, APP_VERSION, AUTHOR_NAME, AUTHOR_URL, BRAND_DIR, EXPORTS_DIR, GITHUB_URL, OUTPUTS_DIR, STATIC_DIR

@asynccontextmanager
async def lifespan(_app: FastAPI):
    workspace.start_worker()
    yield


app = FastAPI(title=APP_NAME, version=APP_VERSION, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

NO_CACHE = {"Cache-Control": "no-store"}


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html", headers=NO_CACHE)


@app.get("/api/info")
def info():
    return {
        "name": APP_NAME, "version": APP_VERSION, "github": GITHUB_URL,
        "author": AUTHOR_NAME, "author_url": AUTHOR_URL,
        "os": platform.system(), "ram_gb": round(segment.total_ram_gb(), 1),
        "gpu": library.gpu_providers(), "presets": studio.PRESETS, "sizes": list(studio.SIZES),
        "identify_warning": identify.WARNING,
        "logo_styles": logos.STYLES, "fonts": {k: v[2] for k, v in logos.FONTS.items()},
        "watermark_styles": logos.WATERMARK_STYLES, "lightings": {k: v[0] for k, v in studio.LIGHTINGS.items()},
    }


@app.get("/api/preset-preview")
def preset_preview(name: str = "classic"):
    """Small picture of a ready-made studio design, with the dealer's own logo."""
    from dataclasses import replace
    if name not in studio.PRESETS:
        raise HTTPException(404)
    p = {k: v for k, v in studio.PRESETS[name].items() if k in studio.StudioSettings.__dataclass_fields__}
    img = studio.render_scene(replace(workspace.get_settings(), **p))
    img.thumbnail((320, 220))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return Response(buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/studio-boxes")
def studio_boxes():
    """Where the movable parts of the studio are, as fractions of the picture (for the studio editor)."""
    s = workspace.get_settings()
    W, H = studio.SIZES.get(s.size, studio.SIZES["16:10"])
    g = studio.floor_geometry(s, W, H)
    out = {"horizon": g["hy"] / H, "car_bottom": s.car_bottom, "turntable": s.turntable,
           "table": {"cx": g["cx"] / W, "cy": g["cy"] / H, "rx": g["rx"] / W, "ry": g["ry"] / H},
           "logo": None, "watermark": None}
    logo = studio.brand_logo(s)
    if logo is not None:
        x0, y0, lw, lh = studio.logo_box(s, logo, W, H, g["hy"])
        out["logo"] = {"x": x0 / W, "y": y0 / H, "w": lw / W, "h": lh / H}
    if s.watermark:
        placed = studio.watermark_place(s, W, H)
        if placed:
            wm, x, y = placed
            out["watermark"] = {"x": x / W, "y": y / H, "w": wm.width / W, "h": wm.height / H}
    return out


@app.get("/api/relight-status")
def relight_status():
    from . import complete, generate, relight
    return {**relight.status(), "complete": complete.status(), "default_prompt": complete.PROMPT,
            "generate": generate.status(), "generate_prompt": generate.PROMPT}


@app.get("/api/watermark-preview")
def watermark_preview(style: str = "pill"):
    """Small preview of a watermark design on a piece of studio floor, with the current settings,
    large and in the middle so the design can be seen."""
    s = workspace.get_settings()
    W, H = 360, 150
    top = np.linspace(0, 1, H)[:, None, None]
    bg = (np.array([214, 216, 220]) * (1 - top) + np.array([92, 96, 102]) * top) * np.ones((H, W, 1))
    canvas = Image.fromarray(bg.astype(np.uint8)).convert("RGBA")
    logo = studio.brand_logo(s) if style == "logo" else None
    sub = s.watermark_sub or ("phone · website" if style == "contact" else "")
    wm = logos.render_watermark(style, s.watermark_text or s.logo_text, sub, s.watermark_font,
                                30 if style != "diagonal" else 34, logo)
    if wm is not None:
        if style == "diagonal":
            wm = wm.rotate(18, resample=Image.BICUBIC, expand=True)
            wm.putalpha(wm.getchannel("A").point(lambda v: int(v * 0.6)))
        k = min(1.0, W * 0.86 / wm.width, H * 0.8 / wm.height)
        if k < 1:
            wm = wm.resize((max(1, int(wm.width * k)), max(1, int(wm.height * k))), Image.LANCZOS)
        canvas.alpha_composite(wm, ((W - wm.width) // 2, (H - wm.height) // 2))
    buf = io.BytesIO()
    canvas.convert("RGB").save(buf, "JPEG", quality=88)
    return Response(buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/logo-preview")
def logo_preview(style: str = "script"):
    """Small preview of a logo design using the current name, colours and fonts."""
    s = workspace.get_settings()
    img = logos.render_logo(style, s.logo_text or "My Motors", s.logo_tagline, s.logo_color, s.tagline_color,
                            s.logo_font, s.tagline_font, size=90)
    bg = Image.new("RGBA", (img.width + 40, img.height + 30),
                   (58, 61, 66, 255) if style == "neon" else (228, 231, 234, 255))
    bg.alpha_composite(img, (20, 15))
    bg.thumbnail((360, 160))
    buf = io.BytesIO()
    bg.convert("RGB").save(buf, "JPEG", quality=88)
    return Response(buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/generate-all")
def generate_all(d: dict = Body(default={})):
    _require_ready()
    # names: {photo id: {"name": ..., "remember": the user chose it, not just kept the AI's guess}}
    known = {i["id"] for i in workspace.list_items()}
    for iid, n in (d.get("names") or {}).items():
        if iid in known:
            workspace.rename([iid], str(n.get("name", "")), remember=bool(n.get("remember")))
    return workspace.generate_all(d.get("ids"), bool(d.get("force_relight")))


# ---------------------------------------------------------------- download library

@app.get("/api/library")
def library_status():
    return library.status()


@app.post("/api/library/install-recommended")
def library_install_recommended():
    library.start_recommended()
    return {"ok": True}


@app.post("/api/library/install-required")
def library_install_required():
    library.start_required()
    return {"ok": True}


@app.post("/api/library/{item_id}/install")
def library_install(item_id: str):
    try:
        library.start(item_id)
    except KeyError:
        raise HTTPException(404, "Unknown library item")
    return {"ok": True}


@app.delete("/api/library/{item_id}")
def library_remove(item_id: str):
    try:
        library.remove(item_id)
    except (KeyError, ValueError) as e:
        raise HTTPException(400, str(e))
    return {"ok": True}


def _require_ready():
    if not library.status()["ready"]:
        raise HTTPException(409, "Download the required models in the Download Library first.")


# ---------------------------------------------------------------- settings / brand

@app.get("/api/settings")
def get_settings():
    s = workspace.get_settings()
    d = s.to_dict()
    d["seg_model_in_use"] = _seg_in_use(s)
    return d


def _seg_in_use(s) -> str:
    try:
        return segment.pick_model(s.seg_model)
    except RuntimeError:
        return ""


@app.put("/api/settings")
def put_settings(d: dict = Body(...)):
    if "preset" in d and d["preset"] in studio.PRESETS and d.get("apply_preset"):
        d = {**d, **studio.PRESETS[d["preset"]]}
    s = workspace.save_settings(d)
    out = s.to_dict()
    out["seg_model_in_use"] = _seg_in_use(s)
    return out


@app.post("/api/brand/logo")
def upload_logo(file: UploadFile = File(...)):
    data = file.file.read()
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception:
        raise HTTPException(400, "That file is not an image. Use a PNG with a transparent background.")
    name = f"logo_{uuid.uuid4().hex[:8]}.png"
    im.convert("RGBA").save(BRAND_DIR / name)
    s = workspace.save_settings({"logo_file": name, "logo_mode": "image"})
    return s.to_dict()


@app.get("/api/brand/logo")
def get_logo():
    s = workspace.get_settings()
    if s.logo_file and (BRAND_DIR / s.logo_file).exists():
        return FileResponse(BRAND_DIR / s.logo_file, headers=NO_CACHE)
    raise HTTPException(404)


@app.get("/api/preview")
def preview(item_id: str = ""):
    """Studio preview: the empty scene, or one photo rendered with the current settings."""
    s = workspace.get_settings()
    if item_id:
        try:
            it = workspace.get(item_id)
        except KeyError:
            raise HTTPException(404)
        from .config import MASKS_DIR
        if not (MASKS_DIR / f"{item_id}.png").exists():
            raise HTTPException(409, "This photo is still being cut out.")
        photo, mask, _, relit = workspace.render_inputs(it, s)
        img = studio.render(photo, mask, s, studio.ItemAdjust.from_dict(it.get("adj")), relit=relit)
    else:
        img = studio.render_scene(s)
        if s.watermark:
            canvas = img.convert("RGBA")
            studio.draw_watermark(canvas, s)
            img = canvas.convert("RGB")
    img.thumbnail((1280, 1280))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return Response(buf.getvalue(), media_type="image/jpeg", headers=NO_CACHE)


# ---------------------------------------------------------------- photos

@app.get("/api/items")
def items():
    return {"items": workspace.list_items(), "queue": workspace.queue_status()}


@app.post("/api/items/upload")
def upload(files: list[UploadFile] = File(...)):   # not async: loading the AI libraries must not freeze the page
    _require_ready()
    added, errors = [], []
    for f in files:
        try:
            added.append(workspace.add_photo(f.filename or "photo.jpg", data=f.file.read(), queue_it=False))
        except ValueError as e:
            errors.append(str(e))
    naming = workspace.start_new([a["id"] for a in added]) if added else False
    return {"added": added, "errors": errors, "naming": naming}


@app.post("/api/items/import-folder")
def import_folder(d: dict = Body(...)):
    _require_ready()
    try:
        return workspace.import_folder(d.get("path", ""))
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.patch("/api/items/{item_id}")
def patch_item(item_id: str, d: dict = Body(...)):
    try:
        it = workspace.get(item_id)
    except KeyError:
        raise HTTPException(404)
    changes = {}
    if "name" in d:
        workspace.rename([item_id], str(d["name"]), remember=bool(d.get("remember", True)))
    if "adj" in d:
        adj = {**it.get("adj", {}), **d["adj"]}
        changes["adj"] = studio.ItemAdjust.from_dict(adj).__dict__
    if changes:
        workspace.update(item_id, **changes)
        if d.get("render", True):
            workspace.enqueue("render", item_id)
    return workspace.get(item_id)


@app.post("/api/items/delete")
def delete_items(d: dict = Body(...)):
    for i in d.get("ids", []):
        workspace.delete(i)
    return {"ok": True}


@app.post("/api/items/rename")
def rename_items(d: dict = Body(...)):
    ids = d.get("ids", [])
    workspace.rename(ids, d.get("name", ""), remember=bool(d.get("remember", True)))
    return {"ok": True}


@app.post("/api/items/identify")
def identify_items(d: dict = Body(...)):
    _require_ready()
    ids = d.get("ids", [])
    if not ids:
        raise HTTPException(400, "Select at least one photo.")
    for group in ([[i] for i in ids] if d.get("one_by_one") else [ids]):
        workspace.enqueue_identify(group, bool(d.get("as_one_car")))
    return {"ok": True, "warning": identify.WARNING}


@app.post("/api/items/rerender")
def rerender(d: dict = Body(default={})):
    ids = d.get("ids")
    if d.get("recut"):
        workspace.reset_masks(ids or [i["id"] for i in workspace.list_items()])
        return {"ok": True}
    if ids:
        for i in ids:
            workspace.enqueue("render", i)
        return {"count": len(ids)}
    return {"count": workspace.rerender_all()}


def _file(path: Path):
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path, headers=NO_CACHE)


@app.get("/api/items/{item_id}/original")
def original(item_id: str):
    try:
        return _file(workspace.original_path(workspace.get(item_id)))
    except KeyError:
        raise HTTPException(404)


@app.get("/api/items/{item_id}/output")
def output(item_id: str, download: int = 0):
    p = OUTPUTS_DIR / f"{item_id}.jpg"
    if download:
        it = workspace.get(item_id)
        from .config import safe_filename
        name = safe_filename(it["name"] or Path(it["source_name"]).stem, "photo") + "_studio.jpg"
        return FileResponse(p, filename=name)
    return _file(p)


@app.get("/api/items/{item_id}/thumb")
def thumb(item_id: str, src: int = 0):
    return _file(workspace.thumb_path(item_id, src=bool(src)))


# ---------------------------------------------------------------- export

@app.post("/api/export")
def export(d: dict = Body(default={})):
    res = workspace.export(d.get("ids"))
    if not res["count"]:
        raise HTTPException(400, "No finished photos to export yet.")
    return res


@app.get("/api/export/{name}")
def export_zip(name: str):
    p = (EXPORTS_DIR / name).resolve()
    if p.parent != EXPORTS_DIR.resolve() or p.suffix != ".zip" or not p.exists():
        raise HTTPException(404)
    return FileResponse(p, filename=f"auto-studio_{name}")


@app.post("/api/open-folder")
def open_folder(d: dict = Body(default={})):
    target = {"exports": EXPORTS_DIR, "outputs": OUTPUTS_DIR}.get(d.get("which", "exports"), EXPORTS_DIR)
    if d.get("path"):
        p = Path(d["path"]).resolve()
        if EXPORTS_DIR.resolve() in p.parents or p == EXPORTS_DIR.resolve():
            target = p
    try:
        workspace.open_in_explorer(target)
    except Exception as e:
        return JSONResponse({"ok": False, "path": str(target), "error": str(e)})
    return {"ok": True, "path": str(target)}
