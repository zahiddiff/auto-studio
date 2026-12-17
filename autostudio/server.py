"""Local web server: the app's UI talks to these endpoints on 127.0.0.1."""
from __future__ import annotations

import io
import platform
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from PIL import Image

from . import identify, library, logos, segment, studio, workspace
from .config import APP_NAME, APP_VERSION, BRAND_DIR, EXPORTS_DIR, GITHUB_URL, OUTPUTS_DIR, STATIC_DIR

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
        "os": platform.system(), "ram_gb": round(segment.total_ram_gb(), 1),
        "gpu": library.gpu_providers(), "presets": studio.PRESETS, "sizes": list(studio.SIZES),
        "identify_warning": identify.WARNING,
        "logo_styles": logos.STYLES, "fonts": {k: v[2] for k, v in logos.FONTS.items()},
    }


@app.get("/api/relight-status")
def relight_status():
    from . import complete, generate, relight
    return {**relight.status(), "complete": complete.status(), "default_prompt": complete.PROMPT,
            "generate": generate.status(), "generate_prompt": generate.PROMPT}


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
async def upload_logo(file: UploadFile = File(...)):
    data = await file.read()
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
    img.thumbnail((1280, 1280))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return Response(buf.getvalue(), media_type="image/jpeg", headers=NO_CACHE)


# ---------------------------------------------------------------- photos

@app.get("/api/items")
def items():
    return {"items": workspace.list_items(), "queue": workspace.queue_status()}


@app.post("/api/items/upload")
async def upload(files: list[UploadFile] = File(...)):
    _require_ready()
    added, errors = [], []
    for f in files:
        try:
            added.append(workspace.add_photo(f.filename or "photo.jpg", data=await f.read(), queue_it=False))
        except ValueError as e:
            errors.append(str(e))
    if added:
        workspace.generate_all([a["id"] for a in added])
    return {"added": added, "errors": errors}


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
    workspace.enqueue_identify(ids, bool(d.get("as_one_car")))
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
