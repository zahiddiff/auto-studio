"""AI Generate: the whole studio picture is drawn by the AI.

The car (cut out, lit and placed in the middle of the turntable) and the studio give the AI a
layout. Stable Diffusion (Realistic Vision 5.1) then paints a new photograph from it with one fixed
prompt, guided by ControlNet edges so the car keeps its shape, angle and paint colour. Car, wall,
turntable, light and reflections come out of one picture, like a real studio shot.

The logo, watermark and plate badges are put on afterwards: AI garbles lettering.

Because the AI redraws the car, small details (badges, trim, wheels, damage) can differ from the
real car. Pictures made this way are marked "AI-generated · check" in the app.
"""
from __future__ import annotations

import threading

import numpy as np
from PIL import Image, ImageFilter

from . import library
from .relight import BASE_DIR, device_name

ITEM_ID = "controlnet-canny"
CN_DIR = "controlnet-canny"
# IP-Adapter Plus: shows the AI the real car (cut out of the photo) as well as telling it in words,
# so "New AI car" keeps the car's paint, lights, grille and body lines rather than guessing them from
# its name (Stable Diffusion 1.5 has seen few recent models)
IPA_ITEM = "ip-adapter"
IPA_DIR = "ip-adapter"
IPA_WEIGHTS = "ip-adapter-plus_sd15.safetensors"
IPA_SCALE = 0.6      # how much the AI follows the photo (0 = words only)
METHOD = "g4"   # bump when the method changes: cached pictures are then redone

PROMPT = ("professional automotive studio photograph of a car standing in the middle of a large round turntable "
          "in an empty car dealership photo studio, light grey studio wall, dark grey glossy floor, "
          "soft even overhead studio lighting, "
          "clean glossy car paint with soft reflections, realistic, sharp focus, high detail, dslr photo")
NEG_PROMPT = ("outdoor, trees, street, sky, people, cables, wires, hoses, pipes, antenna, objects on the floor, "
              "text, watermark, logo, letters, deformed car, distorted, "
              "melted, extra wheels, blurry, lowres, cartoon, drawing, painting, cgi, noise, grain, red brake calipers, "
              "coloured brake calipers")

_lock = threading.Lock()
_pipes: dict = {}


def installed() -> bool:
    """Like status()["ready"], without loading the AI libraries (up to a minute the first time)."""
    from importlib.util import find_spec
    from . import relight
    return all(library.is_installed(library.get_item(i)) for i in (ITEM_ID, relight.ITEM_ID)) and all(
        find_spec(m) for m in ("torch", "diffusers", "transformers"))


def status() -> dict:
    from . import relight
    model_ok = library.is_installed(library.get_item(ITEM_ID))
    base_ok = library.is_installed(library.get_item(relight.ITEM_ID))
    deps = relight.deps_installed()
    ready = deps and model_ok and base_ok
    note = ""
    if not deps:
        note = "Install the 'AI Studio Lighting' plugin in the Download Library."
    elif not base_ok:
        note = "Download the 'IC-Light' model (it holds the base model) in the Download Library."
    elif not model_ok:
        note = "Download the 'AI Generate' model in the Download Library."
    elif relight.device_name() == "cpu":
        note = "No supported graphics card found: generating takes about 12-15 minutes per photo on the CPU (Draft about 6-9)."
    return {"ready": ready, "note": note}


def _load():
    with _lock:
        if _pipes:
            return _pipes
        import torch
        from diffusers import (AutoencoderKL, ControlNetModel, DPMSolverMultistepScheduler,
                               StableDiffusionControlNetImg2ImgPipeline, UNet2DConditionModel)
        from transformers import CLIPTextModel, CLIPTokenizer

        root = library.MODELS_DIR / BASE_DIR
        dev = device_name()
        dtype = torch.float16 if dev == "cuda" else torch.float32
        cn_dir = library.MODELS_DIR / CN_DIR
        variant = "fp16" if (cn_dir / "diffusion_pytorch_model.fp16.safetensors").exists() else None
        controlnet = ControlNetModel.from_pretrained(cn_dir, variant=variant, torch_dtype=dtype)
        pipe = StableDiffusionControlNetImg2ImgPipeline(
            vae=AutoencoderKL.from_pretrained(root / "vae", torch_dtype=dtype),
            text_encoder=CLIPTextModel.from_pretrained(root / "text_encoder", torch_dtype=dtype),
            tokenizer=CLIPTokenizer.from_pretrained(root / "tokenizer"),
            unet=UNet2DConditionModel.from_pretrained(root / "unet", torch_dtype=dtype),
            controlnet=controlnet,
            scheduler=DPMSolverMultistepScheduler(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
                                                  beta_schedule="scaled_linear", algorithm_type="dpmsolver++",
                                                  use_karras_sigmas=True, steps_offset=1),
            safety_checker=None, feature_extractor=None, requires_safety_checker=False)
        pipe = pipe.to(dev)
        pipe.set_progress_bar_config(disable=True)
        if library.is_installed(library.get_item(IPA_ITEM)):
            try:
                pipe.load_ip_adapter(str(library.MODELS_DIR / IPA_DIR), subfolder="", weight_name=IPA_WEIGHTS,
                                     image_encoder_folder=None)
                _pipes["ipa"] = True
            except Exception as e:  # noqa: BLE001 - words only, as before
                print(f"[generate] IP-Adapter not loaded: {e}", flush=True)
        if not _pipes.get("ipa"):
            # (not with IP-Adapter: slicing replaces its attention layers; PyTorch 2's own
            # attention already keeps memory low)
            try:
                pipe.enable_attention_slicing()
            except Exception:
                pass
        _pipes["pipe"] = pipe
        return _pipes


def _encoder():
    """The IP-Adapter's image encoder (CLIP ViT-H). It runs once per photo, so it stays on the CPU
    and leaves the graphics card's memory to the drawing."""
    if "encoder" not in _pipes:
        import torch
        from transformers import CLIPVisionModelWithProjection
        _pipes["encoder"] = CLIPVisionModelWithProjection.from_pretrained(
            library.MODELS_DIR / IPA_DIR / "image_encoder", torch_dtype=torch.float32).eval()
    return _pipes["encoder"]


def _reference_embeds(pipe, ref: Image.Image | None):
    """IP-Adapter input for the pipeline: [negative, positive] embeddings of the reference car, or of
    nothing (scale 0) when there is no reference picture."""
    import torch
    from diffusers.models.embeddings import ImageProjection
    plus = not isinstance(pipe.unet.encoder_hid_proj.image_projection_layers[0], ImageProjection)
    enc = _encoder()
    side = enc.config.image_size
    if ref is None:
        ref = Image.new("RGB", (side, side), (128, 128, 128))
    # the whole car, made square by repeating the picture's edges (wall above, floor below); the
    # usual centre crop would cut off the car's ends
    if ref.mode == "RGBA":
        bg = Image.new("RGB", ref.size, (128, 128, 128))
        bg.paste(ref, (0, 0), ref)
        ref = bg
    a = np.asarray(ref.convert("RGB"))
    h, w = a.shape[:2]
    n = max(h, w)
    a = np.pad(a, (((n - h) // 2, n - h - (n - h) // 2), ((n - w) // 2, n - w - (n - w) // 2), (0, 0)), mode="edge")
    x = np.asarray(Image.fromarray(a).resize((side, side), Image.BICUBIC), np.float32) / 255.0
    mean, std = np.array([0.48145466, 0.4578275, 0.40821073]), np.array([0.26862954, 0.26130258, 0.27577711])
    x = torch.from_numpy(((x - mean) / std).transpose(2, 0, 1)[None].astype(np.float32))
    with torch.no_grad():
        if plus:
            pos = enc(x, output_hidden_states=True).hidden_states[-2]
            neg = enc(torch.zeros_like(x), output_hidden_states=True).hidden_states[-2]
        else:
            pos = enc(x).image_embeds
            neg = torch.zeros_like(pos)
    dtype = pipe.unet.dtype
    return [torch.cat([neg, pos])[:, None].to(pipe.device, dtype)]


def uses_reference() -> bool:
    """Whether pictures are drawn with the photo as reference (IP-Adapter downloaded)."""
    return library.is_installed(library.get_item(IPA_ITEM))


def unload() -> None:
    with _lock:
        _pipes.clear()
    import gc
    gc.collect()


# ----------------------------------------------------------------- edges

def canny(img: Image.Image, low: float = 0.12, high: float = 0.28, sigma: float = 1.8) -> Image.Image:
    """Canny edge map (white edges on black) in plain numpy. The thresholds keep the car's lines
    (body, lights, grille, wheels) and drop reflection texture (trees in the paint and glass)."""
    g = np.asarray(img.convert("L").filter(ImageFilter.GaussianBlur(sigma)), np.float32) / 255.0
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[1:-1, 1:-1] = (g[:-2, 2:] + 2 * g[1:-1, 2:] + g[2:, 2:]) - (g[:-2, :-2] + 2 * g[1:-1, :-2] + g[2:, :-2])
    gy[1:-1, 1:-1] = (g[2:, :-2] + 2 * g[2:, 1:-1] + g[2:, 2:]) - (g[:-2, :-2] + 2 * g[:-2, 1:-1] + g[:-2, 2:])
    mag = np.hypot(gx, gy)
    mag /= max(1e-6, float(np.percentile(mag, 99.5)))
    ang = (np.rad2deg(np.arctan2(gy, gx)) + 180.0) % 180.0
    # non-maximum suppression along the gradient direction
    nms = np.zeros_like(mag)
    p = np.pad(mag, 1)
    c = p[1:-1, 1:-1]
    dirs = [((ang < 22.5) | (ang >= 157.5), (0, 1)), ((ang >= 22.5) & (ang < 67.5), (1, -1)),
            ((ang >= 67.5) & (ang < 112.5), (1, 0)), ((ang >= 112.5) & (ang < 157.5), (1, 1))]
    H, W = mag.shape
    for sel, (dy, dx) in dirs:
        a = p[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
        b = p[1 - dy:1 - dy + H, 1 - dx:1 - dx + W]
        keep = sel & (c >= a) & (c >= b)
        nms[keep] = c[keep]
    strong = nms >= high
    weak = nms >= low
    # hysteresis: weak edges survive when connected to strong ones
    edges = strong.copy()
    for _ in range(12):
        grown = edges.copy()
        grown[1:, :] |= edges[:-1, :]
        grown[:-1, :] |= edges[1:, :]
        grown[:, 1:] |= edges[:, :-1]
        grown[:, :-1] |= edges[:, 1:]
        new = grown & weak
        if (new == edges).all():
            break
        edges = new
    return Image.fromarray((edges * 255).astype(np.uint8)).convert("RGB")


# ----------------------------------------------------------------- generate

def _size(W: int, H: int, long_side: int) -> tuple[int, int]:
    k = long_side / max(W, H)
    return max(64, int(round(W * k / 8)) * 8), max(64, int(round(H * k / 8)) * 8)


def generate(layout: Image.Image, prompt: str = "", strength: float = 0.7, control: float = 0.8,
             quality: str = "normal", seed: int = 2024, progress=None,
             guide: Image.Image | None = None, loose_outline: Image.Image | None = None,
             reference: Image.Image | None = None, reference_scale: float = IPA_SCALE) -> Image.Image:
    """Paint a new studio photograph from the layout picture (car placed in the empty studio).
    guide: extra lines the AI must keep (white on black, e.g. the turntable's outline).
    loose_outline: the car's mask, when the car in the layout is only a rough pose model (the clay
    model of "New AI car"): its outline is not forced, except low down where the wheels stand, so the AI
    draws the real car's own shape. A forced box outline is what leaves dark slabs and panels where a
    real car is rounder or smaller than the model.
    reference: the real car cut out of its photo (RGBA), shown to the AI through IP-Adapter when that
    model is downloaded, so it draws this car's paint and details."""
    import torch
    pipes = _load()
    pipe = pipes["pipe"]
    extra = {}
    if pipes.get("ipa"):
        pipe.set_ip_adapter_scale(reference_scale if reference is not None else 0.0)
        extra["ip_adapter_image_embeds"] = _reference_embeds(pipe, reference)
    W, H = layout.size
    passes = [(768, strength, 28)]
    if quality != "draft":
        passes.append((1152, 0.35, 24))
    total = sum(int(st * n) for _, st, n in passes)
    done = [0]
    layout = layout.convert("RGB")
    cur = layout
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for long_side, st, steps in passes:
        w, h = _size(W, H, long_side)
        init = cur.resize((w, h), Image.LANCZOS)
        if cur is layout:
            # calm the reflections of the street in paint and glass; the AI paints studio ones
            init = init.filter(ImageFilter.MedianFilter(5))
        # edges always from the layout: the shape of the real car, not of an earlier AI pass
        edge = canny(layout.resize((w, h), Image.LANCZOS))
        if loose_outline is not None:
            band = _outline_band(loose_outline, w, h)
            e = np.asarray(edge).copy()
            e[band] = 0
            edge = Image.fromarray(e)
            if cur is layout:
                # a soft edge in the starting picture too, so no hard box shape is left to copy
                k = max(2.0, w * 0.012)
                soft = init.filter(ImageFilter.GaussianBlur(k))
                m = Image.fromarray((band * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(k / 2))
                init = Image.composite(soft, init, m)
        if guide is not None:
            gl = np.asarray(guide.convert("L").resize((w, h), Image.LANCZOS)) > 40
            edge = Image.fromarray(np.maximum(np.asarray(edge), (gl * 255).astype(np.uint8)[..., None]))

        def cb(p, i, t, kw):
            done[0] += 1
            if progress:
                progress(min(0.99, done[0] / max(1, total)))
            return kw

        cur = pipe(prompt=prompt or PROMPT, negative_prompt=NEG_PROMPT, image=init, control_image=edge,
                   strength=st, num_inference_steps=steps, guidance_scale=6.0,
                   controlnet_conditioning_scale=control, generator=gen,
                   callback_on_step_end=cb, **extra).images[0]
    return cur.resize((W, H), Image.LANCZOS)


def _outline_band(alpha: Image.Image, w: int, h: int) -> np.ndarray:
    """The ring along the car's outline (w x h), without its lowest part (wheels and ground contact)."""
    a = np.asarray(alpha.convert("L").resize((w, h), Image.BILINEAR), np.float32) / 255.0
    k = max(2.0, w * 0.012)
    inside = a > 0.5
    soft = _blur(inside.astype(np.float32), k)
    band = (soft > 0.03) & (soft < 0.97)
    ys = np.where(inside.any(1))[0]
    if len(ys):
        y0, y1 = ys[0], ys[-1]
        band[int(y0 + 0.62 * (y1 - y0)):, :] = False
    return band


def remove_roof_aerial(img: Image.Image, car_mask: Image.Image) -> Image.Image:
    """Paint out a thin aerial (or anything thin) sticking up above the roof of the AI car, with the
    wall behind it. car_mask: the AI car cut out of img (white = car). Only thin things above the
    roof line are touched; the car body, mirrors and the studio are left as they are."""
    rgb = np.asarray(img.convert("RGB"), np.float32)
    H, W = rgb.shape[:2]
    m = np.asarray(car_mask.convert("L").resize((W, H), Image.BILINEAR)) > 128
    if m.sum() < 100:
        return img
    r = max(3.0, W * 0.006)
    # the car without its thin parts (opening): what stays is the body and the roof
    body = _blur(_blur(m.astype(np.float32), r) > 0.97, r) > 0.03
    cols = np.where(body.any(0))[0]
    rows = np.where(body.any(1))[0]
    if not len(cols):
        return img
    car_h = rows[-1] - rows[0]
    top = np.where(body.any(0), body.argmax(0), H)            # roof line per column
    near_body = _blur(body.astype(np.float32), 0.5 * r + 1) > 0.02  # roof edge and corners stay
    yy = np.arange(H)[:, None]
    x0, x1 = max(0, cols[0] - int(r * 3)), min(W, cols[-1] + int(r * 3))
    roof = np.full(W, H)
    roof[x0:x1] = top[x0:x1]
    roof[roof >= H] = 0   # columns without the car: nothing to clean
    # only over the roof itself, not the bonnet or the boot (where a spoiler is meant to be)
    roof[roof > rows[0] + 0.15 * car_h] = 0
    zone = (yy < roof[None, :]) & (yy >= roof[None, :] - int(0.35 * car_h)) & ~near_body
    zone[:, :x0] = False
    zone[:, x1:] = False
    if not zone.any():
        return img
    # the wall at each point: the median of the same row around it, leaving out car pixels
    k = int(max(15, W * 0.025)) | 1
    pad = k // 2
    ys, xs = np.where(zone)
    y_lo, y_hi = ys.min(), ys.max() + 1
    band = rgb[y_lo:y_hi].copy()
    band[m[y_lo:y_hi]] = np.nan
    bp = np.pad(band, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(bp, k, axis=1)       # h, W, 3, k
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wall = np.nanmedian(win, axis=-1)
    wall = np.where(np.isnan(wall), rgb[y_lo:y_hi], wall)
    diff = np.abs(rgb[y_lo:y_hi] - wall).max(-1)
    z = zone[y_lo:y_hi]
    # the aerial's foot on the roof: a narrow bump above the roof line of the columns around it
    top_m = np.where(m.any(0), m.argmax(0), H).astype(np.float32)
    kk = int(max(15, W * 0.02)) | 1
    tp = np.pad(top_m, kk // 2, mode="edge")
    smooth = np.median(np.lib.stride_tricks.sliding_window_view(tp, kk), axis=-1)
    roofcol = np.zeros(W, bool)
    roofcol[x0:x1] = roof[x0:x1] > 0
    bump = m & (yy < smooth[None, :] - 1) & roofcol[None, :] & (yy >= smooth[None, :] - int(0.35 * car_h))
    z = z | bump[y_lo:y_hi]
    thin = z & ((diff > 14) | m[y_lo:y_hi])
    if thin.sum() < 4:
        return img
    # then its faint, soft edges and tip next to it
    thin = z & (thin | ((_blur(thin.astype(np.float32), 4.0) > 0.02) & (diff > 4)))
    thin = (_blur(thin.astype(np.float32), 2.0) > 0.05) & z
    out = rgb.copy()
    out[y_lo:y_hi][thin] = wall[thin]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


# ----------------------------------------------------------------- finish

def _box1(a: np.ndarray, k: int, axis: int) -> np.ndarray:
    pad = [(0, 0)] * a.ndim
    pad[axis] = (k + 1, k)
    c = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis, dtype=np.float64)
    n = a.shape[axis]
    hi = np.take(c, np.arange(2 * k + 1, 2 * k + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return ((hi - lo) / (2 * k + 1)).astype(np.float32)


def _blur(a: np.ndarray, r: float) -> np.ndarray:
    """Gaussian-like blur of a 2-D float array (three box blurs)."""
    k = max(1, int(round(r * 0.58)))
    out = a.astype(np.float32)
    for _ in range(3):
        out = _box1(_box1(out, k, 0), k, 1)
    return out


def _masked_blur(img: np.ndarray, m: np.ndarray, r: float) -> np.ndarray:
    wm = _blur(m, r)
    return np.stack([_blur(img[..., c] * m, r) for c in range(3)], -1) / np.maximum(wm, 1e-4)[..., None]


def finish(gen: Image.Image, layout: Image.Image, final: Image.Image, car_alpha: Image.Image,
           colour: float = 0.85, scene: str = "ai") -> Image.Image:
    """Put the AI picture together with the studio:
    - the car keeps its real paint colour and brightness (taken from the real car at a coarse
      scale, so the AI's reflections and detail stay);
    - around the car (and its reflection and shadow) the AI picture is used; further away it fades
      into the studio, so every photo has the same wall, turntable and logo spot, like Encar;
    - the logo, watermark and plate badges (whatever differs between the final layout and the
      clean one) go on top, sharp."""
    W, H = layout.size
    g = np.asarray(gen.convert("RGB").resize((W, H), Image.LANCZOS), np.float32)
    lay = np.asarray(layout.convert("RGB"), np.float32)
    fin = np.asarray(final.convert("RGB"), np.float32)
    a = np.asarray(car_alpha, np.float32) / 255.0

    # 1. paint colour and brightness of the real car
    core = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(5)), np.float32) / 255
    r = W * 0.02
    lo_real = _masked_blur(lay, core, r)
    lo_gen = _masked_blur(g, core, r)
    ratio = np.clip((lo_real + 4) / (lo_gen + 4), 0.45, 2.2) ** colour
    fixed = np.clip(g * ratio, 0, 255)
    soft_a = _blur(a, 2.0)[..., None]
    g = fixed * soft_a + g * (1 - soft_a)

    # 2. the AI picture around the car, the fixed studio further away
    reach = Image.fromarray((a > 0.3).astype(np.uint8) * 255)
    hug = np.asarray(reach.filter(ImageFilter.MaxFilter(int(W * 0.004) | 1)), np.float32) / 255
    if scene == "ai":
        out = g              # the AI's own studio room around the car
    else:
        out = _fixed_studio(g, lay, hug, W)

    # 3. logo, watermark, plate badges on top
    diff = np.abs(fin - lay).max(axis=2) > 6
    grow = 5 if scene != "ai" else 3
    dm = Image.fromarray(diff.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(grow)).filter(ImageFilter.GaussianBlur(1.0))
    dm = (np.asarray(dm, np.float32) / 255)[..., None]
    out = fin * dm + out * (1 - dm)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _fixed_studio(g: np.ndarray, lay: np.ndarray, hug: np.ndarray, W: int) -> np.ndarray:
    """The AI car on the app's fixed studio (the same wall and turntable in every photo)."""
    # the car is the AI's; the studio around it (wall, floor, the car's shadow and reflection) is
    # the fixed one, so there is no bright rim around the car and no patch on the floor
    w = _blur(hug, W * 0.004)
    w = np.clip(w * 1.1, 0, 1)[..., None]
    # the AI's wall and floor take the studio's tones (no bright glow around the car); its
    # shadow and reflection right under the car stay
    keep = _blur(hug, W * 0.004)
    r2 = W * 0.04
    tone = np.stack([_blur(lay[..., c], r2) - _blur(g[..., c], r2) for c in range(3)], -1)
    g = g + tone * (1 - keep)[..., None]
    return g * w + lay * (1 - w)


def turntable_guide(size: tuple[int, int], geom: dict) -> Image.Image:
    """The turntable's outline as a line for the AI to keep."""
    from PIL import ImageDraw
    W, H = size
    im = Image.new("L", (W, H), 0)
    cx, cy, rx, ry = geom["cx"], geom["cy"], geom["rx"], geom["ry"]
    ImageDraw.Draw(im).ellipse((cx - rx, cy - ry, cx + rx, cy + ry), outline=255, width=max(3, W // 300))
    return im.convert("RGB")


# ----------------------------------------------------------------- new car (AI draws the car itself)

NEW_STRENGTH = 0.85   # how much the AI repaints the clay model
NEW_CONTROL = 0.55    # how closely it follows the clay model's lines
# "New AI car" from a photo that shows the car's front: the AI repaints the real car instead of the clay
# model. Less than 0.5 leaves street reflections and shadows, more than 0.6 changes the lights and grille.
FOLLOW_STRENGTH = 0.55
FOLLOW_CONTROL = 0.8
FOLLOW_REFERENCE = 0.7
NEW_PROMPT = ("professional automotive studio photograph of a {desc}, front three-quarter view, the whole car with all "
              "four wheels, blank number plate, standing in the middle of a large round turntable in a {room}, "
              "{light}, glossy paint, "
              "realistic, sharp focus, high detail, dslr photo")


def room_words(s) -> str:
    """The studio in words for the AI (the default studio gives the original wording)."""
    def lum_warm(hexc):
        h = hexc.lstrip("#")
        r, g_, b = (int(h[i:i + 2], 16) for i in (0, 2, 4)) if len(h) == 6 else (200, 200, 200)
        return (r + g_ + b) / 3, r - b
    wl, warm = lum_warm(s.wall)
    fl, _ = lum_warm(s.floor)
    floor = "black glossy floor" if fl < 60 else "dark grey glossy floor" if fl < 145 else "light grey glossy floor"
    if warm > 10 and wl > 100:
        wall = "warm beige studio wall"
    else:
        wall = ("white studio wall" if wl > 238 else "light grey studio wall" if wl > 170
                else "grey studio wall" if wl > 100 else "dark charcoal studio wall")
    place = "bright car dealership photo studio" if wl > 170 else "car dealership photo studio"
    return f"{place}, {wall}, {floor}"


def light_words(s) -> str:
    from .studio import LIGHTINGS
    return LIGHTINGS.get(getattr(s, "lighting", "soft"), LIGHTINGS["soft"])[1]

def paint_colour(img: Image.Image, car_alpha: Image.Image) -> str:
    """Name of the car's paint colour, read from the (colour-corrected) car pixels."""
    x = np.asarray(img.convert("RGB"), np.float32)
    a = np.asarray(car_alpha) > 230
    px = x[a]
    if len(px) < 500:
        return ""
    mx, mn = px.max(1), px.min(1)
    lum = px.mean(1)
    body = (lum > 30) & (mx < 245)
    px, mx, mn, lum = px[body], mx[body], mn[body], lum[body]
    sat = (mx - mn) / np.maximum(mx, 1)
    col = sat > 0.28
    if col.mean() > 0.30:
        r, g, b = np.median(px[col], 0)
        import colorsys
        hue, s, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
        hue *= 360
        if hue < 15 or hue >= 340:
            return "dark red" if v < 0.45 else "red"
        if hue < 40:
            return "brown" if v < 0.5 else "orange"
        if hue < 70:
            return "yellow" if s > 0.55 else "gold"
        if hue < 170:
            return "dark green" if v < 0.45 else "green"
        if hue < 255:
            return "dark blue" if v < 0.45 else "blue"
        return "purple"
    # neutral paint: by brightness; slightly warm and dark reads as brown
    warm = np.percentile(px[:, 0] - px[:, 2], 75)
    m = float(np.median(lum))
    if m > 175:
        return "white"
    if warm > 9 and m < 130:
        return "dark brown"
    if m > 120:
        return "silver"
    if m > 75:
        return "grey"
    return "black"
