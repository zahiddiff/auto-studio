"""Studio renderer: builds the showroom scene and composites the cut-out car.

The scene recreates a professional turntable photo studio: a bright curved
backdrop wall with the dealer's logo, a glossy grey floor with a round
turntable, soft contact shadows and a floor reflection under the car.
The car pixels themselves are never repainted, so the photo stays truthful.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from .config import BRAND_DIR

SIZES = {"4:3": (1600, 1200), "16:10": (1600, 1000), "16:9": (1920, 1080), "1:1": (1400, 1400), "5:3": (1600, 960)}

# Ready-made studio designs. Each sets the room (walls, floor, lights) and where the logo hangs;
# the dealer's own name, colours and watermark are kept.
PRESETS = {
    "classic": {"label": "Classic studio", "wall": "#e3e6e9", "floor": "#7c8086", "turntable": True, "gloss": 0.55,
                "wall_style": "plain", "horizon": 0.60, "logo_x": 0.66, "logo_y": 0.17, "logo_w": 0.26, "logo_mount": "print"},
    "bright": {"label": "White infinity", "wall": "#f3f4f5", "floor": "#c4c7cb", "turntable": True, "gloss": 0.40,
               "wall_style": "plain", "horizon": 0.58, "logo_x": 0.50, "logo_y": 0.16, "logo_w": 0.24, "logo_mount": "print"},
    "showroom": {"label": "Showroom lights", "wall": "#dfe2e6", "floor": "#6c7076", "turntable": True, "gloss": 0.60,
                 "wall_style": "strips", "horizon": 0.60, "logo_x": 0.50, "logo_y": 0.15, "logo_w": 0.24, "logo_mount": "sign"},
    "spotlight": {"label": "Spotlight", "wall": "#33363b", "floor": "#202226", "turntable": True, "gloss": 0.70,
                  "wall_style": "spot", "horizon": 0.60, "logo_x": 0.50, "logo_y": 0.16, "logo_w": 0.24, "logo_mount": "sign"},
    "dark": {"label": "Dark studio", "wall": "#3a3d42", "floor": "#24262a", "turntable": True, "gloss": 0.65,
             "wall_style": "plain", "horizon": 0.60, "logo_x": 0.66, "logo_y": 0.17, "logo_w": 0.26, "logo_mount": "print"},
    "warm": {"label": "Warm studio", "wall": "#ebe6df", "floor": "#968d84", "turntable": True, "gloss": 0.45,
             "wall_style": "plain", "horizon": 0.60, "logo_x": 0.34, "logo_y": 0.17, "logo_w": 0.26, "logo_mount": "print"},
    "concrete": {"label": "Concrete loft", "wall": "#b9b6b1", "floor": "#5d5b58", "turntable": False, "gloss": 0.35,
                 "wall_style": "concrete", "horizon": 0.62, "logo_x": 0.30, "logo_y": 0.18, "logo_w": 0.26, "logo_mount": "sign"},
    "wood": {"label": "Wood panels", "wall": "#a97d55", "floor": "#3e3b38", "turntable": True, "gloss": 0.50,
             "wall_style": "slats", "horizon": 0.60, "logo_x": 0.50, "logo_y": 0.17, "logo_w": 0.26, "logo_mount": "sign"},
    "night": {"label": "Blue night", "wall": "#1f2b3c", "floor": "#141a22", "turntable": True, "gloss": 0.75,
              "wall_style": "spot", "horizon": 0.60, "logo_x": 0.50, "logo_y": 0.16, "logo_w": 0.24, "logo_mount": "print"},
}
WALL_STYLES = {"plain": "Plain", "spot": "Spotlight", "strips": "Light strips", "slats": "Wood slats", "concrete": "Concrete"}


@dataclass
class StudioSettings:
    preset: str = "classic"
    size: str = "16:10"
    wall: str = "#e3e6e9"
    floor: str = "#7c8086"
    wall_style: str = "plain"     # see WALL_STYLES
    turntable: bool = True
    gloss: float = 0.55           # floor reflection strength 0..1
    shadow: float = 0.75          # contact-shadow strength 0..1
    horizon: float = 0.60         # where the wall meets the floor (fraction of height)
    car_width: float = 0.74       # max car width, fraction of image width
    car_height: float = 0.60      # max car height, fraction of image height
    car_bottom: float = 0.85      # floor position: the turntable centre is just above this (fraction of height)
    layout: int = 2               # settings version of the car placement (2: centred on the turntable)
    auto_tone: bool = True        # automatic lighting correction on/off
    light_fix: float = 0.6        # strength of the lighting correction 0..1
    # brand / logo on the wall
    logo_mode: str = "text"       # "text" | "image" | "none"
    logo_file: str = ""           # file name inside data/brand
    logo_text: str = "My Motors"
    logo_tagline: str = "Trusted"
    logo_color: str = "#c8202f"
    tagline_color: str = "#c98a2b"
    logo_x: float = 0.66          # logo centre, fraction of width
    logo_y: float = 0.17          # logo centre, fraction of height
    logo_w: float = 0.26          # logo width, fraction of image width
    logo_style: str = "script"    # see logos.STYLES
    logo_font: str = "montserrat" # see logos.FONTS
    tagline_font: str = "greatvibes"
    logo_mount: str = "print"     # "print" (painted on the wall) | "sign" (3D letters with shadow)
    # watermark bottom-right
    watermark: bool = True
    watermark_text: str = ""      # empty -> uses logo text
    watermark_opacity: float = 0.55
    watermark_style: str = "pill"    # see logos.WATERMARK_STYLES
    watermark_pos: str = "br"        # corner: br, bl, tr, tl, or custom (dragged in the studio editor)
    watermark_x: float = 0.88        # custom position: centre, fraction of width
    watermark_y: float = 0.92        # custom position: centre, fraction of height
    watermark_size: float = 1.0      # 0.5 - 2
    watermark_sub: str = ""          # second line: phone number or website
    watermark_font: str = "montserrat"
    # licence-plate cover badge
    plate_color: str = "#d0202e"
    plate_text: str = ""          # empty -> uses logo text
    plate_use_logo: bool = False  # put the uploaded logo on the badge instead of text
    ai_generate: bool = True      # AI Generate: the AI draws the whole studio photo (when installed)
    gen_prompt: str = ""          # prompt for AI Generate, the same for every car ("" = built-in)
    gen_scene: str = "new"
    gen_plate_badge: bool = True  # "New AI car": the dealer's badge on the number plate        # new: a new AI picture of the same model and colour at the Encar angle |
                                  # ai: the real car repainted in an AI-drawn room | studio: real car, fixed studio
    ai_light: bool = True         # AI Studio Lighting (IC-Light), used when installed
    ai_scope: str = "all"         # all photos | auto: only badly lit photos (dark / colour cast)
    ai_complete: bool = True      # AI Complete: draw the cut-off part of a car (when installed)
    ai_prompt: str = ""           # prompt for AI Complete, the same for every car ("" = built-in)
    ai_quality: str = "normal"    # draft | normal | best
    ai_detail: float = 1.0        # how much real photo detail to keep 0..1
    seg_model: str = "auto"         # auto | birefnet-general | birefnet-lite | isnet-general
    jpeg_quality: int = 92

    @classmethod
    def from_dict(cls, d: dict) -> "StudioSettings":
        known = {k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def to_dict(self) -> dict:
        return asdict(self)

    def scene_key(self) -> str:
        keys = ["size", "wall", "wall_style", "floor", "turntable", "gloss", "horizon", "logo_mode", "logo_file", "logo_text",
                "logo_tagline", "logo_color", "tagline_color", "logo_x", "logo_y", "logo_w", "logo_style", "logo_font",
                "tagline_font", "logo_mount"]
        logo_mtime = 0.0
        if self.logo_file and (BRAND_DIR / self.logo_file).exists():
            logo_mtime = (BRAND_DIR / self.logo_file).stat().st_mtime
        raw = json.dumps([getattr(self, k) for k in keys] + [logo_mtime])
        return hashlib.md5(raw.encode()).hexdigest()


@dataclass
class ItemAdjust:
    scale: float = 1.0       # multiply car size
    dx: float = 0.0          # horizontal shift, fraction of width
    dy: float = 0.0          # vertical shift, fraction of height
    exposure: float = 0.0    # -1..1
    flip: bool = False
    rotate: float = 0.0      # straighten a tilted photo, degrees
    ai: str = "default"      # AI lighting for this photo: default (studio setting) | on | off
    complete: str = "default"  # AI Complete for this photo: default | on | off
    generate: str = "default"  # AI Generate for this photo: default | on | off
    desc: str = ""           # AI Generate "new car": the car for the AI, e.g. "silver 2019 Honda Civic coupe"
    body: str = "auto"       # AI Generate "new car": body shape (auto from the name, sedan, suv, ...)
    variant: int = 0         # "Try another AI version": changes the AI's random start for this photo
    plates: list = field(default_factory=list)  # [[x0,y0,x1,y1]] in output fractions

    @classmethod
    def from_dict(cls, d: dict) -> "ItemAdjust":
        known = {k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__}
        return cls(**known)


# ----------------------------------------------------------------- helpers

def _rgb(hexstr: str) -> np.ndarray:
    h = hexstr.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32)


def _noise(h: int, w: int, scale: int, seed: int) -> np.ndarray:
    """Smooth value noise in 0..1 (cheap: random grid upscaled bicubically)."""
    rng = np.random.default_rng(seed)
    g = rng.random((max(2, h // scale + 2), max(2, w // scale + 2))).astype(np.float32)
    im = Image.fromarray((g * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    return np.asarray(im, dtype=np.float32) / 255.0


def _blur(a: np.ndarray, r: float) -> np.ndarray:
    im = Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(r)), dtype=np.float32) / 255.0


_FONT_CANDIDATES = {
    "bold": ["arialbd.ttf", "Arial Bold.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf",
             "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
    "script": ["segoesc.ttf", "Segoe Script.ttf", "Brush Script.ttf", "/System/Library/Fonts/Supplemental/Brush Script.ttf",
               "ariali.ttf", "DejaVuSerif-Italic.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
               "DejaVuSans-Oblique.ttf"],
}


@lru_cache(maxsize=64)
def _font(kind: str, size: int):
    for name in _FONT_CANDIDATES[kind]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def brand_logo(s: StudioSettings) -> Image.Image | None:
    if s.logo_mode == "image" and s.logo_file:
        p = BRAND_DIR / s.logo_file
        if p.exists():
            im = Image.open(p)
            im.load()
            return im.convert("RGBA")
    if s.logo_mode in ("text", "image") and (s.logo_text or s.logo_tagline):
        from .logos import render_logo
        return render_logo(s.logo_style, s.logo_text, s.logo_tagline, s.logo_color, s.tagline_color,
                           s.logo_font, s.tagline_font)
    return None


# ----------------------------------------------------------------- scene

def _wall_style(wall, style, wall_c, xx, yy, nx, W, H, hy):
    """Extra look for the backdrop wall: spotlight, light strips, wood slats or concrete."""
    lum = float(wall_c.mean())
    vy = np.clip(yy / max(hy, 1), 0, 1.2)
    if style == "spot":
        # a soft pool of light behind the car, the rest of the room falls off into shadow
        d = np.sqrt((nx / 0.75) ** 2 + ((vy - 0.92) / 0.75) ** 2)
        pool = np.exp(-d ** 2 * 1.6)
        gain = 0.55 + 0.95 * pool
        wall = wall * gain[..., None] + (pool * 22)[..., None]
    elif style == "strips":
        # vertical LED light panels set into the wall
        strips = np.zeros_like(nx)
        for c in (-0.80, -0.40, 0.40, 0.80):
            core = np.clip(1 - np.abs(nx - c) / 0.018, 0, 1)
            glow = np.exp(-((nx - c) / 0.07) ** 2)
            strips += core * 1.0 + glow * 0.22
        top = np.clip((yy - H * 0.03) / (H * 0.02), 0, 1) * np.clip((hy * 0.93 - yy) / (H * 0.02), 0, 1)
        wall = wall * (0.93 + 0.05 * vy)[..., None] + (strips * top * (255 - lum * 0.35) * 0.55)[..., None]
    elif style == "slats":
        # vertical wooden slats with dark gaps and grain
        n = 46
        ph = (xx / W * n) % 1.0
        gap = np.clip(1 - np.abs(ph - 0.5) / 0.045, 0, 1)
        col = np.floor(xx / W * n)
        tone = 1 + (np.sin(col * 12.9898) * 43758.5453 % 1 - 0.5) * 0.10
        grain = (_noise(H, W, 6, 7) - 0.5) * 0.10 + np.sin(yy / H * 90 + col * 3.1) * 0.015
        wall = wall * (tone + grain - gap * 0.55)[..., None]
    elif style == "concrete":
        tex = (_noise(H, W, 4, 8) - 0.5) * 0.09 + (_noise(H, W, 40, 9) - 0.5) * 0.06
        # formwork panel joints with small tie holes
        px = (xx / (W / 4)) % 1
        py = (yy / (hy / 2.2)) % 1
        joint = np.clip(1 - np.minimum(np.minimum(px, 1 - px) * W / 4, np.minimum(py, 1 - py) * hy / 2.2) / 2.0, 0, 1)
        holes = np.zeros_like(nx)
        for fx in (0.15, 0.85):
            for fy in (0.2, 0.8):
                holes += np.clip(1 - np.sqrt((px - fx) ** 2 * (W / 4) ** 2 + (py - fy) ** 2 * (hy / 2.2) ** 2) / 5.0, 0, 1)
        wall = wall * (1 + tex - joint * 0.12 - holes * 0.35)[..., None]
    return wall


def floor_geometry(s: StudioSettings, W: int, H: int) -> dict:
    hy = int(H * s.horizon)
    cy = int(H * (s.car_bottom - 0.035))
    rx = int(W * 0.47)
    ry = max(20, int((H - hy) * 0.40))
    return {"hy": hy, "cx": W // 2, "cy": cy, "rx": rx, "ry": ry}


_scene_cache: dict[str, Image.Image] = {}


def logo_box(s: StudioSettings, logo: Image.Image, W: int, H: int, hy: int):
    """Where the logo goes on the wall: (x0, y0, width, height) in pixels."""
    # size by the solid lettering, so a neon glow or sign padding does not make the text smaller
    solid = logo.getchannel("A").point(lambda v: 255 if v > 150 else 0).getbbox()
    core_w = (solid[2] - solid[0]) if solid else logo.width
    lw = max(10, int(W * s.logo_w * logo.width / max(1, core_w)))
    lh = max(1, int(logo.height * lw / logo.width))
    if lh > hy * 0.6:
        lh = int(hy * 0.6)
        lw = int(logo.width * lh / logo.height)
    lw = min(lw, W)
    x0 = int(W * s.logo_x - lw / 2)
    y0 = int(H * s.logo_y - lh / 2)
    x0 = min(max(0, x0), W - lw)
    y0 = min(max(0, y0), max(0, hy - lh))
    return x0, y0, lw, lh


def render_scene(s: StudioSettings) -> Image.Image:
    key = s.scene_key()
    if key in _scene_cache:
        return _scene_cache[key].copy()
    W, H = SIZES.get(s.size, SIZES["16:10"])
    g = floor_geometry(s, W, H)
    hy = g["hy"]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W / 2) / (W / 2)            # -1..1

    wall_c = _rgb(s.wall)
    floor_c = _rgb(s.floor)
    img = np.zeros((H, W, 3), np.float32)

    # --- backdrop wall: soft light falloff, brightest just above the car
    vy = yy / max(hy, 1)
    light = 1.0 - 0.10 * (nx ** 2) - 0.07 * (1 - vy) ** 2 + 0.02 * vy
    light += (_noise(H, W, 220, 1) - 0.5) * 0.025       # large soft blotches
    wall = wall_c[None, None, :] * light[..., None]
    # grime band where the cyclorama curves into the floor
    band = np.exp(-((yy - hy) / (H * 0.018)) ** 2)
    grime = (_noise(H, W, 14, 2) * 0.5 + _noise(H, W, 50, 3) * 0.5)
    wall -= (band * (grime - 0.3).clip(0, 1) * 26 * np.clip(wall_c.mean() / 220.0, 0.2, 1.0))[..., None]

    wall = _wall_style(wall, s.wall_style, wall_c, xx, yy, nx, W, H, hy)

    # --- floor: glossy grey; lighter at the back (reflects the wall)
    fy = np.clip((yy - hy) / max(H - hy, 1), 0, 1)
    floor_light = 1.0 + 0.30 * np.exp(-fy * 5.5) * s.gloss - 0.10 * fy - 0.06 * nx ** 2
    floor = floor_c[None, None, :] * floor_light[..., None]
    floor += ((wall_c - floor_c) * 0.35 * s.gloss)[None, None, :] * np.exp(-fy * 9)[..., None]
    texture = (_noise(H, W, 3, 4) - 0.5) * 8 + (_noise(H, W, 90, 5) - 0.5) * 9
    floor += (texture * np.clip(floor_c.mean() / 130.0, 0.35, 1.2))[..., None]
    # faint vertical streaks: reflections of the studio lights on the wet-look floor
    streak = np.exp(-((nx - 0.55) / 0.10) ** 2) + np.exp(-((nx + 0.6) / 0.12) ** 2)
    floor += (streak * np.exp(-fy * 3) * 14 * s.gloss)[..., None]

    # blend wall -> floor with a soft cove instead of a hard line
    t = np.clip((yy - (hy - H * 0.02)) / (H * 0.05), 0, 1)[..., None]
    t = t * t * (3 - 2 * t)
    img = wall * (1 - t) + floor * t

    # --- turntable
    if s.turntable:
        cx, cy, rx, ry = g["cx"], g["cy"], g["rx"], g["ry"]
        d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        inside = np.clip((1.0 - d) * rx / 2.0, 0, 1)   # anti-aliased disc
        img -= (inside * 16)[..., None]
        rim = np.exp(-((d - 1.0) * rx / 3.0) ** 2)
        upper = (yy < cy).astype(np.float32)
        img += (rim * (16 + 14 * upper))[..., None]                     # light rim edge
        rim_dark = np.exp(-((d - 1.014) * rx / 3.0) ** 2)
        img -= (rim_dark * 26)[..., None]                               # gap around the disc
        ring = np.exp(-((d - 0.62) * rx / 1.6) ** 2)
        img -= (ring * 9)[..., None]                                    # inner seam
        img += (inside * np.exp(-((yy - (cy - ry * 0.55)) / (ry * 0.5)) ** 2) * 8 * s.gloss)[..., None]

    # vignette
    vig = 1.0 - 0.10 * ((nx ** 2) * 0.7 + ((yy / H - 0.5) * 2) ** 2 * 0.3)
    img *= vig[..., None]
    scene = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")

    # --- logo on the wall (printed, or as a 3D sign casting a shadow)
    logo = brand_logo(s)
    if logo is not None:
        x0, y0, lw, lh = logo_box(s, logo, W, H, hy)
        logo = logo.resize((lw, lh), Image.LANCZOS)
        glowing = s.logo_mode == "text" and s.logo_style == "neon"
        if s.logo_mount == "sign" and not glowing:
            from .logos import mount_as_sign
            shadow, logo_s = mount_as_sign(logo, max(8.0, lh / 3))
            pad = (logo_s.width - lw) // 3
            canvas = scene.convert("RGBA")
            _paste_clipped(canvas, shadow, x0 - pad, y0 - pad)
            _paste_clipped(canvas, logo_s, x0 - pad, y0 - pad)
            scene = canvas.convert("RGB")
        else:
            if not glowing:
                logo = logo.filter(ImageFilter.GaussianBlur(0.6))
            a = np.asarray(logo.getchannel("A"), np.float32) / 255 * (1.0 if glowing else 0.93)
            region = np.asarray(scene, np.float32)[y0:y0 + lh, x0:x0 + lw]
            lrgb = np.asarray(logo.convert("RGB"), np.float32)
            if not glowing:  # take on the wall's lighting so the logo looks printed on it
                shade = region.mean(axis=2, keepdims=True) / max(1.0, float(wall_c.mean()))
                lrgb = lrgb * np.clip(shade, 0.6, 1.1)
            out = region * (1 - a[..., None]) + lrgb * a[..., None]
            arr = np.asarray(scene).copy()
            arr[y0:y0 + lh, x0:x0 + lw] = np.clip(out, 0, 255).astype(np.uint8)
            scene = Image.fromarray(arr)

    if len(_scene_cache) > 8:
        _scene_cache.clear()
    _scene_cache[key] = scene
    return scene.copy()


# ----------------------------------------------------------------- car

def prepare_cutout(photo: Image.Image, mask: Image.Image) -> Image.Image:
    """RGBA cut-out with edge colour decontamination (removes old-background halo)."""
    rgb = np.asarray(photo.convert("RGB"), np.float32)
    a = np.asarray(mask, np.float32) / 255.0
    # estimate pure foreground colour near the edges from the opaque interior
    solid = (a > 0.97).astype(np.float32)
    r = max(2, int(max(photo.size) / 400))
    num = np.stack([_blur_f(rgb[..., c] * solid, r) for c in range(3)], -1)
    den = _blur_f(solid, r)[..., None]
    est = np.where(den > 1e-3, num / np.maximum(den, 1e-3), rgb)
    w = np.clip((0.97 - a) / 0.5, 0, 1)[..., None] * (den > 0.02)
    rgb = rgb * (1 - w) + est * w
    out = np.dstack([np.clip(rgb, 0, 255), a * 255]).astype(np.uint8)
    im = Image.fromarray(out, "RGBA")
    bbox = Image.fromarray((a > 0.08).astype(np.uint8) * 255).getbbox()
    im = im.crop(bbox) if bbox else im
    im.info["cut_sides"] = cut_sides(a)
    return im


def cut_sides(a: np.ndarray) -> str:
    """Which photo borders the car is cut off by ('l', 'r', 't', 'b'): the car touches that
    border along a real stretch, not just a mirror tip or a few pixels."""
    H, W = a.shape
    solid = a > 0.5
    rows, cols = solid.any(axis=1), solid.any(axis=0)
    if not rows.any():
        return ""
    car_h, car_w = int(rows.sum()), int(cols.sum())
    out = ""
    for side, edge, span in (("l", solid[:, :2].any(axis=1), car_h), ("r", solid[:, -2:].any(axis=1), car_h),
                             ("t", solid[:2, :].any(axis=0), car_w), ("b", solid[-2:, :].any(axis=0), car_w)):
        if edge.sum() > 0.15 * span:
            out += side
    return out


def _blur_f(a: np.ndarray, r: float) -> np.ndarray:
    """Float box blur (applied twice ~ gaussian) using cumulative sums."""
    r = int(max(1, r))
    out = a.astype(np.float32)
    for _ in range(2):
        for axis in (0, 1):
            pad = [(0, 0), (0, 0)]
            pad[axis] = (r + 1, r)
            c = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis, dtype=np.float64)
            hi = np.take(c, np.arange(2 * r + 1, c.shape[axis]), axis=axis)
            lo = np.take(c, np.arange(0, c.shape[axis] - 2 * r - 1), axis=axis)
            out = ((hi - lo) / (2 * r + 1)).astype(np.float32)
    return out


def _auto_tone(car: Image.Image, strength: float, exposure: float) -> Image.Image:
    from .lightfix import studio_light
    car = studio_light(car, strength)
    if not exposure:
        return car
    rgb = np.asarray(car.convert("RGB"), np.float32) * 2 ** (exposure * 0.8)
    out = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")
    out.putalpha(car.getchannel("A"))
    return out


def _lower_hull(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Ground line under the car: the lower convex hull of its bottom outline
    (touches the tyres), evaluated at every x in xs. y grows downwards."""
    hull: list[tuple[float, float]] = []
    for x, y in zip(xs.tolist(), ys.tolist()):
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            # keep only turns that bulge downwards (max y side)
            if (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1) >= 0:
                hull.pop()
            else:
                break
        hull.append((x, y))
    hx = np.array([h[0] for h in hull], np.float32)
    hy = np.array([h[1] for h in hull], np.float32)
    return np.interp(xs, hx, hy)


def _shadow_layer(alpha: np.ndarray, x0: int, y0: int, W: int, H: int) -> np.ndarray:
    ch, cw = alpha.shape
    solid = alpha > 0.5
    has = solid.any(axis=0)
    shade = np.zeros((H, W), np.float32)
    if has.sum() < 4:
        return shade
    cols = np.where(has)[0]
    bottom = (ch - 1 - np.argmax(solid[::-1, :], axis=0)).astype(np.float32)[cols]
    # the ground line rests on the lowest parts (tyres, bumper); mirror tips and overhangs
    # high above the ground must not bend it
    near = bottom >= bottom.max() - ch * 0.25
    hx = cols[near].astype(np.float32)
    hull_y = _lower_hull(hx, bottom[near])
    ground = np.interp(cols.astype(np.float32), hx, hull_y)
    occl = np.zeros((H, W), np.float32)
    contact = np.zeros((H, W), np.float32)
    pool = np.zeros((H, W), np.float32)
    t_contact = max(2, int(ch * 0.012))
    t_pool = max(3, int(ch * 0.05))
    for c, b, g in zip(cols.tolist(), bottom.tolist(), ground.tolist()):
        x = x0 + c
        if not 0 <= x < W:
            continue
        yb, yg = int(y0 + b), int(y0 + g)
        gap = yg - yb
        if gap < ch * 0.12:  # under the body; a mirror or overhang high above the floor casts no column
            a, z = max(0, yb - 2), min(H, yg + 1)
            if z > a:
                occl[a:z, x] = 1.0                  # dark gap under the body, between the wheels
        if gap < ch * 0.05:
            a, z = max(0, yg - t_contact), min(H, yg + t_contact)
            if z > a:
                contact[a:z, x] = 1.0               # tyre contact line
        a, z = max(0, yg - t_pool), min(H, yg + t_pool // 2)
        if z > a:
            pool[a:z, x] = 1.0                      # soft ambient pool
    shade += _blur(occl, max(1.5, ch * 0.012)) * 0.80
    shade += _blur(contact, max(1.5, ch * 0.008)) * 0.95
    shade += _blur(pool, max(4.0, ch * 0.06)) * 0.55
    return np.clip(shade, 0, 1)


def composite(scene: Image.Image, cutout: Image.Image, s: StudioSettings, adj: ItemAdjust,
              relit: bool = False) -> Image.Image:
    W, H = scene.size
    g = floor_geometry(s, W, H)
    sides = cutout.info.get("cut_sides", "")
    if adj.flip:
        sides = sides.translate(str.maketrans("lr", "rl"))
    car = ImageOps.mirror(cutout) if adj.flip else cutout
    # an AI-relit car only needs a light touch of the classic correction
    fix = (min(s.light_fix, 0.3) if relit else s.light_fix) if s.auto_tone else 0.0
    car = _auto_tone(car, fix, adj.exposure)
    if adj.rotate:
        car = car.rotate(-adj.rotate, resample=Image.BICUBIC, expand=True)
        bb = car.getchannel("A").getbbox()
        if bb:
            car = car.crop(bb)

    # ---- size and place the car like a studio shot: centred on the turntable
    a0 = np.asarray(car.getchannel("A"), np.float32) / 255
    g = floor_geometry(s, W, H)
    bottom0, spread0 = _footprint(a0)
    top_min = H * 0.24                    # keep clear of the logo on the wall
    k = min(W * s.car_width * adj.scale / car.width, H * s.car_height * adj.scale / car.height)
    for _ in range(4):
        # The car's ground footprint goes in the middle of the turntable: in a 3/4 view the near
        # front tyre sits in front of the centre and the far rear tyre behind it; a straight front or side view (spread 0) stands just in front of
        # the centre because the rest of the car reaches back into the picture.
        near = g["cy"] + min(0.55 * g["ry"], max(0.30 * g["ry"], k * spread0 * 0.4 + 0.05 * g["ry"]))
        top = near - k * bottom0
        if top >= top_min:
            break
        k *= max(0.6, (near - top_min) / max(1.0, near - top))
    cw, ch = max(1, int(car.width * k)), max(1, int(car.height * k))
    car = car.resize((cw, ch), Image.LANCZOS)
    alpha = np.asarray(car.getchannel("A"), np.float32) / 255
    bottom, _ = _footprint(alpha)

    x0 = int(W / 2 - cw / 2 + adj.dx * W)
    # a car cut off by the photo edge runs out of the picture on that side, like a cropped
    # studio shot, instead of ending in a hard straight edge in the middle of the room
    if "l" in sides and "r" not in sides:
        x0 = int(min(0, adj.dx * W))
    elif "r" in sides and "l" not in sides:
        x0 = int(W - cw + max(0, adj.dx * W))
    y_contact = int(near + adj.dy * H)
    y0 = y_contact - bottom

    canvas = scene.convert("RGBA")

    # ---- floor reflection
    if s.gloss > 0:
        refl = ImageOps.flip(car.crop((0, 0, cw, bottom + 1)))
        rh = refl.height
        ra = np.asarray(refl.getchannel("A"), np.float32) / 255
        fade = np.clip(1 - np.arange(rh) / (rh * 0.42), 0, 1) ** 1.6
        ra = ra * fade[:, None] * 0.30 * s.gloss
        rr = np.asarray(refl.convert("RGB"), np.float32) * 0.85
        rimg = Image.fromarray(np.dstack([np.clip(rr, 0, 255), ra * 255]).astype(np.uint8), "RGBA")
        rimg = rimg.filter(ImageFilter.GaussianBlur(max(1.0, cw / 500)))
        _paste_clipped(canvas, rimg, x0, y0 + bottom + 1)

    # ---- shadows (built on a full-size layer, then multiplied in)
    shade = _shadow_layer(alpha, x0, y0, W, H)
    cur = np.asarray(canvas, np.float32)
    cur[..., :3] *= (1 - np.clip(shade * s.shadow, 0, 0.85))[..., None]
    canvas = Image.fromarray(np.clip(cur, 0, 255).astype(np.uint8), "RGBA")

    # ---- the car
    _paste_clipped(canvas, car, x0, y0)
    car_alpha = Image.new("L", canvas.size, 0)
    car_alpha.paste(car.getchannel("A"), (x0, y0))

    # ---- plate covers
    for p in adj.plates or []:
        draw_plate_badge(canvas, p, s)

    # ---- watermark
    if s.watermark:
        draw_watermark(canvas, s)
    out = canvas.convert("RGB")
    out.info["car_alpha"] = car_alpha     # where the car is (used by AI Generate)
    return out


def _footprint(alpha: np.ndarray) -> tuple[int, float]:
    """(near contact row, spread) of a car cut-out: the lowest solid row (the nearest tyre),
    and how much higher the ground contact is at the far end of the car (0 for a straight
    front or side view, large for a 3/4 view)."""
    h, w = alpha.shape
    solid = alpha > 0.5
    rows = solid.sum(axis=1)
    solid_rows = np.where(rows > max(3, w * 0.02))[0]
    bottom = int(solid_rows[-1]) if len(solid_rows) else h - 1
    cols = np.where(solid.any(axis=0))[0]
    if len(cols) < 10:
        return bottom, 0.0
    low = np.full(w, -1)
    has = solid.any(axis=0)
    low[has] = h - 1 - np.argmax(solid[::-1, has], axis=0)
    c0, c1 = cols[0], cols[-1]
    span = c1 - c0
    ends = []
    for a, b in ((c0, c0 + span * 0.18), (c1 - span * 0.18, c1)):
        seg = low[int(a):int(b) + 1]
        seg = seg[seg >= 0]
        if len(seg):
            ends.append(float(np.percentile(seg, 90)))
    far = min(ends) if ends else bottom
    return bottom, float(max(0.0, min(bottom - far, h * 0.45)))


def _paste_clipped(canvas: Image.Image, im: Image.Image, x: int, y: int) -> None:
    sx0, sy0 = max(0, -x), max(0, -y)
    sx1, sy1 = min(im.width, canvas.width - x), min(im.height, canvas.height - y)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    canvas.alpha_composite(im.crop((sx0, sy0, sx1, sy1)), (x + sx0, y + sy0))


def watermark_place(s: StudioSettings, W: int, H: int):
    """The watermark picture (opacity applied) and its top-left corner, or None."""
    from .logos import WATERMARK_STYLES, render_watermark
    size = int(H * 0.038 * max(0.4, min(2.5, s.watermark_size)))
    style = s.watermark_style if s.watermark_style in WATERMARK_STYLES else "pill"
    logo = brand_logo(s) if style == "logo" else None
    if style == "diagonal":
        size = int(H * 0.11 * max(0.4, min(2.5, s.watermark_size)))
    wm = render_watermark(style, s.watermark_text or s.logo_text, s.watermark_sub, s.watermark_font, size, logo)
    if wm is None:
        return None
    op = max(0.05, min(1.0, s.watermark_opacity))
    if style == "diagonal":
        op *= 0.35
        wm = wm.rotate(18, resample=Image.BICUBIC, expand=True)
        if wm.width > W * 0.9:
            k = W * 0.9 / wm.width
            wm = wm.resize((max(1, int(wm.width * k)), max(1, int(wm.height * k))), Image.LANCZOS)
    if s.watermark_pos == "custom":
        x, y = int(W * s.watermark_x - wm.width / 2), int(H * s.watermark_y - wm.height / 2)
    elif style == "diagonal":
        x, y = (W - wm.width) // 2, int(H * 0.58 - wm.height / 2)
    else:
        mx, my = int(W * 0.022), int(H * 0.03)
        pos = s.watermark_pos if s.watermark_pos in ("br", "bl", "tr", "tl") else "br"
        x = W - wm.width - mx if pos[1] == "r" else mx
        y = H - wm.height - my if pos[0] == "b" else my
    x = min(max(0, x), max(0, W - wm.width))
    y = min(max(0, y), max(0, H - wm.height))
    a = wm.getchannel("A").point(lambda v: int(v * op))
    wm.putalpha(a)
    return wm, x, y


def draw_watermark(canvas: Image.Image, s: StudioSettings) -> None:
    """The watermark in its chosen design and place (or faintly across the picture)."""
    placed = watermark_place(s, *canvas.size)
    if placed:
        wm, x, y = placed
        canvas.alpha_composite(wm, (x, y))


def draw_plate_badge(canvas: Image.Image, rect, s: StudioSettings) -> None:
    W, H = canvas.size
    x0, y0, x1, y1 = rect
    x0, x1 = sorted((int(x0 * W), int(x1 * W)))
    y0, y1 = sorted((int(y0 * H), int(y1 * H)))
    bw, bh = x1 - x0, y1 - y0
    if bw < 6 or bh < 4:
        return
    canvas.alpha_composite(plate_badge(bw, bh, s), (x0, y0))


def _perspective_coeffs(dst, src):
    """Coefficients for Image.transform(PERSPECTIVE): output point dst[i] samples input point src[i]."""
    A, b = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b += [u, v]
    return np.linalg.solve(np.array(A, np.float64), np.array(b, np.float64)).tolist()


def draw_plate_quad(img: Image.Image, quad, s: StudioSettings, grow: float = 1.15,
                    grow_h: float = 1.4) -> Image.Image:
    """The dealer's plate badge drawn in perspective over a number plate seen at an angle.
    quad: the plate's corners in pixels (top-left, top-right, bottom-right, bottom-left); grow
    (along the plate) and grow_h (up and down) > 1 make the badge a little larger, so it fully
    covers the plate the AI painted there (the AI's plate is often a bit taller than planned)."""
    q = np.array(quad, np.float64)
    c = q.mean(0)
    u = (q[1] - q[0] + q[2] - q[3]) / 2          # along the plate
    v = (q[3] - q[0] + q[2] - q[1]) / 2          # up and down the plate
    M = np.stack([u, v], 1)
    if abs(np.linalg.det(M)) > 1e-6:
        ab = np.linalg.solve(M, (q - c).T).T     # each corner in plate directions
        q = c + (ab * [grow, grow_h]) @ M.T
    else:
        q = c + (q - c) * grow
    top, bottom = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])
    left, right = np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])
    bh = 160
    bw = int(bh * max(top, bottom) / max(1.0, max(left, right)))
    bw = int(np.clip(bw, bh * 2, bh * 6))
    badge = plate_badge(bw, bh, s)
    coeffs = _perspective_coeffs([tuple(p) for p in q], [(0, 0), (bw, 0), (bw, bh), (0, bh)])
    warped = badge.transform(img.size, Image.PERSPECTIVE, coeffs, Image.BICUBIC)
    out = img.convert("RGBA")
    out.alpha_composite(warped)
    return out.convert(img.mode) if img.mode != "RGBA" else out


def plate_badge(bw: int, bh: int, s: StudioSettings) -> Image.Image:
    """The plate badge (dealer name or logo) as a bw x bh RGBA picture."""
    badge = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    dr = ImageDraw.Draw(badge)
    dr.rounded_rectangle((0, 0, bw - 1, bh - 1), radius=max(2, bh // 8), fill=s.plate_color,
                         outline=(255, 255, 255, 90), width=max(1, bh // 30))
    inner = None
    if s.plate_use_logo and s.logo_mode == "image" and s.logo_file:
        lg = brand_logo(s)
        if lg is not None:
            inner = lg
    if inner is None:
        txt = s.plate_text or s.logo_text or ""
        if txt:
            f = _font("bold", max(8, int(bh * 0.55)))
            bb = dr.textbbox((0, 0), txt, font=f)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            if tw > bw * 0.88:
                f = _font("bold", max(6, int(bh * 0.55 * bw * 0.88 / tw)))
                bb = dr.textbbox((0, 0), txt, font=f)
                tw, th = bb[2] - bb[0], bb[3] - bb[1]
            dr.text(((bw - tw) / 2 - bb[0], (bh - th) / 2 - bb[1]), txt, font=f, fill="white")
    else:
        k = min(bw * 0.85 / inner.width, bh * 0.75 / inner.height)
        inner = inner.resize((max(1, int(inner.width * k)), max(1, int(inner.height * k))), Image.LANCZOS)
        badge.alpha_composite(inner, ((bw - inner.width) // 2, (bh - inner.height) // 2))
    return badge


def render(photo: Image.Image, mask: Image.Image, s: StudioSettings, adj: ItemAdjust,
           relit: bool = False) -> Image.Image:
    return composite(render_scene(s), prepare_cutout(photo, mask), s, adj, relit=relit)


def load_photo(path: Path, max_side: int = 2600) -> Image.Image:
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    im = im.convert("RGB")
    if max(im.size) > max_side:
        k = max_side / max(im.size)
        im = im.resize((int(im.width * k), int(im.height * k)), Image.LANCZOS)
    return im

