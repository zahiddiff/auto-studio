"""Automatic lighting correction for the cut-out car (runs on any PC, no AI).

Roadside photos have uneven light: tree and building shadows across the body,
orange street lights, dull overcast or harsh sun. This module:

1. removes colour casts, measured on the car's neutral parts (tyres, glass,
   trim), so a red car stays red;
2. flattens large-scale light differences (shadows) while keeping every small
   detail, using a retinex-style base/detail split in log space;
3. sets a studio exposure, compresses blown highlights, lifts crushed shadows;
4. adds a soft top-down studio light gradient.
"""
from __future__ import annotations

import numpy as np
from PIL import Image


def _box(a: np.ndarray, r: int) -> np.ndarray:
    """Separable box blur via cumulative sums (float, edge padded)."""
    r = max(1, int(r))
    out = a.astype(np.float32)
    for axis in (0, 1):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (r + 1, r)
        c = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis, dtype=np.float64)
        n = c.shape[axis]
        hi = np.take(c, np.arange(2 * r + 1, n), axis=axis)
        lo = np.take(c, np.arange(0, n - 2 * r - 1), axis=axis)
        out = ((hi - lo) / (2 * r + 1)).astype(np.float32)
    return out


def _masked_blur(v: np.ndarray, w: np.ndarray, r: int) -> np.ndarray:
    """Blur v using only pixels where w>0 (normalised convolution, 3 passes ~ gaussian)."""
    num, den = v * w, w.astype(np.float32)
    for _ in range(3):
        num, den = _box(num, r), _box(den, r)
    return num / np.maximum(den, 1e-4)


def studio_light(car: Image.Image, strength: float = 0.6) -> Image.Image:
    if strength <= 0:
        return car
    rgb = np.asarray(car.convert("RGB"), np.float32) / 255.0
    alpha = np.asarray(car.getchannel("A"), np.float32) / 255.0
    m = alpha > 0.6
    if m.sum() < 500:
        return car
    h, w = alpha.shape
    eps = 1.0 / 255

    # work on a smaller copy for the smooth light map (fast), apply at full res
    scale = min(1.0, 700 / max(h, w))
    sw, sh = max(8, int(w * scale)), max(8, int(h * scale))

    # ---- 1. white balance: grey-world first, then refine on near-neutral pixels
    def medians(sel):
        return np.array([np.median(rgb[..., c][sel]) for c in range(3)]) + 1e-3
    k = min(1.0, strength * 1.3)
    # The colour of the light is estimated three ways and the median is used, so one estimate
    # fooled by the car itself can't win:
    #  - the car's darker parts (tyres, grille, trim): a cast tints them, coloured paint doesn't;
    #  - the near-neutral pixels (silver/white/black surfaces);
    #  - the whole car (grey world): right for strong casts, wrong for a yellow or red car.
    # Correction is mainly along warm/cool (orange street light, tungsten, blue shade); only a
    # little green/magenta, which usually comes from reflected trees and grass, not the light.
    lum0 = rgb.mean(axis=2)
    mx0, mn0 = rgb.max(axis=2), rgb.min(axis=2)
    sat0 = (mx0 - mn0) / np.maximum(mx0, eps)
    lo, hi = np.percentile(lum0[m], [3, 35])
    sels = [m & (lum0 >= max(lo, 0.03)) & (lum0 <= hi),
            m & (sat0 < 0.25) & (mx0 > 0.06) & (mx0 < 0.97),
            m]
    wc_axis = np.array([1.0, 0.0, -1.0]) / np.sqrt(2.0)
    gm_axis = np.array([1.0, -2.0, 1.0]) / np.sqrt(6.0)
    wcs, gms = [], []
    for sel in sels:
        if sel.sum() > 300:
            g = np.log(np.clip((lambda md: md.mean() / md)(medians(sel)), 0.4, 2.5))
            wcs.append(float(g @ wc_axis))
            gms.append(float(g @ gm_axis))
    if wcs:
        wc = float(np.median(wcs))
        gm = float(np.clip(np.median(gms), -0.08, 0.08))
        g1 = np.exp(wc_axis * wc + gm_axis * gm)
        rgb = rgb * (1 + (g1 - 1) * k)[None, None, :]

    # ---- 2. flatten large-scale illumination (shadows) in log-luminance
    lum = np.clip(0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2], eps, None)
    log_l = np.log(lum)
    small_l = np.asarray(Image.fromarray(log_l.astype(np.float32), "F").resize((sw, sh), Image.BILINEAR))
    small_m = np.asarray(Image.fromarray(m.astype(np.float32), "F").resize((sw, sh), Image.BILINEAR))
    r = max(4, int(max(sw, sh) * 0.045))
    base_s = _masked_blur(small_l, small_m, r)
    base = np.asarray(Image.fromarray(base_s.astype(np.float32), "F").resize((w, h), Image.BILINEAR))
    mean_base = float(np.median(base[m]))
    flatten = 0.65 * strength
    new_base = mean_base + (base - mean_base) * (1 - flatten)

    # ---- 3. exposure to a studio level + soft studio top light
    # only pull exposure into the studio range; well-exposed photos keep their level
    target = float(np.clip(mean_base, np.log(0.24), np.log(0.48)))
    new_base += (target - mean_base) * min(1.0, strength * 1.1)
    ys = np.nonzero(m.any(axis=1))[0]
    y0, y1 = (ys[0], ys[-1]) if len(ys) else (0, h - 1)
    t = np.clip((np.arange(h, dtype=np.float32) - y0) / max(1, y1 - y0), 0, 1)
    new_base += (np.log(1.18 - 0.20 * t) * strength)[:, None]

    new_log = new_base + (log_l - base)
    new_l = np.exp(new_log)
    # levels: stretch the car's own range to a studio range (restores dull, hazy photos)
    lo, hi = np.percentile(new_l[m], [1.0, 99.5])
    lo_t, hi_t = min(lo, 0.03), max(hi, 0.92)  # only widen the range, never squash it
    stretched = (new_l - lo) / max(hi - lo, 1e-3) * (hi_t - lo_t) + lo_t
    new_l = new_l + (np.clip(stretched, 0.004, None) - new_l) * min(1.0, strength * 1.2)
    # soft highlight roll-off so paint reflections don't clip
    knee = 0.8
    over = np.clip(new_l - knee, 0, None)
    new_l = np.where(new_l > knee, knee + over / (1 + over / (1 - knee + 1e-3)), new_l)

    ratio = (new_l / lum)[..., None]
    out = rgb * ratio
    # keep colours from blowing past white: desaturate towards luminance when clipping
    over = np.clip(out.max(axis=2, keepdims=True) - 1, 0, None)
    out = out - over * 0.5
    out = np.clip(out, 0, 1)
    # only change pixels that belong to the car
    a3 = alpha[..., None]
    out = out * a3 + rgb * (1 - a3)
    img = Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGB")
    img.putalpha(car.getchannel("A"))
    return img


def lighting_report(photo: Image.Image, mask: Image.Image) -> dict:
    """How badly lit is the car? Used by 'AI lighting: only photos that need it'.
    Returns {score 0..1, reasons [...]} from the car pixels only:
    - colour cast (orange street light, blue shade),
    - a dark photo.
    Tree-shadow patches can't be told apart reliably from a car's own dark parts (windows,
    tyres, grille), so for those the user turns AI lighting on per photo."""
    k = 600 / max(photo.size)
    if k < 1:
        size = (max(1, int(photo.width * k)), max(1, int(photo.height * k)))
        photo, mask = photo.resize(size, Image.BILINEAR), mask.resize(size, Image.BILINEAR)
    rgb = np.asarray(photo.convert("RGB"), np.float32)
    a = np.asarray(mask.convert("L"), np.float32) / 255.0
    m = a > 0.6
    if m.sum() < 500:
        return {"score": 0.0, "reasons": []}
    px = rgb[m]
    lum = px.mean(axis=1)
    reasons, parts = [], []

    # colour cast: grey-world over the car (a red car is red everywhere, so use the neutral pixels)
    sat = (px.max(1) - px.min(1)) / (px.max(1) + 40.0)
    neu = px[(sat < 0.25) & (lum > 30) & (lum < 240)]
    if len(neu) > 200:
        mean = neu.mean(axis=0) + 1.0
        cast = float(np.abs(np.log(mean / mean.mean())).max())
    else:
        cast = 0.0
    parts.append(np.clip((cast - 0.07) / 0.09, 0, 1))
    if cast > 0.13:
        reasons.append("colour cast")

    med = float(np.median(lum))
    parts.append(np.clip((75 - med) / 40, 0, 1))
    if med < 65:
        reasons.append("dark photo")

    score = float(max(parts))
    return {"score": round(score, 2), "reasons": reasons, "cast": round(cast, 3), "median": round(med, 1)}
