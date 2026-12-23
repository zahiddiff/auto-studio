"""Finds the number plate in a car photo, so the dealer's badge can cover it.

Small upright boxes with a lot of side-to-side contrast (letters) are only guesses: wheels and grilles
look the same. The identification model (CLIP) then says which of them really show a plate, and the
plate's own background colour gives its exact corners.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import identify

PLATE = ["a close-up of a car license plate with letters and numbers.", "a vehicle registration number plate.",
         "a blank white license plate on a car bumper."]
OTHER = ["a car wheel with spokes.", "a car headlight.", "a car tail light.", "a car grille.", "a car bumper.",
         "a car door.", "a car brand emblem.", "a fog light.", "the painted body of a car.", "a tyre on the road.",
         "a sticker on a car."]
SURE = 0.9        # plates score 0.99 and more, everything else stays under 0.4
CAR_W = 900       # the car is looked at in this width


def find(photo: Image.Image, mask: Image.Image) -> list[tuple[float, float]] | None:
    """The plate's corners in photo pixels (top-left, top-right, bottom-right, bottom-left), or None."""
    a = np.asarray(mask, np.float32) / 255.0
    ys, xs = np.where(a > 0.5)
    if not len(xs):
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    k = CAR_W / (x1 - x0)
    size = (CAR_W, max(1, int((y1 - y0) * k)))
    car = photo.convert("RGB").crop((x0, y0, x1, y1)).resize(size, Image.LANCZOS)
    inside = np.asarray(mask.convert("L").crop((x0, y0, x1, y1)).resize(size)) > 128
    boxes = _sure_boxes(car, _guesses(car, inside))
    if not boxes:
        return None
    quad = _corners(car, boxes) or _leaning_box(car, boxes)
    return [(x / k + x0, y / k + y0) for x, y in quad]


def _guesses(car: Image.Image, inside: np.ndarray, n: int = 14) -> list[tuple[int, int, int, int]]:
    """The n most letter-like boxes (x, y, w, h) in the lower part of the car."""
    g = np.asarray(car.convert("L"), np.float32)
    H, W = g.shape
    dx, dy = np.zeros_like(g), np.zeros_like(g)
    dx[:, 1:-1] = np.abs(g[:, 2:] - g[:, :-2])
    dy[1:-1] = np.abs(g[2:] - g[:-2])
    sums = [np.pad(m.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            for m in (np.minimum(dx, 120) * inside, np.minimum(dy, 120) * inside, inside.astype(np.float32))]
    found = []
    for w in (56, 76, 100, 130):
        for ratio in (1.6, 2.3, 3.4):
            h, step = int(w / ratio), max(4, w // 8)
            Y, X = (m.ravel() for m in np.mgrid[int(H * 0.40):H - h:step, 0:W - w:step])
            if not len(Y):
                continue
            ix, iy, im = ((I[Y + h, X + w] - I[Y, X + w] - I[Y + h, X] + I[Y, X]) / (w * h) for I in sums)
            score = (ix - 0.5 * iy) * (im > 0.95)
            found += [(float(score[i]), int(X[i]), int(Y[i]), w, h) for i in np.argsort(-score)[:60]]
    found.sort(reverse=True)
    keep: list[tuple[int, int, int, int]] = []
    for _, x, y, w, h in found:
        if all(max(0, min(x + w, p + r) - max(x, p)) * max(0, min(y + h, q + t) - max(y, q)) < 0.35 * min(w * h, r * t)
               for p, q, r, t in keep):
            keep.append((x, y, w, h))
        if len(keep) >= n:
            break
    return keep


def _sure_boxes(car: Image.Image, boxes: list) -> list:
    """The boxes that show a plate for CLIP, the surest first."""
    text = identify.text_embeddings("plate", PLATE + OTHER, ["{}"])
    out = []
    for x, y, w, h in boxes:
        cx, cy, r = x + w / 2, y + h / 2, w * 0.75
        e = identify.picture_embedding(car.crop((int(cx - r), int(cy - r), int(cx + r), int(cy + r))))
        z = 100.0 * text @ e
        p = np.exp(z - z.max())
        p = float(p[:len(PLATE)].sum() / p.sum())
        if p >= SURE:
            out.append((p, (x, y, w, h)))
            if len(out) == 4:      # enough to know where it is
                break
    return [b for _, b in sorted(out, key=lambda c: -c[0])]


def _near(boxes: list) -> tuple[list, tuple[int, int, int, int]]:
    """The boxes on the same plate as the first one, and the box around them (x0, y0, x1, y1)."""
    x, y, w, h = boxes[0]
    near = [b for b in boxes if abs(b[0] + b[2] / 2 - x - w / 2) < 150 and abs(b[1] + b[3] / 2 - y - h / 2) < 90]
    return near, (min(b[0] for b in near), min(b[1] for b in near),
                  max(b[0] + b[2] for b in near), max(b[1] + b[3] for b in near))


def _connected(m: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """The connected parts of m that touch the seed: whole runs of pixels, along rows and columns in turn."""
    H, W = m.shape
    row = np.cumsum(~m, 1) + np.arange(H)[:, None] * (W + 1)
    col = np.cumsum(~m, 0) + np.arange(W)[None] * (H + 1)
    cur, n = seed & m, -1
    while cur.sum() != n:
        n = cur.sum()
        for key in (row, col):
            cur = (np.bincount(key.ravel(), weights=cur.ravel(), minlength=key.max() + 1) > 0)[key] & m
    return cur


def _filter(m: np.ndarray, *sizes: int) -> np.ndarray:
    """Grow (positive size) and shrink (negative size) a mask."""
    im = Image.fromarray(m.astype(np.uint8) * 255)
    for s in sizes:
        im = im.filter(ImageFilter.MaxFilter(s) if s > 0 else ImageFilter.MinFilter(-s))
    return np.asarray(im) > 0


def _corners(car: Image.Image, boxes: list) -> list | None:
    """Exact corners: the area of the plate's background colour (letters filled in) that is most like a
    straight-sided plate; None when no colour gives one."""
    near, (x0, y0, x1, y1) = _near(boxes)
    X0, Y0, X1, Y1 = max(0, x0 - 110), max(0, y0 - 60), min(car.width, x1 + 110), min(car.height, y1 + 60)
    k = 2
    c = car.crop((X0, Y0, X1, Y1)).resize(((X1 - X0) * k, (Y1 - Y0) * k), Image.LANCZOS)
    a = np.asarray(c.filter(ImageFilter.MedianFilter(5)), np.float32)
    seed = np.zeros(a.shape[:2], bool)
    for x, y, w, h in near:
        seed[(y - Y0) * k:(y + h - Y0) * k, (x - X0) * k:(x + w - X0) * k] = True
    px = a[seed]
    q = (px // 32).astype(int)
    colours, count = np.unique(q, axis=0, return_counts=True)
    best = (0.0, None)
    for j in np.argsort(-count)[:7]:
        colour = px[(q == colours[j]).all(1)].mean(0)
        if colour.max() < 70:         # the dark grille around it
            continue
        for tolerance in (30, 48):
            m = np.abs(a - colour).max(2) < tolerance
            for r in (7, 13, 19):
                got = _quad(_connected(_filter(m, r, -r, -5, 5), seed), k)
                if got and got[0] > best[0]:
                    best = (got[0], [(x / k + X0, y / k + Y0) for x, y in got[1]])
    return best[1]


def _quad(area: np.ndarray, k: int) -> tuple[float, list] | None:
    """(how plate-like, corners) of an area; None when it cannot be a plate."""
    ys, xs = np.where(area)
    H, W = area.shape
    if len(xs) < 300 or xs.min() == 0 or ys.min() == 0 or xs.max() == W - 1 or ys.max() == H - 1:
        return None
    xa, xb = float(np.percentile(xs, 0.7)), float(np.percentile(xs, 99.3))
    w = xb - xa
    if not 42 * k < w < 230 * k:
        return None
    X = np.array([x for x in range(int(xa + 0.1 * w), int(xb - 0.1 * w), 3) if area[:, x].any()])
    if len(X) < 8:
        return None

    def line(y):
        d = X[:, None] - X[None]
        i, j = np.where(d > 0.3 * w)
        slope = float(np.median((y[i] - y[j]) / d[i, j]))
        start = float(np.median(y - slope * X))
        return slope, start, float(np.mean(np.abs(y - slope * X - start) > 0.03 * w))

    s1, o1, e1 = line(np.array([np.argmax(area[:, x]) for x in X], float))
    s2, o2, e2 = line(np.array([H - 1 - np.argmax(area[::-1, x]) for x in X], float))
    quad = [(xa, s1 * xa + o1), (xb, s1 * xb + o1), (xb, s2 * xb + o2), (xa, s2 * xa + o2)]
    left, right = quad[3][1] - quad[0][1], quad[2][1] - quad[1][1]
    if (min(left, right) <= 6 * k or max(left, right) / min(left, right) > 1.6
            or not 1.15 < w / ((left + right) / 2) < 5.8 or abs(s1) > 0.75):
        return None
    im = Image.new("L", (W, H))
    ImageDraw.Draw(im).polygon(quad, fill=1)
    inside = np.asarray(im) > 0
    fit = float((area & inside).sum() / max(1, (area | inside).sum()))
    if fit < 0.82 or e1 + e2 > 0.35:
        return None
    return fit * (1 - 0.5 * (e1 + e2)) * (w * (left + right) / 2) ** 0.25, quad


def _leaning_box(car: Image.Image, boxes: list) -> list:
    """Without exact corners: the box around the letters, leaning like the lines around it."""
    _, (x0, y0, x1, y1) = _near(boxes)
    g = np.asarray(car.convert("L").crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(1.2)), np.float32)
    gy, gx = np.gradient(g)
    flat = np.abs(gy) > 1.3 * np.abs(gx)
    weight = np.abs(gy) * flat
    lean = 0.0
    if weight.sum() > 0:
        s = np.where(flat, -gx / np.where(np.abs(gy) < 1e-3, 1e-3, gy), 0.0).ravel()
        order = np.argsort(s)
        total = np.cumsum(weight.ravel()[order])
        lean = float(s[order][np.searchsorted(total, total[-1] / 2)])
    w, h = x1 - x0, y1 - y0
    half = max(0.24 * w, h - 0.5 * abs(lean) * w) / 2
    cy = (y0 + y1) / 2
    left, right = cy - lean * w / 2, cy + lean * w / 2
    return [(x0, left - half), (x1, right - half), (x1, right + half), (x0, left + half)]
