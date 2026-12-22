"""A simple 3-D "clay model" car drawn at the Encar angle (front three-quarter view).

AI Generate "New car" gives this model to the AI as the pose: the AI then paints a real-looking car of the
described make, model and colour over it. Because the model is the same for every photo (only its body
shape changes), every picture has the same angle, size and place on the turntable, like Encar.
"""
from __future__ import annotations

import math
import re

import numpy as np
from PIL import Image, ImageDraw

from .config import PACKAGE_DIR

# body shapes: length, width, height (m); belt line, hood height, trunk/deck height (m);
# from the front, as a fraction of the length: windshield base, roof start, roof end, rear-glass base;
# wheel radius (m)
BODIES = {
    "sedan":     dict(L=4.8, W=1.85, H=1.45, belt=0.95, hood=0.80, deck=0.98, ws=0.30, rs=0.46, re=0.72, rb=0.86, r=0.33),
    "coupe":     dict(L=4.6, W=1.80, H=1.38, belt=0.93, hood=0.78, deck=0.95, ws=0.31, rs=0.48, re=0.68, rb=0.88, r=0.33),
    "hatchback": dict(L=4.4, W=1.80, H=1.45, belt=0.95, hood=0.80, deck=0.95, ws=0.30, rs=0.44, re=0.86, rb=0.98, r=0.33),
    "wagon":     dict(L=4.8, W=1.85, H=1.50, belt=0.95, hood=0.80, deck=0.95, ws=0.30, rs=0.44, re=0.92, rb=0.99, r=0.33),
    "suv":       dict(L=4.7, W=1.90, H=1.72, belt=1.10, hood=1.00, deck=1.08, ws=0.28, rs=0.38, re=0.92, rb=0.99, r=0.38),
    "city":      dict(L=3.6, W=1.67, H=1.55, belt=0.95, hood=0.85, deck=0.95, ws=0.24, rs=0.36, re=0.90, rb=0.99, r=0.30),
    "van":       dict(L=5.0, W=2.00, H=1.95, belt=1.10, hood=1.05, deck=1.10, ws=0.16, rs=0.24, re=0.98, rb=1.00, r=0.34),
    "pickup":    dict(L=5.3, W=1.95, H=1.82, belt=1.08, hood=1.05, deck=1.08, ws=0.26, rs=0.36, re=0.55, rb=0.58, r=0.38),
}

# Body shape by words in the car's name; the first list with a match wins.
KEYWORDS = [
    ("sedan", ["sedan", "saloon", "e-tron gt"]),
    ("pickup", ["pickup", "pick-up", "truck", "hilux", "ranger", "f-150", "f150", "tacoma", "navara", "frontier",
                "silverado", "ram 1500", "tundra", "porter", "bongo", "colorado", "gladiator", "cybertruck",
                "rexton sports", "korando sports", "actyon sports", "musso", "l200", "triton", "d-max", "amarok",
                "ridgeline", "maverick"]),
    ("van", ["van", "minivan", "mpv", "carnival", "sedona", "sienna", "odyssey", "staria", "starex", "transit",
             "sprinter", "hiace", "alphard", "vellfire", "noah", "voxy", "v-class", "vito", "pacifica", "caravan"]),
    ("suv", ["suv", "crossover", "4x4", "jeep", "rav4", "cr-v", "crv", "tucson", "sportage", "santa fe", "santafe",
             "sorento", "highlander", "pilot", "explorer", "palisade", "telluride", "outlander", "forester",
             "land cruiser", "prado", "pajero", "land rover", "range rover", "discovery", "defender", "tiguan",
             "touareg", "id.4", "kona", "seltos", "qashqai", "x-trail", "cx-3", "cx-5", "cx-9", "hr-v", "hrv", "ev3",
             "ev6", "ev9", "ioniq 5", "ioniq 9", "venue", "nexo", "maxcruz", "creta", "gv60", "gv70", "gv80", "niro",
             "soul", "mohave", "trax", "trailblazer", "equinox", "traverse", "tahoe", "suburban", "qm3", "qm5", "qm6",
             "xm3", "arkana", "koleos", "tivoli", "korando", "rexton", "torres", "actyon", "gla", "glb", "glc", "gle",
             "gls", "g-class", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "ix", "ix3", "q2", "q3", "q5", "q7", "q8",
             "e-tron", "cayenne", "macan", "xc40", "xc60", "xc90", "f-pace", "e-pace", "lexus nx", "lexus rx", "lexus ux",
             "lexus lx", "lexus gx",
             "rogue", "murano", "pathfinder", "patrol", "qx50", "qx60", "qx80", "expedition", "bronco", "escape",
             "kuga", "aviator", "nautilus", "navigator", "corsair", "durango", "xt4", "xt5", "xt6", "escalade",
             "model x", "model y", "3008", "5008", "aircross", "ds 7", "stelvio", "levante", "urus", "bentayga",
             "cullinan", "atto 3", "countryman"]),
    ("city", ["smart", "fortwo", "forfour", "fiat 500", "mini", "spark", "morning", "picanto", "i10", "aygo",
              "up!", "twingo", "city car", "kei", "ray", "casper"]),
    ("coupe", ["coupe", "coupé", "2-door", "2 door", "2dr", "mustang", "camaro", "86", "gt86", "brz", "supra",
               "corvette", "challenger", "911", "boxster", "cayman", "amg gt", "z4", "tt", "r8", "f-type", "gt-r",
               "gtr", "nissan z", "370z", "mx-5", "miata", "continental gt", "ferrari", "huracan", "lamborghini",
               "mclaren"]),
    ("wagon", ["wagon", "estate", "series touring", "m3 touring", "m5 touring", "avant", "variant", "sportwagon", "v60", "v90", "outback"]),
    ("hatchback", ["hatch", "hatchback", "golf", "polo", "yaris", "fit", "jazz", "i30", "ceed", "focus",
                   "5-door", "5 door", "veloster", "bolt", "leaf", "prius", "a-class", "1 series", "208", "308"]),
]


PLATE_W, PLATE_H = 0.50, 0.12   # front number plate (m)
PLATE_MARK = (255, 0, 255)       # plate colour for finding the plate in the placed picture


def _has_word(name: str, word: str) -> bool:
    """Whole words only ("van" is not in "Avante", "q5" not in "Q50"), but "GLC300" has "glc"."""
    end = r"(?!\d)" if word[-1].isdigit() else r"(?![a-z])"
    return re.search(r"(?<![a-z0-9])" + re.escape(word) + end, name) is not None


def body_from_name(name: str) -> str:
    """Body shape of a car from its name, or "" when the name does not tell."""
    n = (name or "").lower()
    for body, words in KEYWORDS:
        if any(_has_word(n, w) for w in words):
            return body
    # a car the app knows by name that is in none of the lists is a sedan
    known = (PACKAGE_DIR / "assets" / "car_labels.txt").read_text(encoding="utf-8").lower().splitlines()
    return "sedan" if any(_has_word(n, k.strip()) for k in known if k.strip() and k[0] != "#") else ""


def _boxes(p: dict) -> list[tuple[str, list[np.ndarray]]]:
    """The car as polygons (each a list of 3-D points), with a material name."""
    L, W, H = p["L"], p["W"], p["H"]
    F, R = L / 2, -L / 2
    x = lambda f: F - f * L
    # the nose (front 5% of the length) is drawn on its own, narrower at the front with bevelled
    # corners like a real bumper: a square box corner sticks out past a real car's rounded nose and
    # the AI paints the leftover as a dark slab beside the headlight
    b = 0.05 * L
    wn = W / 2 * 0.78
    low = [(F - b, 0.24), (F - b, p["hood"]), (x(p["ws"]), p["belt"]),
           (x(p["rb"]), p["belt"]), (R + 0.03 * L, p["deck"]), (R, p["deck"] - 0.12), (R, 0.26)]
    cab = [(x(p["ws"]), p["belt"]), (x(p["rs"]), H), (x(p["re"]), H), (x(p["rb"]), p["belt"])]
    polys: list[tuple[str, list[np.ndarray]]] = []

    def extrude(prof, half, mat_side, mat_bands):
        halves = half if isinstance(half, list) else [half] * len(prof)
        left = [np.array([px, h, pz]) for (px, pz), h in zip(prof, halves)]
        right = [np.array([px, -h, pz]) for (px, pz), h in zip(prof, halves)]
        polys.append((mat_side, left))
        polys.append((mat_side, right[::-1]))
        n = len(prof)
        for i in range(n):
            j = (i + 1) % n
            mat = mat_bands[i] if isinstance(mat_bands, list) else mat_bands
            if mat:
                polys.append((mat, [left[i], right[i], right[j], left[j]]))

    # (the body's front face is inside the nose: not drawn)
    extrude(low, W / 2, "body", [None] + ["body"] * (len(low) - 1))
    zf, zb = p["hood"] - 0.10, p["hood"]
    nose = lambda xx, yy, zz: np.array([xx, yy, zz])
    polys.append(("body", [nose(F, wn, 0.24), nose(F, -wn, 0.24), nose(F, -wn, zf), nose(F, wn, zf)]))
    polys.append(("body", [nose(F, wn, zf), nose(F, -wn, zf), nose(F - b, -W / 2, zb), nose(F - b, W / 2, zb)]))
    for side in (1, -1):
        q = [nose(F, side * wn, 0.24), nose(F - b, side * W / 2, 0.24), nose(F - b, side * W / 2, zb),
             nose(F, side * wn, zf)]
        polys.append(("body", q if side > 0 else q[::-1]))
    # windshield, roof, rear window, (hidden bottom)
    # the roof narrower than the waist, as on a real car: a boxy cabin leaves square roof corners
    # that the AI does not always paint away
    extrude(cab, [W / 2 * 0.84, W / 2 * 0.66, W / 2 * 0.66, W / 2 * 0.84], "glass",
            ["glass", "roof", "glass", "roof"])
    # front details so the front reads as a front: headlights and grille
    fz0, fz1 = p["hood"] - 0.22, p["hood"] - 0.11
    fx = F + 0.01
    for side in (1, -1):
        y0, y1 = side * wn * 0.97, side * wn * 0.55
        polys.append(("lamp", [np.array([fx, y0, fz0]), np.array([fx, y1, fz0]),
                               np.array([fx, y1, fz1]), np.array([fx, y0, fz1])]))
    # a dark grille between the lights (without it, a bare front with light blocks is painted as
    # flat white patches), and the number plate on it, in the middle of the bumper, where the app
    # puts the dealer's plate badge afterwards
    g0, g1 = 0.30, max(0.52, fz0 - 0.03)
    polys.append(("grille", [np.array([fx, wn * 0.5, g0]), np.array([fx, -wn * 0.5, g0]),
                             np.array([fx, -wn * 0.5, g1]), np.array([fx, wn * 0.5, g1])]))
    pw, pz0, pz1 = PLATE_W / 2, 0.33, 0.33 + PLATE_H
    polys.append(("plate", [np.array([fx + 0.005, pw, pz0]), np.array([fx + 0.005, -pw, pz0]),
                            np.array([fx + 0.005, -pw, pz1]), np.array([fx + 0.005, pw, pz1])]))
    return polys


def render(body: str = "sedan", colour=(170, 172, 176), size: int = 1400, yaw: float = 38.0,
           cam_height: float = 1.25, distance: float = 8.5, plate_colour=(232, 233, 235)) -> Image.Image:
    """The clay car as an RGBA picture (transparent around it), front toward the left.
    plate_colour=PLATE_MARK gives the same picture with the plate in a marker colour."""
    p = BODIES.get(body, BODIES["sedan"])
    th = math.radians(yaw)
    cam = np.array([distance * math.cos(th), distance * math.sin(th), cam_height])
    target = np.array([0.0, 0.0, p["H"] * 0.45])
    fwd = target - cam
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    f = 1.9  # focal length (normalised): a long lens like studio shots

    def proj(P):
        v = P - cam
        z = v @ fwd
        return np.array([v @ right / z * f, -(v @ up) / z * f]), z

    polys = []
    for mat, pts in _boxes(p):
        P = np.array(pts)
        c = P.mean(0)
        n = np.cross(P[1] - P[0], P[2] - P[0])
        if np.linalg.norm(n) < 1e-9:
            n = np.cross(P[2] - P[0], P[3] - P[0]) if len(P) > 3 else n
        n = n / max(1e-9, np.linalg.norm(n))
        if n @ (c - np.array([0, 0, c[2]])) < 0 and abs(n[2]) < 0.99:
            n = -n  # outward
        if mat in ("lamp", "grille", "plate"):
            n = np.array([1.0, 0.0, 0.0])   # on the front face
        if n @ (cam - c) <= 0:
            continue  # facing away
        light = np.array([0.35, 0.25, 1.0])
        light /= np.linalg.norm(light)
        shade = 0.45 + 0.55 * max(0.0, float(n @ light))
        xy = [proj(q)[0] for q in P]
        depth = float(np.mean([proj(q)[1] for q in P]))
        if mat in ("lamp", "grille", "plate"):
            depth -= 100.0 if mat != "plate" else 101.0   # on top of the front face, the plate on the grille
        polys.append((depth, mat, shade, xy))

    # wheels: discs on the outside of each side, seen in perspective
    wb_front, wb_rear = p["L"] / 2 - 0.19 * p["L"], -p["L"] / 2 + 0.20 * p["L"]
    for wx in (wb_front, wb_rear):
        for side in (1, -1):
            cy = side * p["W"] / 2 * 0.97
            ring = [np.array([wx + p["r"] * math.cos(a), cy, p["r"] + p["r"] * math.sin(a)])
                    for a in np.linspace(0, 2 * math.pi, 40, endpoint=False)]
            rim = [np.array([wx + 0.62 * p["r"] * math.cos(a), cy + side * 0.01, p["r"] + 0.62 * p["r"] * math.sin(a)])
                   for a in np.linspace(0, 2 * math.pi, 40, endpoint=False)]
            visible = (np.array([0, side, 0]) @ (cam - np.array([wx, cy, p["r"]]))) > 0
            d = float(np.mean([proj(q)[1] for q in ring]))
            polys.append((d - (0.05 if visible else -0.05), "tyre", 1.0, [proj(q)[0] for q in ring]))
            if visible:
                polys.append((d - 0.06, "rim", 1.0, [proj(q)[0] for q in rim]))

    allxy = np.array([pt for *_, xy in polys for pt in xy])
    lo, hi = allxy.min(0), allxy.max(0)
    k = (size - 20) / max(hi - lo)
    Wd, Hd = int((hi - lo)[0] * k) + 20, int((hi - lo)[1] * k) + 20
    img = Image.new("RGBA", (Wd, Hd), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    col = np.array(colour, np.float32)
    mats = {"body": col, "roof": col, "glass": np.array([38, 44, 54], np.float32),
            "tyre": np.array([24, 24, 26], np.float32), "rim": np.array([150, 152, 158], np.float32),
            "lamp": np.array([225, 230, 235], np.float32), "grille": np.array([30, 31, 34], np.float32),
            "plate": np.array(plate_colour, np.float32)}
    for depth, mat, shade, xy in sorted(polys, key=lambda t: -t[0]):
        c = np.clip(mats[mat] * (shade if mat in ("body", "roof", "glass") else 1.0), 0, 255).astype(int)
        pts = [tuple(((q - lo) * k + 10).tolist()) for q in xy]
        dr.polygon(pts, fill=(int(c[0]), int(c[1]), int(c[2]), 255))
    bb = img.getchannel("A").getbbox()
    if bb:
        img = img.crop(bb)
    # a transparent margin, so the studio doesn't take the car for one cut off by the photo edge
    m = int(max(img.size) * 0.06)
    out = Image.new("RGBA", (img.width + 2 * m, img.height + 2 * m), (0, 0, 0, 0))
    out.paste(img, (m, m))
    return out
