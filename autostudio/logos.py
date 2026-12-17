"""Dealership logo designs for the studio wall (text logos).

Every style turns (name, tagline, colours, fonts) into a transparent RGBA image.
Fonts are bundled (SIL Open Font License) so the result looks the same on every PC.
"""
from __future__ import annotations

from functools import lru_cache

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from .config import ASSETS_DIR

FONT_DIR = ASSETS_DIR / "fonts"

# key: (file, variable-font weight or None, label)
FONTS = {
    "montserrat": ("Montserrat-VF.ttf", 800, "Montserrat Bold (modern)"),
    "montserrat-light": ("Montserrat-VF.ttf", 300, "Montserrat Light (minimal)"),
    "bebas": ("BebasNeue-Regular.ttf", None, "Bebas Neue (tall)"),
    "anton": ("Anton-Regular.ttf", None, "Anton (heavy)"),
    "playfair": ("PlayfairDisplay-VF.ttf", 700, "Playfair Display (luxury)"),
    "orbitron": ("Orbitron-VF.ttf", 800, "Orbitron (tech)"),
    "righteous": ("Righteous-Regular.ttf", None, "Righteous (retro)"),
    "greatvibes": ("GreatVibes-Regular.ttf", None, "Great Vibes (elegant script)"),
    "kaushan": ("KaushanScript-Regular.ttf", None, "Kaushan (brush script)"),
    "pacifico": ("Pacifico-Regular.ttf", None, "Pacifico (friendly script)"),
}

STYLES = {
    "script": "Script tagline above bold name",
    "underline": "Name with line and spaced tagline",
    "box": "Name in a coloured box",
    "outline": "Outlined letters",
    "neon": "Neon glow",
    "emblem": "Round emblem with initials",
    "minimal": "Minimal spaced capitals",
}


@lru_cache(maxsize=128)
def font(key: str, size: int) -> ImageFont.FreeTypeFont:
    file, weight, _ = FONTS.get(key, FONTS["montserrat"])
    f = ImageFont.truetype(str(FONT_DIR / file), size)
    if weight:
        try:
            f.set_variation_by_axes([weight])
        except Exception:
            pass
    return f


def _text_img(text: str, f, fill, spacing: float = 0.0, stroke: int = 0, stroke_fill=None) -> Image.Image:
    """Render text (optionally letter-spaced) tightly cropped, RGBA."""
    if not text:
        return Image.new("RGBA", (1, 1), (0, 0, 0, 0))
    size = f.size
    pad = int(size * 0.3) + stroke * 2
    if spacing:
        widths = [f.getlength(c) for c in text]
        total = int(sum(widths) + spacing * size * (len(text) - 1)) + pad * 2
    else:
        total = int(f.getlength(text)) + pad * 2
    img = Image.new("RGBA", (max(1, total), int(size * 1.6) + pad * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if spacing:
        x = pad
        for c, w in zip(text, widths):
            d.text((x, pad), c, font=f, fill=fill, stroke_width=stroke, stroke_fill=stroke_fill)
            x += w + spacing * size
    else:
        d.text((pad, pad), text, font=f, fill=fill, stroke_width=stroke, stroke_fill=stroke_fill)
    bb = img.getbbox()
    return img.crop(bb) if bb else img


def _stack(parts: list[tuple[Image.Image, str]], gap: int) -> Image.Image:
    """Stack images vertically; align = 'l' | 'c' per part."""
    W = max(p.width for p, _ in parts)
    H = sum(p.height for p, _ in parts) + gap * (len(parts) - 1)
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    y = 0
    for p, align in parts:
        x = 0 if align == "l" else (W - p.width) // 2
        out.alpha_composite(p, (x, y))
        y += p.height + gap
    return out


def _rgba(hexstr: str, alpha: int = 255) -> tuple:
    h = hexstr.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4)) + (alpha,)


def render_logo(style: str, name: str, tagline: str, color: str, tag_color: str,
                name_font: str = "montserrat", tag_font: str = "greatvibes", size: int = 240) -> Image.Image:
    c, tc = _rgba(color), _rgba(tag_color)
    name = name or ""
    tagline = tagline or ""

    if style == "underline":
        main = _text_img(name, font(name_font, size), c)
        rule = Image.new("RGBA", (main.width, max(3, size // 22)), tc)
        parts = [(main, "c"), (rule, "c")]
        if tagline:
            parts.append((_text_img(tagline.upper(), font("montserrat", int(size * 0.24)), tc, spacing=0.35), "c"))
        return _stack(parts, int(size * 0.12))

    if style == "box":
        main = _text_img(name, font(name_font, size), (255, 255, 255, 255))
        px, py = int(size * 0.35), int(size * 0.22)
        box = Image.new("RGBA", (main.width + px * 2, main.height + py * 2), (0, 0, 0, 0))
        ImageDraw.Draw(box).rounded_rectangle((0, 0, box.width - 1, box.height - 1), radius=int(size * 0.18), fill=c)
        box.alpha_composite(main, (px, py))
        parts = [(box, "c")]
        if tagline:
            parts.append((_text_img(tagline.upper(), font("montserrat", int(size * 0.24)), tc, spacing=0.3), "c"))
        return _stack(parts, int(size * 0.14))

    if style == "outline":
        st = max(3, size // 26)
        main = _text_img(name, font(name_font, size), (0, 0, 0, 0), stroke=st, stroke_fill=c)
        parts = [(main, "c")]
        if tagline:
            parts.append((_text_img(tagline, font(tag_font, int(size * 0.42)), tc), "c"))
        return _stack(parts, int(size * 0.06))

    if style == "neon":
        f = font(name_font, size)
        core = _text_img(name, f, (255, 255, 255, 255))
        tube = _text_img(name, f, c)
        pad = int(size * 0.8)  # room for the widest glow, so it fades out before the edge
        W, H = core.width + pad * 2, core.height + pad * 2
        out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        # transparent pixels carry the tube colour, so the blurred glow stays red instead of turning grey
        glow = Image.new("RGBA", (W, H), (*c[:3], 0))
        glow.paste(tube, (pad, pad), tube)
        glow.putalpha(Image.new("L", (W, H), 0))
        ga = Image.new("L", (W, H), 0)
        ga.paste(tube.getchannel("A"), (pad, pad))
        for r, k in ((size * 0.24, 0.9), (size * 0.10, 1.0), (size * 0.04, 1.0)):
            g = glow.copy()
            g.putalpha(ga.filter(ImageFilter.GaussianBlur(r)).point(lambda v, k=k: min(255, int(v * k * 1.4))))
            out.alpha_composite(g)
        out.alpha_composite(tube, (pad, pad))
        thin = core.filter(ImageFilter.MinFilter(3)) if size > 80 else core
        out.alpha_composite(thin, (pad, pad))
        parts = [(out, "c")]
        if tagline:
            tg = _text_img(tagline, font(tag_font, int(size * 0.45)), tc)
            parts.append((tg, "c"))
        return _stack(parts, -(pad - int(size * 0.2)))

    if style == "emblem":
        initials = "".join(w[0] for w in name.split()[:2]).upper() or "A"
        d = int(size * 1.7)
        em = Image.new("RGBA", (d, d), (0, 0, 0, 0))
        dr = ImageDraw.Draw(em)
        dr.ellipse((0, 0, d - 1, d - 1), fill=c)
        dr.ellipse((d * 0.07, d * 0.07, d * 0.93, d * 0.93), outline=(255, 255, 255, 200), width=max(2, d // 60))
        ini = _text_img(initials, font(name_font, int(size * 0.8)), (255, 255, 255, 255))
        em.alpha_composite(ini, ((d - ini.width) // 2, (d - ini.height) // 2))
        text_parts = [(_text_img(name, font(name_font, int(size * 0.75)), c), "l")]
        if tagline:
            text_parts.append((_text_img(tagline.upper(), font("montserrat", int(size * 0.22)), tc, spacing=0.3), "l"))
        txt = _stack(text_parts, int(size * 0.12))
        gap = int(size * 0.3)
        out = Image.new("RGBA", (d + gap + txt.width, max(d, txt.height)), (0, 0, 0, 0))
        out.alpha_composite(em, (0, (out.height - d) // 2))
        out.alpha_composite(txt, (d + gap, (out.height - txt.height) // 2))
        return out

    if style == "minimal":
        main = _text_img(name.upper(), font("montserrat-light" if name_font == "montserrat" else name_font, size),
                         c, spacing=0.22)
        parts = [(main, "c")]
        if tagline:
            parts.append((_text_img(tagline.upper(), font("montserrat", int(size * 0.2)), tc, spacing=0.6), "c"))
        return _stack(parts, int(size * 0.2))

    # "script" (default): slanted script tagline above-left of a bold name
    main = _text_img(name, font(name_font, size), c)
    if not tagline:
        return main
    tag = _text_img(tagline, font(tag_font, int(size * 0.5)), tc).rotate(8, resample=Image.BICUBIC, expand=True)
    tag = tag.crop(tag.getbbox() or (0, 0, *tag.size))
    overlap = int(tag.height * 0.18)
    W = max(main.width, tag.width + int(size * 0.1))
    out = Image.new("RGBA", (W, tag.height + main.height - overlap), (0, 0, 0, 0))
    out.alpha_composite(main, (0, tag.height - overlap))
    out.alpha_composite(tag, (int(size * 0.05), 0))
    return out


def mount_as_sign(logo: Image.Image, scale: float) -> tuple[Image.Image, Image.Image]:
    """3D wall sign: returns (shadow layer, logo with a subtle top highlight), same size."""
    pad = max(4, int(scale * 0.25))
    W, H = logo.width + pad * 3, logo.height + pad * 3
    a = logo.getchannel("A")
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sh = Image.new("RGBA", logo.size, (0, 0, 0, 110))
    sh.putalpha(a.point(lambda v: v * 110 // 255))
    shadow.alpha_composite(sh, (pad + max(2, int(scale * 0.10)), pad + max(3, int(scale * 0.16))))
    shadow = shadow.filter(ImageFilter.GaussianBlur(max(1.5, scale * 0.07)))
    # bevel: lighten the top edge of every letter a little
    lit = logo.copy()
    edge = ImageChops.subtract(a, a.transform(a.size, Image.AFFINE, (1, 0, 0, 0, 1, max(1, int(scale * 0.03)))))
    hl = Image.new("RGBA", logo.size, (255, 255, 255, 0))
    hl.putalpha(edge.point(lambda v: v * 90 // 255))
    lit.alpha_composite(hl)
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    out.alpha_composite(lit, (pad, pad))
    return shadow, out



# ------------------------------------------------------------------ watermark (bottom corner)

WATERMARK_STYLES = {
    "pill": "Name on a dark rounded tag",
    "text": "Plain white text",
    "outline": "Hollow outlined letters",
    "contact": "Name with phone or website",
    "logo": "Small logo card",
    "diagonal": "Faint name across the picture",
}


def render_watermark(style: str, name: str, sub: str, font_key: str, size: int,
                     logo: Image.Image | None = None) -> Image.Image | None:
    """The watermark as an RGBA picture at full strength (the studio applies the opacity).
    size: the height of the name's letters in pixels. 'diagonal' is placed by the studio across the
    picture; every other style goes in a corner."""
    name = (name or "").strip()
    sub = (sub or "").strip()
    white = (255, 255, 255, 255)
    if style == "logo":
        if logo is None:
            style = "pill"
        else:
            k = size * 2.2 / max(1, logo.height)
            lg = logo.resize((max(1, int(logo.width * k)), max(1, int(logo.height * k))), Image.LANCZOS)
            pad = int(size * 0.45)
            card = Image.new("RGBA", (lg.width + 2 * pad, lg.height + 2 * pad), (0, 0, 0, 0))
            ImageDraw.Draw(card).rounded_rectangle((0, 0, card.width - 1, card.height - 1), radius=pad,
                                                   fill=(245, 246, 248, 215))
            card.alpha_composite(lg, (pad, pad))
            return card
    if not name:
        return None
    f = font(font_key, size)
    if style == "text":
        return _shadowed(_text_img(name, f, white), size)
    if style == "outline":
        return _text_img(name, f, (0, 0, 0, 0), stroke=max(2, size // 11), stroke_fill=white)
    if style == "contact":
        parts = [(_text_img(name, f, white), "l")]
        if sub:
            line = Image.new("RGBA", (int(f.getlength(name)), max(1, size // 14)), white)
            parts += [(line, "l"), (_text_img(sub, font("montserrat-light", int(size * 0.55)), white), "l")]
        return _shadowed(_stack(parts, int(size * 0.18)), size)
    if style == "diagonal":
        return _text_img(name.upper(), font(font_key, size), white, spacing=0.12)
    # pill: a dark translucent tag, the second line (if any) smaller below the name
    parts = [(_text_img(name, f, white), "c")]
    if sub:
        parts.append((_text_img(sub, font("montserrat-light", int(size * 0.5)), (225, 228, 232, 255)), "c"))
    body = _stack(parts, int(size * 0.15))
    px, py = int(size * 0.6), int(size * 0.35)
    tag = Image.new("RGBA", (body.width + 2 * px, body.height + 2 * py), (0, 0, 0, 0))
    ImageDraw.Draw(tag).rounded_rectangle((0, 0, tag.width - 1, tag.height - 1), radius=min(tag.height // 2, size),
                                          fill=(18, 20, 24, 170))
    tag.alpha_composite(body, (px, py))
    return tag


def _shadowed(img: Image.Image, size: int) -> Image.Image:
    """White text with a soft dark shadow, readable on a light wall or a dark floor."""
    pad = max(2, size // 6)
    out = Image.new("RGBA", (img.width + 2 * pad, img.height + 2 * pad), (0, 0, 0, 0))
    sh = Image.new("RGBA", out.size, (0, 0, 0, 0))
    a = img.getchannel("A").point(lambda v: v * 0.55)
    sh.paste((0, 0, 0, 255), (pad + max(1, size // 25), pad + max(1, size // 25)), a)
    out.alpha_composite(sh.filter(ImageFilter.GaussianBlur(max(1, size // 14))))
    out.alpha_composite(img, (pad, pad))
    return out
