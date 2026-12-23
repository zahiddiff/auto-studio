"""Car make/model guess with CLIP zero-shot classification (ONNX).

The guess is only a suggestion: CLIP is good at makes and distinctive models,
weaker at telling generations or trims apart. The UI always shows a warning.
"""
from __future__ import annotations

import hashlib
import shutil
import threading

import numpy as np
from PIL import Image

from . import library
from pathlib import Path

from .config import ASSETS_DIR, CACHE_DIR, DATA_DIR
from .clip_tokenizer import SimpleTokenizer

LABELS_FILE = DATA_DIR / "car_labels.txt"
TEMPLATES = ["a photo of a {}.", "a photo of a {}, a type of car.", "a photo of my {}.", "a {} parked in a showroom."]
MAKE_TEMPLATES = ["a photo of a {}.", "a photo of a {} car.", "a {} vehicle, a car brand."]
MEMORY_DIR = DATA_DIR / "car_memory"
MEMORY_DIR.mkdir(parents=True, exist_ok=True)
MEMORY_MATCH = 0.88  # image-image cosine similarity needed to trust a remembered car
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

WARNING = ("Car names are guessed by AI and can be wrong (similar models, generations and trims are easily "
           "confused). Always check the name before publishing.")

_lock = threading.Lock()
_state: dict = {}


def labels() -> list[str]:
    if not LABELS_FILE.exists():
        shutil.copy(ASSETS_DIR / "car_labels.txt", LABELS_FILE)
    out = []
    for line in LABELS_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and line not in out:
            out.append(line)
    return out


MULTI_WORD_MAKES = ("Land Rover", "Alfa Romeo", "Aston Martin", "Renault Samsung", "Mercedes-Benz", "Rolls-Royce")


def make_of(name: str) -> str:
    for mk in MULTI_WORD_MAKES:
        if name.startswith(mk + " "):
            return mk
    return name.split(" ")[0]


def model_id() -> str:
    """Use the accurate ViT-L/14 when downloaded, else ViT-B/16."""
    for mid in ("clip-vit-l14", "clip-vit-b16"):
        if library.is_installed(library.get_item(mid)):
            return mid
    raise RuntimeError("The car identification model is not downloaded. Open the Download Library.")


def _encode_texts(textual, tok, names: list[str], templates: list[str]) -> np.ndarray:
    embs = []
    for t in templates:
        prompts = [t.format(n) for n in names]
        parts = []
        for i in range(0, len(prompts), 64):
            ids, mask = tok(prompts[i:i + 64])
            parts.append(textual.run(None, {"input_ids": ids, "attention_mask": mask})[0])
        e = np.concatenate(parts).astype(np.float32)
        embs.append(e / np.linalg.norm(e, axis=1, keepdims=True))
    out = np.mean(embs, axis=0)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def unload() -> None:
    """Forget the loaded identification model; it is loaded again (on the CPU, after a graphics-card
    failure) when needed."""
    with _lock:
        _state.clear()


def _load():
    from .segment import make_session
    mid = model_id()
    with _lock:
        if _state.get("mid") == mid and _state.get("labels_mtime") == LABELS_FILE.stat().st_mtime:
            return _state
        visual = make_session(library.model_path(mid, f"{mid}/visual.onnx"))
        names = labels()
        makes = sorted({make_of(n) for n in names})
        key = hashlib.md5(("\n".join(names) + "|" + "|".join(TEMPLATES + MAKE_TEMPLATES) + mid).encode()).hexdigest()
        cache = CACHE_DIR / f"text_{key}.npz"
        if cache.exists():
            z = np.load(cache)
            text_emb, make_emb = z["models"], z["makes"]
        else:
            textual = make_session(library.model_path(mid, f"{mid}/textual.onnx"))
            tok = SimpleTokenizer()
            text_emb = _encode_texts(textual, tok, names, TEMPLATES)
            make_emb = _encode_texts(textual, tok, makes, MAKE_TEMPLATES)
            np.savez(cache, models=text_emb, makes=make_emb)
            del textual
        _state.clear()
        _state.update(mid=mid, visual=visual, names=names, text=text_emb, makes=makes, make_text=make_emb,
                      labels_mtime=LABELS_FILE.stat().st_mtime)
        return _state


# ---------------------------------------------------------------- memory of confirmed names

def _memory_file() -> Path:
    return MEMORY_DIR / f"{model_id()}.npz"


def remember(name: str, embeddings: list[np.ndarray]) -> None:
    """Store embeddings of photos the user confirmed as `name` (few-shot learning)."""
    name = name.strip()
    if not name or not embeddings:
        return
    with _lock:
        f = _memory_file()
        names, embs = [], np.zeros((0, len(embeddings[0])), np.float32)
        if f.exists():
            z = np.load(f, allow_pickle=False)
            names, embs = list(z["names"]), z["embs"]
        new = np.stack(embeddings).astype(np.float32)
        names += [name] * len(new)
        embs = np.concatenate([embs, new])[-5000:]
        names = names[-5000:]
        np.savez(f, names=np.array(names), embs=embs)


def forget_all() -> None:
    for f in MEMORY_DIR.glob("*.npz"):
        f.unlink()


def _memory_matches(e: np.ndarray) -> list[dict]:
    f = _memory_file()
    if not f.exists():
        return []
    z = np.load(f, allow_pickle=False)
    if not len(z["names"]):
        return []
    sims = z["embs"] @ e
    best: dict[str, float] = {}
    for n, sim in zip(z["names"].tolist(), sims.tolist()):
        best[n] = max(best.get(n, -1.0), sim)
    return [{"name": n, "similarity": round(v, 4)} for n, v in sorted(best.items(), key=lambda kv: -kv[1])[:3]]


def _prep(cutout: Image.Image) -> np.ndarray:
    """Car on a neutral grey square (no background clutter), CLIP-normalised."""
    im = cutout.convert("RGBA")
    side = int(max(im.size) * 1.05)
    sq = Image.new("RGBA", (side, side), (200, 200, 200, 255))
    sq.alpha_composite(im, ((side - im.width) // 2, (side - im.height) // 2))
    x = np.asarray(sq.convert("RGB").resize((224, 224), Image.BICUBIC), np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


def image_embedding(cutout: Image.Image) -> np.ndarray:
    return _embed(_prep(cutout))


def picture_embedding(im: Image.Image) -> np.ndarray:
    """Embedding of a square picture as it is (a part of a photo)."""
    x = np.asarray(im.convert("RGB").resize((224, 224), Image.BICUBIC), np.float32) / 255.0
    return _embed(((x - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32))


def _embed(x: np.ndarray) -> np.ndarray:
    sess = _load()["visual"]
    e = sess.run(None, {sess.get_inputs()[0].name: x})[0][0].astype(np.float32)
    return e / np.linalg.norm(e)


def classify(embeddings: list[np.ndarray], top: int = 5) -> dict:
    """Average one or more photo embeddings of the same car and rank the labels.

    1. Photos the user already confirmed (memory) win when they are very similar.
    2. Otherwise CLIP zero-shot: model score x make score (the make is easier to
       recognise from badges and grille shapes, so it steers the model guess).
    """
    st = _load()
    e = np.mean(embeddings, axis=0)
    e /= np.linalg.norm(e)

    def softmax(logits):
        p = np.exp(logits - logits.max())
        return p / p.sum()

    p_make = softmax(100.0 * st["make_text"] @ e)
    make_p = dict(zip(st["makes"], p_make.tolist()))
    p_model = softmax(100.0 * st["text"] @ e)
    combined = np.array([pm * make_p[make_of(n)] for n, pm in zip(st["names"], p_model)])
    combined /= combined.sum()
    order = np.argsort(-combined)[:top]
    candidates = [{"name": st["names"][i], "score": round(float(combined[i]), 4), "source": "ai"} for i in order]

    memory = _memory_matches(e)
    if memory and memory[0]["similarity"] >= MEMORY_MATCH:
        m = memory[0]
        candidates = [{"name": m["name"], "score": round(min(0.99, (m["similarity"] - 0.5) * 2), 4),
                       "source": "memory"}] + [c for c in candidates if c["name"] != m["name"]][:top - 1]
    best_make = max(make_p, key=make_p.get)
    return {
        "model": st["mid"],
        "candidates": candidates,
        "make": best_make, "make_score": round(make_p[best_make], 4),
        "memory": memory,
        "warning": WARNING,
    }


# ---------------------------------------------------------------- paint colour

PAINT_COLOURS = ["black", "dark grey", "grey", "silver", "white", "pearl white", "beige", "brown", "dark brown",
                 "red", "dark red", "orange", "yellow", "gold", "green", "dark green", "blue", "dark blue",
                 "light blue", "purple"]
PAINT_TEMPLATES = ["a photo of a {} car.", "a {} car parked outside.", "a car with {} paint."]
# typical paint of each colour name, for the clay model that guides AI Generate
PAINT_RGB = {"black": (22, 23, 25), "dark grey": (60, 62, 66), "grey": (110, 113, 117), "silver": (178, 181, 185),
             "white": (236, 237, 238), "pearl white": (232, 230, 224), "beige": (200, 185, 160),
             "brown": (110, 75, 50), "dark brown": (65, 45, 35), "red": (190, 25, 30), "dark red": (120, 15, 25),
             "orange": (225, 110, 25), "yellow": (235, 200, 30), "gold": (190, 160, 90), "green": (40, 140, 60),
             "dark green": (25, 70, 40), "blue": (30, 80, 180), "dark blue": (20, 35, 90),
             "light blue": (120, 170, 220), "purple": (100, 40, 130)}


def text_embeddings(kind: str, words: list[str], templates: list[str]) -> np.ndarray:
    """One embedding per word; the texts are encoded once and cached."""
    st = _load()
    if f"{kind}_text" not in st:
        key = hashlib.md5(("|".join(words + templates) + st["mid"]).encode()).hexdigest()
        cache = CACHE_DIR / f"{kind}_{key}.npy"
        if cache.exists():
            st[f"{kind}_text"] = np.load(cache)
        else:
            from .segment import make_session
            textual = make_session(library.model_path(st["mid"], f"{st['mid']}/textual.onnx"))
            st[f"{kind}_text"] = _encode_texts(textual, SimpleTokenizer(), words, templates)
            np.save(cache, st[f"{kind}_text"])
    return st[f"{kind}_text"]


def _zero_shot(kind: str, words: list[str], templates: list[str], embedding: np.ndarray) -> np.ndarray:
    """How well each word describes the photo (sums to 1)."""
    logits = 100.0 * text_embeddings(kind, words, templates) @ embedding
    p = np.exp(logits - logits.max())
    return p / p.sum()


def paint_colour(embedding: np.ndarray) -> dict:
    """Zero-shot paint colour of the car (CLIP looks past reflections and shadows, which
    pixel statistics can't). Returns {colour, score, scores}."""
    p = _zero_shot("paint", PAINT_COLOURS, PAINT_TEMPLATES, embedding)
    i = int(p.argmax())
    return {"colour": PAINT_COLOURS[i], "score": float(p[i]),
            "scores": {c: round(float(v), 3) for c, v in sorted(zip(PAINT_COLOURS, p), key=lambda x: -x[1])}}


# body shapes of clay.BODIES, in words CLIP knows
BODY_WORDS = {"sedan": "sedan", "coupe": "two-door sports coupe", "hatchback": "hatchback", "wagon": "station wagon",
              "suv": "SUV", "city": "tiny city car", "van": "minivan", "pickup": "pickup truck"}


def body_shape(embedding: np.ndarray) -> str:
    """Body shape seen in the photo, for cars whose name does not tell it."""
    p = _zero_shot("body", list(BODY_WORDS.values()), ["a photo of a {}.", "a {} parked outside."], embedding)
    return list(BODY_WORDS)[int(p.argmax())]


SURE = 0.85      # names the AI is less sure of than this are often wrong (12 of 21 test photos were right)

FRONT = ["a photo of the front of a car.", "a car facing the camera.", "a car with its headlights and grille visible.",
         "a car from the front three-quarter angle."]
REAR = ["a photo of the rear of a car.", "a car facing away from the camera.",
        "a car with its tail lights and rear window visible.", "a car from the rear three-quarter angle."]


def front_view(embedding: np.ndarray) -> bool:
    """Whether the photo shows the front of the car, not its back."""
    t = text_embeddings("view", FRONT + REAR, ["{}"])
    f, r = (m / np.linalg.norm(m) for m in (t[:len(FRONT)].mean(0), t[len(FRONT):].mean(0)))
    return float(100.0 * (r - f) @ embedding) < 0.35


def colour_in_text(text: str) -> str:
    """The paint colour named in a description such as "red 2021 Hyundai Tucson", or ''."""
    import re
    t = " " + re.sub(r"[^a-z]+", " ", (text or "").lower().replace("gray", "grey")) + " "
    for c in sorted(PAINT_COLOURS, key=len, reverse=True):   # "dark red" before "red"
        if f" {c} " in t:
            return c
    return ""


def embedding_dim() -> int:
    """Length of the embeddings the current identification model makes (512 for B/16, 768 for L/14)."""
    return int(_load()["text"].shape[1])
