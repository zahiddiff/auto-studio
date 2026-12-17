"""AI Studio Lighting: re-lights the car as if photographed in a studio (IC-Light).

IC-Light (lllyasviel, foreground-conditioned "fc" model) on a Stable Diffusion 1.5
base (Realistic Vision 5.1). It removes street shadows, colour casts and
reflections of trees/buildings and replaces them with soft studio light.

The AI starts from the colour-corrected real car at half strength, so it changes
the light but keeps the paint colour and the car's shape. Afterwards only smooth
whole-car corrections are applied (paint brightness and colour matched to the real
car, a touch of the photo's finest detail); the clean studio look stays.

Needs the optional "AI Studio Lighting" plugin (PyTorch + diffusers) and model.
Runs on NVIDIA (CUDA), Apple Silicon (MPS) or, very slowly, on the CPU.
"""
from __future__ import annotations

import threading

import numpy as np
from PIL import Image, ImageFilter

from . import library

ITEM_ID = "iclight"
METHOD = "m4"  # bump when the relighting method changes: cached results are then redone
BASE_DIR = "iclight/base"
FC_FILE = "iclight/iclight_sd15_fc.safetensors"

PROMPT = ("a car in a bright professional car photo studio, soft white studio lighting, large softbox "
          "reflections on glossy paint, clean, sharp, high quality, best quality")
NEG_PROMPT = "lowres, worst quality, blurry, dark, shadows of trees, street, night, colour cast, deformed"

_lock = threading.Lock()
_pipes: dict = {}


def deps_installed() -> bool:
    try:
        import diffusers  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except Exception:
        return False


def device_name() -> str:
    try:
        import torch
    except Exception:
        return "none"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def gpu_info() -> dict:
    """What the PC can do, for the UI."""
    info = {"deps": deps_installed(), "device": "none", "gpu_name": "", "vram_gb": 0.0}
    if not info["deps"]:
        return info
    import torch
    info["device"] = device_name()
    if info["device"] == "cuda":
        p = torch.cuda.get_device_properties(0)
        info["gpu_name"] = p.name
        info["vram_gb"] = round(p.total_memory / 1024 ** 3, 1)
    elif info["device"] == "mps":
        info["gpu_name"] = "Apple Silicon GPU"
    return info


def status() -> dict:
    model_ok = library.is_installed(library.get_item(ITEM_ID))
    gi = gpu_info()
    ready = gi["deps"] and model_ok
    note = ""
    if not gi["deps"]:
        note = "Install the 'AI Studio Lighting' plugin in the Download Library."
    elif not model_ok:
        note = "Download the 'IC-Light' model in the Download Library."
    elif gi["device"] == "cpu":
        note = "No supported graphics card found: AI lighting will run on the CPU (about 2 minutes per photo on Draft, 5-10 minutes on Normal)."
    elif gi["device"] == "cuda" and gi["vram_gb"] < 6:
        note = f"{gi['gpu_name']} has {gi['vram_gb']} GB of video memory; 8 GB or more is recommended."
    return {"ready": ready, **gi, "note": note}


# ---------------------------------------------------------------- pipeline

def _load():
    with _lock:
        if _pipes:
            return _pipes
        import torch
        from diffusers import (AutoencoderKL, DPMSolverMultistepScheduler, StableDiffusionImg2ImgPipeline,
                               UNet2DConditionModel)
        from safetensors.torch import load_file
        from transformers import CLIPTextModel, CLIPTokenizer

        root = library.MODELS_DIR / BASE_DIR
        dev = device_name()
        dtype = torch.float16 if dev == "cuda" else torch.float32
        tokenizer = CLIPTokenizer.from_pretrained(root / "tokenizer")
        text_encoder = CLIPTextModel.from_pretrained(root / "text_encoder", torch_dtype=dtype)
        vae = AutoencoderKL.from_pretrained(root / "vae", torch_dtype=dtype)
        unet = UNet2DConditionModel.from_pretrained(root / "unet", torch_dtype=torch.float32)

        # IC-Light: the UNet takes 4 extra input channels (the encoded foreground)
        with torch.no_grad():
            new_conv = torch.nn.Conv2d(8, unet.conv_in.out_channels, unet.conv_in.kernel_size,
                                       unet.conv_in.stride, unet.conv_in.padding)
            new_conv.weight.zero_()
            new_conv.weight[:, :4, :, :].copy_(unet.conv_in.weight)
            new_conv.bias = unet.conv_in.bias
            unet.conv_in = new_conv
        offset = load_file(str(library.MODELS_DIR / FC_FILE))
        sd = unet.state_dict()
        unet.load_state_dict({k: sd[k] + offset[k].to(sd[k].dtype) for k in sd}, strict=True)
        del offset, sd
        unet = unet.to(dtype)

        original_forward = unet.forward

        def hooked_forward(sample, timestep, encoder_hidden_states, **kwargs):
            c = kwargs["cross_attention_kwargs"]["concat_conds"].to(sample)
            c = torch.cat([c] * (sample.shape[0] // c.shape[0]), dim=0)
            kwargs["cross_attention_kwargs"] = {}
            return original_forward(torch.cat([sample, c], dim=1), timestep, encoder_hidden_states, **kwargs)

        unet.forward = hooked_forward

        scheduler = DPMSolverMultistepScheduler(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
                                                algorithm_type="sde-dpmsolver++", use_karras_sigmas=True,
                                                steps_offset=1)
        pipe = StableDiffusionImg2ImgPipeline(vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, unet=unet,
                                              scheduler=scheduler, safety_checker=None, requires_safety_checker=False,
                                              feature_extractor=None, image_encoder=None)
        pipe = pipe.to(dev)
        if dev == "cuda":
            try:
                pipe.enable_attention_slicing()
            except Exception:
                pass
        _pipes.update(pipe=pipe, torch=torch, dev=dev, dtype=dtype)
        return _pipes


def unload() -> None:
    with _lock:
        _pipes.clear()
        try:
            import gc

            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _encode_prompt(p, text: str):
    torch = p["torch"]
    pipe = p["pipe"]
    ids = pipe.tokenizer(text, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids
    with torch.no_grad():
        return pipe.text_encoder(ids.to(p["dev"]))[0]


def _to_tensor(p, img: np.ndarray):
    torch = p["torch"]
    t = torch.from_numpy(img[None].astype(np.float32) / 127.0 - 1.0).permute(0, 3, 1, 2)
    return t.to(device=p["dev"], dtype=p["dtype"])


def _encode(p, img: np.ndarray):
    vae = p["pipe"].vae
    with p["torch"].no_grad():
        return vae.encode(_to_tensor(p, img)).latent_dist.mode() * vae.config.scaling_factor


def _decode(p, latents) -> np.ndarray:
    vae = p["pipe"].vae
    with p["torch"].no_grad():
        x = vae.decode(latents.to(vae.dtype) / vae.config.scaling_factor).sample
    x = (x.movedim(1, -1)[0].float().cpu().numpy() * 127.5 + 127.5)
    return np.clip(x, 0, 255).astype(np.uint8)


def _fit(w: int, h: int, long_side: int) -> tuple[int, int]:
    k = long_side / max(w, h)
    return max(64, int(round(w * k / 64)) * 64), max(64, int(round(h * k / 64)) * 64)


def _relight_pixels(fg: np.ndarray, quality: str, seed: int, progress=None,
                    init: np.ndarray | None = None, strength: float = 0.9) -> np.ndarray:
    """fg: HxWx3 uint8 car on neutral grey. Returns the relit image (same size).
    init: optional start image (same size); default is a top-down studio light gradient."""
    p = _load()
    torch = p["torch"]
    pipe = p["pipe"]
    H, W = fg.shape[:2]
    steps, long_lo, hr_scale = {"draft": (14, 512, 1.0), "normal": (25, 640, 1.5), "best": (32, 704, 1.75)}[quality]
    w0, h0 = _fit(W, H, long_lo)
    cond = _encode_prompt(p, PROMPT)
    uncond = _encode_prompt(p, NEG_PROMPT)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # progress: pass 1 covers 0.05-span1, pass 2 the rest (its cost grows with the pixel count)
    span1 = 0.95 if hr_scale <= 1.0 else 0.05 + 0.9 / (1.0 + hr_scale ** 2)

    def run(fg_np, init_np, strength, n_steps, w, h, p0=0.05, p1=1.0):
        concat = _encode(p, fg_np)

        def on_step(pipe_, i, t, kw):
            if progress:
                progress(p0 + (p1 - p0) * (i + 1) / max(1, n_steps))
            return kw
        init = Image.fromarray(init_np).resize((w, h), Image.LANCZOS)
        out = pipe(image=init, strength=strength, prompt_embeds=cond, negative_prompt_embeds=uncond,
                   num_inference_steps=int(round(n_steps / strength)), guidance_scale=2.0, generator=gen,
                   output_type="latent", cross_attention_kwargs={"concat_conds": concat},
                   callback_on_step_end=on_step).images
        return _decode(p, out)

    # pass 1: start from a top-down studio light gradient (light from above)
    fg0 = np.asarray(Image.fromarray(fg).resize((w0, h0), Image.LANCZOS))
    if init is None:
        start = np.linspace(215, 60, h0, dtype=np.float32)[:, None, None].repeat(w0, 1).repeat(3, 2).astype(np.uint8)
    else:
        start = np.asarray(Image.fromarray(init).resize((w0, h0), Image.LANCZOS))
    if progress:
        progress(0.05)
    low = run(fg0, start, strength, steps, w0, h0, 0.05, span1)
    if hr_scale <= 1.0:
        return np.asarray(Image.fromarray(low).resize((W, H), Image.LANCZOS))
    # pass 2: higher resolution refinement
    w1, h1 = _fit(W, H, int(long_lo * hr_scale))
    fg1 = np.asarray(Image.fromarray(fg).resize((w1, h1), Image.LANCZOS))
    high = run(fg1, np.asarray(Image.fromarray(low).resize((w1, h1), Image.LANCZOS)), 0.5, steps, w1, h1, span1, 1.0)
    if progress:
        progress(1.0)
    return np.asarray(Image.fromarray(high).resize((W, H), Image.LANCZOS))


def _gauss(a: np.ndarray, r: float) -> np.ndarray:
    chans = [np.asarray(Image.fromarray(a[..., c]).filter(ImageFilter.GaussianBlur(r)), np.float32)
             for c in range(a.shape[2])]
    return np.stack(chans, -1)


def match_tones(out: np.ndarray, ref: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Remap the luminance of `out` so its 2/50/97th percentiles on mask `m` match `ref`'s.
    Colour is kept by scaling all three channels by the same gain."""
    lo = np.clip(out, 0, 255).mean(axis=2)
    lr = np.clip(ref, 0, 255).mean(axis=2)
    po = np.percentile(lo[m], [2, 50, 97])
    pr = np.percentile(lr[m], [2, 50, 97])
    pr[2] = min(max(pr[2], po[2]), 242.0)  # brighter highlights only, never blown out
    pr[0] = min(pr[0], po[0] + 6.0)        # keep deep blacks (tyres, grille)
    po = np.maximum.accumulate(po + np.array([0.0, 1.0, 2.0]))
    pr = np.maximum.accumulate(pr + np.array([0.0, 1.0, 2.0]))
    xs = np.concatenate([[0.0], po, [255.0]])
    ys = np.concatenate([[0.0], pr, [255.0]])
    if ys[-2] > 255.0:
        ys[-1] = ys[-2]
    new = np.interp(lo, xs, ys)
    gain = np.clip((new + 1.0) / (lo + 1.0), 0.6, 1.8)
    return out * gain[..., None]


def relight(photo: Image.Image, mask: Image.Image, quality: str = "normal", detail: float = 1.0,
            seed: int = 12345, progress=None, raw_cache=None) -> Image.Image:
    """Return a copy of `photo` where the car is re-lit in studio light (background unchanged)."""
    a = np.asarray(mask, np.float32) / 255.0
    ys, xs = np.nonzero(a > 0.1)
    if not len(xs):
        return photo
    W, H = photo.size
    mx, my = int((xs.max() - xs.min()) * 0.06) + 8, int((ys.max() - ys.min()) * 0.06) + 8
    x0, x1 = max(0, xs.min() - mx), min(W, xs.max() + mx + 1)
    y0, y1 = max(0, ys.min() - my), min(H, ys.max() + my + 1)
    crop = np.asarray(photo.convert("RGB"), np.float32)[y0:y1, x0:x1]
    ca = a[y0:y1, x0:x1, None]
    fg = (127 + (crop - 127) * ca).clip(0, 255).astype(np.uint8)  # car on neutral grey, as IC-Light expects

    # the raw AI result is cached, so changing only the finishing (detail etc.) is quick
    relit = None
    if raw_cache is not None and raw_cache.exists():
        try:
            im = Image.open(raw_cache)
            im.load()
            if im.size == (fg.shape[1], fg.shape[0]):
                relit = np.asarray(im.convert("RGB"), np.float32)
        except Exception:
            relit = None
    if relit is None:
        # Start from the colour-corrected real car (on a studio light gradient) at half strength:
        # the AI changes the light but keeps the paint colour. Starting from a plain gradient at
        # high strength turns dark cars white, and that can't be undone afterwards.
        from .lightfix import studio_light
        rgba = Image.fromarray(np.dstack([crop, ca[..., 0] * 255]).clip(0, 255).astype(np.uint8), "RGBA")
        ref = np.asarray(studio_light(rgba, 0.8).convert("RGB"), np.float32)
        grad = np.linspace(215, 60, crop.shape[0], dtype=np.float32)[:, None, None]
        init = (grad * (1 - ca) + ref * ca).clip(0, 255).astype(np.uint8)
        relit = _relight_pixels(fg, quality, seed, progress, init=init, strength=0.5).astype(np.float32)
        if raw_cache is not None:
            Image.fromarray(np.clip(relit, 0, 255).astype(np.uint8)).save(raw_cache)

    out = finish(crop, ca, relit, detail)
    full = np.asarray(photo.convert("RGB"), np.float32).copy()
    region = full[y0:y1, x0:x1]
    full[y0:y1, x0:x1] = region * (1 - ca) + out * ca
    return Image.fromarray(full.astype(np.uint8), "RGB")


def _chroma(img: np.ndarray) -> np.ndarray:
    return img / (img.mean(axis=2, keepdims=True) + 1.0)


def finish(crop: np.ndarray, ca: np.ndarray, relit: np.ndarray, detail: float = 1.0) -> np.ndarray:
    """Trust the AI image (clean studio light and gloss); fix only what it gets wrong, with
    smooth whole-car corrections: paint brightness, paint colour, and a touch of real sharpness."""
    from .lightfix import studio_light
    rgba = Image.fromarray(np.dstack([crop, ca[..., 0] * 255]).clip(0, 255).astype(np.uint8), "RGBA")
    ref = np.asarray(studio_light(rgba, 0.8).convert("RGB"), np.float32)
    m = ca[..., 0] > 0.6
    out = np.clip(relit, 0, 255).astype(np.float32)
    if m.sum() < 200:
        return out

    # 1. sharpness: only the finest real detail (text, badge edges, panel gaps); too fine to
    #    carry leaf shadows or reflections, and only where the AI image has structure there too
    r = max(1.0, max(crop.shape[:2]) / 900.0)
    lum_o = crop.mean(axis=2, keepdims=True)
    ratio = np.clip((lum_o + 10) / (_gauss(np.clip(lum_o, 0, 255).astype(np.uint8), r) + 10), 0.7, 1.4)
    l_ai = out.mean(axis=2, keepdims=True)
    hf_ai = np.abs(l_ai - _gauss(l_ai.astype(np.uint8), r))
    w = np.clip((_gauss(np.clip(hf_ai * 8, 0, 255).astype(np.uint8), 2 * r) / 8.0 - 0.5) / 2.5, 0.0, 1.0)
    out = out * (1 + (ratio - 1) * w * 0.5 * detail)

    # 2. paint colour: the AI tends to whiten paint. Shift the AI's paint colour to the real one
    #    on the paint (pixels that are paint-coloured in the real photo), smoothly.
    ref_s = _gauss(np.clip(ref, 0, 255).astype(np.uint8), 2.0)
    mx, mn = ref_s.max(axis=2, keepdims=True), ref_s.min(axis=2, keepdims=True)
    sat = ((mx - mn) / (mx + 40.0))[..., 0]
    c_ref = _chroma(ref_s) - 1.0
    c_out = _chroma(_gauss(np.clip(out, 0, 255).astype(np.uint8), 2.0)) - 1.0
    colourful = m & (sat > 0.18)
    if colourful.sum() > 0.25 * m.sum():  # coloured paint (gold, red, blue ...)
        p_real = np.median(c_ref[colourful], axis=0)
        p_ai = np.median(c_out[colourful], axis=0)
        cos = (c_ref * p_real).sum(axis=2) / (np.linalg.norm(c_ref, axis=2) * (np.linalg.norm(p_real) + 1e-6) + 1e-6)
        w_paint = np.clip((cos - 0.4) / 0.4, 0, 1) * np.clip((sat - 0.08) / 0.12, 0, 1) * m
        w_paint = _gauss((w_paint[..., None] * 255).astype(np.uint8), 4.0) / 255.0
        lum = out.mean(axis=2, keepdims=True)
        out = out + lum * (p_real - p_ai)[None, None, :] * w_paint
    else:  # silver / white / grey / black paint: neutral, no tinted reflections
        lum = out.mean(axis=2, keepdims=True)
        c = _chroma(out) - 1.0
        keep = np.clip((sat[..., None] - 0.25) / 0.15, 0, 1)  # lights, badges, red trim keep colour
        keep = _gauss((keep * 255).astype(np.uint8), 2.0) / 255.0
        out = lum * (1 + c * (0.35 + 0.65 * keep))

    # 3. paint brightness: whole-car tone curve to the real car's dark/mid/bright levels
    out = 0.5 * out + 0.5 * match_tones(out, ref, m)  # halfway: keep the AI's clean studio look

    # 4. neutral balance for grey surfaces
    o = np.clip(out, 0, 255)
    omx, omn = o.max(axis=2), o.min(axis=2)
    neutral = m & ((omx - omn) / (omx + 40.0) < 0.12) & (omx > 40) & (omx < 245)
    if neutral.sum() > 300:
        med = np.array([np.median(o[..., c][neutral]) for c in range(3)]) + 1e-3
        out = out * np.clip(med.mean() / med, 0.9, 1.1)[None, None, :]
    return np.clip(out, 0, 255)
