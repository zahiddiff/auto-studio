"""AI Complete: draw the missing part of a car that is cut off by the photo edge
(close-ups, bad angles, listing screenshots).

The photo is extended on the cut-off sides and Stable Diffusion inpainting
(Realistic Vision V5.1 inpainting, SD 1.5) draws the rest of the car and some
surroundings there. The real photo is kept pixel-for-pixel; only the missing area is
AI-drawn. The result is cut out again, so the whole car can stand in the studio.

AI-drawn car parts are invented: the app labels such pictures "AI-completed" so the
dealer checks them before publishing.
"""
from __future__ import annotations

import threading

import numpy as np
from PIL import Image, ImageFilter

from . import library, relight

ITEM_ID = "inpaint"
UNET_FILE = "inpaint/rv51_inpaint_fp16.safetensors"

# one fixed prompt for every car (the model sees the car itself in the photo)
PROMPT = ("professional photo of a whole car, the entire car is visible with all four wheels on the ground, "
          "realistic car body, sharp focus, high quality, detailed")
NEG_PROMPT = ("cropped, cut off, deformed car, distorted, extra wheels, missing wheels, melted, blurry, "
              "lowres, text, watermark, logo, cartoon, drawing, people, hanging parts, tow hook, cables, objects under the car")

_lock = threading.Lock()
_pipes: dict = {}


def status() -> dict:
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
        note = "Download the 'AI Complete' model in the Download Library."
    elif relight.device_name() == "cpu":
        note = "No supported graphics card found: completing a car takes about 2-4 minutes on the CPU."
    return {"ready": ready, "note": note}


def _load():
    with _lock:
        if _pipes:
            return _pipes
        import torch
        from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, StableDiffusionInpaintPipeline, UNet2DConditionModel
        from diffusers.loaders.single_file_utils import convert_ldm_unet_checkpoint
        from safetensors.torch import load_file
        from transformers import CLIPTextModel, CLIPTokenizer

        base = library.MODELS_DIR / relight.BASE_DIR
        dev = relight.device_name()
        dtype = torch.float16 if dev == "cuda" else torch.float32
        tokenizer = CLIPTokenizer.from_pretrained(base / "tokenizer")
        text_encoder = CLIPTextModel.from_pretrained(base / "text_encoder", torch_dtype=dtype)
        vae = AutoencoderKL.from_pretrained(base / "vae", torch_dtype=dtype)

        # the inpainting UNet ships as one original-format checkpoint: convert its UNet part
        cfg = dict(UNet2DConditionModel.load_config(base / "unet"))
        cfg["in_channels"] = 9  # latents + mask + masked-image latents
        ckpt = load_file(str(library.MODELS_DIR / UNET_FILE))
        unet_sd = convert_ldm_unet_checkpoint(ckpt, cfg)
        del ckpt
        unet = UNet2DConditionModel.from_config(cfg)
        missing, unexpected = unet.load_state_dict(unet_sd, strict=False)
        if missing:
            raise RuntimeError(f"AI Complete model is incomplete ({len(missing)} weights missing)")
        del unet_sd
        unet = unet.to(dtype)

        scheduler = DPMSolverMultistepScheduler(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
                                                beta_schedule="scaled_linear", algorithm_type="dpmsolver++",
                                                use_karras_sigmas=True, steps_offset=1)
        pipe = StableDiffusionInpaintPipeline(vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, unet=unet,
                                              scheduler=scheduler, safety_checker=None, feature_extractor=None,
                                              requires_safety_checker=False)
        pipe = pipe.to(dev)
        if dev == "cuda":
            try:
                pipe.enable_attention_slicing()
            except Exception:
                pass
        _pipes.update(pipe=pipe, torch=torch, dev=dev)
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


def _fit8(w: float, h: float, long_side: int) -> tuple[int, int]:
    k = long_side / max(w, h)
    return max(64, int(round(w * k / 8)) * 8), max(64, int(round(h * k / 8)) * 8)


def plan(mask: Image.Image, sides: str) -> tuple[int, int, int, int]:
    """How many pixels to add on the left, top, right and bottom so the whole car fits."""
    a = np.asarray(mask, np.float32) / 255.0
    ys, xs = np.nonzero(a > 0.5)
    if not len(xs):
        return 0, 0, 0, 0
    cw, ch = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    both = "l" in sides and "r" in sides
    side_add = int(cw * (0.30 if both else 0.45))
    left = side_add if "l" in sides else 0
    right = side_add if "r" in sides else 0
    bottom = int(ch * 0.35) if "b" in sides else 0
    top = int(ch * 0.15) if "t" in sides else 0
    return left, top, right, bottom


def complete(photo: Image.Image, mask: Image.Image, sides: str, prompt: str = "",
             steps: int = 30, seed: int = 7, progress=None) -> Image.Image | None:
    """Return the photo extended on the cut-off `sides` with the rest of the car drawn in,
    or None when nothing is cut off."""
    left, top, right, bottom = plan(mask, sides)
    if not (left or top or right or bottom):
        return None
    W, H = photo.size
    EW, EH = W + left + right, H + top + bottom

    # work area: the car's region plus the new strips (keeps the car big in the AI's view)
    a = np.asarray(mask, np.float32) / 255.0
    ys, xs = np.nonzero(a > 0.5)
    pad_x, pad_y = int((xs.max() - xs.min()) * 0.08), int((ys.max() - ys.min()) * 0.08)
    x0 = 0 if "l" in sides else max(0, xs.min() - pad_x) + left
    x1 = EW if "r" in sides else min(W, xs.max() + pad_x) + left
    y0 = 0 if "t" in sides else max(0, ys.min() - pad_y) + top
    y1 = EH if "b" in sides else min(H, ys.max() + pad_y) + top

    big = Image.new("RGB", (EW, EH))
    # start the new strips from stretched edge colours (the inpainting model replaces them)
    arr = np.asarray(photo.convert("RGB"))
    ext = np.pad(arr, ((top, bottom), (left, right), (0, 0)), mode="edge")
    big = Image.fromarray(ext).filter(ImageFilter.GaussianBlur(8))
    big.paste(photo.convert("RGB"), (left, top))

    hole = np.ones((EH, EW), np.float32)
    hole[top:top + H, left:left + W] = 0.0
    # let the AI blend a thin seam into the real photo along the cut edges
    seam = max(6, int(min(W, H) * 0.02))
    if "l" in sides:
        hole[top:top + H, left:left + seam] = 1.0
    if "r" in sides:
        hole[top:top + H, left + W - seam:left + W] = 1.0
    if "t" in sides:
        hole[top:top + seam, left:left + W] = 1.0
    if "b" in sides:
        hole[top + H - seam:top + H, left:left + W] = 1.0
    hole_im = Image.fromarray((hole * 255).astype(np.uint8))

    crop_box = (x0, y0, x1, y1)
    work, work_hole = big.crop(crop_box), hole_im.crop(crop_box)
    gw, gh = _fit8(work.width, work.height, 768 if max(work.size) > 600 else 640)

    p = _load()
    pipe, torch = p["pipe"], p["torch"]
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def on_step(pipe_, i, t, kw):
        if progress:
            progress(min(0.98, (i + 1) / steps))
        return kw

    out = pipe(prompt=prompt or PROMPT, negative_prompt=NEG_PROMPT,
               image=work.resize((gw, gh), Image.LANCZOS), mask_image=work_hole.resize((gw, gh), Image.NEAREST),
               width=gw, height=gh, num_inference_steps=steps, guidance_scale=6.5, strength=1.0,
               generator=gen, callback_on_step_end=on_step).images[0]
    gen_full = out.resize(work.size, Image.LANCZOS)

    # paste: AI only inside the hole (feathered), the real photo everywhere else at full resolution
    soft = np.asarray(work_hole.filter(ImageFilter.GaussianBlur(max(2, seam // 2))), np.float32) / 255.0
    # inside the real photo: feathered seam only; outside it: fully AI
    real_area = np.zeros((EH, EW), bool)
    real_area[top:top + H, left:left + W] = True
    wgt = np.where(real_area[y0:y1, x0:x1], soft, 1.0)[..., None]
    w_arr = np.asarray(work, np.float32)
    g_arr = np.asarray(gen_full, np.float32)
    mix = w_arr * (1 - wgt) + g_arr * wgt
    big.paste(Image.fromarray(np.clip(mix, 0, 255).astype(np.uint8)), (x0, y0))
    if progress:
        progress(1.0)
    return big.crop(crop_box)
