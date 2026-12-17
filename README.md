# Auto Studio

**Turn ordinary car photos into professional showroom studio pictures automatically, on your own PC.**

Built for car dealerships: instead of driving every car to a photo studio, import the photos you already
have (hundreds or thousands at once). Auto Studio cuts each car out, places it on a turntable in a bright studio
with **your dealership's logo on the wall**, adds realistic floor shadows and reflections, optionally covers the
number plate with your badge, and exports the pictures named by car.

## Features

- **Download Library on first start.** The app downloads the AI models it needs (with progress, resume and
  checksum check), then works fully offline.
- **Studio generator.** Wall, floor, turntable, contact shadows and reflection. Four presets (classic, bright,
  dark, warm) plus custom colours, sizes (16:10, 4:3, 16:9, 1:1, 5:3) and car position.
- **Your logo.** Upload a PNG logo or type a text logo (name + tagline, your colours) and place it on the wall.
  Optional watermark.
- **Number-plate cover.** Drag a box over the plate and it becomes a badge with your name or logo.
- **Batch processing.** Drag & drop, or import a whole folder. A background queue processes everything,
  and finished cut-outs are cached so changing the studio style re-renders in under a second per photo.
- **Car identification and renaming.** The AI suggests make and model. Rename one photo or many at once, and
  exports are named `Hyundai_Grandeur_2023_01.jpg`, … ⚠ *The app warns that AI names can be wrong; always check.*
  Every name you confirm is remembered, so the app recognises your stock better over time (including models
  newer than the AI's training data).
- **Honest pictures.** The car's own pixels are never repainted by a generative model, so scratches, trims and
  colours stay exactly as they are. Only the background is replaced.

## AI models used

| Purpose | Model | Size | License |
|---|---|---|---|
| Background removal (default, low memory) | **ISNet general-use** (DIS) | 179 MB | Apache-2.0 |
| Background removal (best quality, optional) | **BiRefNet General** (epoch 244) | 973 MB | MIT |
| Background removal (faster, optional) | **BiRefNet Lite** (Swin-Tiny) | 224 MB | MIT |
| Car identification | **OpenAI CLIP ViT-B/16** (zero-shot) | 599 MB | MIT |
| Car identification (more accurate, optional) | **OpenAI CLIP ViT-L/14** | 1.7 GB | MIT |

All models run through **ONNX Runtime** (CPU by default; GPU with the optional plugin). The studio scene itself
is rendered by the app (no image-generation model), which keeps every picture consistent across your whole stock,
like a real studio.

## PC requirements

| | Minimum | Recommended |
|---|---|---|
| OS | Windows 10/11 64-bit, macOS 12+, or Ubuntu 20.04+ | Windows 11 |
| CPU | 4 cores (Intel i5 8th gen / Ryzen 5 2600) | 6+ cores |
| RAM | **8 GB** (uses ISNet) | **16 GB** (BiRefNet General, best edges) |
| GPU | not needed | Any DirectX 12 GPU (NVIDIA / AMD / Intel) on Windows, or NVIDIA with CUDA 12 on Linux, 4 GB+ VRAM |
| Disk | 3 GB free + space for photos | 6 GB free (all optional models) + SSD |
| Software | Python 3.10–3.13 | |
| Internet | only for the first download of the models | |

Measured speed per photo on a 4-core CPU: ISNet ≈ 1.5 s, BiRefNet Lite ≈ 10 s, BiRefNet General ≈ 17 s (peak RAM
about 1 GB, 7.5 GB and 9 GB). Placing a cut-out in the studio takes about 0.5 s. With the GPU plugin,
BiRefNet usually takes under 1 s. 1,000 photos take about 30 min with ISNet on CPU, or roughly 5 hours with BiRefNet
General on CPU (fine overnight).

## Install & run

**Windows**
1. Install Python 3.10+ from python.org and tick **"Add python.exe to PATH"**.
2. Download this repository (Code → Download ZIP) and unzip it.
3. Double-click **`install.bat`** (one time), then **`run.bat`**. The app opens in your browser.

**macOS / Linux**
```bash
./install.sh   # one time
./run.sh       # opens http://127.0.0.1:7865
```

On first start, the **Download Library** opens: click **Download all required** (about 780 MB). Optional upgrades
(BiRefNet, CLIP ViT-L/14, GPU plugin) can be added later from the same screen.

All data (models, photos, results, exports) lives in the `data/` folder next to the app. Set the
`AUTOSTUDIO_DATA` environment variable to move it. The list of car names the AI can choose from is
`data/car_labels.txt`; add any model you sell.

## How to use

1. **Studio settings:** pick a style, type or upload your logo, set the plate-badge colour. The live preview
   shows the result.
2. **Photos:** add photos or import a folder. They are processed automatically.
3. Select photos of one car → **Identify as one car** → check the suggestion → **Rename…**
4. Click a photo to fine-tune size and position, draw a plate cover, or download it.
5. **Export:** all finished pictures are saved to a folder named by car, plus a ZIP.

## Tips for the best results

- Shoot the whole car, with nothing in front of it, in daylight or even light. Avoid harsh midday sun.
- Shoot at about headlight height, like a studio camera.
- Keep the same angles for every car (front 3/4, side, rear 3/4, front, rear) for a consistent listing.

## Project layout

```
autostudio/
  server.py      local web server (FastAPI), REST API for the UI
  library.py     Download Library: model downloads, GPU plugin install
  segment.py     background removal (BiRefNet / ISNet, ONNX)
  studio.py      studio scene renderer and compositing (shadows, reflection, logo, plate badge)
  identify.py    car identification (CLIP zero-shot + memory of confirmed names)
  workspace.py   photo list, background job queue, export
  static/        the user interface (HTML/CSS/JS)
  manifest.json  list of downloadable models and plugins (URLs, sizes, MD5)
```

## Credits

BiRefNet (Zheng Peng et al., MIT) · DIS / ISNet (Xuebin Qin et al., Apache-2.0) · OpenAI CLIP (MIT) ·
ONNX model conversions hosted by the rembg and clip-as-service projects.
