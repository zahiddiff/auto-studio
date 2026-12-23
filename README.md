# Auto Studio

![Warning: AI pictures can be wrong. They are not photos of the real car. Check every picture before you use it.](docs/ai-warning.svg)

> [!CAUTION]
> **The pictures are made by AI and can be wrong.** The car in the picture can have the wrong colour, model year,
> wheels, lights, badges or trim, parts can look broken, and damage on the real car may not show.
> The car names the AI suggests are often wrong too.
>
> **Check every picture and name before you use it.** In a car listing, say that the picture is made by AI and show
> the real photos as well.

**Turn ordinary car photos into professional showroom studio pictures automatically, on your own PC.**

Built for car dealerships: instead of driving every car to a photo studio, import the photos you already
have (hundreds or thousands at once). Auto Studio cuts each car out, places it on a turntable in a bright studio
with **your dealership's logo on the wall**, adds realistic floor shadows and reflections, optionally covers the
number plate with your badge, and exports the pictures named by car.

## Features

- **Download Library on first start.** The app downloads the AI models it needs (with progress, resume and
  checksum check), then works fully offline.
- **Studio generator.** Wall, floor, turntable, contact shadows and reflection. Nine ready-made designs, each a
  name design on the wall with a studio lighting (Classic, Bright minimal, Showroom sign, Spotlight, Warm emblem,
  Cool underline, Evening neon, 3D sign, Clean white). Six lightings: soft, bright, warm, cool daylight, spotlight,
  dramatic; with AI Generate the AI paints the studio in that light. Plus custom colours, sizes (16:10, 4:3, 16:9,
  1:1, 5:3) and car position.
- **Studio editor.** In the live preview, drag the logo, the watermark, the wall / floor line and the turntable
  with the mouse; drag a corner dot to resize the logo or watermark.
- **Your logo, many designs.** Upload a PNG logo, or type your dealership name and pick a design: Script,
  Underline, Box, Outline, Neon, Emblem or Minimal, with 10 fonts. Print it on the wall or mount it as a 3D sign.
- **Optional watermark with its own designs.** Pill, Text, Outline, Name + contact, Logo or faint Diagonal; any
  corner or anywhere you drag it; a second line for a phone number or website; own font, size and opacity.
- **Number-plate badge.** On AI pictures the dealer's badge is put on the number plate in perspective.
- **AI Generate: the whole picture painted by AI.** With the AI models installed (on by default). Three kinds of picture:
  - **New AI car** (default): the AI draws a brand-new studio photograph of the same model and colour. When the photo
    shows the front of the car, the AI draws over that car, so its shape, lights and grille follow the real one even
    if the suggested name is wrong. A car seen from behind, straight from the side, cut off or very small is drawn
    from its name instead, at the front three-quarter angle like Encar, on a 3-D clay model of the right body shape
    (sedan, coupe, hatchback, wagon, SUV, city car, van, pickup). Turn off "Follow the car in the photo" in Studio
    settings to draw every car that way. **This is not a photo of the actual car**: condition, wheels, trim and
    badges can differ, and the newest models can get the lights or grille of another version. These pictures are
    marked **"AI picture · not the real car"**; tell customers they are illustrations and show the real photos too.
  - **Your real car, AI-drawn studio room**: the AI repaints the actual car (same shape, angle and colour) in a
    studio room it draws.
  - **Your real car, fixed studio**: the AI repaints the actual car on the app's fixed studio.

  Your logo and watermark are added sharp afterwards. **↻ Try another AI version** in the editor gives a different
  result. One fixed prompt for all cars, editable in Studio settings.
- **Bad roadside photos fixed.** Every car is colour-balanced and evenly lit like in a studio (shadows from trees,
  orange street light and dark photos are corrected). Optional **AI Studio Lighting** (IC-Light) re-lights the
  car with soft studio top light for the most realistic result.
- **Odd angles and cut-off cars.** Straighten slider (±20°), mirror, size and position per photo. When part of
  the car is outside the photo (close-ups, listing screenshots), **AI Complete** draws the missing part so the
  whole car stands in the studio. Those pictures are marked **"AI-completed · check"**: the drawn part is invented
  by the AI, so check it before publishing. If something looks wrong, press **↻ Try another AI version** in the
  editor (the AI starts again from a different random point), or switch AI Complete off for that photo. Without AI Complete, a cut-off car
  runs out of the picture on that side instead of ending in a hard edge.
- **Full AI by default.** When the AI models are installed, every photo gets AI Studio Lighting and every
  cut-off car gets AI Complete, with one fixed prompt for all cars (editable in Studio settings). You can limit
  AI lighting to badly lit photos only (dark or street-light colour), or switch AI off per photo.
- **Number-plate cover.** Drag a box over the plate and it becomes a badge with your name or logo.
- **Bulk "Generate all".** Drag & drop, or import a whole folder, then press **Generate all**. A progress bar shows
  how many are done and the time left. Cut-outs and AI lighting are cached, so changing the studio style or logo
  re-renders in under a second per photo.
- **Car identification and renaming.** The AI suggests make and model. Rename one photo or many at once, and
  exports are named `Hyundai_Grandeur_2023_01.jpg`, … ⚠ *The app warns that AI names can be wrong; always check.*
  Every name you confirm is remembered, so the app recognises your stock better over time (including models
  newer than the AI's training data).
- **Honest pictures.** Without AI lighting the car's own pixels are only colour- and light-corrected, never
  repainted. With AI lighting on, the new light comes from the AI but every fine detail (scratches, badges, trims)
  and the paint colour are copied back from your original photo.

## AI models used

| Purpose | Model | Size | License |
|---|---|---|---|
| Background removal (default, low memory) | **ISNet general-use** (DIS) | 179 MB | Apache-2.0 |
| Background removal (best quality, optional) | **BiRefNet General** (epoch 244) | 973 MB | MIT |
| Background removal (faster, optional) | **BiRefNet Lite** (Swin-Tiny) | 224 MB | MIT |
| Car identification | **OpenAI CLIP ViT-B/16** (zero-shot) | 599 MB | MIT |
| Car identification (more accurate, optional) | **OpenAI CLIP ViT-L/14** | 1.7 GB | MIT |
| AI Studio Lighting (optional) | **IC-Light fc** (lllyasviel) on **Realistic Vision V5.1** (Stable Diffusion 1.5) | 3.85 GB | Apache-2.0 / CreativeML OpenRAIL-M |
| AI Complete (optional) | **Realistic Vision V5.1 inpainting** (Stable Diffusion 1.5) | 2.1 GB | CreativeML OpenRAIL-M |
| AI Generate (optional) | **ControlNet 1.1 Canny** (lllyasviel) with **Realistic Vision V5.1** | 0.72 GB (+ IC-Light download for the base) | OpenRAIL / CreativeML OpenRAIL-M |
| AI Generate: looks at your photo of the car (optional) | **IP-Adapter Plus** for Stable Diffusion 1.5 (h94) | 2.6 GB | Apache-2.0 |

Background removal and identification run through **ONNX Runtime** (CPU by default; GPU with the optional plugin).
AI Studio Lighting runs through PyTorch + diffusers (the "AI lighting" plugin, about 2.5 GB, installed from the
Download Library). The empty studio is rendered by the app, so the wall, turntable and logo are the same in every
picture, like a real studio; with AI Generate on, the car and everything around it is painted by Stable Diffusion.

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

**With the AI features** (AI Generate, AI Studio Lighting and AI Complete, optional but on by default once installed):

| | Minimum | Recommended |
|---|---|---|
| GPU | NVIDIA, 6 GB VRAM (GTX 1660 / RTX 2060) | NVIDIA RTX 3060 12 GB or better |
| RAM | 16 GB | 16–32 GB |
| Disk | 20 GB free (everything) + space for photos | SSD |
| Speed (estimated, not yet measured on a GPU) | about 15–30 s per photo | about 5–15 s per photo |

Without an NVIDIA GPU, the AI also works on the CPU (12+ GB RAM), but slowly: AI Generate takes about 12–13 minutes
per photo on Normal quality (about 6–9 minutes on Draft), measured on a 4-core CPU; AI lighting (used when AI Generate is
off) takes about 5–10 minutes. 1,000 photos would take several days. AI Complete adds about 3–4 minutes per cut-off car on the CPU
(roughly 5–15 s on an NVIDIA GPU, estimated). Apple Silicon Macs use the GPU through MPS (roughly 1 minute per photo; not measured).

Measured speed per photo on a 4-core CPU: ISNet ≈ 1.5 s, BiRefNet Lite ≈ 10 s, BiRefNet General ≈ 17 s (peak RAM
about 1 GB, 7.5 GB and 9 GB). Placing a cut-out in the studio takes about 0.5 s. With the GPU plugin,
BiRefNet usually takes under 1 s. 1,000 photos take about 30 min with ISNet on CPU, or roughly 5 hours with BiRefNet
General on CPU (fine overnight).

### Windows: installer (recommended)

Download **`AutoStudio-Setup.exe`** from the [releases page](https://github.com/zahiddiff/auto-studio/releases) and run it.
Auto Studio gets its own window and shortcuts, and is removed in Windows *Settings → Apps*. To update, run the newer
installer: photos, settings and AI models are kept. If something goes wrong, the reason is in `data\log.txt` in the
install folder. To build the installer: `py -3 packaging/build_installer.py <version>`.

## Install & run

**Windows**
1. Install Python 3.10+ from python.org and tick **"Add python.exe to PATH"**.
2. Download this repository (Code → Download ZIP) and unzip it. Use a short folder such as `C:\AutoStudio`:
   Windows cannot load the app from a very long folder path.
3. Double-click **`install.bat`** (one time), then **`run.bat`**. The app opens in your browser.
   If an installation was interrupted or stopped working, run `install.bat` again: it repairs itself.

**macOS / Linux**
```bash
./install.sh   # one time
./run.sh       # opens http://127.0.0.1:7865
```

On first start, the **Download Library** opens. Click **Download everything (best quality)**: it installs the
required models, the AI engine (PyTorch), AI Generate, AI Studio Lighting, AI Complete, the best background-removal model and the
more accurate car identification, about 15 GB in all. **Only the required** (about 780 MB) gives the basic studio
without AI; the rest can be added later from the same screen.

All data (models, photos, results, exports) lives in the `data/` folder next to the app. Set the
`AUTOSTUDIO_DATA` environment variable to move it. The list of car names the AI can choose from is
`data/car_labels.txt`; add any model you sell.

## How to use

Two illustrated PDF guides are in the `docs/` folder: **Auto_Studio_User_Guide.pdf** (step-by-step, for the
dealership) and **Auto_Studio_How_It_Was_Made.pdf** (how the app works and how it was built).

1. **Studio settings:** pick a studio design, type your dealership name and choose a logo design (or upload a
   logo), pick a watermark design (or turn it off) and set the plate-badge colour. In the live preview, drag the
   logo, watermark, wall line and turntable where you want them.
2. **Photos:** add photos or import a folder. With *New AI car*, a list shows a suggested name for every car: keep
   it or type your own, then press **Draw**. Otherwise the pictures are made right away.
3. Select photos of one car → **Identify as one car** → check the suggestion → **Rename…**
4. Click a photo to fine-tune size, position, brightness and straightness, mirror it, draw a plate cover, or
   download it.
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
  lightfix.py    classic lighting correction (white balance, shadow flattening, exposure)
  relight.py     AI Studio Lighting (IC-Light) with detail and colour transfer from the original
  complete.py    AI Complete: draws the cut-off part of a car (Stable Diffusion inpainting)
  generate.py    AI Generate: paints the whole studio photo (Stable Diffusion + ControlNet)
  clay.py        3-D clay-model car at the Encar angle ("New AI car" when the photo cannot be followed)
  plate.py       finds the number plate in a photo, for the dealer's badge
  logos.py       text-logo designs and fonts
  identify.py    car identification (CLIP zero-shot + memory of confirmed names)
  workspace.py   photo list, background job queue, export
  static/        the user interface (HTML/CSS/JS)
  manifest.json  list of downloadable models and plugins (URLs, sizes, MD5)
```

## Credits

BiRefNet (Zheng Peng et al., MIT) · DIS / ISNet (Xuebin Qin et al., Apache-2.0) · OpenAI CLIP (MIT) ·
IC-Light (Lvmin Zhang, Apache-2.0) · IP-Adapter (Tencent AI Lab, Apache-2.0) · Realistic Vision V5.1 and its inpainting version (SG161222,
CreativeML OpenRAIL-M) ·
ONNX model conversions hosted by the rembg and clip-as-service projects.
Fonts (SIL Open Font License, see `autostudio/assets/fonts/FONTS.txt` and `OFL.txt`): Montserrat, Bebas Neue, Anton,
Playfair Display, Orbitron, Righteous, Great Vibes, Kaushan Script, Pacifico.
