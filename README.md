<div align="center">

# 🎨 AutoPainter Studio

**The auto painter for Roblox drawing games & MS Paint — turn any picture into a painting automatically, with human-like curved brush strokes.**

[![English](https://img.shields.io/badge/Language-English-0284c7?style=for-the-badge)](README.md)
[![Türkçe](https://img.shields.io/badge/T%C3%BCrk%C3%A7e-Rehber-e11d48?style=for-the-badge)](README.tr.md)

[![GitHub Stars](https://img.shields.io/github/stars/fatihtuncel-tr/auto-painter?style=flat-square&logo=github&color=f59e0b)](https://github.com/fatihtuncel-tr/auto-painter/stargazers)
[![Download](https://img.shields.io/github/v/release/fatihtuncel-tr/auto-painter?style=flat-square&color=10b981&label=Download)](https://github.com/fatihtuncel-tr/auto-painter/releases/latest)
[![Build](https://github.com/fatihtuncel-tr/auto-painter/actions/workflows/build.yml/badge.svg)](https://github.com/fatihtuncel-tr/auto-painter/actions/workflows/build.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/Windows-10%20%2F%2011-0078d6?style=flat-square&logo=windows&logoColor=white)
![PyTorch CUDA](https://img.shields.io/badge/AI-PyTorch%20%2F%20CUDA-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-10b981?style=flat-square)

*No more robotic printer-style scanlines: it layers broad underpainting, curved brush strokes and fine details, like a real artist.*

<br/>

<img src="assets/monalisa-timelapse.gif" alt="AutoPainter Studio Mona Lisa GPU Coarse-to-Fine Painting Time-Lapse" width="540"/>

<sub><i>Real GPU output from the <b>Mona Lisa Ultra</b> engine — painting from blank canvas to finished artwork via curved coarse → fine brushwork (0 horizontal scanlines).</i></sub>

</div>

---

## ✨ At a Glance

- 🏆 **#1 on the Roblox DMPgram weekly leaderboard** — proof below
- 🎮 Works in **Roblox** (Free Draw, DMPgram, Speed Draw, Starving Artists, Draw & Donate), **MS Paint**, **Skribbl.io** and **Gartic Phone**
- 📦 **One-click portable app** — no Python needed ([download for Windows](https://github.com/fatihtuncel-tr/auto-painter/releases/latest/download/AutoPainterStudio-Windows.zip))
- 🖥️ **No GPU required** — the CPU engines already paint full-color pictures; an NVIDIA GPU unlocks the AI engines
- 🌍 **English and Türkçe interface** — starts in your Windows language, switch any time from the top-right corner
- 🆓 Free and open source ([MIT](LICENSE))

**Under the hood:** instead of raster-scanning like an inkjet printer, AutoPainter Studio paints like a human artist — broad **Imprimatura** underpainting, curved **Paint Transformer++** Bézier strokes, translucent **Opacity Glazing** and crisp micro-details — in **Roblox Free Draw, DMPgram, Speed Draw, Starving Artists, MS Paint, Skribbl.io & Gartic Phone**.

## 🚀 Try It in 2 Minutes

### Option A — Portable app (no Python needed)

1. Download [**AutoPainterStudio-Windows.zip**](https://github.com/fatihtuncel-tr/auto-painter/releases/latest/download/AutoPainterStudio-Windows.zip) (about 80 MB) and extract it to a normal folder such as your Desktop.
2. Double-click **`AutoPainterStudio.exe`**.

> Windows SmartScreen may warn because the app is not code-signed — click **More info → Run anyway**. The portable build includes the CPU engines. It is a self-contained app, so it **cannot use a PyTorch you installed yourself** — for the GPU engines use Option B or C.

### Option B — ⚡ Quick Install (all engines, incl. GPU) — Windows

1. Download this project with **Code → Download ZIP** (green button above) and **extract it** — right-click → *Extract All*, don't run it from inside the ZIP. A simple folder such as `C:\AutoPainter` is best (not OneDrive).
2. Double-click **`quick_install.bat`**.

It finds Python (and offers to install it if it is missing), builds a private environment, picks the right PyTorch for your graphics card (**NVIDIA → CUDA build, about 3 GB; no NVIDIA card → small CPU build**), downloads the pre-trained AI models and adds an **AutoPainter Studio** shortcut to your desktop. Expect 5–15 minutes, mostly downloading. Run it again any time to repair or update.

### Option C — Run from source (developers)

> **Requirements:** Windows 10/11 and [Python 3.10+](https://www.python.org/downloads/) (tick **Add python.exe to PATH** in the installer).

```bash
git clone https://github.com/fatihtuncel-tr/auto-painter.git
cd auto-painter
pip install -r requirements.txt
python app.py
```

No git? Use **Code → Download ZIP** on this page, unzip it, open a terminal in that folder and run the last two commands. Then follow the Quick Start Guide below. For the optional GPU engines and pre-trained models, see the Installation section.

---

## 🏆 #1 Ranked in Roblox Drawing Contest & In-Game Proof

With its multi-scale human-like curved brushstrokes, **AutoPainter Studio** hit **#1 on the Roblox DMPgram weekly leaderboard** with nearly 2,000 likes and community praise:

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/roblox-leaderboard-rank1.jpg" alt="Roblox DMPgram Weekly Leaderboard Rank #1 with AutoPainter Studio" width="100%"/>
      <br/>
      <sub><b>🏆 Roblox DMPgram — Weekly Leaderboard #1 (1,934 ♥ Likes)</b><br/>
      Reached #1 overall with community comments like <i>"This is amazing!"</i>.</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/roblox-train-painting.jpg" alt="In-Game Roblox Steam Train and Autumn Mountains Painting" width="100%"/>
      <br/>
      <sub><b>🚂 Actual In-Game Roblox Painting Output</b><br/>
      Autumn mountains, river reflections, and steam locomotive painted with coarse → mid → fine curved strokes.</sub>
    </td>
  </tr>
</table>

---

## 🎮 Supported Games & Drawing Apps

| Game / App | Best Color Mode | Recommended Engine | Speed Profile |
| :--- | :--- | :--- | :--- |
| **Roblox — Free Draw / DMPgram / Draw Me** | `#HEX` or `Color Wheel` | 🏆 **Super Hybrid (95%)** or 🧠 **Mona Lisa Ultra** | `Roblox 144 / 240 FPS` |
| **Roblox — Speed Draw / Timed Contests** | `Auto Palette` or `Wheel` | ⚡ **Fast & Smart Mode** (≤3–5 min) | `Roblox 144 FPS` |
| **Roblox — Starving Artists / Pixel Art** | `Auto Palette` or `#HEX` | 🟦 **Pixel Grid (`32×32`)** | `Roblox 60 / 144 FPS` |
| **Roblox — Draw & Donate / Spray Paint** | `#HEX` or `Color Wheel` | 🧠 **AI v2 Ultra** or 👑 **Master Artist** | `Roblox 60 / 144 FPS` |
| **Windows 10 / 11 MS Paint** | `#HEX` or `Auto Palette` | 🏆 **Super Hybrid** or 🧠 **Mona Lisa Ultra** | `Turbo` / `Fast` |
| **Skribbl.io / Gartic Phone / Browser Canvas** | `Auto Palette` | ✏️ **Fast Sketch** or 🎨 **Artist Mode** | `Fast` / `Normal` |

---

## 🧠 Step-by-Step Painting Logic & The "Mona Lisa Method"

Typical auto-draw scripts raster-scan images left-to-right like an inkjet printer. That immediately looks robotic, leaves jagged stair-stepping along diagonals, and triggers white seam gaps on Roblox canvases.

**AutoPainter Studio**'s **Mona Lisa Method (`AI Ressam • Mona Lisa Ultra` & `AI v2 Ultra`)** faithfully replicates classical oil painting—building the artwork from broad color masses down to razor-sharp highlights on your GPU:

<p align="center">
  <img src="assets/monalisa-stages-en.png" alt="Mona Lisa Method — 5-Stage Coarse-to-Fine Painting Progression" width="100%"/>
</p>

### 📐 5-Stage Coarse-to-Fine Architecture

```mermaid
flowchart LR
    A["1. Imprimatura<br/>(Broad Underpainting)<br/>~15-28px Spiral Wash"] --> B["2. Paint Transformer++<br/>Multi-Scale Pyramid<br/>2x2 → 4x4 → 8x8 → 16x16 → 32x32"]
    B --> C["3. Edge-Tangent Flow<br/>Curved Bézier Tracing<br/>Boundary-Aware Stops"]
    C --> D["4. Differentiable GPU<br/>Polish + Monotonic Gate<br/>Reject Non-Improving Strokes"]
    D --> E["5. Micro Polish &<br/>1px-2px Eye/Edge<br/>Crisp Finisher"]
```

1. **Phase 0A — Imprimatura (Local-Color Underpainting):**
   Softly clusters the artwork into ~12–14 base tonal zones and seals the canvas with wide inward concentric spirals in each region's true local hue—guaranteeing **zero white gaps** and never laying dark mud beneath bright skin or sky. A radius-matched border inset keeps thick round brush caps flush with the canvas frame.
2. **Phase 0B — Multi-Scale Paint Transformer++ Pyramid (`2×2 → 32×32`):**
   Using the pre-trained `models/artist_transformer.pt` checkpoint, the scene is evaluated across `2×2`, `4×4`, shifted `8×8`, shifted `16×16`, and `32×32` grids. Each cell predicts **quadratic curved Bézier brushstrokes**, while stroke colors are sampled directly from the median target pixels underneath the curve (zero color drift).
3. **Structure-Tensor Edge-Tangent Flow Tracing:**
   Local orientation tensors bend every stroke naturally along hair waves, mountain ridges, jawlines, eyelids, and fabric folds—stopping cleanly at high-contrast boundaries so fine features remain razor-sharp.
4. **Differentiable GPU Polish & Strict Monotonic Error Gate:**
   - **Mona Lisa Ultra (`ai_painter.py`)**: Runs isotropic pixel-space differentiable quadratic Bézier optimization (Adam) on CUDA for coarse & mid-scale stages.
   - **AI v2 Ultra (`ai_painter_v2.py`)**: Combines face/eye + spectral-residual saliency guidance with exact coordinate ascent maximizing:
     `J = 0.72 × Perceptual Color Similarity (CIELAB) + 0.28 × Structural/Edge Similarity (Sobel)`
   - **Zero wasted strokes:** every single brushstroke is mathematically verified to strictly reduce local error before being accepted.
5. **Micro-Detail & Eye / Lip / Edge Finisher:**
   The final pass shrinks the brush down to `2px / 1px` for specular catchlights, eyelashes, lettering, and crisp foreground contours.

---

## ✨ All 6 Painting Engines & Smart Features

| Engine | Hardware | Highlights |
| :--- | :--- | :--- |
| **🏆 Gallery Pro — Super Hybrid (95%)** | CPU / Optional GPU | **VTracer/LIVE** stacked back-to-front hierarchy + Euclidean distance-transform curved contour peeling (`20px → 10px → 5px → 2.5px`), **Inverse-Alpha Opacity Glazing** (`28%–76%`), optional **Smudge (`Leke`)** airbrush silk blending & **Lasso** polygon fills. |
| **🧠 AI Artist (Mona Lisa / AI v2 Ultra)** | PyTorch (CUDA GPU rec.) | **Imprimatura → Paint Transformer++ → Edge-Tangent Flow → GPU Bézier polish**. Unmatched painterly realism for landscapes, portraits & fine art. |
| **👑 Master Artist (Human-Like)** | PyTorch (+ YOLOv8-Seg) | **5-Phase Choreography:** `1. Gesture Sketch → 2. Background Wash → 3. Body & Hair → 4. Face & Eyes (Portrait Specialist) → 5. Final Highlights`. Powered by 128×128 genre specialists. |
| **🎨 Artist Mode** | CPU Only | Fast GPU-free concentric spiral fills + flowing collinear contour merging + selective 1px face/eye HD finisher. |
| **⚡ Fast & Smart Mode** | CPU Only | Low-stroke (`~400–960` strokes) broad-brush mode built to finish complete paintings in 3–5 minutes. |
| **✏️ Fast Sketch & 🟦 Pixel Grid** | CPU Only | 10–45s lineart (Manga, Crosshatch Portrait, Pencil, Canny, Anime) + `32×32` Starving Artists pixel grid. |

### 🛠️ Built-In Pro Utilities
- **👻 Click-Through Ghost Preview Overlay:** Projects a translucent guide over your canvas while passing all mouse clicks straight into the game.
- **🩺 Live Visual Self-Correction & Repair Existing Canvas:** Captures your already-drawn in-game canvas, compares it pixel-by-pixel to the target image, and paints **only** missing colors/details on top without erasing!
- **🎯 Automatic Brush Slider LUT Calibration:** Probes your game's brush-size bar directly on screen to map linear/logarithmic sliders to exact pixel diameters.
- **💧 True Translucent Opacity Glazing:** Drives Roblox's opacity slider via `P* = clip(C_old + (Target - C_old) / α)` for silky sky, cloud, water & skin transitions.
- **🎮 Roblox-Safe Win32 Input Engine:** DPI-aware low-level `SendInput` curved mouse motion with `60 / 144 / 240 FPS` presets that eliminate dropped lines.

---

## ⚙️ Installation & 1-Click Pre-Trained Models

> **Requirements:** Windows 10/11 and **Python 3.10+** (includes `tkinter`).

### 1. Clone & Install Core Dependencies
```bash
git clone https://github.com/fatihtuncel-tr/auto-painter.git
cd auto-painter
pip install -r requirements.txt
```

### 2. (Optional) Enable AI GPU Engines (Mona Lisa Ultra & Master Artist)
**Easiest on Windows:** double-click **`quick_install.bat`** (see *Try It in 2 Minutes → Option B*). It picks the right PyTorch for your graphics card and also takes care of step 3.

**By hand:** install PyTorch **and** TorchVision from the same index, then Ultralytics — in this order:
```bash
# NVIDIA RTX 20 / 30 / 40 / 50 (current driver):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# no NVIDIA card:  use  https://download.pytorch.org/whl/cpu  instead
pip install ultralytics
```
> ⚠️ A plain `pip install torch` gives a **CPU-only** build on Windows, and installing Ultralytics first can replace a CUDA build with a CPU one. GTX 10-series and older cards need `cu126` instead of `cu128`.
> *No GPU? No problem! **Gallery Pro (Super Hybrid 95%)**, **Artist Mode**, **Fast & Smart**, **Sketch**, and **Pixel Grid** all run fast on CPU alone.*

### 3. Download Pre-Trained AI Weights (1-Click — Verified SHA-256)
Instead of spending hours training models yourself, grab the official pre-trained weights from [**GitHub Release `v1.0.0`**](https://github.com/fatihtuncel-tr/auto-painter/releases/tag/v1.0.0) in one command:

```bash
# Download all 3 pre-trained models (~128 MB total) into models/
python download_models.py

# Or download ONLY Paint Transformer++ for Mona Lisa Ultra (19.4 MB):
python download_models.py --monalisa
```
*(Windows users can also just double-click **`modelleri_indir.bat`**!)*

| Model File | Size | Purpose |
| :--- | :---: | :--- |
| `models/artist_transformer.pt` | `19.4 MB` | **64×64 Paint Transformer++** — Powers `Mona Lisa Ultra` & `AI v2 Ultra` |
| `models/master_portrait.pt` | `57.6 MB` | **128×128 Portrait Specialist** — Faces, eyes, hair & classical portraits (`Master Artist`) |
| `models/master_anime.pt` | `57.6 MB` | **128×128 Anime Specialist** — Cel-shading, anime & clean illustrations (`Master Artist`) |

### 4. Launch AutoPainter Studio
Double-click **`baslat.bat`** or run:
```bash
python app.py
```

---

## 📖 Quick Start Guide

> *Use the language selector at the top-right corner to switch between **English** and **Türkçe** — your choice is remembered. Button names below are the English labels; the [Turkish guide](README.tr.md) uses the Turkish ones.*

1. **Load an image (`1. Load Image`):** click **`📂 Open File`** or paste any image from your clipboard with **`Ctrl+V`**. Click **`✨ Auto-Find Best Settings`** to let the app pick the settings for you.
2. **Select the canvas (`2. Canvas Area`):** click **`🎯 Select Canvas Area on Screen`** and drag across your Roblox or MS Paint canvas.
3. **Calibrate colors (`3. Drawing Mode`):**
   - **🔢 Auto `#HEX` (best fidelity for Roblox & Win11 Paint):** pick `1. Open Window` → `2. HEX Box*` → `3. OK / Close (X/OK)`, then verify with **`🧪 Test (Red)`**.
   - **🎡 Color Wheel:** select the wheel (`1. Select Color Wheel*`) and the brightness bar (`2. Select Brightness Bar*`), then run **`🧪 Test (Yellow → Blue)`**.
   - **🎨 Auto Palette:** teach the app the fixed color boxes with `Scan Grid` or `🖱️ Click Colors One by One`.
   - **🧩 Color Layers (semi-auto):** pauses before each color and copies its `#HEX`; pick the color, press **`F9`**, and that layer is painted.
4. **Calibrate brush & tools (`4. Speed, Quality & Roblox`):** pick your game's brush slider with **`🖌️ Select Bar`**, then **`🎯 Auto Measure`** builds the brush table automatically. *(Optional for Gallery Pro: `💧 Opacity Bar`, `👆 Smudge`, `🪄 Lasso`, `🖌️ Brush`.)*
5. **Save a profile & paint (`5. Calibration Profiles`):** save the calibration once per game, choose **`Roblox 60 / 144 / 240 FPS`**, press **`▶ START DRAWING`**, click into your game during the 3-second countdown and watch it paint!

---

## ⌨️ Global Hotkeys (Work Inside Games)

| Hotkey | Action |
| :---: | :--- |
| **`ESC`** | **Emergency Stop** — immediately halts drawing and releases the mouse button. |
| **`F8`** | **Pause / Resume** live painting. |
| **`F9`** | Continue to the next color layer in Semi-Auto Layers mode. |
| **`Ctrl + V`** | Paste any clipboard image directly into AutoPainter Studio. |

---

## 🧪 Train Your Own Custom Models (Free Google Colab)

Want to fine-tune your own style or train `master_landscape.pt`? Both Google Colab GPU notebooks are included right in the repo:
- [`train_artist_transformer_colab.ipynb`](train_artist_transformer_colab.ipynb) — 64×64 Paint Transformer++ (VGG16 perceptual + Sobel edge loss)
- [`train_master_artist_colab.ipynb`](train_master_artist_colab.ipynb) — 128×128 Flow-Aware Genre Specialists (Portrait, Landscape, Anime)

---

## 🗂️ Project Structure

```text
auto-painter/
├── app.py                                 # Main Tkinter desktop GUI, live HUD & drawing orchestrator
├── ai_painter.py                          # 🧠 Mona Lisa Ultra (Paint Transformer++ & CUDA Bézier GPU)
├── ai_painter_v2.py                       # ✨ AI v2 Ultra (CIELAB+Sobel coordinate ascent & face saliency)
├── master_artist.py                       # 👑 Master Artist (5-phase human choreography & 128×128 specialists)
├── gallery_painter.py                     # ✨ Gallery Pro (Opacity glazing, cel-shading, Catmull-Rom splines)
├── hybrid_master.py                       # 🏆 Super Hybrid (95% • Zero-printer, Smudge, Lasso & live repair)
├── artist_engine.py                       # 🎨 CPU Artist Mode & ⚡ Fast & Smart Mode (spirals & flow strokes)
├── image_processor.py                     # K-Means/CIELAB quantization, vectorization & similarity scoring
├── win_input.py                           # Win32 SendInput mouse/keyboard engine & Roblox-safe dragging
├── overlays.py                            # Full-screen region/point pickers & click-through Ghost Preview
├── profiles.py                            # Save/load per-game calibration profiles
├── i18n.py / i18n_en.py                   # English ⇄ Türkçe interface switch (display-only translation)
├── autopainter.spec                       # PyInstaller recipe for the portable Windows build
├── .github/workflows/                     # CI: build check on every push, release zip on version tags
├── download_models.py                     # 1-click SHA-256 verified pre-trained model downloader (v1.0.0)
├── quick_install.bat / quick_install.py   # ⚡ One-click setup: Python env + GPU-matched PyTorch + models + shortcut
├── baslat.bat / modelleri_indir.bat       # One-click Windows launchers
├── runtime_info.py                        # Portable-exe vs. source detection and the "PyTorch missing" hints
├── tests/                                 # Unit tests (run in CI)
├── requirements.txt                       # Python dependencies
├── train_artist_transformer_colab.ipynb   # Google Colab notebook — 64×64 Paint Transformer++
├── train_master_artist_colab.ipynb        # Google Colab notebook — 128×128 Master Specialists
├── models/                                # Pre-trained .pt weights folder
└── assets/                                # Showcase photos, timelapse GIF, stage cards & Social Preview
```

---

## ⭐ Support & License

If **AutoPainter Studio** helped you win a Roblox drawing contest or inspired your computer-vision project, please consider giving this repository a **⭐ Star**!

> **Disclaimer:** Built for educational purposes, algorithmic painting research, and creative experimentation. Please respect the rules and Terms of Service of any game or platform you use it with.

Released under the [MIT License](LICENSE).
