<div align="center">

# 🎨 AutoPainter Studio

**AI-Powered, Human-Like Automated Painter for Roblox Drawing Games, MS Paint & Browser Canvases**

[![Türkçe](https://img.shields.io/badge/Dil-T%C3%BCrk%C3%A7e-e11d48?style=for-the-badge)](README.md)
[![English](https://img.shields.io/badge/Language-English-0284c7?style=for-the-badge)](README.en.md)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11-0078d6?style=flat-square&logo=windows&logoColor=white)
![PyTorch CUDA](https://img.shields.io/badge/AI%20Engine-PyTorch%20%2F%20CUDA-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/Vision-OpenCV%20%2B%20NumPy-5c3ee8?style=flat-square&logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-10b981?style=flat-square)

*Unlike robotic printer-style bots that scan row by row, **AutoPainter Studio** paints from **broad underpainting down to micro-details** using curved Bézier brushstrokes, translucent opacity glazing, and authentic human-painter choreography.*

</div>

---

## 🏆 #1 Ranked in Roblox Drawing Contest & In-Game Showcase

Using its multi-scale curved brushstroke architecture, **AutoPainter Studio** reached **#1 on the Roblox DMPgram weekly leaderboard** with organic, hand-painted visual fidelity:

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/roblox-leaderboard-rank1.jpg" alt="Roblox DMPgram Weekly Leaderboard Rank #1" width="100%"/>
      <br/>
      <sub><b>🏆 Roblox DMPgram — Weekly Leaderboard #1 (1,934 ♥ Likes)</b><br/>
      Top of the rankings with hundreds of likes and community comments like <i>"This is amazing!"</i>.</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/roblox-train-painting.jpg" alt="In-Game Roblox Steam Train and Autumn Mountains Painting" width="100%"/>
      <br/>
      <sub><b>🚂 Real In-Game Roblox Painting Output</b><br/>
      Autumn mountains, river reflections, and a steam locomotive painted via coarse → mid → fine curved brushwork.</sub>
    </td>
  </tr>
</table>

---

## 🧠 Step-by-Step Painting Logic & The "Mona Lisa Method"

Conventional auto-painters sweep horizontally like an inkjet printer—creating unnatural artifacts, jagged diagonals, and tiny white gaps.

**AutoPainter Studio**'s **Mona Lisa Method (`AI Ressam • Mona Lisa Ultra` & `AI v2 Ultra`)** mirrors how classical oil painters build a masterpiece from broad masses down to crisp highlights on the GPU:

<p align="center">
  <img src="assets/monalisa-stages-en.png" alt="Mona Lisa Method — 5-Stage Coarse-to-Fine Painting Progression" width="100%"/>
</p>

### 📐 How the Mona Lisa Engine Works (5-Stage Pipeline)

```mermaid
flowchart LR
    A["1. Imprimatura<br/>(Broad Underpainting)<br/>~15-28px Spiral Wash"] --> B["2. Paint Transformer++<br/>Multi-Scale Pyramid<br/>2x2 → 4x4 → 8x8 → 16x16 → 32x32"]
    B --> C["3. Edge-Tangent Flow<br/>Curved Bézier Tracing<br/>Boundary-Aware Stops"]
    C --> D["4. Differentiable GPU<br/>Polish + Monotonic Gate<br/>Reject Non-Improving Strokes"]
    D --> E["5. Micro Polish &<br/>1px-2px Eye/Edge<br/>Crisp Finisher"]
```

1. **Phase 0A — Imprimatura (Broad Local-Color Underpainting):**
   The target is softly clustered into ~12–14 base tonal zones and filled with inward concentric spirals using a wide brush so the entire canvas is sealed with zero white gaps—always matching local hue (never dark mud underneath pale skin). A radius-matched edge inset keeps round brush caps flush with the canvas border.
2. **Phase 0B — Multi-Scale Paint Transformer++ Pyramid (`2×2 → 32×32`):**
   When `models/artist_transformer.pt` is available, the canvas is decomposed across `2×2`, `4×4`, shifted `8×8`, shifted `16×16`, and `32×32` grids. The neural network predicts **curved quadratic Bézier strokes** per cell, while each stroke's color is sampled from the exact median target pixels underneath the curve (zero color drift).
3. **Structure-Tensor Edge-Tangent Flow Tracing:**
   Local image orientation tensors guide curved brushstrokes along hair waves, mountain ridges, jawlines, eyelids, and clothing folds—automatically halting at sharp color boundaries to protect crisp fine features.
4. **Differentiable GPU Polish & Strict Monotonic Verification:**
   - **Mona Lisa Ultra (`ai_painter.py`)**: Runs isotropic pixel-space differentiable quadratic Bézier optimization (Adam) on CUDA for broad and mid-scale tiers.
   - **AI v2 Ultra (`ai_painter_v2.py`)**: Combines face/eye + spectral-residual saliency guidance with exact global coordinate ascent on:
     `J = 0.72 × Perceptual Color Similarity (CIELAB) + 0.28 × Structural/Edge Similarity (Sobel)`
   - **Every single stroke** is mathematically verified to strictly reduce local error before being committed to the drawing plan.
5. **Micro-Detail & Eye / Lip / Contour Finisher:**
   In the final pass, the brush shrinks to its finest diameter (2px / 1px) to place sharp specular catchlights, eyelashes, lettering, and crisp foreground contours on top.

---

## ✨ All Included Painting Engines

AutoPainter Studio bundles **6 specialized engines** tailored to different games, hardware, and artistic styles:

| Engine | Requirement | Core Logic & Best Use Case |
| :--- | :--- | :--- |
| **🏆 Gallery Pro — Super Hybrid (95%)** | CPU / Optional GPU | **VTracer/LIVE** back-to-front hierarchical layering + Euclidean distance-transform curved contour peeling (`20px → 10px → 5px → 2.5px`), **Opacity Glazing** (`28%–76%`), optional **Smudge** airbrush silk blending & **Lasso** polygon fills. Zero printer scanlines! |
| **🧠 AI Artist (Mona Lisa / AI v2 Ultra)** | PyTorch (CUDA GPU recommended) | **Imprimatura → Paint Transformer++ pyramid → Edge-Tangent Flow → Differentiable GPU polish**. Best painterly feel for portraits, landscapes, and fine art. |
| **👑 Master Artist (Human-Like)** | PyTorch (+ optional YOLOv8-Seg) | **5-Phase Human Choreography:** `1. Gesture Sketch → 2. Background Wash → 3. Body & Hair → 4. Face & Eyes (Portrait Specialist) → 5. Final Specular Highlights`. Supports 128×128 genre specialists. |
| **🎨 Artist Mode** | CPU Only | Fast, GPU-free inward concentric spiral fills + flowing collinear contour merging + optional 1px face/eye HD finisher. |
| **⚡ Fast & Smart Mode** | CPU Only | Timed-round mode (`Speed Draw`, etc.): ~3–5 minute low-stroke (`~400–960` strokes) natural broad-brush painting. |
| **✏️ Fast Sketch & 🟦 Pixel Grid** | CPU Only | 10–45s B&W lineart (Manga, Crosshatch Portrait, Pencil, Canny, Anime) or `32×32` pixel-grid mode for `Starving Artists`. |

### 🛠️ Additional Smart Features
- **👻 Click-Through Ghost Preview Overlay:** Projects a translucent preview directly over the game canvas while letting mouse clicks pass right through to the game.
- **🩺 Live Visual Self-Correction & Repair Existing Canvas:** Captures the live in-game canvas, diffs it pixel-by-pixel against the target image, and paints **only** the missing colors/details on top without erasing or restarting!
- **🎯 Automated Brush Slider Calibration (LUT):** Probes the game's brush-size bar directly on screen to map nonlinear/logarithmic sliders to exact pixel diameters.
- **💧 True Inverse-Alpha Opacity Glazing:** Drives Roblox's opacity slider using `P* = clip(C_old + (Target - C_old) / α)` for seamless gradients, clouds, water reflections, and skin tones.
- **🎮 Roblox-Safe Win32 Input Engine:** Low-level DPI-aware `SendInput` curved mouse motion with `60 / 144 / 240 FPS` timing presets to prevent dropped strokes.

---

## ⚙️ Installation

> **Requirements:** Windows 10/11 and Python **3.10+** (with standard `tkinter` included).

### 1. Clone the Repository
```bash
git clone https://github.com/fatihtuncel-tr/auto-painter.git
cd auto-painter
```

### 2. Install Core Dependencies (CPU Engines + Gallery Pro / Super Hybrid)
```bash
pip install -r requirements.txt
```

### 3. (Optional) AI Artist (Mona Lisa GPU) & Master Artist Dependencies
If you have an NVIDIA CUDA GPU, install the matching PyTorch CUDA wheel from [pytorch.org](https://pytorch.org/get-started/locally/) (e.g. CUDA 12.x):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install ultralytics
```
> **Note:** Even without `PyTorch`, **Gallery Pro (Super Hybrid)**, **Artist Mode**, **Fast & Smart**, **Sketch**, and **Pixel Grid** modes all run natively on CPU.

### 4. Launch the App
- Double-click **`baslat.bat`** **or** run from terminal:
```bash
python app.py
```

---

## 📖 Quick Start Guide

> *Note: The desktop GUI labels are currently in Turkish (`app.py`). Below are the exact step-by-step actions.*

1. **Load an Image (`1. Görsel Yükle`):** Click **`📂 Dosyadan Seç`** or copy any image to your clipboard and press **`Ctrl+V`**. Optionally click **`✨ En İyi Ayarı Otomatik Bul`** to auto-pick optimal settings.
2. **Select the Canvas (`2. Tuval Alanı`):** Click **`🎯 Ekrandan Tuval Alanı Seç`** and drag a rectangle over the Roblox or MS Paint drawing canvas.
3. **Calibrate Color Input (`3. Çizim Modu`):**
   - **🔢 `#HEX` Mode (Best for Roblox / Win11 Paint):** Pick `1. Open Color Picker` → `2. HEX Box` → `3. Confirm/Close (X)`, then click **`🧪 Test (Kırmızı)`**.
   - **🎡 Color Wheel Mode:** Select the wheel bounding box and brightness slider, then test.
   - **🎨 Auto Palette Mode:** Scan a fixed color grid (`Izgara Tara`) or click swatches one by one (`Tek Tek Renk Tıkla`).
   - **🧩 Semi-Auto Layers:** Pauses before each color, copies its `#HEX` to clipboard, and draws the layer when you press **`F9`**.
4. **Calibrate Brush & Tools (`4. Hız, Kalite & Roblox Ayarları`):**
   - Click **`🖌️ Çubuk Seç`** on your game's brush-size bar, then **`🎯 Otomatik Ölç`** to build an exact pixel-diameter lookup table.
   - *(Optional for Gallery Pro)* Pick **`💧 Opaklık Çubuğu`** (Opacity), **`👆 Leke`** (Smudge), **`🪄 Lasso`**, and **`🖌️ Fırça`** (Brush).
5. **Save Profile & Start (`5. Kalibrasyon Profilleri`):** Save your setup once per game, select your Roblox FPS speed preset (`60 / 144 / 240 FPS`), click **`▶ ÇİZİMİ BAŞLAT`**, focus the game during the 3-second countdown, and enjoy!

---

## ⌨️ Global Hotkeys (Work Inside Games)

| Key | Action |
| :---: | :--- |
| **`ESC`** | **Immediately stops** drawing and safely releases the mouse button. |
| **`F8`** | **Pauses / resumes** drawing. |
| **`F9`** | Advances to the next color layer in Semi-Auto Layers mode. |
| **`Ctrl + V`** | Pastes an image directly from the clipboard into the app. |

---

## 🧪 Train Your Own AI Weights (Free Google Colab)

Large `.pt` model checkpoints are excluded from git via `.gitignore` to keep the repository lightweight. You can train all neural models on free Google Colab GPUs using the included notebooks and place them inside `models/`:

| Notebook | Output Checkpoint | Description |
| :--- | :--- | :--- |
| [`train_artist_transformer_colab.ipynb`](train_artist_transformer_colab.ipynb) | `models/artist_transformer.pt` | **64×64 Paint Transformer++** — curved Bézier stroke predictor for Mona Lisa & AI v2 Ultra. |
| [`train_master_artist_colab.ipynb`](train_master_artist_colab.ipynb) | `models/master_portrait.pt`<br/>`models/master_landscape.pt`<br/>`models/master_anime.pt` | **128×128 Flow-Aware Specialists** — Portrait, Landscape & Anime models for `👑 Master Artist`. |

> **Tip:** Both the **Mona Lisa GPU Bézier Engine** and **Gallery Pro (Super Hybrid)** work great even without `.pt` weights; dropping trained checkpoints into `models/` automatically enables neural pyramid acceleration.

---

## 🗂️ Project Structure

```text
auto-painter/
├── app.py                                 # Main Tkinter desktop GUI, live HUD & drawing orchestrator
├── ai_painter.py                          # 🧠 AI Artist (Mona Lisa Ultra • Paint Transformer++ & GPU Bézier)
├── ai_painter_v2.py                       # ✨ AI v2 Ultra (CIELAB+Sobel coordinate ascent & face focus)
├── master_artist.py                       # 👑 Master Artist (5-phase human choreography & 128×128 specialists)
├── gallery_painter.py                     # ✨ Gallery Pro (Opacity glazing, cel-shading, Catmull-Rom splines)
├── hybrid_master.py                       # 🏆 Super Hybrid (95% • Zero-printer, Smudge, Lasso & live repair)
├── artist_engine.py                       # 🎨 CPU Artist Mode & ⚡ Fast & Smart Mode (spirals & flow strokes)
├── image_processor.py                     # Palette extraction (K-Means/CIELAB), vectorization & similarity scoring
├── win_input.py                           # Win32 SendInput mouse/keyboard engine & Roblox-safe dragging
├── overlays.py                            # Full-screen region/point pickers & click-through Ghost Preview
├── profiles.py                            # Per-game / per-monitor calibration profile save & load
├── baslat.bat                             # One-click Windows launcher
├── requirements.txt                       # Python dependencies
├── train_artist_transformer_colab.ipynb   # Paint Transformer++ (64×64) Google Colab training notebook
├── train_master_artist_colab.ipynb        # Master Artist Specialists (128×128) Google Colab training notebook
├── models/                                # Folder for optional trained .pt weights
├── profiles/                              # User's local calibration profiles (.json)
└── assets/                                # Showcase & step-by-step Mona Lisa visuals
```

---

## ⚠️ Disclaimer & License

This project is created for **educational purposes, computer-vision / algorithmic painting research, and personal creative experimentation**. Always respect the rules and Terms of Service of any game or platform you use it with.

Released under the [MIT License](LICENSE).
