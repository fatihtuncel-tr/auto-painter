"""
Master Artist Engine ("👑 Usta Ressam — İnsan Gibi") for AutoPainter Studio.

Authentic human-painter choreography + modular genre-specialist AI architecture:
  1. Specialist 128×128 Flow-Aware Paint Transformer (`MasterArtistTransformer`):
       - Automatically loads any trained specialist weights placed in `models/`:
           * `models/master_portrait.pt`  (Portrait / face / hair specialist)
           * `models/master_landscape.pt` (Landscape / scenery / background specialist)
           * `models/master_anime.pt`     (Anime / illustration / cel-shaded specialist)
           * `models/master_base.pt`      (Universal curved-brush base model)
       - Gracefully falls back to legacy `models/artist_transformer.pt` (64×64) or pure
         GPU Bézier + Flow Tracing when specialist weights are not yet trained!
  2. Semantic Scene Decomposition (YOLOv8-Seg + Multi-Orientation Face/Eye + Anime Detector):
       - Automatically classifies the image (`portrait` / `landscape` / `hybrid` / `anime`)
         or obeys manual specialist selection.
       - Segments foreground person/subject vs background (`yolov8n-seg` via `ultralytics`,
         cached locally in `models/`, with GrabCut/saliency offline fallback).
  3. True 5-Phase Human Artist Choreography (Zero Printer Scanlines, Zero Wild Jumps):
       - Phase 1: Gesture Underdrawing / Sketch (optional, sweeping long structural contours)
       - Phase 2: Background / Scenery Wash (broad relaxed strokes — Landscape Specialist)
       - Phase 3: Subject Body, Clothing & Hair (curved tangent-flow strokes — Regional order)
       - Phase 4: Face, Eyes & Focal Features (Portrait Specialist + high-precision GPU polish)
       - Phase 5: Final Specular Highlights (eye catchlights, rim lights, optional ink accents)
  4. Exact Physical Synchronization:
       - Opaque binary `cv2.LINE_8` rasterization + Pillow round endcaps matching Roblox / MS Paint 1:1.
       - Per-phase exact Z-order layer coalescing (strictly preserves Sketch -> BG -> Body -> Face -> Light!).
"""

from __future__ import annotations

import contextlib
import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ai_painter import (
    DEFAULT_MODEL_PATH as LEGACY_MODEL_PATH,
    TORCH_AVAILABLE,
    DifferentiableBezierRenderer,
    _load_trained_transformer as _load_legacy_transformer,
    _pick_gain_peaks,
    _trace_boundary_aware_bezier,
)
from ai_painter_v2 import (
    _coalesce_color_layers_exact,
    _compute_face_and_eye_boost,
    _compute_spectral_saliency,
    _gpu_smooth_sobel_mag,
    _make_gaussian_kernel_2d,
    _snap_cv_lab_to_palette,
    _torch_rgb01_to_cv_lab,
)
from artist_engine import (
    _absorb_tiny_islands,
    _compute_tangent_flow,
    _estimate_human_duration,
    _fill_mask_concentric_spirals,
    _heal_horizontal_speckles,
    build_artist_outline_plan,
    merge_flowing_strokes,
    run_precision_feature_linework_pass,
    run_selective_1px_hd_pass,
)
from gallery_painter import _extract_clean_vector_lineart
from runtime_info import torch_missing_status
from image_processor import (
    ColorLayer,
    DrawPlan,
    PaletteSwatch,
    Point,
    RGB,
    Stroke,
    _border_background_mask,
    _extract_kmeans_palette,
    _is_near_white,
    _quantize_to_palette,
    _rgb_array_to_lab,
    _sort_strokes_nearest,
    _trace_open_edge_chains,
    compute_similarity_score,
    draw_strokes_on_preview,
    fit_image_to_canvas,
    rgb_to_hex,
)

if TORCH_AVAILABLE:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
else:
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore


MODELS_DIR = Path(__file__).resolve().parent / "models"

MASTER_EXPERT_OPTIONS: List[Tuple[str, str]] = [
    ("auto", "🤖 Otomatik (Akıllı Hibrit)"),
    ("portrait", "👤 Portre Uzmanı"),
    ("landscape", "🏔️ Manzara / Fon Uzmanı"),
    ("anime", "✨ Anime / İllüstrasyon Uzmanı"),
]

MASTER_STYLE_OPTIONS: List[Tuple[str, str]] = [
    ("classic", "🎨 Gerçekçi Klasik Ressam"),
    ("painterly", "🖌️ Sanatsal Tablo (Belirgin Fırça)"),
]

SPECIALIST_MODEL_FILES: Dict[str, Path] = {
    "portrait": MODELS_DIR / "master_portrait.pt",
    "landscape": MODELS_DIR / "master_landscape.pt",
    "anime": MODELS_DIR / "master_anime.pt",
    "base": MODELS_DIR / "master_base.pt",
}

_MASTER_MODEL_CACHE: Dict[Tuple[str, float, str], Tuple[object, dict]] = {}
_YOLO_SEG_MODEL = None
_YOLO_SEG_TRIED = False


# ---------------------------------------------------------------------------
# 1. MasterArtistTransformer (128x128 Flow-Aware Paint Transformer)
#    100% BIT-EXACT IDENTICAL TO `train_master_artist_colab.ipynb`!
# ---------------------------------------------------------------------------
if TORCH_AVAILABLE:
    from ai_painter import _ResBlock

    class MasterArtistTransformer(nn.Module):
        """
        128x128 Structure-Tensor Flow-Aware Paint Transformer for Specialist Artist Models.
        Identical architecture to `train_master_artist_colab.ipynb` (arch == 'master_artist_v1').
        """

        def __init__(
            self,
            img_size: int = 128,
            num_strokes: int = 16,
            d_model: int = 384,
            nhead: int = 8,
            num_dec_layers: int = 4,
            feat_grid: int = 16,
        ):
            super().__init__()
            self.img_size = int(img_size)
            self.num_strokes = int(num_strokes)
            self.d_model = int(d_model)
            self.feat_grid = int(feat_grid)

            # 13 channels: target(3) + canvas(3) + diff(3) + tangent_flow(2) + coord_grid(2)
            self.encoder = nn.Sequential(
                nn.Conv2d(13, 64, kernel_size=3, stride=2, padding=1, bias=False),  # 128 -> 64
                nn.BatchNorm2d(64),
                nn.GELU(),
                _ResBlock(64, 128, stride=2),                                       # 64 -> 32
                _ResBlock(128, 256, stride=2),                                      # 32 -> 16
                _ResBlock(256, d_model, stride=1),                                  # 16 -> 16
                _ResBlock(d_model, d_model, stride=1),                              # 16 -> 16
            )

            self.pos_embed = nn.Parameter(torch.randn(1, feat_grid * feat_grid, d_model) * 0.02)
            self.stroke_queries = nn.Parameter(torch.randn(1, num_strokes, d_model) * 0.02)

            dec_layer = nn.TransformerDecoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=1024,
                dropout=0.05,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_dec_layers)
            self.norm = nn.LayerNorm(d_model)
            self.param_head = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, 10),
            )
            self.decision_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 1),
            )

            # Coordinate grid buffer
            ys = torch.linspace(-1.0, 1.0, img_size)
            xs = torch.linspace(-1.0, 1.0, img_size)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            self.register_buffer("coord_grid", torch.stack([gx, gy], dim=0).unsqueeze(0))

            # Fixed Sobel & smooth kernels for GPU Structure-Tensor Tangent Flow
            kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
            ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
            self.register_buffer("sobel_x", kx)
            self.register_buffer("sobel_y", ky)

            g1 = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0])
            g2 = (g1[:, None] * g1[None, :]) / 256.0
            self.register_buffer("flow_blur", g2.view(1, 1, 5, 5))

        @torch.no_grad()
        def _tangent_flow(self, rgb: torch.Tensor) -> torch.Tensor:
            """Compute coherent Structure-Tensor tangent orientation (cos2t, sin2t) in [-1, 1] (FP32 NaN-safe)."""
            with torch.amp.autocast(device_type=rgb.device.type, enabled=False):
                rgb_f = rgb.float()
                gray = 0.299 * rgb_f[:, 0:1] + 0.587 * rgb_f[:, 1:2] + 0.114 * rgb_f[:, 2:3]
                gx = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="reflect"), self.sobel_x.float())
                gy = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="reflect"), self.sobel_y.float())
                fb = self.flow_blur.float()
                jxx = F.conv2d(F.pad(gx * gx, (2, 2, 2, 2), mode="reflect"), fb)
                jyy = F.conv2d(F.pad(gy * gy, (2, 2, 2, 2), mode="reflect"), fb)
                jxy = F.conv2d(F.pad(gx * gy, (2, 2, 2, 2), mode="reflect"), fb)

                # Tangent direction is perpendicular to gradient -> negate double-angle components
                diff_j = jyy - jxx
                two_jxy = -2.0 * jxy
                mag = torch.sqrt((diff_j * diff_j + two_jxy * two_jxy).clamp(min=0.0) + 1e-6)
                denom = mag.clamp(min=1e-4)
                trace = (jxx + jyy).clamp(min=0.0) + 1e-4
                coh = (mag / trace).clamp(0.0, 1.0) * torch.tanh(trace * 4.0)
                c2 = (diff_j / denom) * coh
                s2 = (two_jxy / denom) * coh
                out = torch.cat([c2, s2], dim=1)
                return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

        def forward(self, target: torch.Tensor, canvas: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            bsz = target.shape[0]
            if target.shape[-1] != self.img_size or target.shape[-2] != self.img_size:
                target = F.interpolate(target, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
            if canvas.shape[-1] != self.img_size or canvas.shape[-2] != self.img_size:
                canvas = F.interpolate(canvas, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
            flow = self._tangent_flow(target).to(dtype=target.dtype)
            coords = self.coord_grid.expand(bsz, -1, -1, -1).to(dtype=target.dtype)
            diff = target - canvas
            x = torch.cat([target, canvas, diff, flow, coords], dim=1)
            feat = self.encoder(x)
            if feat.shape[-1] != self.feat_grid or feat.shape[-2] != self.feat_grid:
                feat = F.adaptive_avg_pool2d(feat, (self.feat_grid, self.feat_grid))
            mem = feat.flatten(2).transpose(1, 2) + self.pos_embed
            q = self.stroke_queries.expand(bsz, -1, -1)
            h = self.norm(self.decoder(q, mem))
            params = torch.sigmoid(self.param_head(h))
            decisions = self.decision_head(h).squeeze(-1)
            return params, decisions


def _is_specialist_model_healthy(model, patch_size: int, device) -> bool:
    """
    Fast (~35ms) sanity check verifying a loaded specialist `.pt` outputs finite,
    angle-diverse curved strokes (NOT collapsed to uniform vertical/horizontal barcode stripes).
    """
    try:
        ys = torch.linspace(0.0, 1.0, patch_size, device=device).view(1, 1, patch_size, 1)
        xs = torch.linspace(0.0, 1.0, patch_size, device=device).view(1, 1, 1, patch_size)
        # Batch of 3 diverse test targets: horizontal gradient, vertical gradient, concentric rings
        t1 = torch.cat([xs.expand(1, 1, patch_size, patch_size), 1.0 - xs.expand(1, 1, patch_size, patch_size), torch.full((1, 1, patch_size, patch_size), 0.5, device=device)], dim=1)
        t2 = torch.cat([ys.expand(1, 1, patch_size, patch_size), torch.full((1, 1, patch_size, patch_size), 0.4, device=device), 1.0 - ys.expand(1, 1, patch_size, patch_size)], dim=1)
        ring = (((xs - 0.5) ** 2 + (ys - 0.5) ** 2) < 0.09).float()
        t3 = torch.cat([ring, 0.5 * xs + 0.5 * ys, 1.0 - ring], dim=1)
        tgt = torch.cat([t1, t2, t3], dim=0)
        cnv = torch.ones_like(tgt)
        with torch.no_grad():
            pr, dl = model(tgt, cnv)
        if not (torch.isfinite(pr).all() and torch.isfinite(dl).all()):
            return False
        p = pr.float().cpu().numpy().reshape(-1, 10)
        dx = np.abs(p[:, 4] - p[:, 0])
        dy = np.abs(p[:, 5] - p[:, 1])
        chord = np.hypot(dx, dy)
        # 1. Collapsed vertical/horizontal barcode detector
        vert_bars = float(np.mean((dy > 0.65) & (dx < 0.22)))
        horiz_bars = float(np.mean((dx > 0.65) & (dy < 0.22)))
        ratio = (float(dy.mean()) + 1e-4) / (float(dx.mean()) + 1e-4)
        # 2. Collapsed invisible-dot / single-point mode collapse detector
        mean_chord = float(chord.mean())
        mean_r = float(p[:, 6].mean())
        pos_spread = float(np.std(p[:, 0]) + np.std(p[:, 1]))
        if (
            vert_bars >= 0.45
            or horiz_bars >= 0.45
            or ratio > 2.8
            or ratio < (1.0 / 2.8)
            or mean_chord < 0.06
            or mean_r < 0.05
            or pos_spread < 0.12
        ):
            return False
        return True
    except Exception:
        return False


def get_available_specialists() -> Dict[str, bool]:
    return {k: (p.exists() and p.is_file()) for k, p in SPECIALIST_MODEL_FILES.items()}


def get_master_status_text() -> Tuple[str, str]:
    """Return (status_text, hex_color) showing loaded specialist models & GPU availability."""
    if not TORCH_AVAILABLE:
        return (torch_missing_status(), "#f87171")
    avail = get_available_specialists()

    def _badge(name: str) -> str:
        if not avail.get(name, False):
            return "○"
        path = SPECIALIST_MODEL_FILES[name]
        for (p_str, _mt, _dev), (m_obj, meta) in _MASTER_MODEL_CACHE.items():
            if p_str == str(path) and m_obj is None and meta.get("collapsed"):
                return "⚠️"
        return "✓"

    p_ic = _badge("portrait")
    l_ic = _badge("landscape")
    a_ic = _badge("anime")
    n_ok = int(p_ic == "✓") + int(l_ic == "✓") + int(a_ic == "✓")
    has_warn = "⚠️" in (p_ic, l_ic, a_ic)
    gpu_tag = "CUDA" if torch.cuda.is_available() else "CPU"
    if has_warn:
        return (f"🟠 Portre {p_ic} | Manzara {l_ic} | Anime {a_ic} (⚠️ eski model atlandı, sağlıklı AI aktif)", "#fb923c")
    if n_ok == 3:
        return (f"🟢 Tüm Uzmanlar Hazır ({gpu_tag}): Portre {p_ic} | Manzara {l_ic} | Anime {a_ic}", "#34d399")
    if n_ok > 0:
        return (f"🟢 Uzmanlar ({gpu_tag}): Portre {p_ic} | Manzara {l_ic} | Anime {a_ic}", "#34d399")
    if avail["base"] or LEGACY_MODEL_PATH.exists():
        return (f"🟡 Portre {p_ic} | Manzara {l_ic} | Anime {a_ic} (Mevcut AI + Koreografi Hazır)", "#fbbf24")
    return (f"🟡 Uzman .pt bekleniyor (GPU Akış + İnsan Koreografisi Hazır)", "#fbbf24")


def _load_specialist_model(
    specialist: str,
    device,
) -> Tuple[Optional[object], dict]:
    """
    Load specialist `.pt` (`portrait` | `landscape` | `anime`) with automatic collapse-guard
    and clean fallback chain:
      specialist.pt -> master_base.pt -> legacy artist_transformer.pt -> None
    """
    if not TORCH_AVAILABLE:
        return None, {}

    candidates: List[Tuple[str, Path]] = []
    if specialist in SPECIALIST_MODEL_FILES:
        candidates.append((specialist, SPECIALIST_MODEL_FILES[specialist]))
    if "base" in SPECIALIST_MODEL_FILES:
        candidates.append(("base", SPECIALIST_MODEL_FILES["base"]))

    for tag, path in candidates:
        if not path.exists() or not path.is_file():
            continue
        stat = path.stat()
        ckey = (str(path), stat.st_mtime, str(device))
        if ckey in _MASTER_MODEL_CACHE:
            cached_m, cached_meta = _MASTER_MODEL_CACHE[ckey]
            if cached_m is not None:
                return cached_m, cached_meta
            continue
        try:
            ckpt = torch.load(path, map_location=device, weights_only=False)
            arch = ckpt.get("arch", "")
            cfg = ckpt.get("config", {})
            if arch == "master_artist_v1":
                patch_sz = int(cfg.get("img_size", 128))
                model = MasterArtistTransformer(
                    img_size=patch_sz,
                    num_strokes=int(cfg.get("num_strokes", 16)),
                    d_model=int(cfg.get("d_model", 384)),
                    nhead=int(cfg.get("nhead", 8)),
                    num_dec_layers=int(cfg.get("num_dec_layers", 4)),
                    feat_grid=int(cfg.get("feat_grid", 16)),
                ).to(device)
                model.load_state_dict(ckpt["model_state"], strict=True)
                model.eval()
                if not _is_specialist_model_healthy(model, patch_sz, device):
                    # Cache negative result so we don't re-load a collapsed barcode checkpoint every call
                    _MASTER_MODEL_CACHE[ckey] = (None, {"collapsed": True, "label": tag})
                    del model
                    continue
                meta = {
                    "arch": "master_artist_v1",
                    "patch_size": patch_sz,
                    "num_strokes": int(cfg.get("num_strokes", 16)),
                    "r_base": 0.012,
                    "r_span": float(cfg.get("r_span", 0.18)),
                    "label": tag,
                }
                _MASTER_MODEL_CACHE[ckey] = (model, meta)
                return model, meta
        except Exception:
            continue

    # Fallback to existing 64x64 Paint Transformer++ if present
    legacy = _load_legacy_transformer(device)
    if legacy is not None:
        return legacy, {
            "arch": "legacy_64",
            "patch_size": 64,
            "num_strokes": int(getattr(legacy, "num_strokes", 12)),
            "r_base": 0.02,
            "r_span": 0.26,
            "label": "legacy",
        }
    return None, {}


# ---------------------------------------------------------------------------
# 2. Semantic Scene Analyzer (YOLOv8-Seg + Multi-Orientation Face + Anime)
# ---------------------------------------------------------------------------
def _get_yolo_seg_model():
    global _YOLO_SEG_MODEL, _YOLO_SEG_TRIED
    if _YOLO_SEG_MODEL is not None:
        return _YOLO_SEG_MODEL
    if _YOLO_SEG_TRIED:
        return None
    try:
        from ultralytics import YOLO  # type: ignore

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        seg_path = MODELS_DIR / "yolov8n-seg.pt"
        # Load cached local weights if present; otherwise allow ultralytics one-time download (~6.7 MB)
        _YOLO_SEG_MODEL = YOLO(str(seg_path))
        _YOLO_SEG_TRIED = True
    except ImportError:
        _YOLO_SEG_MODEL = None
        _YOLO_SEG_TRIED = True
    except Exception:
        _YOLO_SEG_MODEL = None
    return _YOLO_SEG_MODEL


def _synthesize_face_boost_from_zone(
    rgb_u8: np.ndarray,
    gray_u8: np.ndarray,
    face_zone: np.ndarray,
) -> np.ndarray:
    """
    Build a smooth `[0.0, 1.15]` attention boost inside `face_zone` when OpenCV Haar cascades
    miss anime/stylized faces (or XML files are absent). Emphasizes fine facial ridges
    (eyes, eyelashes, nose, lips) over smooth skin while keeping the whole face elevated.
    """
    h, w = gray_u8.shape
    if not np.any(face_zone):
        return np.zeros((h, w), dtype=np.float32)

    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    bh_g = cv2.morphologyEx(gray_u8, cv2.MORPH_BLACKHAT, k7)
    bh_ch = np.maximum(
        cv2.morphologyEx(rgb_u8[:, :, 1], cv2.MORPH_BLACKHAT, k7),
        cv2.morphologyEx(rgb_u8[:, :, 2], cv2.MORPH_BLACKHAT, k7),
    )
    ridge = np.maximum(bh_g, bh_ch).astype(np.float32)
    r_p95 = float(np.percentile(ridge[face_zone], 95.0)) + 1e-4
    r_norm = np.clip(ridge / max(18.0, r_p95), 0.0, 1.0)
    k_r = max(5, int(round(min(h, w) * 0.025)) | 1)
    r_soft = cv2.GaussianBlur(r_norm, (k_r, k_r), 0)

    fz_f = face_zone.astype(np.float32)
    k_b = max(9, int(round(min(h, w) * 0.055)) | 1)
    base_f = cv2.GaussianBlur(fz_f, (k_b, k_b), 0)
    boost = base_f * (0.52 + 0.65 * np.clip(r_soft * 1.4, 0.0, 1.0))
    return np.clip(boost, 0.0, 1.15).astype(np.float32)


def _estimate_yolo_face_boost(rgb_u8: np.ndarray, gray_u8: np.ndarray) -> np.ndarray:
    """
    Lightweight YOLO-person upper-head/face boost fallback shared with Galeri Pro
    when OpenCV Haar cascades find nothing (e.g. anime characters or missing XMLs).
    Returns all zeros on pure landscapes / non-character scenes.
    """
    h, w = gray_u8.shape
    yolo = _get_yolo_seg_model()
    if yolo is None:
        return np.zeros((h, w), dtype=np.float32)
    try:
        bgr_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        res = yolo.predict(bgr_u8, imgsz=384, conf=0.17, verbose=False)
        if not (res and res[0].masks is not None and res[0].boxes is not None):
            return np.zeros((h, w), dtype=np.float32)
        classes = res[0].boxes.cls.detach().cpu().numpy().astype(int)
        confs = res[0].boxes.conf.detach().cpu().numpy()
        masks_np = res[0].masks.data.detach().cpu().numpy()
        person_comb = np.zeros((h, w), dtype=bool)
        for cls_id, cf, m_raw in zip(classes, confs, masks_np):
            if cls_id == 0 and float(cf) >= 0.17:
                m_res = cv2.resize(m_raw.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.45
                person_comb |= m_res
        if float(np.mean(person_comb)) < 0.03:
            return np.zeros((h, w), dtype=np.float32)
        ys_s, xs_s = np.where(person_comb)
        sy0, sy1 = int(ys_s.min()), int(ys_s.max())
        sx0, sx1 = int(xs_s.min()), int(xs_s.max())
        sw_f = max(8, sx1 - sx0)
        sh_f = max(8, sy1 - sy0)
        ell = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(
            ell,
            ((sx0 + sx1) // 2, sy0 + int(round(sh_f * 0.34))),
            (max(4, int(round(sw_f * 0.38))), max(4, int(round(sh_f * 0.31)))),
            0,
            0,
            360,
            255,
            -1,
        )
        fz = (ell > 0) & person_comb
        if float(np.mean(fz)) < 0.02:
            return np.zeros((h, w), dtype=np.float32)
        return _synthesize_face_boost_from_zone(rgb_u8, gray_u8, fz)
    except Exception:
        return np.zeros((h, w), dtype=np.float32)


def _detect_face_mask_multi_angle(gray_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Detect faces/eyes across 0°, 90°, 270° orientations so tilted/side-lying portraits work too.
    Returns `(face_mask_bool, face_boost_f32, face_area_ratio)`.
    """
    h, w = gray_u8.shape
    best_boost = _compute_face_and_eye_boost(gray_u8)
    best_max = float(best_boost.max())

    if best_max < 0.25:
        for rot_code, inv_code in (
            (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE),
            (cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE),
        ):
            g_rot = cv2.rotate(gray_u8, rot_code)
            b_rot = _compute_face_and_eye_boost(g_rot)
            if float(b_rot.max()) > best_max + 0.10:
                best_boost = cv2.rotate(b_rot, inv_code)
                best_max = float(best_boost.max())

    face_mask = best_boost >= 0.22
    if np.any(face_mask):
        k_pad = max(5, int(round(min(h, w) * 0.04)) | 1)
        face_mask = cv2.dilate(face_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_pad, k_pad))) > 0
    area_ratio = float(np.mean(face_mask))
    return face_mask, best_boost.astype(np.float32), area_ratio


def _detect_anime_score(rgb_u8: np.ndarray) -> float:
    """
    Estimate how strongly an image resembles anime / cel-shaded illustration [0.0, 1.0].
    High when flat-color regions + crisp dark ink lines + high chromatic saturation coexist.
    """
    h, w = rgb_u8.shape[:2]
    scale = min(1.0, 256.0 / float(max(1, h, w)))
    small = cv2.resize(rgb_u8, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)

    # Local gradient flatness ratio (cel-shaded art has large smooth patches separated by crisp lines)
    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    flat_ratio = float(np.mean(gmag < 12.0))
    sharp_edge_ratio = float(np.mean(gmag > 90.0))

    # Dark crisp contour ink lines (BOTH classic black ink AND soft pastel rose/violet/grey anime lineart!)
    dark_edges = (gmag > 70.0) & (gray < 85)
    ink_ratio = float(np.mean(dark_edges))
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    bh_small = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k7)
    bh_ch_sm = np.maximum(
        np.maximum(
            cv2.morphologyEx(small[:, :, 0], cv2.MORPH_BLACKHAT, k7),
            cv2.morphologyEx(small[:, :, 1], cv2.MORPH_BLACKHAT, k7),
        ),
        cv2.morphologyEx(small[:, :, 2], cv2.MORPH_BLACKHAT, k7),
    )
    soft_ink_ratio = float(np.mean((bh_small >= 26) & (gray <= 155)))
    pastel_ink_ratio = float(np.mean((bh_ch_sm >= 22) & (gray <= 215)))
    mean_lum = float(np.mean(gray))

    # Color saturation profile
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    vivid_ratio = float(np.mean(sat > 0.50))
    pastel_ratio = float(np.mean((sat > 0.14) & (gray > 150)))
    mono_ratio = float(np.mean(sat < 0.08))

    # Score: cel-art (flat + sharp dark ink), pastel/bright anime (colorful lineart + dark-ridge outlines),
    # textured-BG anime (crisp dark ink + vivid saturation), or manga (mono + strong dark ink)
    score = 0.0
    if flat_ratio > 0.56 and sharp_edge_ratio > 0.035:
        score += 0.45
    elif (
        mean_lum >= 138.0
        and soft_ink_ratio >= 0.048
        and sharp_edge_ratio >= 0.20
        and (pastel_ratio >= 0.35 or (pastel_ratio >= 0.15 and pastel_ink_ratio >= 0.12 and flat_ratio >= 0.26))
    ):
        score += 0.52
    elif flat_ratio > 0.48 and soft_ink_ratio > 0.025 and (pastel_ratio > 0.30 or mean_lum >= 150.0):
        score += 0.50
    elif flat_ratio > 0.22 and sharp_edge_ratio > 0.085 and ink_ratio > 0.045 and vivid_ratio > 0.45:
        score += 0.40
    if ink_ratio > 0.025:
        score += min(0.35, ink_ratio * 6.0)
    elif soft_ink_ratio > 0.020:
        score += min(0.35, soft_ink_ratio * 5.0)
    if vivid_ratio > 0.25 and flat_ratio > 0.52:
        score += 0.25
    elif mean_lum >= 138.0 and soft_ink_ratio >= 0.048 and (pastel_ratio >= 0.35 or (pastel_ratio >= 0.15 and pastel_ink_ratio >= 0.12)):
        score += 0.22
    elif vivid_ratio > 0.55 and ink_ratio > 0.045:
        score += 0.15
    if mono_ratio > 0.80 and ink_ratio > 0.035:
        score += 0.30
    return float(min(1.0, score))


def _segment_scene_regions(
    rgb_u8: np.ndarray,
    gray_u8: np.ndarray,
    requested_expert: str = "auto",
) -> dict:
    """
    Decompose scene into semantic masks:
      - `bg_mask`: background / scenery
      - `body_mask`: foreground person / subject excluding face
      - `face_mask`: face / eyes / primary focal zone
      - `face_boost`: smooth continuous attention map [0..1.2]
      - `saliency`: spectral residual visual saliency [0..1]
      - `resolved_genre`: 'portrait' | 'landscape' | 'hybrid' | 'anime'
      - `bg_specialist`: 'landscape' | 'anime' | 'portrait'
      - `fg_specialist`: 'portrait' | 'anime' | 'landscape'
    """
    h, w = gray_u8.shape
    saliency = _compute_spectral_saliency(gray_u8)
    face_mask, face_boost, face_ratio = _detect_face_mask_multi_angle(gray_u8)
    anime_score = _detect_anime_score(rgb_u8)

    # 1. Foreground subject mask via YOLOv8n-seg (person / animal / main foreground objects)
    fg_mask = np.zeros((h, w), dtype=bool)
    has_person = False
    yolo = _get_yolo_seg_model()
    if yolo is not None:
        try:
            # Ultralytics YOLO expects OpenCV BGR channel order for numpy arrays!
            # Use conf=0.17 for person (catches stylized anime characters cleanly) and 0.25 for animals.
            bgr_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
            res = yolo.predict(bgr_u8, imgsz=384, conf=0.17, verbose=False)
            if res and res[0].masks is not None and res[0].boxes is not None:
                classes = res[0].boxes.cls.detach().cpu().numpy().astype(int)
                confs = res[0].boxes.conf.detach().cpu().numpy()
                masks_np = res[0].masks.data.detach().cpu().numpy()
                person_comb = np.zeros((h, w), dtype=bool)
                other_comb = np.zeros((h, w), dtype=bool)
                for cls_id, cf, m_raw in zip(classes, confs, masks_np):
                    m_res = cv2.resize(m_raw.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.45
                    if cls_id == 0 and float(cf) >= 0.17:  # COCO person (including anime portraits)
                        person_comb |= m_res
                        has_person = True
                    elif cls_id in (14, 15, 16, 17, 18, 19, 20, 21, 22, 23) and float(cf) >= 0.25:  # birds/cats/dogs/animals
                        other_comb |= m_res
                if np.any(person_comb):
                    fg_mask = person_comb
                elif np.any(other_comb):
                    fg_mask = other_comb
        except Exception:
            pass

    # 2. Fallback foreground estimation if YOLO found nothing but face exists
    if not np.any(fg_mask) and np.any(face_mask):
        has_person = True
        ys_f, xs_f = np.where(face_mask)
        fx0, fx1 = int(xs_f.min()), int(xs_f.max())
        fy0, fy1 = int(ys_f.min()), int(ys_f.max())
        fw = max(8, fx1 - fx0)
        fh = max(8, fy1 - fy0)
        cx_f = (fx0 + fx1) // 2
        cy_f = (fy0 + fy1) // 2
        est = np.zeros((h, w), dtype=np.uint8)
        # Head + hair ellipse
        cv2.ellipse(est, (cx_f, cy_f), (int(fw * 0.95), int(fh * 1.05)), 0, 0, 360, 255, -1)
        # Shoulders / torso ellipse below face
        cv2.ellipse(est, (cx_f, min(h - 1, cy_f + int(fh * 1.45))), (int(fw * 1.85), int(fh * 1.55)), 0, 0, 360, 255, -1)
        fg_mask = (est > 0) | face_mask

    # Ensure face_mask is always part of foreground
    if np.any(face_mask):
        fg_mask = fg_mask | face_mask

    fg_ratio = float(np.mean(fg_mask))

    # 3. If YOLO/Haar missed the subject (cartoon/anime mascot, chibi, still-life, meme, or landscape):
    #    separate true foreground objects from the backdrop (and fill enclosed interiors like character bellies!)
    #    so characters/props/hearts are NEVER dumped into coarse 17px-only background wash!
    if fg_ratio < 0.03:
        img_lab = _rgb_array_to_lab(rgb_u8).astype(np.float32)
        b_px = np.concatenate(
            [
                img_lab[:4, :, :].reshape(-1, 3),
                img_lab[-4:, :, :].reshape(-1, 3),
                img_lab[:, :4, :].reshape(-1, 3),
                img_lab[:, -4:, :].reshape(-1, 3),
            ],
            axis=0,
        )
        border_med = np.median(b_px, axis=0)
        d_border = np.linalg.norm(img_lab - border_med.reshape(1, 1, 3), axis=2)
        border_spread = float(np.percentile(np.linalg.norm(b_px - border_med.reshape(1, 3), axis=1), 85.0))

        focal = None
        if border_spread <= 28.0:
            thr_b = max(14.0, border_spread * 1.45)
            blur_g = cv2.GaussianBlur(gray_u8, (3, 3), 0.8)
            ed_b = cv2.Canny(blur_g, 45, 130) > 0
            raw_obj = (d_border >= thr_b) | ed_b | (saliency >= 0.38)
            k_cl = max(5, int(round(min(h, w) * 0.024)) | 1)
            k_ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_cl, k_cl))
            closed_obj = cv2.morphologyEx(raw_obj.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k_ell) > 0
            # Flood-fill interior regions enclosed by character outlines (e.g. white belly/face)
            inv_obj = (~closed_obj).astype(np.uint8)
            n_h, h_lbl, _, _ = cv2.connectedComponentsWithStats(inv_obj, connectivity=4)
            if n_h > 1:
                touch_b = set(np.unique(h_lbl[0, :]).tolist())
                touch_b.update(np.unique(h_lbl[h - 1, :]).tolist())
                touch_b.update(np.unique(h_lbl[:, 0]).tolist())
                touch_b.update(np.unique(h_lbl[:, w - 1]).tolist())
                touch_b.discard(0)
                keep_bg_lut = np.zeros(n_h, dtype=bool)
                for tb in touch_b:
                    keep_bg_lut[int(tb)] = True
                closed_obj = ~keep_bg_lut[h_lbl]
            n_fg, fg_lbl, fg_st, _ = cv2.connectedComponentsWithStats(closed_obj.astype(np.uint8), connectivity=8)
            if n_fg > 1:
                min_obj_ar = max(24, int(round(h * w * 0.0005)))
                keep_fg = np.zeros(n_fg, dtype=bool)
                keep_fg[1:] = fg_st[1:, cv2.CC_STAT_AREA] >= min_obj_ar
                closed_obj = keep_fg[fg_lbl]
            obj_frac = float(np.mean(closed_obj))
            if 0.08 <= obj_frac <= 0.86:
                focal = closed_obj

        if focal is None:
            is_fullbleed_anime = ((requested_expert or "auto").lower() == "anime") or (anime_score >= 0.55)
            if is_fullbleed_anime:
                # Full-bleed anime/illustration close-up where YOLO & Haar missed the character:
                # NEVER chop the character's face, eyes, hair, or props into Swiss-cheese `bg_mask` holes!
                # Keep the entire artwork as foreground `body_mask` and focus `face_zone` cleanly on the
                # central-upper high-detail core (eyes/face/lollipop/stars)!
                body_mask = np.ones((h, w), dtype=bool)
                ell_a = np.zeros((h, w), dtype=np.uint8)
                cv2.ellipse(
                    ell_a,
                    (w // 2, int(round(h * 0.42))),
                    (max(8, int(round(w * 0.38))), max(8, int(round(h * 0.34)))),
                    0, 0, 360, 255, -1,
                )
                gx_s = cv2.Sobel(gray_u8.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
                gy_s = cv2.Sobel(gray_u8.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
                ed_e = cv2.GaussianBlur(np.hypot(gx_s, gy_s), (11, 11), 0)
                ed_n = ed_e / (float(np.percentile(ed_e, 98.0)) + 1e-4)
                hi_det = (0.5 * saliency + 0.5 * np.clip(ed_n, 0.0, 1.0)) >= float(np.percentile(0.5 * saliency + 0.5 * np.clip(ed_n, 0.0, 1.0), 68.0))
                face_zone = (ell_a > 0) | hi_det
                bg_mask = np.zeros((h, w), dtype=bool)
                if float(face_boost.max()) < 0.15 and np.any(face_zone):
                    face_boost = _synthesize_face_boost_from_zone(rgb_u8, gray_u8, face_zone)
            else:
                # Complex scenic / full-bleed landscape: keep top ~45% edge+saliency focal structure
                gx_s = cv2.Sobel(gray_u8.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
                gy_s = cv2.Sobel(gray_u8.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
                ed_e = cv2.GaussianBlur(np.hypot(gx_s, gy_s), (15, 15), 0)
                ed_n = ed_e / (float(np.percentile(ed_e, 98.0)) + 1e-4)
                comb_sal = 0.55 * saliency + 0.45 * np.clip(ed_n, 0.0, 1.0)
                focal_thr = float(np.percentile(comb_sal, 55.0))
                focal = comb_sal >= max(0.22, focal_thr)
                k_m = max(7, int(round(min(h, w) * 0.03)) | 1)
                focal = cv2.morphologyEx(focal.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k_m, k_m), np.uint8)) > 0

                body_mask = focal
                fg_sal_v = saliency[body_mask]
                f_thr = max(0.45, float(np.percentile(fg_sal_v, 80.0))) if fg_sal_v.size else 0.58
                face_zone = body_mask & (saliency >= f_thr)
                k_fz = max(5, int(round(min(h, w) * 0.025)) | 1)
                face_zone = (
                    cv2.morphologyEx(face_zone.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k_fz, k_fz), np.uint8)) > 0
                ) & body_mask
                bg_mask = ~body_mask
        else:
            body_mask = focal
            fg_sal_v = saliency[body_mask]
            f_thr = max(0.45, float(np.percentile(fg_sal_v, 80.0))) if fg_sal_v.size else 0.58
            face_zone = body_mask & (saliency >= f_thr)
            k_fz = max(5, int(round(min(h, w) * 0.025)) | 1)
            face_zone = (
                cv2.morphologyEx(face_zone.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k_fz, k_fz), np.uint8)) > 0
            ) & body_mask
            bg_mask = ~body_mask
    else:
        bg_mask = ~fg_mask
        body_mask = fg_mask & (~face_mask)
        if np.any(face_mask):
            face_zone = face_mask
        elif has_person:
            # Human subject without frontal Haar face (e.g. anime/makeup/tilted portrait):
            # Use a natural upper head/face ellipse strictly for fine portrait detail boost.
            ys_s, xs_s = np.where(fg_mask)
            sy0, sy1 = int(ys_s.min()), int(ys_s.max())
            sx0, sx1 = int(xs_s.min()), int(xs_s.max())
            sw_f = max(8, sx1 - sx0)
            sh_f = max(8, sy1 - sy0)
            ell = np.zeros((h, w), dtype=np.uint8)
            cv2.ellipse(
                ell,
                ((sx0 + sx1) // 2, sy0 + int(round(sh_f * 0.34))),
                (max(4, int(round(sw_f * 0.38))), max(4, int(round(sh_f * 0.32)))),
                0,
                0,
                360,
                255,
                -1,
            )
            face_zone = (ell > 0) & fg_mask
            if float(np.mean(face_zone)) < 0.04:
                top_cut = sy0 + int(round(sh_f * 0.58))
                face_zone = fg_mask.copy()
                face_zone[top_cut:, :] = False
            body_mask = fg_mask & (~face_zone)
            if float(face_boost.max()) < 0.15 and np.any(face_zone):
                face_boost = _synthesize_face_boost_from_zone(rgb_u8, gray_u8, face_zone)
        else:
            # Non-human subject (cat/dog/bird/object): NEVER stamp a fake geometric oval across the belly!
            # Follow natural high-saliency detail (animal's actual head/eyes/ears) seamlessly!
            fg_sal = saliency[fg_mask]
            sal_thr = max(0.45, float(np.percentile(fg_sal, 78.0))) if fg_sal.size else 0.55
            face_zone = fg_mask & (saliency >= sal_thr)
            k_fz = max(5, int(round(min(h, w) * 0.025)) | 1)
            face_zone = (cv2.morphologyEx(face_zone.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k_fz, k_fz), np.uint8)) > 0) & fg_mask
            body_mask = fg_mask & (~face_zone)

    # 4. Resolve expert routing (`auto` vs manual override)
    req = (requested_expert or "auto").lower()
    if req in ("portrait", "landscape", "anime"):
        resolved_genre = req
    else:
        if anime_score >= 0.62:
            resolved_genre = "anime"
        elif face_ratio >= 0.075 or (has_person and fg_ratio >= 0.48):
            resolved_genre = "portrait"
        elif has_person and fg_ratio >= 0.045:
            resolved_genre = "hybrid"
        else:
            resolved_genre = "landscape"

    if resolved_genre == "anime":
        has_anime_pt = SPECIALIST_MODEL_FILES["anime"].exists()
        bg_spec = "anime" if has_anime_pt else "landscape"
        fg_spec = "anime" if has_anime_pt else ("portrait" if (has_person or face_ratio > 0.0) else "landscape")
    elif resolved_genre == "portrait":
        bg_spec, fg_spec = "landscape", "portrait"
    elif resolved_genre == "hybrid":
        bg_spec, fg_spec = "landscape", "portrait"
    else:
        bg_spec, fg_spec = "landscape", "landscape"

    return {
        "bg_mask": bg_mask,
        "body_mask": body_mask,
        "face_mask": face_zone,
        "fg_mask": fg_mask if fg_ratio >= 0.03 else body_mask,
        "face_boost": face_boost,
        "saliency": saliency,
        "has_person": has_person,
        "anime_score": anime_score,
        "resolved_genre": resolved_genre,
        "bg_specialist": bg_spec,
        "fg_specialist": fg_spec,
    }


# ---------------------------------------------------------------------------
# 3. Gesture Underdrawing Sketch Extractor (Phase 1 — Human Blocking-In)
# ---------------------------------------------------------------------------
def _sample_bezier_np(
    x0: float,
    y0: float,
    cx: float,
    cy: float,
    x1: float,
    y1: float,
    n_pts: int = 10,
) -> np.ndarray:
    """Sample a quadratic Bezier curve in working pixel coordinates as float32 `(n_pts, 2)`."""
    ts = np.linspace(0.0, 1.0, max(2, int(n_pts)), dtype=np.float32)
    omt = 1.0 - ts
    xs = omt * omt * x0 + 2.0 * omt * ts * cx + ts * ts * x1
    ys = omt * omt * y0 + 2.0 * omt * ts * cy + ts * ts * y1
    return np.stack([xs, ys], axis=1)


def _build_gesture_sketch_strokes(
    work_rgb_u8: np.ndarray,
    fg_mask: np.ndarray,
    face_mask: np.ndarray,
    scale_x: float,
    scale_y: float,
    dx: int,
    dy: int,
    is_anime: bool = False,
    max_strokes: int = 65,
) -> List[Stroke]:
    """
    Extract long, confident, sweeping structural gesture lines (shoulders, jawline,
    hair silhouette, eyes/brows, horizon) just like a human painter's charcoal underdrawing.
    Strictly rejects noisy short speckle edges.
    """
    h, w = work_rgb_u8.shape[:2]
    gray = cv2.cvtColor(work_rgb_u8, cv2.COLOR_RGB2GRAY)
    smooth = cv2.bilateralFilter(gray, 7, 45, 45)

    # Strong structural Canny edges
    med = float(np.median(smooth))
    lo = max(28.0, med * 0.55)
    hi = min(220.0, max(lo * 2.1, med * 1.45))
    edges = cv2.Canny(smooth, lo, hi)

    # Emphasize subject silhouette + face structure, thin out busy background clutter
    if np.any(fg_mask):
        fg_u8 = fg_mask.astype(np.uint8) * 255
        sil = cv2.Canny(cv2.GaussianBlur(fg_u8, (5, 5), 0), 60, 150)
        bg_edges = cv2.Canny(cv2.GaussianBlur(gray, (9, 9), 2.0), hi * 0.85, min(250.0, hi * 1.6))
        edges = np.where(fg_mask | face_mask, edges, bg_edges) | sil

    # Trace connected edge chains & merge collinear curves into long sweeping artist lines
    raw_chains = _trace_open_edge_chains(edges, dx=0, dy=0, min_chain_len=14 if not is_anime else 10, simplify_eps=1.6)
    if not raw_chains:
        return []
    merged = merge_flowing_strokes(raw_chains, max_gap_px=8.0, min_cos_angle=0.50, max_merged_len=420.0)

    # Score each gesture stroke by length + importance (face/silhouette boost)
    scored: List[Tuple[float, Stroke]] = []
    min_len_px = max(14.0, min(h, w) * (0.032 if is_anime else 0.045))
    for ch in merged:
        if len(ch) < 2:
            continue
        length = sum(math.hypot(ch[i][0] - ch[i - 1][0], ch[i][1] - ch[i - 1][1]) for i in range(1, len(ch)))
        if length < min_len_px:
            continue
        # Sample importance along chain
        imp = 1.0
        n_face = 0
        n_fg = 0
        for px, py in ch[:: max(1, len(ch) // 8)]:
            ix = max(0, min(w - 1, int(round(px))))
            iy = max(0, min(h - 1, int(round(py))))
            if face_mask[iy, ix]:
                n_face += 1
            if fg_mask[iy, ix]:
                n_fg += 1
        imp += 1.2 * (n_face > 0) + 0.5 * (n_fg > 0)
        scored.append((length * imp, ch))

    scored.sort(key=lambda t: t[0], reverse=True)
    chosen = [ch for _, ch in scored[:max_strokes]]
    if not chosen:
        return []

    # Map to screen canvas coords & order spatially so the hand glides naturally across the silhouette
    canvas_strokes: List[Stroke] = []
    for ch in chosen:
        st: Stroke = []
        for px, py in ch:
            cx_s = dx + int(round(px * scale_x))
            cy_s = dy + int(round(py * scale_y))
            if not st or abs(cx_s - st[-1][0]) + abs(cy_s - st[-1][1]) >= 2:
                st.append((cx_s, cy_s))
        if len(st) >= 2:
            canvas_strokes.append(st)
    return _sort_strokes_nearest(canvas_strokes)


# ---------------------------------------------------------------------------
# 4. Main Public Builder: Master Artist ("👑 Usta Ressam — İnsan Gibi")
# ---------------------------------------------------------------------------
def build_master_artist_plan(
    img: Image.Image,
    canvas_rect: Tuple[int, int, int, int],
    mode: str,  # "outline" | "palette" | "wheel" | "hex" | "layers"
    palette_swatches: Optional[Sequence[PaletteSwatch]] = None,
    num_colors: int = 32,
    brush_step: int = 3,
    skip_white: bool = True,
    no_white_color: bool = False,
    add_outline: bool = False,
    keep_aspect: bool = True,
    point_delay: float = 0.0020,
    stroke_delay: float = 0.0080,
    roblox_mode: bool = False,
    use_multi_brush: bool = True,
    allow_1px: bool = True,
    expert_mode: str = "auto",        # "auto" | "portrait" | "landscape" | "anime"
    style_feel: str = "classic",      # "classic" | "painterly"
    include_sketch: bool = True,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    preview_cb: Optional[Callable[[Image.Image], None]] = None,
) -> DrawPlan:
    """
    Generate a truly human-like, artistic, semantically choreographed brushstroke DrawPlan:
      Phase 1: Sweeping Gesture Sketch (optional)
      Phase 2: Broad Background Wash (Landscape Specialist)
      Phase 3: Subject Body, Clothing & Hair (Curved Flow + Specialist)
      Phase 4: Face, Eyes & Focal Features (Portrait Specialist + Precision GPU Polish)
      Phase 5: Final Specular Highlights & Optional Ink Accents
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("Usta Ressam modu için PyTorch (CUDA/CPU) gerekli.")

    def _cancelled() -> bool:
        return bool(cancel_check and cancel_check())

    is_mono = mode == "outline"
    if is_mono:
        return build_artist_outline_plan(
            img=img,
            canvas_rect=canvas_rect,
            outline_style="sketch",
            detail_level=5,
            simplify_eps=1.1,
            keep_aspect=keep_aspect,
            point_delay=point_delay,
            stroke_delay=stroke_delay,
            roblox_mode=roblox_mode,
        )

    is_painterly = (style_feel or "classic").lower() == "painterly"
    resized, bounds = fit_image_to_canvas(img, canvas_rect, keep_aspect=keep_aspect)
    dx, dy, dw, dh = bounds

    max_side = 600 if not is_painterly else 500
    scale = min(1.0, max_side / float(max(1, dw, dh)))
    wh = max(64, int(round(dh * scale)))
    ww = max(64, int(round(dw * scale)))
    work_rgb_u8 = np.array(resized.resize((ww, wh), Image.Resampling.LANCZOS), dtype=np.uint8)
    work_gray = cv2.cvtColor(work_rgb_u8, cv2.COLOR_RGB2GRAY)

    # Full canvas reference for exact similarity scoring & final preview
    rgb_full_hi = np.array(resized, dtype=np.uint8)
    scale_x = float(dw) / float(max(1, ww))
    scale_y = float(dh) / float(max(1, wh))
    min_dim_c = float(max(1, min(dw, dh)))
    min_dim_w = float(max(1, min(ww, wh)))

    if progress_cb:
        progress_cb(3.0, "👑 Usta Ressam: Sahne analiz ediliyor (Yüz / İnsan / Arka Plan)...")

    # --- Scene Semantic Decomposition ---
    scene = _segment_scene_regions(work_rgb_u8, work_gray, requested_expert=expert_mode)
    bg_mask = scene["bg_mask"]
    body_mask = scene["body_mask"]
    face_mask = scene["face_mask"]
    fg_subject_mask = scene["fg_mask"]
    face_boost = scene["face_boost"]
    saliency = scene["saliency"]
    resolved_genre = scene["resolved_genre"]
    bg_spec_name = scene["bg_specialist"]
    fg_spec_name = scene["fg_specialist"]

    genre_tr = {
        "portrait": "Portre",
        "landscape": "Manzara",
        "hybrid": "Hibrit (Manzara+Portre)",
        "anime": "Anime",
    }.get(resolved_genre, resolved_genre)

    if progress_cb:
        progress_cb(7.0, f"👑 Usta Ressam [{genre_tr}]: Palet & uzman modeller yükleniyor...")

    # --- Palette Extraction (full-res so tiny vivid eyes/lips/piercings stay 100% accurate!) ---
    border_bg_w = _border_background_mask(work_rgb_u8, threshold=232) if skip_white else None
    has_border_bg_w = bool(border_bg_w is not None and np.any(border_bg_w))
    paintable_w = (~border_bg_w) if has_border_bg_w else np.ones((wh, ww), dtype=bool)
    if no_white_color:
        raw_w_w = (np.min(work_rgb_u8, axis=2) >= 236) & (
            (np.max(work_rgb_u8, axis=2) - np.min(work_rgb_u8, axis=2)) <= 16
        )
        paintable_w = paintable_w & (~raw_w_w)

    if mode == "palette" and palette_swatches:
        pal_rgb = np.array([s.rgb for s in palette_swatches], dtype=np.uint8)
        swatch_coords: List[Optional[Tuple[int, int]]] = [(s.x, s.y) for s in palette_swatches]
    else:
        k_req = max(6, min(128, int(num_colors)))
        pal_rgb = _extract_kmeans_palette(rgb_full_hi, k_req, skip_white=(has_border_bg_w or no_white_color))
        if no_white_color and len(pal_rgb) > 1:
            keep_nw = [
                i for i in range(len(pal_rgb))
                if not _is_near_white((int(pal_rgb[i][0]), int(pal_rgb[i][1]), int(pal_rgb[i][2])), threshold=236)
            ]
            if keep_nw:
                pal_rgb = pal_rgb[keep_nw]
        swatch_coords = [None] * len(pal_rgb)

    white_pal_set = {
        i for i in range(len(pal_rgb))
        if _is_near_white((int(pal_rgb[i][0]), int(pal_rgb[i][1]), int(pal_rgb[i][2])), threshold=236)
    }

    # Precompute OpenCV-LAB color tables, color-affinity maps & frequency-matched Sobel target map
    pal_cv_lab = _rgb_array_to_lab(pal_rgb.reshape(1, -1, 3)).reshape(-1, 3).astype(np.float32)
    target_cv_lab = _rgb_array_to_lab(work_rgb_u8).astype(np.float32)
    k_pal = len(pal_rgb)
    pal_err_lut = np.empty((k_pal, wh, ww), dtype=np.float32)
    pal_aff_lut = np.empty((k_pal, wh, ww), dtype=np.float32)
    for ci in range(k_pal):
        err_ci = np.linalg.norm(target_cv_lab - pal_cv_lab[ci].reshape(1, 1, 3), axis=2)
        pal_err_lut[ci] = err_ci
        # Color affinity forces every color to seed strictly on its OWN true tone (silky smooth skin/hair!)
        pal_aff_lut[ci] = np.exp(-err_ci / 18.0)
    best_pal_idx_w = np.argmin(pal_err_lut, axis=0).astype(np.int32)

    # Match `compute_similarity_score`'s 300px Gaussian(3, 0.8) + Sobel frequency scale at work resolution
    k_sob = 5 if max(wh, ww) > 400 else 3
    sig_sob = 1.35 if k_sob == 5 else 0.8
    r_sob_inf = (k_sob // 2) + 1

    def _sobel_mag_w(gray_f32: np.ndarray) -> np.ndarray:
        gs = cv2.GaussianBlur(gray_f32, (k_sob, k_sob), sig_sob)
        gx_s = cv2.Sobel(gs, cv2.CV_32F, 1, 0, ksize=3)
        gy_s = cv2.Sobel(gs, cv2.CV_32F, 0, 1, ksize=3)
        return np.hypot(gx_s, gy_s).astype(np.float32)

    t_edge_mag = _sobel_mag_w(work_gray.astype(np.float32))
    e_norm_w = np.clip(t_edge_mag / (float(np.percentile(t_edge_mag, 98.0)) + 1e-4), 0.0, 1.0)
    sum_t_edge2 = float(np.sum(t_edge_mag * t_edge_mag)) + 1e-6

    # Dual-scale Structure-Tensor Tangent Flow (broad for BG/sweeps, fine for hair/eyes/folds)
    tx_broad, ty_broad = _compute_tangent_flow(work_gray, smooth_sigma=6.5)
    tx_fine, ty_fine = _compute_tangent_flow(work_gray, smooth_sigma=2.2)

    # Device & Specialist Models
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bg_model, bg_meta = _load_specialist_model(bg_spec_name, device)
    fg_model, fg_meta = (
        (bg_model, bg_meta)
        if fg_spec_name == bg_spec_name
        else _load_specialist_model(fg_spec_name, device)
    )

    # Fast GPU tensors for bounded sub-pixel Bézier polish (192px grid = ~9x faster than 600px!)
    pol_scale = min(1.0, 192.0 / float(max(1, ww, wh)))
    pw_g = max(48, int(round(ww * pol_scale)))
    ph_g = max(48, int(round(wh * pol_scale)))
    t_rgb_pol = torch.from_numpy(
        cv2.resize(work_rgb_u8, (pw_g, ph_g), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    ).permute(2, 0, 1).to(device)
    t_lab_gpu = _torch_rgb01_to_cv_lab(t_rgb_pol)
    gauss_k_gpu = _make_gaussian_kernel_2d(3, 0.7, device)
    kx_gpu = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device).view(1, 1, 3, 3)
    ky_gpu = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=device).view(1, 1, 3, 3)
    t_edge_gpu = _gpu_smooth_sobel_mag(t_rgb_pol, gauss_k_gpu, kx_gpu, ky_gpu)
    renderer_w = DifferentiableBezierRenderer(height=ph_g, width=pw_g, num_segments=8, sharpness=1.9).to(device)

    # Working canvas state (100% synchronized with full-res preview!)
    preview = Image.new("RGB", (dw, dh), (255, 255, 255))
    draw_prev = ImageDraw.Draw(preview)
    work_cur_u8 = np.full((wh, ww, 3), 255, dtype=np.uint8)
    cur_cv_lab = _rgb_array_to_lab(work_cur_u8).astype(np.float32)
    cur_err_map = np.linalg.norm(target_cv_lab - cur_cv_lab, axis=2).astype(np.float32)
    cur_edge_mag = _sobel_mag_w(cv2.cvtColor(work_cur_u8, cv2.COLOR_RGB2GRAY).astype(np.float32))

    s_de = float(np.sum(cur_err_map, dtype=np.float64))
    s_op = float(np.sum(t_edge_mag.astype(np.float64) * cur_edge_mag.astype(np.float64)))
    s_pp = float(np.sum(cur_edge_mag.astype(np.float64) ** 2))
    o_norm_f = math.sqrt(max(1e-12, sum_t_edge2))
    n_pix = float(wh * ww)

    def _eval_global_j(v_de: float, v_op: float, v_pp: float, w_struct: float = 0.28) -> float:
        """Exact `0..100` similarity objective aligned 1:1 with `compute_similarity_score`."""
        mean_de = max(0.0, v_de / n_pix)
        color_s = 100.0 * math.exp(-mean_de / 32.0)
        p_norm = math.sqrt(max(1e-12, v_pp))
        cos_s = max(0.0, v_op / (o_norm_f * p_norm + 1e-6))
        e_rat = min(o_norm_f / (p_norm + 1e-6), p_norm / (o_norm_f + 1e-6))
        struct_s = 100.0 * cos_s * (0.65 + 0.35 * e_rat)
        return (1.0 - w_struct) * color_s + w_struct * struct_s

    def _sync_from_preview(emit_live: bool = False) -> None:
        nonlocal work_cur_u8, cur_cv_lab, cur_err_map, cur_edge_mag, s_de, s_op, s_pp
        if emit_live and preview_cb is not None and not _cancelled():
            try:
                preview_cb(preview.copy())
            except Exception:
                pass
        work_cur_u8 = np.array(preview.resize((ww, wh), Image.Resampling.BILINEAR), dtype=np.uint8)
        cur_cv_lab = _rgb_array_to_lab(work_cur_u8).astype(np.float32)
        cur_err_map = np.linalg.norm(target_cv_lab - cur_cv_lab, axis=2).astype(np.float32)
        cur_edge_mag = _sobel_mag_w(cv2.cvtColor(work_cur_u8, cv2.COLOR_RGB2GRAY).astype(np.float32))
        s_de = float(np.sum(cur_err_map, dtype=np.float64))
        s_op = float(np.sum(t_edge_mag.astype(np.float64) * cur_edge_mag.astype(np.float64)))
        s_pp = float(np.sum(cur_edge_mag.astype(np.float64) ** 2))

    def _draw_layer_preview(strokes_l: List[Stroke], rgb_col: RGB, b_px: int) -> None:
        draw_strokes_on_preview(draw_prev, strokes_l, rgb_col, dx, dy, b_px)

    def _pts_w_to_canvas_stroke(pts_w: np.ndarray) -> Optional[Stroke]:
        st: Stroke = []
        for x_w, y_w in pts_w:
            cx_s = dx + int(round(float(x_w) * scale_x))
            cy_s = dy + int(round(float(y_w) * scale_y))
            cx_s = max(dx, min(dx + dw - 1, cx_s))
            cy_s = max(dy, min(dy + dh - 1, cy_s))
            if not st or abs(cx_s - st[-1][0]) + abs(cy_s - st[-1][1]) >= 2:
                st.append((cx_s, cy_s))
        if not st:
            return None
        return st

    def _try_accept_stroke(
        pts_w: np.ndarray,
        c_idx: int,
        diam_w: int,
        region_mask: Optional[np.ndarray],
        tau_j: float,
        allow_region_bleed: float = 0.35,
    ) -> bool:
        """
        Evaluate a candidate curved stroke with 100% exact binary `cv2.LINE_8` rasterization
        on `J = 0.72 * color_sim(OpenCV LAB) + 0.28 * struct_sim(Sobel)`.
        Supports true `1px..28px` diameters without clamping 1-2px strokes to thick blobs.
        """
        nonlocal s_de, s_op, s_pp
        if len(pts_w) == 0:
            return False
        thick = max(1, int(diam_w))
        rad_i = max(0, thick // 2)
        pad_bb = max(1, rad_i) + 2

        x0 = max(0, int(math.floor(float(pts_w[:, 0].min()))) - pad_bb)
        y0 = max(0, int(math.floor(float(pts_w[:, 1].min()))) - pad_bb)
        x1 = min(ww, int(math.ceil(float(pts_w[:, 0].max()))) + pad_bb + 1)
        y1 = min(wh, int(math.ceil(float(pts_w[:, 1].max()))) + pad_bb + 1)
        bw, bh = x1 - x0, y1 - y0
        if bw <= 0 or bh <= 0:
            return False

        # Rasterize opaque stroke mask in local bbox (exact cv2.LINE_8 matching Roblox/Paint!)
        m_u8 = np.zeros((bh, bw), dtype=np.uint8)
        if len(pts_w) == 1:
            cx_l = int(round(pts_w[0, 0])) - x0
            cy_l = int(round(pts_w[0, 1])) - y0
            if rad_i <= 0:
                if 0 <= cy_l < bh and 0 <= cx_l < bw:
                    m_u8[cy_l, cx_l] = 255
            else:
                cv2.circle(m_u8, (cx_l, cy_l), rad_i, 255, -1, lineType=cv2.LINE_8)
        else:
            pl = np.empty((len(pts_w), 1, 2), dtype=np.int32)
            pl[:, 0, 0] = np.round(pts_w[:, 0]).astype(np.int32) - x0
            pl[:, 0, 1] = np.round(pts_w[:, 1]).astype(np.int32) - y0
            cv2.polylines(m_u8, [pl], False, 255, thickness=thick, lineType=cv2.LINE_8)
            if rad_i >= 1:
                cv2.circle(m_u8, (int(pl[0, 0, 0]), int(pl[0, 0, 1])), rad_i, 255, -1, lineType=cv2.LINE_8)
                cv2.circle(m_u8, (int(pl[-1, 0, 0]), int(pl[-1, 0, 1])), rad_i, 255, -1, lineType=cv2.LINE_8)

        smask = m_u8 > 0
        if not np.any(smask):
            return False
        # Strictly protect pure-white studio background from floating stray dots & edge spill!
        if has_border_bg_w:
            p_sub = paintable_w[y0:y1, x0:x1]
            max_bg_spill = 0.14 if thick >= 10 else (0.09 if thick >= 5 else 0.06)
            if float(np.mean(~p_sub[smask])) > max_bg_spill:
                return False

        # Enforce semantic region ownership (prevents BG strokes from stomping over Face!)
        if region_mask is not None:
            r_sub = region_mask[y0:y1, x0:x1]
            inside_frac = float(np.mean(r_sub[smask]))
            if inside_frac < (1.0 - allow_region_bleed):
                return False

        # Stage 1: Exact OpenCV-LAB color error delta (fast reject on full real brush footprint!)
        old_e = cur_err_map[y0:y1, x0:x1][smask]
        new_e = pal_err_lut[c_idx, y0:y1, x0:x1][smask]
        n_m = float(len(old_e))
        d_sde = float(np.sum(new_e - old_e, dtype=np.float64))  # negative = improvement!
        if d_sde > 2.0 * n_m:
            return False

        # Stage 2: Bit-exact incremental local Sobel structure similarity delta on 0..100 `J` scale!
        # Must pad by `2 * r_sob_inf` around `[x0:x1]` so Gaussian+Sobel has ZERO border-reflection error at `[ix0:ix1]`!
        ix0, iy0 = max(0, x0 - r_sob_inf), max(0, y0 - r_sob_inf)
        ix1, iy1 = min(ww, x1 + r_sob_inf), min(wh, y1 + r_sob_inf)
        px0, py0 = max(0, ix0 - r_sob_inf), max(0, iy0 - r_sob_inf)
        px1, py1 = min(ww, ix1 + r_sob_inf), min(wh, iy1 + r_sob_inf)

        old_patch = work_cur_u8[py0:py1, px0:px1]
        new_patch = old_patch.copy()
        rgb_arr = pal_rgb[c_idx]
        sub_view = new_patch[(y0 - py0) : (y1 - py0), (x0 - px0) : (x1 - px0)]
        sub_view[smask] = rgb_arr

        em_new = _sobel_mag_w(cv2.cvtColor(new_patch, cv2.COLOR_RGB2GRAY).astype(np.float32))

        em_old_sub = cur_edge_mag[iy0:iy1, ix0:ix1]
        em_new_sub = em_new[(iy0 - py0) : (iy1 - py0), (ix0 - px0) : (ix1 - px0)]
        te_sub = t_edge_mag[iy0:iy1, ix0:ix1]

        d_op = float(np.sum(te_sub.astype(np.float64) * (em_new_sub.astype(np.float64) - em_old_sub.astype(np.float64))))
        d_pp = float(np.sum(em_new_sub.astype(np.float64) ** 2 - em_old_sub.astype(np.float64) ** 2))

        # Coarse base-mass brushes paint OVER the Phase 1 charcoal underdrawing -> emphasize color fill
        # so covering a sketch line with real skin/hair paint is never falsely rejected as a struct drop!
        w_st = 0.08 if thick >= 10 else (0.16 if thick >= 5 else 0.24)
        j_before = _eval_global_j(s_de, s_op, s_pp, w_struct=w_st)
        j_after = _eval_global_j(s_de + d_sde, s_op + d_op, s_pp + d_pp, w_struct=w_st)
        d_j = j_after - j_before
        # Focus discount grants finer detail acceptance on face/eyes while ALWAYS requiring d_j > 0!
        fb_m = float(np.mean(face_boost[y0:y1, x0:x1][smask]))
        focus_disc = 1.0 / (1.0 + min(0.65, fb_m * 0.55))
        if d_j <= tau_j * focus_disc:
            return False

        # Commit!
        work_cur_u8[y0:y1, x0:x1][smask] = rgb_arr
        cur_err_map[y0:y1, x0:x1][smask] = new_e
        cur_edge_mag[iy0:iy1, ix0:ix1] = em_new_sub
        s_de += d_sde
        s_op += d_op
        s_pp = max(1e-12, s_pp + d_pp)
        return True

    def _run_specialist_transformer_in_region(
        model_obj,
        model_meta: dict,
        grid_div: int,
        region_mask: np.ndarray,
        r_norm: float,
        brush_lvl: Optional[float],
        phase_layers: List[ColorLayer],
        tau_j: float,
        max_active_patches: int = 128,
        min_patch_err: float = 4.5,
        allow_bleed: float = 0.35,
        max_c_cap: int = 24,
        use_shift: bool = True,
    ) -> int:
        """
        Run loaded specialist Transformer (`128x128` MasterArtistTransformer OR `64x64` legacy)
        strictly on patches intersecting `region_mask`, verifying every curved stroke on exact `J`.
        """
        if model_obj is None or _cancelled():
            return 0
        patch_sz = int(model_meta.get("patch_size", 64))

        # Collect candidate patches overlapping `region_mask`
        patches_meta: List[Tuple[float, int, int, int, int]] = []
        shifts = (0.0, 0.5) if (use_shift and grid_div >= 2) else (0.0,)
        for shift in shifts:
            st_x = float(ww) / float(grid_div)
            st_y = float(wh) / float(grid_div)
            off_x = shift * st_x
            off_y = shift * st_y
            n_g = grid_div if shift == 0.0 else max(1, grid_div - 1)
            for gy in range(n_g):
                for gx in range(n_g):
                    px0 = max(0, int(round(off_x + gx * st_x)))
                    py0 = max(0, int(round(off_y + gy * st_y)))
                    px1 = min(ww, int(round(off_x + (gx + 1) * st_x)))
                    py1 = min(wh, int(round(off_y + (gy + 1) * st_y)))
                    if px1 - px0 < 8 or py1 - py0 < 8:
                        continue
                    rm_sub = region_mask[py0:py1, px0:px1] & paintable_w[py0:py1, px0:px1]
                    if float(np.mean(rm_sub)) < 0.14:
                        continue
                    err_sub = float(np.mean(cur_err_map[py0:py1, px0:px1][rm_sub]))
                    if err_sub < min_patch_err:
                        continue
                    # Boost patches containing eyes/lips/high-contrast edges
                    fb_sub = float(np.mean(face_boost[py0:py1, px0:px1][rm_sub]))
                    patches_meta.append((err_sub * (1.0 + 0.65 * fb_sub), px0, py0, px1, py1))

        if not patches_meta:
            return 0

        # Prioritize highest-error focal patches, then sort spatially for natural human flow!
        patches_meta.sort(key=lambda t: t[0], reverse=True)
        patches_meta = patches_meta[:max_active_patches]
        patches_meta.sort(key=lambda t: (t[2] // max(1, wh // 6), t[1]))

        t_list = []
        c_list = []
        for _, px0, py0, px1, py1 in patches_meta:
            tp = cv2.resize(work_rgb_u8[py0:py1, px0:px1], (patch_sz, patch_sz), interpolation=cv2.INTER_AREA)
            cp = cv2.resize(work_cur_u8[py0:py1, px0:px1], (patch_sz, patch_sz), interpolation=cv2.INTER_AREA)
            t_list.append(tp)
            c_list.append(cp)

        t_np = np.stack(t_list, axis=0).astype(np.float32) / 255.0
        c_np = np.stack(c_list, axis=0).astype(np.float32) / 255.0
        t_all = torch.from_numpy(t_np).permute(0, 3, 1, 2).to(device)
        c_all = torch.from_numpy(c_np).permute(0, 3, 1, 2).to(device)

        all_pr = []
        all_dl = []
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.float16)
            if device.type == "cuda"
            else contextlib.nullcontext()
        )
        bs_inf = 48 if patch_sz >= 128 else 96
        with torch.no_grad(), amp_ctx:
            for i0 in range(0, len(t_all), bs_inf):
                pr_b, dl_b = model_obj(t_all[i0 : i0 + bs_inf], c_all[i0 : i0 + bs_inf])
                all_pr.append(pr_b.float().cpu().numpy())
                all_dl.append(dl_b.float().cpu().numpy())

        pr_np = np.concatenate(all_pr, axis=0)  # (N, S, 10)
        dl_np = np.concatenate(all_dl, axis=0)  # (N, S)

        # Painterly curved strokes stay >=2px width; 1px is reserved strictly for verified HD finishers!
        b_px_stage = max(2, int(round(r_norm * min_dim_c * 2.0)))
        diam_w_stage = max(1, int(round(r_norm * min_dim_w * 2.0)))
        rad_w_f = max(0.5, diam_w_stage * 0.5)

        cand_by_color: Dict[int, List[Tuple[float, np.ndarray]]] = {}
        for idx_p, (_, px0, py0, px1, py1) in enumerate(patches_meta):
            pw_p = float(px1 - px0)
            ph_p = float(py1 - py0)
            order_s = np.argsort(-dl_np[idx_p])
            for s_i in order_s:
                score_d = float(dl_np[idx_p, s_i])
                if score_d < -1.15:
                    continue
                p = pr_np[idx_p, s_i]
                x0_w = px0 + float(p[0]) * pw_p
                y0_w = py0 + float(p[1]) * ph_p
                cx_w = px0 + float(p[2]) * pw_p
                cy_w = py0 + float(p[3]) * ph_p
                x1_w = px0 + float(p[4]) * pw_p
                y1_w = py0 + float(p[5]) * ph_p
                chord = math.hypot(x1_w - x0_w, y1_w - y0_w)
                if grid_div <= 4 and chord < max(5.0, rad_w_f * 1.1):
                    continue

                pts_w = _sample_bezier_np(x0_w, y0_w, cx_w, cy_w, x1_w, y1_w, n_pts=9)
                ixs = np.clip(np.round(pts_w[:, 0]).astype(np.int32), 0, ww - 1)
                iys = np.clip(np.round(pts_w[:, 1]).astype(np.int32), 0, wh - 1)
                mean_lab = np.mean(target_cv_lab[iys, ixs], axis=0, keepdims=True)
                c_idx = int(_snap_cv_lab_to_palette(mean_lab, pal_cv_lab)[0])
                if no_white_color and c_idx in white_pal_set:
                    continue
                if has_border_bg_w and grid_div <= 4 and c_idx in white_pal_set:
                    continue
                cand_by_color.setdefault(c_idx, []).append((score_d, pts_w))

        # Chroma-weighted color ranking keeps small vivid eyes/stars/lips/skin intact (never dropped behind dull BG!)
        pal_chr_m = np.hypot(pal_cv_lab[:, 1] - 128.0, pal_cv_lab[:, 2] - 128.0)
        min_cand_pre = (2 if mode == "hex" else 1) if grid_div <= 8 else 1
        eff_c_cap = max(max_c_cap, min(k_pal, 44 if grid_div >= 8 else 28))
        color_order = [
            c
            for c in sorted(
                cand_by_color.keys(),
                key=lambda ci: len(cand_by_color[ci]) * (1.0 + float(pal_chr_m[ci]) / 42.0),
                reverse=True,
            )
            if len(cand_by_color[c]) >= min_cand_pre
        ][:eff_c_cap]

        accepted_total = 0
        for c_idx in color_order:
            if _cancelled():
                break
            cands = cand_by_color[c_idx]
            cands.sort(key=lambda t: (int(t[1][0, 1] // max(1, wh // 6)), int(t[1][0, 0])))
            acc_strokes: List[Stroke] = []
            for _, pts_w in cands:
                if _try_accept_stroke(pts_w, c_idx, diam_w_stage, region_mask, tau_j=tau_j, allow_region_bleed=allow_bleed):
                    st_c = _pts_w_to_canvas_stroke(pts_w)
                    if st_c:
                        acc_strokes.append(st_c)
                        accepted_total += 1
            if acc_strokes:
                acc_strokes = _sort_strokes_nearest(acc_strokes)
                rgb_c: RGB = (int(pal_rgb[c_idx][0]), int(pal_rgb[c_idx][1]), int(pal_rgb[c_idx][2]))
                phase_layers.append(
                    ColorLayer(
                        rgb=rgb_c,
                        hex_code=rgb_to_hex(rgb_c),
                        swatch_xy=swatch_coords[c_idx],
                        strokes=acc_strokes,
                        is_outline=False,
                        brush_level=brush_lvl if use_multi_brush else None,
                        brush_px=float(b_px_stage),
                    )
                )
                _draw_layer_preview(acc_strokes, rgb_c, b_px_stage)
        return accepted_total

    def _run_regional_flow_stage(
        stage_name: str,
        region_mask: np.ndarray,
        r_norm: float,
        brush_lvl: Optional[float],
        phase_layers: List[ColorLayer],
        max_colors: int,
        strokes_per_round: int,
        rounds: int,
        color_tol: float,
        len_frac: float,
        tau_j: float,
        use_fine_flow: bool,
        min_stroke_px: float,
        allow_bleed: float,
        gpu_polish_steps: int,
        pct_lo: float,
        pct_hi: float,
        priority_map: Optional[np.ndarray] = None,
    ) -> int:
        """
        Trace long, boundary-aware curved brushstrokes following Structure-Tensor Tangent Flow
        strictly inside `region_mask`, optionally refining focal strokes with bounded GPU polish.
        """
        if _cancelled() or not np.any(region_mask & paintable_w):
            return 0

        eff_mask = region_mask & paintable_w
        b_px_stage = max(2, int(round(r_norm * min_dim_c * 2.0)))
        diam_w = max(1, int(round(r_norm * min_dim_w * 2.0)))
        rad_w = max(1.0, diam_w * 0.5)
        max_len_w = max(min_stroke_px + 2.0, min_dim_w * len_frac)
        tx_f, ty_f = (tx_fine, ty_fine) if use_fine_flow else (tx_broad, ty_broad)

        # Choose top colors inside this semantic region by remaining perceptual error
        color_scores: List[Tuple[float, int]] = []
        for ci in range(k_pal):
            if no_white_color and ci in white_pal_set:
                continue
            m_c = eff_mask & (best_pal_idx_w == ci)
            if not np.any(m_c):
                continue
            gain_c = np.maximum(0.0, cur_err_map[m_c] - pal_err_lut[ci][m_c])
            sc = float(np.sum(gain_c))
            min_sc = 110.0 if (mode == "hex" and b_px_stage <= 6) else 45.0
            if sc > min_sc:
                color_scores.append((sc, ci))

        if not color_scores:
            return 0
        color_scores.sort(reverse=True)
        chosen_colors = [ci for _, ci in color_scores[:max_colors]]

        total_acc = 0
        total_c = max(1, len(chosen_colors))
        for q_i, c_idx in enumerate(chosen_colors):
            if _cancelled():
                break
            rgb_c: RGB = (int(pal_rgb[c_idx][0]), int(pal_rgb[c_idx][1]), int(pal_rgb[c_idx][2]))
            col_strokes: List[Stroke] = []
            for _rnd in range(rounds):
                if _cancelled():
                    break
                gain_map = np.maximum(0.0, cur_err_map - pal_err_lut[c_idx]) * pal_aff_lut[c_idx]
                if priority_map is not None:
                    gain_map = gain_map * (1.0 + priority_map)
                gain_map = np.where(eff_mask, gain_map, 0.0)

                min_sep = max(2, int(round(rad_w * (1.40 if is_painterly else 1.05))))
                seeds = _pick_gain_peaks(
                    gain_map,
                    count=strokes_per_round,
                    min_dist_px=min_sep,
                    min_gain=max(2.2, color_tol * 0.14),
                )
                if not seeds:
                    break

                seeds.sort(key=lambda pt: (pt[1] // max(1, wh // 6), pt[0]))

                traced_list: List[Tuple[float, float, float, float, float, float, np.ndarray]] = []
                step_px_t = max(1.2, rad_w * 0.55)
                max_half_steps = max(3, int(round((max_len_w * 0.5) / step_px_t)))
                wn_f = float(max(1, ww - 1))
                hn_f = float(max(1, wh - 1))
                for sx_p, sy_p in seeds:
                    nx0, ny0, ncx, ncy, nx1, ny1 = _trace_boundary_aware_bezier(
                        sx_p,
                        sy_p,
                        tx_f,
                        ty_f,
                        pal_err_lut[c_idx],
                        gain_map,
                        color_tol=color_tol,
                        max_half_steps=max_half_steps,
                        step_px=step_px_t,
                    )
                    x0_w, y0_w = nx0 * wn_f, ny0 * hn_f
                    cx_w, cy_w = ncx * wn_f, ncy * hn_f
                    x1_w, y1_w = nx1 * wn_f, ny1 * hn_f
                    chord = math.hypot(x1_w - x0_w, y1_w - y0_w)
                    if chord < min_stroke_px:
                        continue
                    pts_w = _sample_bezier_np(x0_w, y0_w, cx_w, cy_w, x1_w, y1_w, n_pts=10)
                    traced_list.append((x0_w, y0_w, cx_w, cy_w, x1_w, y1_w, pts_w))

                if gpu_polish_steps > 0 and q_i < 8 and traced_list and device.type == "cuda":
                    batch_tr = traced_list[: min(16, len(traced_list))]
                    init_coords = torch.tensor(
                        [
                            [
                                x0 / max(1.0, ww - 1),
                                y0 / max(1.0, wh - 1),
                                cx / max(1.0, ww - 1),
                                cy / max(1.0, wh - 1),
                                x1 / max(1.0, ww - 1),
                                y1 / max(1.0, wh - 1),
                            ]
                            for (x0, y0, cx, cy, x1, y1, _) in batch_tr
                        ],
                        device=device,
                        dtype=torch.float32,
                    )
                    coords_p = init_coords.clone().detach().requires_grad_(True)
                    radii_t = torch.full((len(batch_tr),), float(r_norm), device=device, dtype=torch.float32)
                    col_t = torch.tensor(
                        [rgb_c[0] / 255.0, rgb_c[1] / 255.0, rgb_c[2] / 255.0],
                        device=device,
                        dtype=torch.float32,
                    ).view(1, 3, 1, 1)
                    base_gpu = torch.from_numpy(
                        cv2.resize(work_cur_u8, (pw_g, ph_g), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                    ).permute(2, 0, 1).to(device)
                    opt_p = torch.optim.Adam([coords_p], lr=0.010)
                    delta_max_x = (1.35 * rad_w) / max(1.0, ww - 1)
                    delta_max_y = (1.35 * rad_w) / max(1.0, wh - 1)

                    for _it in range(gpu_polish_steps):
                        opt_p.zero_grad(set_to_none=True)
                        alphas = renderer_w.stroke_alphas(coords_p.clamp(0.0, 1.0), radii_t)
                        comb_a = 1.0 - torch.prod((1.0 - alphas).clamp(min=1e-4), dim=0)
                        pred_rgb = base_gpu * (1.0 - comb_a.unsqueeze(0)) + col_t.squeeze(0) * comb_a.unsqueeze(0)
                        pred_lab = _torch_rgb01_to_cv_lab(pred_rgb)
                        l_col = torch.mean(torch.sqrt(torch.sum((pred_lab - t_lab_gpu) ** 2, dim=0) + 1e-4))
                        pred_e = _gpu_smooth_sobel_mag(pred_rgb, gauss_k_gpu, kx_gpu, ky_gpu)
                        l_edg = F.l1_loss(pred_e, t_edge_gpu)
                        loss_p = l_col + 0.35 * l_edg
                        loss_p.backward()
                        opt_p.step()
                        with torch.no_grad():
                            dx_c = (coords_p[:, 0::2] - init_coords[:, 0::2]).clamp(-delta_max_x, delta_max_x)
                            dy_c = (coords_p[:, 1::2] - init_coords[:, 1::2]).clamp(-delta_max_y, delta_max_y)
                            coords_p[:, 0::2].copy_((init_coords[:, 0::2] + dx_c).clamp(0.0, 1.0))
                            coords_p[:, 1::2].copy_((init_coords[:, 1::2] + dy_c).clamp(0.0, 1.0))

                    pol_np = coords_p.detach().cpu().numpy()
                    for idx_b in range(len(batch_tr)):
                        px0, py0, pcx, pcy, px1, py1 = (
                            pol_np[idx_b, 0] * (ww - 1),
                            pol_np[idx_b, 1] * (wh - 1),
                            pol_np[idx_b, 2] * (ww - 1),
                            pol_np[idx_b, 3] * (wh - 1),
                            pol_np[idx_b, 4] * (ww - 1),
                            pol_np[idx_b, 5] * (wh - 1),
                        )
                        pts_pol = _sample_bezier_np(px0, py0, pcx, pcy, px1, py1, n_pts=10)
                        if _try_accept_stroke(pts_pol, c_idx, diam_w, region_mask, tau_j=tau_j, allow_region_bleed=allow_bleed):
                            st_c = _pts_w_to_canvas_stroke(pts_pol)
                            if st_c:
                                col_strokes.append(st_c)
                                total_acc += 1
                        elif _try_accept_stroke(batch_tr[idx_b][6], c_idx, diam_w, region_mask, tau_j=tau_j, allow_region_bleed=allow_bleed):
                            st_c = _pts_w_to_canvas_stroke(batch_tr[idx_b][6])
                            if st_c:
                                col_strokes.append(st_c)
                                total_acc += 1
                    remaining = traced_list[len(batch_tr) :]
                else:
                    remaining = traced_list

                for (_, _, _, _, _, _, pts_w) in remaining:
                    if _try_accept_stroke(pts_w, c_idx, diam_w, region_mask, tau_j=tau_j, allow_region_bleed=allow_bleed):
                        st_c = _pts_w_to_canvas_stroke(pts_w)
                        if st_c:
                            col_strokes.append(st_c)
                            total_acc += 1

            if col_strokes:
                col_strokes = _sort_strokes_nearest(col_strokes)
                phase_layers.append(
                    ColorLayer(
                        rgb=rgb_c,
                        hex_code=rgb_to_hex(rgb_c),
                        swatch_xy=swatch_coords[c_idx],
                        strokes=col_strokes,
                        is_outline=False,
                        brush_level=brush_lvl if use_multi_brush else None,
                        brush_px=float(b_px_stage),
                    )
                )
                _draw_layer_preview(col_strokes, rgb_c, b_px_stage)

            if progress_cb:
                pct = pct_lo + ((q_i + 1) / total_c) * (pct_hi - pct_lo)
                progress_cb(pct, f"👑 Usta Ressam [{genre_tr}]: {stage_name} ({q_i + 1}/{total_c})")

        return total_acc

    # Precompute full-res foreground & edge/focus maps lazily for verified 1px HD finishing (classic mode)
    bg_hi = _border_background_mask(rgb_full_hi, threshold=232) if skip_white else None
    has_bg_hi = bool(bg_hi is not None and np.any(bg_hi))
    fg_hi = (~bg_hi) if has_bg_hi else np.ones((dh, dw), dtype=bool)
    bg_halo_hi = cv2.dilate(bg_hi.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 if has_bg_hi else None
    if no_white_color:
        raw_w_hi = (np.min(rgb_full_hi, axis=2) >= 236) & (
            (np.max(rgb_full_hi, axis=2) - np.min(rgb_full_hi, axis=2)) <= 16
        )
        fg_hi = fg_hi & (~raw_w_hi)

    _hd_face_boost_hi: Optional[np.ndarray] = None

    def _run_verified_1px_hd_in_mask(
        region_mask_hi: np.ndarray,
        target_layers: List[ColorLayer],
        max_hd_px: int,
        max_hd_colors: int,
        is_face_zone: bool = False,
    ) -> int:
        """
        Mandatory-only surgical 1px HD finisher strictly inside `region_mask_hi`, delegating to
        the shared `run_selective_1px_hd_pass` (preserves human phase order: Face HD in Phase 4,
        minimal jewelry/outline accents in Phase 5!).
        """
        nonlocal preview, draw_prev, _hd_face_boost_hi
        if is_painterly or (not use_multi_brush) or (not allow_1px) or _cancelled():
            return 0
        if _hd_face_boost_hi is None:
            _hd_face_boost_hi = cv2.resize(face_boost, (dw, dh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        preview, added = run_selective_1px_hd_pass(
            resized=resized,
            preview=preview,
            rgb_full_hi=rgb_full_hi,
            pal_rgb=pal_rgb,
            swatch_coords=swatch_coords,
            fg_mask=fg_hi,
            dx=dx,
            dy=dy,
            target_layers=target_layers,
            white_pal_set=white_pal_set,
            bg_halo_mask=bg_halo_hi,
            region_mask=region_mask_hi,
            face_boost_hi=_hd_face_boost_hi if is_face_zone else None,
            no_white_color=no_white_color,
            roblox_mode=roblox_mode,
            allow_1px=allow_1px,
            max_hd_px=max_hd_px,
            max_hd_colors=max_hd_colors,
            is_face_zone=is_face_zone,
            cancel_check=cancel_check,
        )
        draw_prev = ImageDraw.Draw(preview)
        return added

    # Edge-preserving clean tonal map ONCE for zero-overflow localized per-phase Imprimatura washes
    blur_imp_w = cv2.bilateralFilter(work_rgb_u8, d=9, sigmaColor=28, sigmaSpace=7)
    idx_blur_all = _quantize_to_palette(blur_imp_w, pal_rgb, dither=False)
    idx_blur_all = _heal_horizontal_speckles(idx_blur_all, pal_rgb=pal_rgb)
    idx_blur_all = _absorb_tiny_islands(
        idx_blur_all, pal_rgb, min_area=max(18, int((ww * wh) / 9000)), contrast_thresh=20.0
    )
    # Coherent interior pure-white zones (teeth, eye sclera, white clothes) ALREADY match the white canvas:
    # never bury them under a dark/brown base wash only to struggle covering them back later!
    _raw_pw_w = (np.min(blur_imp_w, axis=2) >= 240) & (
        (np.max(blur_imp_w, axis=2) - np.min(blur_imp_w, axis=2)) <= 16
    )
    pure_white_interior_w = (
        cv2.morphologyEx(_raw_pw_w.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    )

    def _paint_region_imprimatura(
        region_mask: np.ndarray,
        r_base_norm: float,
        brush_lvl: Optional[float],
        phase_layers: List[ColorLayer],
        max_tones: int = 8,
    ) -> int:
        """
        Color-Family 3-Scale Zero-Gap Solid Imprimatura strictly inside `region_mask`:
          1. Groups palette tones into cohesive perceptual Color Families (e.g. Pink, Skin, Hair Brown,
             Red, Dark — NEVER merging contrasting hues like Pink + Brown Hair!).
          2. Orders families Light -> Dark and paints EACH family continuously across 3 tightly-overlapping
             scales (Broad ~18px -> Medium ~9px -> Fine 5px Crevice & Rim Sealer):
               - ZERO brown-under-pink / zero brown-under-skin / zero brown-over-white-teeth!
               - ZERO white cracks between light/mid/dark shades of the same object (hat, hair, skin)!
               - Dense spiral spacing (`0.65 * R`) + generous light-under-dark seam overlap stays
                 100% solid even on Roblox with ±25% brush variance!
        """
        if _cancelled() or not np.any(region_mask & paintable_w):
            return 0

        b_px_base = max(6, min(24, int(round(r_base_norm * min_dim_c * 1.9))))
        r_px_base = max(3.2, (b_px_base * 0.5) / max(1e-4, 0.5 * (scale_x + scale_y)))
        step_w_base = max(2, int(round(r_px_base * 0.65)))

        reg_paint = region_mask & paintable_w & (~pure_white_interior_w)
        if int(np.sum(reg_paint)) < 32:
            return 0

        reg_counts = np.bincount(idx_blur_all[reg_paint].ravel(), minlength=k_pal)
        pal_chr_b = np.hypot(pal_cv_lab[:, 1] - 128.0, pal_cv_lab[:, 2] - 128.0)
        tone_sc = reg_counts.astype(np.float64) * (1.0 + pal_chr_b / 38.0)
        cand_cis = [
            ci
            for ci in np.argsort(-tone_sc).tolist()
            if int(reg_counts[ci]) >= 20
            and not (no_white_color and ci in white_pal_set)
            and not (ci in white_pal_set)
        ][:max_tones]
        if not cand_cis:
            return 0

        sub_pal_rgb = pal_rgb[cand_cis]
        idx_sub = _quantize_to_palette(blur_imp_w, sub_pal_rgb, dither=False)
        idx_sub = _heal_horizontal_speckles(idx_sub, pal_rgb=sub_pal_rgb)
        sub_counts = np.bincount(idx_sub[reg_paint].ravel(), minlength=len(cand_cis))

        # --- Group tones into cohesive perceptual Color Families (eliminates intra-object cracks!) ---
        sub_labs = pal_cv_lab[cand_cis]
        sub_lums = [
            0.299 * float(pal_rgb[ci][0]) + 0.587 * float(pal_rgb[ci][1]) + 0.114 * float(pal_rgb[ci][2])
            for ci in cand_cis
        ]
        by_cnt = sorted(range(len(cand_cis)), key=lambda i: int(sub_counts[i]), reverse=True)
        families: List[List[int]] = []
        fam_anchors: List[int] = []
        for si in by_cnt:
            if int(sub_counts[si]) < 16:
                continue
            best_f = -1
            best_d = 1e9
            for fi, anc_si in enumerate(fam_anchors):
                dl = float(sub_labs[si, 0] - sub_labs[anc_si, 0])
                da = float(sub_labs[si, 1] - sub_labs[anc_si, 1])
                db = float(sub_labs[si, 2] - sub_labs[anc_si, 2])
                d_ab = math.hypot(da, db)
                d_e = math.sqrt(dl * dl + da * da + db * db)
                if d_ab <= 19.0 and d_e <= 38.0 and abs(dl) <= 46.0 and d_e < best_d:
                    best_d = d_e
                    best_f = fi
            if best_f >= 0:
                families[best_f].append(si)
            else:
                families.append([si])
                fam_anchors.append(si)

        si_to_fam = np.zeros(len(cand_cis), dtype=np.int32)
        for fi, members in enumerate(families):
            for si in members:
                si_to_fam[si] = fi
        assigned_set = {si for mem in families for si in mem}
        for si in range(len(cand_cis)):
            if si not in assigned_set and families:
                d_all = [float(np.linalg.norm(sub_labs[si] - sub_labs[a])) for a in fam_anchors]
                fi_best = int(np.argmin(d_all))
                families[fi_best].append(si)
                si_to_fam[si] = fi_best

        fam_rep_ci: List[int] = []
        fam_lum: List[float] = []
        fam_cnt: List[int] = []
        for members in families:
            tot_m = sum(int(sub_counts[s]) for s in members)
            major = [s for s in members if int(sub_counts[s]) >= max(24, int(tot_m * 0.22))]
            pool = major if major else members
            rep_si = max(pool, key=lambda s: sub_lums[s])
            fam_rep_ci.append(cand_cis[rep_si])
            fam_lum.append(sub_lums[rep_si])
            fam_cnt.append(tot_m)

        fam_map = si_to_fam[idx_sub]
        tot_reg_px = float(max(1, int(np.sum(reg_paint))))
        fam_ord = sorted(
            range(len(families)),
            key=lambda fi: (fam_lum[fi] + 10.0 * math.log1p((float(fam_cnt[fi]) / tot_reg_px) * 16.0)),
            reverse=True,
        )
        fam_rank = np.full((wh, ww), len(fam_ord), dtype=np.int32)
        for rk_f, fi in enumerate(fam_ord):
            fam_rank[fam_map == fi] = rk_f

        sx_to_c = (dw - 1) / float(max(1, ww - 1))
        sy_to_c = (dh - 1) / float(max(1, wh - 1))

        def _scale_imp(w_strokes_in: List[Stroke]) -> List[Stroke]:
            out_s: List[Stroke] = []
            for wst in w_strokes_in:
                scaled_st: Stroke = []
                for wx, wy in wst:
                    pt_c = (
                        max(dx, min(dx + dw - 1, dx + int(round(wx * sx_to_c)))),
                        max(dy, min(dy + dh - 1, dy + int(round(wy * sy_to_c)))),
                    )
                    if not scaled_st or abs(pt_c[0] - scaled_st[-1][0]) + abs(pt_c[1] - scaled_st[-1][1]) >= 2:
                        scaled_st.append(pt_c)
                if len(scaled_st) >= 2:
                    out_s.append(scaled_st)
            return out_s

        def _safe_bounds_m(r_px_sc: float, bg_mult: float, pw_mult: float) -> np.ndarray:
            if has_border_bg_w:
                er_bg_sc = max(1, int(round(r_px_sc * bg_mult)))
                k_bg_sc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_bg_sc + 1, 2 * er_bg_sc + 1))
                safe_bg = cv2.erode(paintable_w.astype(np.uint8) * 255, k_bg_sc) > 0
            else:
                safe_bg = paintable_w.copy()
                edge_in = max(1, int(round(r_px_sc * 0.45)))
                if wh > 2 * edge_in + 4 and ww > 2 * edge_in + 4:
                    safe_bg[:edge_in, :] = False
                    safe_bg[-edge_in:, :] = False
                    safe_bg[:, :edge_in] = False
                    safe_bg[:, -edge_in:] = False
            if np.any(pure_white_interior_w):
                er_pw_sc = max(1, int(round(r_px_sc * pw_mult)))
                k_pw_sc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_pw_sc + 1, 2 * er_pw_sc + 1))
                safe_pw = ~(cv2.dilate(pure_white_interior_w.astype(np.uint8) * 255, k_pw_sc) > 0)
            else:
                safe_pw = np.ones((wh, ww), dtype=bool)
            return region_mask & safe_bg & safe_pw

        def _emit_imp_layer(c_st: List[Stroke], ci: int, b_px_l: int, b_lvl_l: Optional[float]) -> int:
            if not c_st:
                return 0
            c_ord = _sort_strokes_nearest(c_st)
            rgb_c: RGB = (int(pal_rgb[ci][0]), int(pal_rgb[ci][1]), int(pal_rgb[ci][2]))
            phase_layers.append(
                ColorLayer(
                    rgb=rgb_c,
                    hex_code=rgb_to_hex(rgb_c),
                    swatch_xy=swatch_coords[ci],
                    strokes=c_ord,
                    is_outline=False,
                    brush_level=b_lvl_l if use_multi_brush else None,
                    brush_px=float(b_px_l),
                )
            )
            _draw_layer_preview(c_ord, rgb_c, b_px_l)
            return len(c_ord)

        added = 0

        # Pass 1: Broad solid family base masses (Light -> Dark, dense overlap, zero brown-under-pink!)
        safe_b1 = _safe_bounds_m(r_px_base, bg_mult=0.88, pw_mult=0.82)
        er_a1 = max(1, int(round(r_px_base * 0.72)))
        k_er1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_a1 + 1, 2 * er_a1 + 1))
        seam_r1 = max(3, int(round(r_px_base * 0.96)))
        k_seam1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * seam_r1 + 1, 2 * seam_r1 + 1))
        min_ar1 = max(28, int(round(r_px_base * r_px_base * 0.9)))

        for rk_f, fi in enumerate(fam_ord):
            if _cancelled() or fam_cnt[fi] < min_ar1:
                continue
            own_f = (fam_map == fi) & reg_paint
            later_f = (fam_rank > rk_f) & reg_paint
            seam_later = (cv2.dilate(own_f.astype(np.uint8) * 255, k_seam1) > 0) & later_f
            allowed_f = own_f | seam_later
            core_f = (cv2.erode(allowed_f.astype(np.uint8) * 255, k_er1) > 0) & safe_b1
            if int(np.sum(core_f & own_f)) < max(12, min_ar1 // 2):
                continue
            w_st = _fill_mask_concentric_spirals(
                core_f, dx=0, dy=0, brush_step=step_w_base, min_area=max(12, min_ar1 // 2), max_spiral_len=860.0
            )
            added += _emit_imp_layer(_scale_imp(w_st), fam_rep_ci[fi], b_px_base, brush_lvl)
        if added > 0:
            _sync_from_preview(emit_live=True)

        # Pass 2: Medium solid family fill (~9-10px) seals narrow hair strands, pom-poms & seams solidly!
        if use_multi_brush and b_px_base >= 11 and not _cancelled():
            b_px_med = max(7, min(11, int(round(b_px_base * 0.50))))
            r_px_med = max(2.0, (b_px_med * 0.5) / max(1e-4, 0.5 * (scale_x + scale_y)))
            step_w_med = max(2, int(round(r_px_med * 0.62)))
            med_lvl = max(0.14, min(0.26, float(brush_lvl or 0.40) * 0.45)) if brush_lvl is not None else None
            safe_b2 = _safe_bounds_m(r_px_med, bg_mult=0.82, pw_mult=0.78)
            er_a2 = max(1, int(round(r_px_med * 0.68)))
            k_er2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_a2 + 1, 2 * er_a2 + 1))
            seam_r2 = max(2, int(round(r_px_med * 0.92)))
            k_seam2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * seam_r2 + 1, 2 * seam_r2 + 1))
            ov_r2 = max(2, int(round(r_px_med * 0.90)))
            k_ov2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ov_r2 + 1, 2 * ov_r2 + 1))

            unpainted_m = reg_paint & (np.min(work_cur_u8, axis=2) >= 240)
            added_m = 0
            for rk_f, fi in enumerate(fam_ord):
                if _cancelled():
                    break
                own_f = (fam_map == fi) & reg_paint
                need_f = own_f & (unpainted_m | (cur_err_map >= 16.0))
                if int(np.sum(need_f)) < 14:
                    continue
                later_f = (fam_rank > rk_f) & reg_paint
                seam_later = (cv2.dilate(own_f.astype(np.uint8) * 255, k_seam2) > 0) & later_f
                allowed_f = own_f | seam_later
                safe_er = (cv2.erode(allowed_f.astype(np.uint8) * 255, k_er2) > 0) & safe_b2
                core_f = safe_er & (cv2.dilate(need_f.astype(np.uint8) * 255, k_ov2) > 0)
                if int(np.sum(core_f)) < 10:
                    continue
                w_st = _fill_mask_concentric_spirals(
                    core_f, dx=0, dy=0, brush_step=step_w_med, min_area=10, max_spiral_len=780.0
                )
                added_m += _emit_imp_layer(_scale_imp(w_st), fam_rep_ci[fi], b_px_med, med_lvl)
            added += added_m
            if added_m > 0:
                _sync_from_preview(emit_live=True)

        # Pass 3: Fine 5px opaque crevice & silhouette rim sealer (guarantees ZERO bare white gaps!)
        if use_multi_brush and not _cancelled():
            b_px_fine = max(4, min(6, int(round(min_dim_c * 0.0065))))
            r_px_fine = max(1.3, (b_px_fine * 0.5) / max(1e-4, 0.5 * (scale_x + scale_y)))
            step_w_fine = max(2, int(round(r_px_fine * 0.62)))
            safe_b3 = _safe_bounds_m(r_px_fine, bg_mult=0.68, pw_mult=0.65)
            k_ov3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

            still_white = reg_paint & (np.min(work_cur_u8, axis=2) >= 238)
            if int(np.sum(still_white)) >= 12:
                added_f = 0
                for rk_f, fi in enumerate(fam_ord):
                    if _cancelled():
                        break
                    own_f = (fam_map == fi) & reg_paint
                    need_w = still_white & own_f
                    if int(np.sum(need_w)) < 8:
                        continue
                    later_f = (fam_rank > rk_f) & reg_paint
                    allowed_3 = (own_f | ((cv2.dilate(own_f.astype(np.uint8) * 255, k_ov3) > 0) & later_f)) & safe_b3
                    core_3 = (cv2.dilate(need_w.astype(np.uint8) * 255, k_ov3) > 0) & allowed_3
                    if int(np.sum(core_3)) < 6:
                        core_3 = need_w & safe_b3
                    if int(np.sum(core_3)) < 6:
                        continue
                    w_st = _fill_mask_concentric_spirals(
                        core_3, dx=0, dy=0, brush_step=step_w_fine, min_area=4, max_spiral_len=520.0
                    )
                    added_f += _emit_imp_layer(_scale_imp(w_st), fam_rep_ci[fi], b_px_fine, 0.08)
                added += added_f
                if added_f > 0:
                    _sync_from_preview(emit_live=True)

        return added

    # -----------------------------------------------------------------------
    # EXECUTE THE 5 HUMAN ARTIST PHASES (Strictly Ordered!)
    # -----------------------------------------------------------------------
    all_layers: List[ColorLayer] = []
    fixed_r = max(0.0032, min(0.036, (brush_step * 0.65) / max(1.0, min_dim_c)))
    style_r_mult = 1.28 if is_painterly else 1.0
    style_tau_mult = 1.35 if is_painterly else 1.0

    # === PHASE 1: Gesture Underdrawing / Sketch ===
    if include_sketch and not _cancelled():
        if progress_cb:
            progress_cb(9.0, f"✏️ Usta Ressam [{genre_tr}]: 1/5 — Kaba eskiz & silüet çiziliyor...")
        sketch_strokes = _build_gesture_sketch_strokes(
            work_rgb_u8,
            fg_subject_mask,
            face_mask,
            scale_x=scale_x,
            scale_y=scale_y,
            dx=dx,
            dy=dy,
            is_anime=(resolved_genre == "anime"),
            max_strokes=55 if is_painterly else 65,
        )
        if sketch_strokes:
            # Keep underdrawing strictly inside foreground & away from interior white teeth/eye sclera
            # so fat minimum Roblox brushes NEVER leave dark scars on white background or teeth!
            safe_sk_mask = paintable_w & (~pure_white_interior_w)
            if has_border_bg_w:
                er_sk = cv2.erode(safe_sk_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            else:
                er_sk = cv2.erode(safe_sk_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            clean_sk: List[Stroke] = []
            for st in sketch_strokes:
                seg: Stroke = []
                for (px_s, py_s) in st:
                    wx = max(0, min(ww - 1, int(round((px_s - dx) / max(1e-6, scale_x)))))
                    wy = max(0, min(wh - 1, int(round((py_s - dy) / max(1e-6, scale_y)))))
                    if er_sk[wy, wx]:
                        seg.append((px_s, py_s))
                    else:
                        if len(seg) >= 3:
                            clean_sk.append(seg)
                        seg = []
                if len(seg) >= 3:
                    clean_sk.append(seg)
            sketch_strokes = clean_sk
        if sketch_strokes:
            # Use a light, delicate artist's graphite/warm-pencil tone (NEVER harsh dark brown that
            # leaves muddy brown scars on pastel pink/skin if Roblox draws thicker than 2px!)
            lums = 0.299 * pal_rgb[:, 0] + 0.587 * pal_rgb[:, 1] + 0.114 * pal_rgb[:, 2]
            mean_img_lum = float(np.mean(work_gray))
            if mode in ("hex", "wheel"):
                sk_rgb: RGB = (182, 174, 168) if mean_img_lum >= 130.0 else (126, 120, 116)
                sk_swatch = None
            else:
                target_sk_lum = 175.0 if mean_img_lum >= 135.0 else 115.0
                soft_idx = int(np.argmin(np.abs(lums - target_sk_lum)))
                sk_rgb = (int(pal_rgb[soft_idx][0]), int(pal_rgb[soft_idx][1]), int(pal_rgb[soft_idx][2]))
                sk_swatch = swatch_coords[soft_idx]
            sk_b_px = (3 if (roblox_mode and not allow_1px) else 2) if (resolved_genre == "anime" and use_multi_brush) else (
                max(2, min(4, int(round(min_dim_c * 0.0040)))) if use_multi_brush else max(1, int(brush_step))
            )
            sk_lvl = 0.03 if (resolved_genre == "anime" and use_multi_brush) else (0.05 if use_multi_brush else None)
            all_layers.append(
                ColorLayer(
                    rgb=sk_rgb,
                    hex_code=rgb_to_hex(sk_rgb),
                    swatch_xy=sk_swatch,
                    strokes=sketch_strokes,
                    is_outline=True,
                    brush_level=sk_lvl,
                    brush_px=float(sk_b_px),
                )
            )
            _draw_layer_preview(sketch_strokes, sk_rgb, sk_b_px)
            _sync_from_preview(emit_live=True)

    # === PHASE 2: Background / Scenery Wash (Landscape Specialist) ===
    # Skip Phase 2 on pure-white studio cutouts where <3.5% paintable BG exists (avoids stray edge layers!)
    if float(np.mean(bg_mask & paintable_w)) >= 0.035 and not _cancelled():
        if progress_cb:
            progress_cb(16.0, f"🏔️ Usta Ressam [{genre_tr}]: 2/5 — Arka plan geniş fırçayla boyanıyor...")
        k_ov = max(5, int(round(min_dim_w * 0.018)) | 1)
        bg_paint_mask = cv2.dilate(bg_mask.astype(np.uint8), np.ones((k_ov, k_ov), np.uint8)) > 0
        bg_paint_mask = bg_paint_mask & (~face_mask)

        p2_layers: List[ColorLayer] = []
        r_bg1 = (0.020 * style_r_mult) if use_multi_brush else fixed_r
        r_bg2 = (0.010 * style_r_mult) if use_multi_brush else fixed_r
        b_bg1 = 0.66 if use_multi_brush else None
        b_bg2 = 0.32 if use_multi_brush else None

        _paint_region_imprimatura(bg_paint_mask, r_bg1, b_bg1, p2_layers, max_tones=8)

        _run_specialist_transformer_in_region(
            bg_model, bg_meta, 2, bg_paint_mask, r_bg1, b_bg1, p2_layers,
            tau_j=0.00044 * style_tau_mult, max_active_patches=24, min_patch_err=3.5,
            allow_bleed=0.40, max_c_cap=14,
        )
        _run_regional_flow_stage(
            "Arka Plan (Geniş)", bg_paint_mask, r_bg1, b_bg1, p2_layers,
            max_colors=16, strokes_per_round=32, rounds=2, color_tol=32.0, len_frac=0.30,
            tau_j=0.00040 * style_tau_mult, use_fine_flow=False, min_stroke_px=7.0,
            allow_bleed=0.40, gpu_polish_steps=0, pct_lo=18.0, pct_hi=26.0,
        )
        _sync_from_preview(emit_live=True)

        _run_specialist_transformer_in_region(
            bg_model, bg_meta, 4, bg_paint_mask, r_bg2, b_bg2, p2_layers,
            tau_j=0.00032 * style_tau_mult, max_active_patches=48, min_patch_err=5.0,
            allow_bleed=0.32, max_c_cap=18,
        )
        _run_regional_flow_stage(
            "Arka Plan (Doku)", bg_paint_mask, r_bg2, b_bg2, p2_layers,
            max_colors=18, strokes_per_round=38, rounds=2, color_tol=26.0, len_frac=0.20,
            tau_j=0.00030 * style_tau_mult, use_fine_flow=False, min_stroke_px=5.5,
            allow_bleed=0.32, gpu_polish_steps=0, pct_lo=27.0, pct_hi=34.0,
        )

        # Add fine background detail pass for landscape, anime, OR whenever background still has crisp high-error props!
        bg_hi_err_frac = float(np.mean((cur_err_map >= 18.0) & bg_paint_mask & paintable_w))
        if (resolved_genre in ("landscape", "anime") or bg_hi_err_frac >= 0.012) and not _cancelled():
            r_bg3 = (0.0046 * style_r_mult) if use_multi_brush else fixed_r
            b_bg3 = 0.14 if use_multi_brush else None
            _run_specialist_transformer_in_region(
                bg_model, bg_meta, 8, bg_paint_mask, r_bg3, b_bg3, p2_layers,
                tau_j=0.00022 * style_tau_mult, max_active_patches=84, min_patch_err=5.5,
                allow_bleed=0.25, max_c_cap=22,
            )
            _run_regional_flow_stage(
                "Arka Plan Detay", bg_paint_mask, r_bg3, b_bg3, p2_layers,
                max_colors=22, strokes_per_round=52, rounds=2, color_tol=20.0, len_frac=0.11,
                tau_j=0.00020 * style_tau_mult, use_fine_flow=True, min_stroke_px=3.0,
                allow_bleed=0.25, gpu_polish_steps=4 if resolved_genre == "landscape" else 0,
                pct_lo=35.0, pct_hi=44.0, priority_map=saliency * 0.6 + e_norm_w * 0.5,
            )

        all_layers.extend(_coalesce_color_layers_exact(p2_layers, dx, dy, dw, dh, grid_n=128))
        _sync_from_preview(emit_live=True)

    # === PHASE 3: Subject Body, Clothing & Hair (Curved Tangent Flow + Specialist) ===
    subject_imprimatura_done = False
    if np.any(body_mask & paintable_w) and not _cancelled():
        if progress_cb:
            progress_cb(45.0, f"🧥 Usta Ressam [{genre_tr}]: 3/5 — Gövde, saç & kıyafet boyanıyor...")
        k_bd = max(5, int(round(min_dim_w * 0.015)) | 1)
        body_paint_mask = cv2.dilate(body_mask.astype(np.uint8), np.ones((k_bd, k_bd), np.uint8)) > 0

        p3_layers: List[ColorLayer] = []
        r_bd1 = (0.014 * style_r_mult) if use_multi_brush else fixed_r
        r_bd2 = (0.0052 * style_r_mult) if use_multi_brush else fixed_r
        r_bd3 = (0.0020 * style_r_mult) if use_multi_brush else fixed_r
        b_bd1 = 0.44 if use_multi_brush else None
        b_bd2 = 0.14 if use_multi_brush else None
        b_bd3 = 0.04 if use_multi_brush else None

        # Lay ONE unified seamless Imprimatura across the ENTIRE foreground subject (body + face together!)
        # so NO visible oval/circle/chin seam can EVER appear between Phase 3 and Phase 4!
        fg_imp_mask = body_paint_mask | face_mask
        _paint_region_imprimatura(fg_imp_mask, r_bd1, b_bd1, p3_layers, max_tones=14)
        subject_imprimatura_done = True

        _run_specialist_transformer_in_region(
            fg_model, fg_meta, 4, body_paint_mask, r_bd1, b_bd1, p3_layers,
            tau_j=0.00040 * style_tau_mult, max_active_patches=48, min_patch_err=3.5,
            allow_bleed=0.38, max_c_cap=14,
        )
        _run_regional_flow_stage(
            "Gövde & Saç (Kütle)", body_paint_mask, r_bd1, b_bd1, p3_layers,
            max_colors=18, strokes_per_round=52, rounds=2, color_tol=26.0, len_frac=0.20,
            tau_j=0.00036 * style_tau_mult, use_fine_flow=False, min_stroke_px=3.0,
            allow_bleed=0.38, gpu_polish_steps=0, pct_lo=46.0, pct_hi=52.0, priority_map=saliency * 0.4,
        )
        _sync_from_preview(emit_live=True)

        _run_specialist_transformer_in_region(
            fg_model, fg_meta, 8, body_paint_mask, r_bd2, b_bd2, p3_layers,
            tau_j=0.00024 * style_tau_mult, max_active_patches=88, min_patch_err=4.0,
            allow_bleed=0.32, max_c_cap=20,
        )
        _run_regional_flow_stage(
            "Saç & Kumaş Akışı", body_paint_mask, r_bd2, b_bd2, p3_layers,
            max_colors=24, strokes_per_round=72, rounds=3, color_tol=19.5, len_frac=0.105,
            tau_j=0.00020 * style_tau_mult, use_fine_flow=True, min_stroke_px=1.8,
            allow_bleed=0.32, gpu_polish_steps=0, pct_lo=53.0, pct_hi=60.0,
            priority_map=saliency * 0.5 + e_norm_w * 0.5,
        )

        if not is_painterly and not _cancelled():
            _run_specialist_transformer_in_region(
                fg_model, fg_meta, 16, body_paint_mask, r_bd3, b_bd3, p3_layers,
                tau_j=0.00014, max_active_patches=110, min_patch_err=5.0,
                allow_bleed=0.26, max_c_cap=22,
            )
            # Crisp 2-3px micro-flow on outlines, hair strands, eyes, barrel & hearts (NEVER 1px confetti!)
            _run_regional_flow_stage(
                "İnce Detay & Kontur", body_paint_mask, r_bd3, b_bd3, p3_layers,
                max_colors=24, strokes_per_round=84, rounds=3 if resolved_genre == "anime" else 2,
                color_tol=14.0, len_frac=0.040,
                tau_j=0.00011, use_fine_flow=True, min_stroke_px=1.0,
                allow_bleed=0.25, gpu_polish_steps=0, pct_lo=61.0, pct_hi=69.0,
                priority_map=e_norm_w * 0.95 + saliency * 0.25,
            )

        all_layers.extend(_coalesce_color_layers_exact(p3_layers, dx, dy, dw, dh, grid_n=128))
        _sync_from_preview(emit_live=True)

    # === PHASE 4: Face, Eyes, Lips & Focal Details (Portrait Specialist Showcase!) ===
    face_hi_mask = np.zeros((dh, dw), dtype=bool)
    if np.any(face_mask & paintable_w) and not _cancelled():
        if progress_cb:
            progress_cb(70.0, f"👤 Usta Ressam [{genre_tr}]: 4/5 — Yüz, göz & portre uzman detayları...")
        k_fc = max(5, int(round(min_dim_w * 0.020)) | 1)
        face_paint_mask = cv2.dilate(face_mask.astype(np.uint8), np.ones((k_fc, k_fc), np.uint8)) > 0
        face_hi_mask = cv2.resize(face_paint_mask.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST) > 0

        p4_layers: List[ColorLayer] = []
        r_f1 = (0.0105 * (1.15 if is_painterly else 1.0)) if use_multi_brush else fixed_r
        r_f2 = (0.0044 * (1.15 if is_painterly else 1.0)) if use_multi_brush else fixed_r
        r_f3 = (0.0018 if not is_painterly else 0.0024) if use_multi_brush else fixed_r
        b_f1 = 0.32 if use_multi_brush else None
        b_f2 = 0.11 if use_multi_brush else None
        b_f3 = 0.03 if use_multi_brush else None

        # Step 4A: Only lay a separate face Imprimatura if Phase 3 was skipped (prevents any oval seam!)
        if not subject_imprimatura_done:
            _paint_region_imprimatura(face_paint_mask, r_f1, b_f1, p4_layers, max_tones=8)

        _run_specialist_transformer_in_region(
            fg_model, fg_meta, 4, face_paint_mask, r_f1, b_f1, p4_layers,
            tau_j=0.00028, max_active_patches=48, min_patch_err=2.8,
            allow_bleed=0.40, max_c_cap=14,
        )
        _run_regional_flow_stage(
            "Yüz Işık & Gölge", face_paint_mask, r_f1, b_f1, p4_layers,
            max_colors=20, strokes_per_round=60, rounds=2, color_tol=24.0, len_frac=0.14,
            tau_j=0.00024, use_fine_flow=True, min_stroke_px=1.6,
            allow_bleed=0.38, gpu_polish_steps=0, pct_lo=71.0, pct_hi=75.0,
            priority_map=face_boost * 0.8 + 0.3,
        )
        _sync_from_preview(emit_live=True)

        # Step 4B: Facial anatomy & smooth skin modeling (nose, brows, cheekbones, blush, lips)
        _run_specialist_transformer_in_region(
            fg_model, fg_meta, 8, face_paint_mask, r_f2, b_f2, p4_layers,
            tau_j=0.00016, max_active_patches=88, min_patch_err=3.2,
            allow_bleed=0.32, max_c_cap=20,
        )
        _run_regional_flow_stage(
            "Yüz Hatları & İfade", face_paint_mask, r_f2, b_f2, p4_layers,
            max_colors=26, strokes_per_round=80, rounds=3, color_tol=16.5, len_frac=0.072,
            tau_j=0.00014, use_fine_flow=True, min_stroke_px=1.0,
            allow_bleed=0.32, gpu_polish_steps=4 if not is_painterly else 2, pct_lo=76.0, pct_hi=82.0,
            priority_map=face_boost * 1.0 + e_norm_w * 0.7,
        )
        _sync_from_preview(emit_live=True)

        # Step 4C: Ultra-fine 16x16 + 32x32 Specialist Portrait Zoom + 2px Micro-Flow on Eyes/Lips/Bangs!
        if not is_painterly and not _cancelled():
            _run_specialist_transformer_in_region(
                fg_model, fg_meta, 16, face_paint_mask, r_f3, b_f3, p4_layers,
                tau_j=0.00012, max_active_patches=120, min_patch_err=3.8,
                allow_bleed=0.26, max_c_cap=22,
            )
            if use_multi_brush and min(wh, ww) >= 380:
                _run_specialist_transformer_in_region(
                    fg_model, fg_meta, 32, face_paint_mask, r_f3, b_f3, p4_layers,
                    tau_j=0.00011, max_active_patches=180, min_patch_err=4.5,
                    allow_bleed=0.24, max_c_cap=22, use_shift=False,
                )
        _run_regional_flow_stage(
            "Göz & İnce Portre", face_paint_mask, r_f3, b_f3, p4_layers,
            max_colors=24, strokes_per_round=84, rounds=2 if is_painterly else 3, color_tol=13.5, len_frac=0.038,
            tau_j=0.00010, use_fine_flow=True, min_stroke_px=1.0,
            allow_bleed=0.25, gpu_polish_steps=0, pct_lo=82.0, pct_hi=88.0,
            priority_map=face_boost * 1.4 + e_norm_w * 0.9,
        )

        all_layers.extend(_coalesce_color_layers_exact(p4_layers, dx, dy, dw, dh, grid_n=128))
        _sync_from_preview(emit_live=True)

        # Step 4D (Classic Realistic Mode): Mandatory-Only Surgical 1px HD Eyes / Pupils / Eyelashes!
        if not is_painterly and use_multi_brush and allow_1px and not _cancelled():
            if progress_cb:
                progress_cb(89.0, f"✨ Usta Ressam [{genre_tr}]: 4/5 — Göz, kirpik & dudak 1px HD netleştirme...")
            p4_hd: List[ColorLayer] = []
            max_face_hd = min(3200, max(1000, int(dw * dh * 0.008)))
            _run_verified_1px_hd_in_mask(
                face_hi_mask,
                target_layers=p4_hd,
                max_hd_px=max_face_hd,
                max_hd_colors=8,
                is_face_zone=True,
            )
            if p4_hd:
                all_layers.extend(p4_hd)
                _sync_from_preview(emit_live=True)

    # === PHASE 5: Zero-Gap Organic Sealer + Specular Catchlights + Final 1px HD Crispness ===
    if not _cancelled():
        if progress_cb:
            progress_cb(92.0, f"✨ Usta Ressam [{genre_tr}]: 5/5 — Son ışık dokunuşları & ince bitiriş...")
        p5_layers: List[ColorLayer] = []

        # 5A. Seal any raw unpainted pure-white holes inside foreground (organic spirals, never printer lines!)
        prev_u8_pre = np.array(preview, dtype=np.uint8)
        raw_white_gaps = fg_hi & (np.min(prev_u8_pre, axis=2) >= 253) & (np.min(rgb_full_hi, axis=2) < 242)
        if int(np.sum(raw_white_gaps)) >= 16:
            idx_gap = _quantize_to_palette(rgb_full_hi, pal_rgb, dither=False)
            gap_w = 4 if use_multi_brush else max(2, int(brush_step) + 1)
            gap_counts = [
                (int(np.sum(raw_white_gaps & (idx_gap == ci))), ci)
                for ci in range(k_pal)
            ]
            gap_counts.sort(reverse=True)
            for g_cnt, ci in gap_counts[:20]:
                if g_cnt < 4 or (no_white_color and ci in white_pal_set):
                    continue
                m_g = raw_white_gaps & (idx_gap == ci)
                g_strokes = _fill_mask_concentric_spirals(
                    m_g, dx=dx, dy=dy, brush_step=2, min_area=2, max_spiral_len=240.0
                )
                if not g_strokes:
                    continue
                rgb_g: RGB = (int(pal_rgb[ci][0]), int(pal_rgb[ci][1]), int(pal_rgb[ci][2]))
                p5_layers.append(
                    ColorLayer(
                        rgb=rgb_g,
                        hex_code=rgb_to_hex(rgb_g),
                        swatch_xy=swatch_coords[ci],
                        strokes=g_strokes,
                        is_outline=False,
                        brush_level=0.07 if use_multi_brush else None,
                        brush_px=float(gap_w),
                    )
                )
                _draw_layer_preview(g_strokes, rgb_g, gap_w)
            _sync_from_preview(emit_live=False)

        # 5A-2. Global High-Error Crisp Detail Polish (ensures stars, hands, candies, props & secondary faces
        # outside `face_mask` NEVER stay blurry or starved of fine 2-3px detail!)
        rem_hi_err_m = paintable_w & (cur_err_map >= 10.5)
        if not is_painterly and float(np.mean(rem_hi_err_m)) >= 0.015 and not _cancelled():
            r_glob = (0.0022 if use_multi_brush else fixed_r)
            b_glob = 0.04 if use_multi_brush else None
            _run_specialist_transformer_in_region(
                fg_model, fg_meta, 16, paintable_w, r_glob, b_glob, p5_layers,
                tau_j=0.00010, max_active_patches=180, min_patch_err=6.5,
                allow_bleed=0.30, max_c_cap=min(k_pal, 44), use_shift=False,
            )
            if use_multi_brush and min(wh, ww) >= 360:
                _run_specialist_transformer_in_region(
                    fg_model, fg_meta, 32, paintable_w, r_glob, b_glob, p5_layers,
                    tau_j=0.00009, max_active_patches=220, min_patch_err=7.5,
                    allow_bleed=0.28, max_c_cap=min(k_pal, 44), use_shift=False,
                )
            _run_regional_flow_stage(
                "Genel İnce Netleştirme", paintable_w, r_glob, b_glob, p5_layers,
                max_colors=min(k_pal, 34), strokes_per_round=72, rounds=2, color_tol=14.0, len_frac=0.042,
                tau_j=0.00009, use_fine_flow=True, min_stroke_px=1.0,
                allow_bleed=0.28, gpu_polish_steps=0, pct_lo=91.5, pct_hi=93.5,
                priority_map=e_norm_w * 0.9 + saliency * 0.4,
            )
            _sync_from_preview(emit_live=True)

        # 5B. Final Specular Highlights (bright catchlights in eyes, rim lights, glossy accents)
        orig_lum_w = 0.299 * work_rgb_u8[:, :, 0] + 0.587 * work_rgb_u8[:, :, 1] + 0.114 * work_rgb_u8[:, :, 2]
        cur_lum_w = 0.299 * work_cur_u8[:, :, 0] + 0.587 * work_cur_u8[:, :, 1] + 0.114 * work_cur_u8[:, :, 2]
        hi_spot_mask = paintable_w & (orig_lum_w >= 200.0) & ((orig_lum_w - cur_lum_w) >= 28.0) & (face_mask | (saliency >= 0.48))
        if int(np.sum(hi_spot_mask)) >= 6:
            r_hl = 0.0020 if use_multi_brush else fixed_r
            b_hl = 0.03 if use_multi_brush else None
            _run_regional_flow_stage(
                "Son Işık & Göz Parıltısı", hi_spot_mask, r_hl, b_hl, p5_layers,
                max_colors=8, strokes_per_round=24, rounds=1, color_tol=18.0, len_frac=0.042,
                tau_j=0.00009, use_fine_flow=True, min_stroke_px=1.0,
                allow_bleed=0.35, gpu_polish_steps=0, pct_lo=93.0, pct_hi=95.0,
                priority_map=face_boost * 1.5,
            )

        if p5_layers:
            all_layers.extend(_coalesce_color_layers_exact(p5_layers, dx, dy, dw, dh, grid_n=128))

        # 5C (Classic Realistic Mode): Minimal Surgical 1px HD Accents Only (never broad flat sprays!)
        if not is_painterly and use_multi_brush and allow_1px and not _cancelled():
            if progress_cb:
                progress_cb(96.0, f"✨ Usta Ressam [{genre_tr}]: 5/5 — Zorunlu ince kenar 1px HD bitiriş...")
            rem_hi_mask = (~face_hi_mask) if np.any(face_hi_mask) else np.ones((dh, dw), dtype=bool)
            p5_hd: List[ColorLayer] = []
            max_rest_hd = min(1400, max(500, int(dw * dh * 0.003)))
            _run_verified_1px_hd_in_mask(
                rem_hi_mask,
                target_layers=p5_hd,
                max_hd_px=max_rest_hd,
                max_hd_colors=4,
                is_face_zone=False,
            )
            if p5_hd:
                all_layers.extend(p5_hd)

        # 5D. Full-Res Per-Stroke Verified 2px Precision Feature Pass (ALL genres: eyes, lashes, nose, mouth, scales!)
        if not is_painterly and not _cancelled():
            if progress_cb:
                progress_cb(97.0, f"✨ Usta Ressam [{genre_tr}]: 5/5 — Yüz, göz, kirpik, burun & ince doku 2px netleştirme...")
            if _hd_face_boost_hi is None:
                _hd_face_boost_hi = cv2.resize(face_boost, (dw, dh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            preview, _ = run_precision_feature_linework_pass(
                preview=preview,
                rgb_full_hi=rgb_full_hi,
                pal_rgb=pal_rgb,
                swatch_coords=swatch_coords,
                fg_mask=fg_hi,
                dx=dx,
                dy=dy,
                target_layers=all_layers,
                white_pal_set=white_pal_set,
                no_white_color=no_white_color,
                use_multi_brush=use_multi_brush,
                max_dark_strokes=320 if resolved_genre in ("anime", "portrait", "hybrid") else 220,
                max_bright_strokes=120,
                cancel_check=cancel_check,
                face_boost_hi=_hd_face_boost_hi,
                max_soft_strokes=340 if resolved_genre in ("anime", "portrait", "hybrid") else 220,
            )
            draw_prev = ImageDraw.Draw(preview)

        # Extra bold ink contour ONLY when user explicitly ticks `add_outline`
        if add_outline and not _cancelled():
            ink_strokes, ink_rgb = _extract_clean_vector_lineart(
                work_rgb_u8,
                fg_mask=paintable_w,
                dx=dx,
                dy=dy,
                scale_x=scale_x,
                scale_y=scale_y,
                min_chain_len=6,
                simplify_eps=1.25,
                max_strokes=200,
            )
            if ink_strokes:
                if mode == "palette" and palette_swatches:
                    darkest = min(
                        palette_swatches,
                        key=lambda s: 0.299 * s.rgb[0] + 0.587 * s.rgb[1] + 0.114 * s.rgb[2],
                    )
                    ink_rgb = darkest.rgb
                    ink_sw_xy: Optional[Tuple[int, int]] = (darkest.x, darkest.y)
                else:
                    ink_sw_xy = None
                ink_b = 2 if use_multi_brush else max(1, int(brush_step))
                _draw_layer_preview(ink_strokes, ink_rgb, ink_b)
                all_layers.append(
                    ColorLayer(
                        rgb=ink_rgb,
                        hex_code=rgb_to_hex(ink_rgb),
                        swatch_xy=ink_sw_xy,
                        strokes=ink_strokes,
                        is_outline=True,
                        is_detail=False,
                        brush_level=0.025 if use_multi_brush else None,
                        brush_px=float(ink_b),
                        smooth_spline=True,
                    )
                )

    # --- Prune wasteful 1-3 micro-stroke HEX layers (eliminates rapid empty color switching!) ---
    if mode == "hex" and all_layers:
        pruned_layers: List[ColorLayer] = []
        dropped_any = False
        for lyr in all_layers:
            bp_l = float(lyr.brush_px) if lyr.brush_px is not None else 3.0
            if (not lyr.is_outline) and bp_l <= 6.5 and len(lyr.strokes) <= 3:
                tot_len = sum(
                    sum(
                        math.hypot(st[k][0] - st[k - 1][0], st[k][1] - st[k - 1][1])
                        for k in range(1, len(st))
                    )
                    for st in lyr.strokes
                )
                if tot_len < 30.0:
                    dropped_any = True
                    continue
            pruned_layers.append(lyr)
        if dropped_any and pruned_layers:
            all_layers = pruned_layers
            # Re-render preview cleanly from exact surviving layers so preview <-> Roblox stays 100% 1:1!
            preview = Image.new("RGB", (dw, dh), (255, 255, 255))
            draw_prev = ImageDraw.Draw(preview)
            for lyr in all_layers:
                w_l = max(1, int(round(float(lyr.brush_px)))) if lyr.brush_px is not None else 2
                if lyr.is_detail and w_l <= 1:
                    for st in lyr.strokes:
                        rel = [(p[0] - dx, p[1] - dy) for p in st]
                        if len(rel) >= 2:
                            draw_prev.line(rel, fill=lyr.rgb, width=1)
                        elif len(rel) == 1:
                            draw_prev.point(rel[0], fill=lyr.rgb)
                else:
                    _draw_layer_preview(lyr.strokes, lyr.rgb, w_l)

    # --- Final Statistics & Exact Similarity Score ---
    total_strokes = sum(len(l.strokes) for l in all_layers)
    total_points = sum(len(s) for l in all_layers for s in l.strokes)
    est_sec = _estimate_human_duration(
        all_layers,
        point_delay=point_delay,
        stroke_delay=stroke_delay,
        roblox_mode=roblox_mode,
        mode=mode,
    )
    sim_score = compute_similarity_score(resized, preview, mode="sketch" if is_mono else "color")

    if progress_cb:
        progress_cb(
            100.0,
            f"👑 Usta Ressam [{genre_tr}] hazır! Benzerlik: %{sim_score:.1f} • {len(all_layers)} katman • {total_strokes:,} darbe",
        )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    plan = DrawPlan(
        layers=all_layers,
        preview_image=preview,
        canvas_rect=canvas_rect,
        draw_bounds=bounds,
        total_strokes=total_strokes,
        total_points=total_points,
        estimated_seconds=est_sec,
        mode=mode,
        similarity_score=sim_score,
    )
    setattr(plan, "master_genre", genre_tr)
    return plan
