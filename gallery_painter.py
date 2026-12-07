"""
Gallery Pro Painting Engine ("✨ Galeri Pro — Opaklık Glazing & Sıfır Tırtık") for AutoPainter Studio.

Designed specifically for gallery-grade Roblox (`Özel çizim defterim` / `Free Draw`) and MS Paint art:
  1. True Translucent Opacity Glazing (`Opaklık` slider: 28% -> 46% -> 72% -> 100%):
       - Computes mathematically exact inverse-alpha glaze colors:
             P* = clip(C_old + (T - C_old) / alpha, 0, 255)
       - Verifies EVERY translucent stroke via exact per-stroke alpha-composite LAB error reduction
         so overlapping translucent passes build silky gradients, glowing sunbeams, auroras, clouds,
         water reflections, and soft skin transitions with ZERO posterized stair-stepping!
  2. Dual Artistic Mastery Styles (Auto-Detected or User-Selectable):
       - `glaze` ("✨ Işıklı Tablo / Opaklık Glazing"): Sweeping multi-scale tangent-flow curves,
         translucent atmospheric glazing, sculptural mid-forms, and crisp specular highlights.
       - `cel` ("🖋️ Temiz İllüstrasyon / Zelda Tarzı"): Ultra-clean bilateral flat cel blocks,
         smooth polygon-contoured region edging, soft translucent blush/sheen glazes, and
         single-centerline morphological-skeleton dark ink vector lineart (ZERO double-line Canny!).
  3. Zero-Jitter Centripetal Catmull-Rom Splines (`smooth_spline=True`):
       - Eliminates jagged polygonal edges and artificial mouse jitter on curves & outlines.
  4. Optional Protected Soft-Zone Smudge Pass (`tool="smudge"`):
       - Strictly off unless user calibrates Smudge & Brush tool buttons.
       - Runs ONLY between opaque base wash and glazing/detail, strictly on low-gradient false
         posterization seams (sky/clouds/water/skin), NEVER touching eyes, faces, or silhouettes.
"""

from __future__ import annotations

import contextlib
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from ai_painter import (
    TORCH_AVAILABLE,
    _load_trained_transformer,
    _pick_gain_peaks,
)

if TORCH_AVAILABLE:
    import torch
    import torch.nn.functional as F
else:
    torch = None  # type: ignore
    F = None  # type: ignore
from ai_painter_v2 import (
    _coalesce_color_layers_exact,
    _compute_face_and_eye_boost,
    _compute_spectral_saliency,
)
from artist_engine import (
    _absorb_tiny_islands,
    _augment_vivid_hue_accents,
    _compute_tangent_flow,
    _estimate_human_duration,
    _fill_mask_concentric_spirals,
    _heal_horizontal_speckles,
    _stroke_length,
    merge_flowing_strokes,
    run_precision_feature_linework_pass,
    run_selective_1px_hd_pass,
)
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
    _rgb_array_to_true_lab,
    _sort_strokes_nearest,
    _trace_open_edge_chains,
    blend_lasso_polygons_on_array,
    blend_strokes_on_array,
    compute_similarity_score,
    fit_image_to_canvas,
    rgb_to_hex,
)

GALLERY_STYLE_OPTIONS: List[Tuple[str, str]] = [
    ("super_hybrid", "🏆 Süper Hibrit (%95 • Sıfır Yazıcı)"),
    ("micro_detail", "🔬 Mikro-Detay (1px • Manga / Kolaj / Yazı)"),
    ("auto", "🤖 Otomatik (Tarz Algıla)"),
    ("glaze", "✨ Işıklı Tablo (Opaklık Glazing)"),
    ("cel", "🖋️ Temiz İllüstrasyon (Zelda Tarzı)"),
    ("ultra_detail", "💎 Ultra Hiper-Detay (1:1 İpek + File/Yazı)"),
]


# ---------------------------------------------------------------------------
# 1. Style Auto-Detection & Morphological Thinning (Single-Line Center Ink!)
# ---------------------------------------------------------------------------
def detect_gallery_style(rgb_u8: np.ndarray) -> str:
    """
    Distinguish crisp cel-shaded illustrations with dark lineart (Zelda, anime, cartoons)
    from atmospheric/painterly artworks & photos (Cyberpunk Train, Aurora, Swan, portraits).
    """
    h, w = rgb_u8.shape[:2]
    scale = min(1.0, 320.0 / float(max(1, h, w)))
    if scale < 1.0:
        sm = cv2.resize(rgb_u8, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        sm = rgb_u8

    gray = cv2.cvtColor(sm, cv2.COLOR_RGB2GRAY)
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k7)

    gf = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0.7)
    gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)

    # True crisp dark ink contours (dark thin valleys sitting on bright/illustrative backgrounds)
    dark_ink = (blackhat >= 35) & (gray <= 125)
    ink_ratio = float(np.mean(dark_ink))
    mean_lum = float(np.mean(gray))
    if mean_lum >= 115.0 and ink_ratio >= 0.035:
        return "cel"
    return "glaze"


def _morphological_skeleton(bin_u8: np.ndarray, max_iters: int = 12) -> np.ndarray:
    """
    Pure-OpenCV fast topological thinning/skeletonization (works without opencv-contrib!).
    Collapses 2-5px dark ink strokes down to ONE crisp single-pixel centerline (zero double-line Canny!).
    """
    img = (bin_u8 > 0).astype(np.uint8) * 255
    if not np.any(img):
        return img
    # Prefer Zhang-Suen thinning if ximgproc happens to be installed
    try:
        if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
            return cv2.ximgproc.thinning(img)
    except Exception:
        pass

    skel = np.zeros_like(img)
    elem = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    work = img.copy()
    for _ in range(max_iters):
        eroded = cv2.erode(work, elem)
        opened = cv2.dilate(eroded, elem)
        temp = cv2.subtract(work, opened)
        skel = cv2.bitwise_or(skel, temp)
        work = eroded
        if cv2.countNonZero(work) == 0:
            break
    return skel


def _extract_clean_vector_lineart(
    rgb_u8: np.ndarray,
    fg_mask: np.ndarray,
    dx: int,
    dy: int,
    scale_x: float,
    scale_y: float,
    min_chain_len: int = 8,
    simplify_eps: float = 1.35,
    max_strokes: int = 240,
) -> Tuple[List[Stroke], RGB]:
    """
    Extract smooth, continuous, single-centerline illustration ink curves (Zelda / anime style)
    using morphological blackhat + skeletonization, and sample the authentic dark ink color directly
    under the ink pixels (e.g. rich dark plum/brown instead of harsh pure black).
    """
    h, w = rgb_u8.shape[:2]
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)

    # Dark narrow valleys (ink strokes 1..6px wide) via dual-scale + color-channel blackhat
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    bh_ch = np.maximum(
        np.maximum(
            cv2.morphologyEx(rgb_u8[:, :, 0], cv2.MORPH_BLACKHAT, k7),
            cv2.morphologyEx(rgb_u8[:, :, 1], cv2.MORPH_BLACKHAT, k7),
        ),
        cv2.morphologyEx(rgb_u8[:, :, 2], cv2.MORPH_BLACKHAT, k7),
    )
    bh = np.maximum(
        np.maximum(
            cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k7),
            (cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k11).astype(np.float32) * 0.78).astype(np.uint8),
        ),
        (bh_ch.astype(np.float32) * 0.82).astype(np.uint8),
    )

    # Also catch dark crisp color-change outlines bordering light regions
    gf = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0.7)
    gmag = np.hypot(cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3))

    ink_bin = fg_mask & (
        ((bh >= 26) & (gray <= 150))
        | ((bh >= 20) & (gray <= 92) & (gmag >= 20.0))
    )
    if not np.any(ink_bin):
        return [], (28, 22, 24)

    # Sample authentic dark ink color (median of darkest 50% ink pixels)
    ink_rgbs = rgb_u8[ink_bin]
    ink_lums = 0.299 * ink_rgbs[:, 0] + 0.587 * ink_rgbs[:, 1] + 0.114 * ink_rgbs[:, 2]
    cut_l = float(np.percentile(ink_lums, 50.0))
    dark_sel = ink_rgbs[ink_lums <= cut_l]
    if len(dark_sel) >= 8:
        med_c = np.median(dark_sel, axis=0)
        ink_rgb: RGB = (int(round(med_c[0])), int(round(med_c[1])), int(round(med_c[2])))
    else:
        ink_rgb = (28, 22, 24)

    # Remove tiny isolated dust (<5 px) then thin cleanly to 1-px centerline
    n_cc, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats(ink_bin.astype(np.uint8), connectivity=8)
    if n_cc > 1:
        keep_cc = np.zeros(n_cc, dtype=bool)
        keep_cc[1:] = cc_st[1:, cv2.CC_STAT_AREA] >= 5
        ink_bin = keep_cc[cc_lbl]

    skel = _morphological_skeleton(ink_bin.astype(np.uint8) * 255)
    raw_chains = _trace_open_edge_chains(skel, dx=0, dy=0, min_chain_len=min_chain_len, simplify_eps=simplify_eps)
    if not raw_chains:
        return [], ink_rgb

    merged = merge_flowing_strokes(raw_chains, max_gap_px=5.5, min_cos_angle=0.55, max_merged_len=460.0)

    # Score by ink strength + length so bold structural contours come first
    scored: List[Tuple[float, Stroke]] = []
    for ch in merged:
        if len(ch) < 2:
            continue
        c_len = _stroke_length(ch)
        if c_len < 6.0:
            continue
        xs = np.clip(np.array([p[0] for p in ch], dtype=np.int32), 0, w - 1)
        ys = np.clip(np.array([p[1] for p in ch], dtype=np.int32), 0, h - 1)
        mean_bh = float(np.mean(bh[ys, xs]))
        scored.append((c_len * (0.6 + mean_bh / 60.0), ch))

    scored.sort(key=lambda t: t[0], reverse=True)
    dw = int(round(w * scale_x))
    dh = int(round(h * scale_y))
    out_strokes: List[Stroke] = []
    for _sc, ch in scored[:max_strokes]:
        st_c: Stroke = []
        for wx, wy in ch:
            cx = max(dx, min(dx + max(1, dw) - 1, dx + int(round(wx * scale_x))))
            cy = max(dy, min(dy + max(1, dh) - 1, dy + int(round(wy * scale_y))))
            if not st_c or abs(cx - st_c[-1][0]) + abs(cy - st_c[-1][1]) >= 2:
                st_c.append((cx, cy))
        if len(st_c) >= 2:
            out_strokes.append(st_c)

    return _sort_strokes_nearest(out_strokes), ink_rgb


# ---------------------------------------------------------------------------
# 2. Smooth Directional Flow Curve Tracer (Long Flowing Curves — Zero Choppy Dashes!)
# ---------------------------------------------------------------------------
def _trace_smooth_flow_curve(
    sx: int,
    sy: int,
    tx: np.ndarray,
    ty: np.ndarray,
    gain_map: np.ndarray,
    edge_wall: np.ndarray,
    max_half_steps: int,
    step_px: float,
    min_gain_continue: float,
    edge_stop_thr: float = 0.68,
) -> Optional[np.ndarray]:
    """
    Trace a long, sweeping, zero-jagged streamline bidirectionally from `(sx, sy)` along
    the smooth tangent flow `(tx, ty)`. Stops cleanly when the stroke's perceptual gain fades
    or when crossing a hard perpendicular boundary wall. Returns simplified float32 `(N, 2)` anchors.
    """
    h, w = gain_map.shape
    fx0, fy0 = float(sx), float(sy)
    vx0 = float(tx[sy, sx])
    vy0 = float(ty[sy, sx])
    vn = math.hypot(vx0, vy0)
    if vn < 1e-4:
        vx0, vy0 = 1.0, 0.0
    else:
        vx0 /= vn
        vy0 /= vn

    seed_edge = float(edge_wall[sy, sx])
    eff_wall = max(edge_stop_thr, seed_edge + 0.28)

    def _march(sign: float) -> List[Tuple[float, float]]:
        pts_m: List[Tuple[float, float]] = []
        cx, cy = fx0, fy0
        pvx, pvy = vx0 * sign, vy0 * sign
        low_streak = 0
        for _ in range(max_half_steps):
            nx = cx + pvx * step_px
            ny = cy + pvy * step_px
            ix, iy = int(round(nx)), int(round(ny))
            if ix < 0 or ix >= w or iy < 0 or iy >= h:
                break
            if float(edge_wall[iy, ix]) > eff_wall and len(pts_m) >= 2:
                break
            g_here = float(gain_map[iy, ix])
            if g_here < min_gain_continue:
                low_streak += 1
                if low_streak >= 2:
                    break
            else:
                low_streak = 0

            # Smooth tangent alignment (dot >= 0 prevents sudden 180° reversals)
            tvx = float(tx[iy, ix])
            tvy = float(ty[iy, ix])
            tn = math.hypot(tvx, tvy)
            if tn > 1e-4:
                tvx /= tn
                tvy /= tn
                if tvx * pvx + tvy * pvy < 0.0:
                    tvx, tvy = -tvx, -tvy
                # Inertial smoothing (0.65 prev + 0.35 local) keeps curves silky and flowing!
                pvx = 0.65 * pvx + 0.35 * tvx
                pvy = 0.65 * pvy + 0.35 * tvy
                pn = math.hypot(pvx, pvy)
                if pn > 1e-4:
                    pvx /= pn
                    pvy /= pn

            cx, cy = nx, ny
            pts_m.append((cx, cy))
        return pts_m

    fwd = _march(1.0)
    bwd = _march(-1.0)
    raw = list(reversed(bwd)) + [(fx0, fy0)] + fwd
    if len(raw) < 2:
        return None

    arr = np.array(raw, dtype=np.float32)
    # Douglas-Peucker simplification into 4..11 clean spline anchor points
    approx = cv2.approxPolyDP(arr.reshape(-1, 1, 2), epsilon=max(1.2, step_px * 0.35), closed=False).reshape(-1, 2)
    if len(approx) < 2:
        return None
    if len(approx) > 12:
        idxs = np.linspace(0, len(approx) - 1, 12).round().astype(np.int32)
        approx = approx[idxs]
    return approx


# ---------------------------------------------------------------------------
# 3. Main Public Builder: Gallery Pro Engine ("✨ Galeri Pro")
# ---------------------------------------------------------------------------
def build_gallery_pro_plan(
    img: Image.Image,
    canvas_rect: Tuple[int, int, int, int],
    mode: str,  # "outline" | "palette" | "wheel" | "hex" | "layers"
    palette_swatches: Optional[Sequence[PaletteSwatch]] = None,
    num_colors: int = 36,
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
    gallery_style: str = "auto",   # "auto" | "glaze" | "cel"
    use_opacity_glaze: bool = True,
    enable_smudge: bool = False,
    enable_lasso: bool = False,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    preview_cb: Optional[Callable[[Image.Image], None]] = None,
) -> DrawPlan:
    """
    Build a gallery-grade smooth brushstroke DrawPlan using:
      - Translucent Opacity Glazing (`Opaklık`: 28% / 46% / 72% / 100%)
      - Zero-jitter Catmull-Rom smooth spline curves (`smooth_spline=True`)
      - Dual mastery pipelines: Luminous Glazing (`glaze`) & Zelda Cel-Shaded Illustration (`cel`)
      - Optional protected soft-zone Smudge blending (`enable_smudge=True`)
    """
    def _cancelled() -> bool:
        return bool(cancel_check and cancel_check())

    if mode == "outline":
        from artist_engine import build_artist_outline_plan

        return build_artist_outline_plan(
            img=img,
            canvas_rect=canvas_rect,
            outline_style="manga",
            detail_level=72,
            simplify_eps=1.1,
            keep_aspect=keep_aspect,
            point_delay=point_delay,
            stroke_delay=stroke_delay,
            roblox_mode=roblox_mode,
        )

    # Resolve style (`super_hybrid` / `micro_detail` -> dedicated VTracer/LIVE stacked + anti-mud airbrush 95% engine!)
    req_style = (gallery_style or "auto").lower()
    if req_style in ("super_hybrid", "micro_detail"):
        from hybrid_master import build_super_hybrid_plan

        return build_super_hybrid_plan(
            img=img,
            canvas_rect=canvas_rect,
            mode=mode,
            palette_swatches=palette_swatches,
            num_colors=num_colors,
            brush_step=brush_step,
            skip_white=skip_white,
            no_white_color=no_white_color,
            add_outline=add_outline,
            keep_aspect=keep_aspect,
            point_delay=point_delay,
            stroke_delay=stroke_delay,
            roblox_mode=roblox_mode,
            use_multi_brush=use_multi_brush,
            allow_1px=allow_1px,
            use_opacity_glaze=use_opacity_glaze,
            enable_smudge=enable_smudge,
            enable_lasso=enable_lasso,
            force_micro_detail=(req_style == "micro_detail"),
            progress_cb=progress_cb,
            cancel_check=cancel_check,
            preview_cb=preview_cb,
        )

    resized, bounds = fit_image_to_canvas(img, canvas_rect, keep_aspect=keep_aspect)
    dx, dy, dw, dh = bounds
    rgb_full_hi = np.array(resized, dtype=np.uint8)

    resolved_style = req_style if req_style in ("glaze", "cel", "ultra_detail") else detect_gallery_style(rgb_full_hi)
    is_ultra = resolved_style == "ultra_detail"
    style_tr = (
        "Ultra Hiper-Detay (1:1 İpek)"
        if is_ultra
        else ("Temiz İllüstrasyon (Zelda)" if resolved_style == "cel" else "Işıklı Tablo (Glazing)")
    )

    if progress_cb:
        progress_cb(4.0, f"✨ Galeri Pro [{style_tr}]: Sahne & renk paleti analiz ediliyor...")

    # Working grid: 1080px in Ultra Hiper-Detay, 800px in Glaze (keeps goggles/eyes/whistle crisp!), 640px in Cel
    max_side = 1080 if is_ultra else (800 if resolved_style == "glaze" else 640)
    scale = min(1.0, max_side / float(max(1, dw, dh)))
    wh = max(64, int(round(dh * scale)))
    ww = max(64, int(round(dw * scale)))
    scale_x = float(dw) / float(max(1, ww))
    scale_y = float(dh) / float(max(1, wh))
    min_dim_c = float(max(1, min(dw, dh)))
    min_dim_w = float(max(1, min(ww, wh)))

    work_rgb_u8 = np.array(resized.resize((ww, wh), Image.Resampling.LANCZOS), dtype=np.uint8)
    work_gray = cv2.cvtColor(work_rgb_u8, cv2.COLOR_RGB2GRAY)

    # Edge-preserving 2-pass bilateral surface smoothing for Glaze mode:
    # Eliminates bokeh noise & "color soup" on cheeks, skies, shirts & trees while keeping sharp boundaries crisp!
    if resolved_style == "glaze":
        smooth_rgb_w = cv2.bilateralFilter(work_rgb_u8, d=9, sigmaColor=36, sigmaSpace=8)
        smooth_rgb_w = cv2.bilateralFilter(smooth_rgb_w, d=9, sigmaColor=26, sigmaSpace=7)
    else:
        smooth_rgb_w = work_rgb_u8
    smooth_gray_w = cv2.cvtColor(smooth_rgb_w, cv2.COLOR_RGB2GRAY)

    # Background / foreground masks
    border_bg_w = _border_background_mask(work_rgb_u8, threshold=232) if skip_white else None
    has_border_bg_w = bool(border_bg_w is not None and np.any(border_bg_w))
    fg_work = (~border_bg_w) if has_border_bg_w else np.ones((wh, ww), dtype=bool)
    if no_white_color:
        raw_w_w = (np.min(work_rgb_u8, axis=2) >= 236) & (
            (np.max(work_rgb_u8, axis=2) - np.min(work_rgb_u8, axis=2)) <= 16
        )
        fg_work = fg_work & (~raw_w_w)
    protect_white_bg = has_border_bg_w or no_white_color

    bg_hi = _border_background_mask(rgb_full_hi, threshold=232) if skip_white else None
    has_bg_hi = bool(bg_hi is not None and np.any(bg_hi))
    fg_hi = (~bg_hi) if has_bg_hi else np.ones((dh, dw), dtype=bool)
    bg_halo_hi = cv2.dilate(bg_hi.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 if has_bg_hi else None
    if no_white_color:
        raw_w_hi = (np.min(rgb_full_hi, axis=2) >= 236) & (
            (np.max(rgb_full_hi, axis=2) - np.min(rgb_full_hi, axis=2)) <= 16
        )
        fg_hi = fg_hi & (~raw_w_hi)

    # Accent-preserving palette extraction (Ultra Hiper-Detay automatically unlocks 56-96 rich colors + micro accents!)
    if mode == "palette" and palette_swatches:
        pal_rgb = np.array([s.rgb for s in palette_swatches], dtype=np.uint8)
        swatch_coords: List[Optional[Point]] = [(s.x, s.y) for s in palette_swatches]
    else:
        if is_ultra:
            k_req = max(56, min(96, max(int(num_colors), 56)))
            extra_acc = 12
        else:
            k_req = max(8, min(64, int(num_colors)))
            extra_acc = 6 if k_req >= 24 else (4 if k_req >= 16 else 2)
        pal_src = smooth_rgb_w if resolved_style == "glaze" else rgb_full_hi
        pal_base = _extract_kmeans_palette(pal_src, max(4, k_req - extra_acc), skip_white=protect_white_bg)
        pal_rgb = _augment_vivid_hue_accents(rgb_full_hi, pal_base, max_extra=extra_acc, skip_white=protect_white_bg)
        if is_ultra or resolved_style == "glaze":
            # Anchor true deepest shadow & brightest highlight (K-Means centroids average away pure jet black
            # and crisp white speculars, washing out contrast — restoring exact dynamic range fixes that!)
            fg_px_hi = rgb_full_hi[fg_hi] if np.any(fg_hi) else rgb_full_hi.reshape(-1, 3)
            if len(fg_px_hi) >= 64:
                lum_hi_p = 0.299 * fg_px_hi[:, 0] + 0.587 * fg_px_hi[:, 1] + 0.114 * fg_px_hi[:, 2]
                extra_anchors = []
                # Deepest 0.3% dark anchor (jet black for fishnet, striped socks, pupils, boiler shadows, rivets!)
                p_dk = float(np.percentile(lum_hi_p, 0.4))
                dk_rgb = np.median(fg_px_hi[lum_hi_p <= p_dk + 2.0], axis=0).astype(np.uint8)
                if np.min(np.linalg.norm(pal_rgb.astype(np.float32) - dk_rgb.astype(np.float32), axis=1)) > 10.0:
                    extra_anchors.append(dk_rgb)
                # Brightest 0.3% specular highlight anchor (crisp white shirt/eyes/glints!)
                if not no_white_color:
                    p_br = float(np.percentile(lum_hi_p, 99.6))
                    br_rgb = np.median(fg_px_hi[lum_hi_p >= p_br - 2.0], axis=0).astype(np.uint8)
                    if np.min(np.linalg.norm(pal_rgb.astype(np.float32) - br_rgb.astype(np.float32), axis=1)) > 10.0:
                        extra_anchors.append(br_rgb)
                if extra_anchors:
                    pal_rgb = np.vstack([pal_rgb, np.array(extra_anchors, dtype=np.uint8)])
        if no_white_color and len(pal_rgb) > 1:
            keep_nw = [
                i for i in range(len(pal_rgb))
                if not _is_near_white((int(pal_rgb[i][0]), int(pal_rgb[i][1]), int(pal_rgb[i][2])), threshold=236)
            ]
            if keep_nw:
                pal_rgb = pal_rgb[keep_nw]
        swatch_coords = [None] * len(pal_rgb)

    k_pal = len(pal_rgb)
    pal_f32 = pal_rgb.astype(np.float32)
    pal_cv_lab = _rgb_array_to_lab(pal_rgb.reshape(1, -1, 3)).reshape(-1, 3).astype(np.float32)
    white_pal_set = {
        i for i in range(k_pal)
        if _is_near_white((int(pal_rgb[i][0]), int(pal_rgb[i][1]), int(pal_rgb[i][2])), threshold=236)
    }

    # Multi-scale tangent flows + edge wall + saliency/face guidance
    # In Glaze mode, broad & mid flows follow the clean bilateral image (silky curves, zero noisy tree wiggles!)
    tx_broad, ty_broad = _compute_tangent_flow(smooth_gray_w, smooth_sigma=7.2 if resolved_style == "glaze" else 6.0)
    tx_mid, ty_mid = _compute_tangent_flow(smooth_gray_w, smooth_sigma=3.8 if resolved_style == "glaze" else 3.2)
    tx_fine, ty_fine = _compute_tangent_flow(work_gray, smooth_sigma=1.6 if resolved_style == "glaze" else 1.8)

    g_blur = cv2.GaussianBlur(smooth_gray_w.astype(np.float32), (3, 3), 0.75)
    orig_edge_w = np.hypot(cv2.Sobel(g_blur, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g_blur, cv2.CV_32F, 0, 1, ksize=3))
    edge_norm_w = np.clip(orig_edge_w / (float(np.percentile(orig_edge_w, 98.0)) + 1e-4), 0.0, 1.0).astype(np.float32)

    sal_w = _compute_spectral_saliency(work_gray)
    face_w = _compute_face_and_eye_boost(work_gray)
    # Reliable YOLO-based head/face fallback when Haar cascades miss anime faces or XMLs are absent
    if float(face_w.max()) < 0.15:
        try:
            from master_artist import _estimate_yolo_face_boost

            face_w = _estimate_yolo_face_boost(work_rgb_u8, work_gray)
        except Exception:
            pass
    # Strong face/eye & vivid-contrast boost ensures faces/eyes/noses NEVER get dropped!
    prio_w = np.clip(1.0 + 0.70 * edge_norm_w + 0.50 * sal_w + 2.80 * face_w, 1.0, 4.4).astype(np.float32)
    # High-edge micro-detail protection mask so soft finishing glazes NEVER blur eyes/lashes/goggles!
    sharp_edge_prot_w = (
        cv2.dilate(
            ((edge_norm_w >= 0.48) | ((face_w >= 0.25) & (edge_norm_w >= 0.16))).astype(np.uint8),
            np.ones((3, 3), np.uint8),
        )
        > 0
    )

    raw_target_lab_w = _rgb_array_to_lab(work_rgb_u8).astype(np.float32)
    raw_target_f32_w = work_rgb_u8.astype(np.float32)
    smooth_target_lab_w = _rgb_array_to_lab(smooth_rgb_w).astype(np.float32)
    smooth_target_f32_w = smooth_rgb_w.astype(np.float32)

    # Crisp focal-detail gate for Glaze mode: selects genuine in-focus high-contrast edges & faces
    # (goggles, eyeballs, whistle, red card, tennis net, hands, anime eyes/lineart) while strictly
    # excluding smooth cheeks, clear skies, white shirts & blurry out-of-focus background trees!
    g_f1 = cv2.GaussianBlur(work_gray.astype(np.float32), (3, 3), 0.6)
    g_f2 = cv2.GaussianBlur(work_gray.astype(np.float32), (9, 9), 2.4)
    sob_f1 = np.hypot(cv2.Sobel(g_f1, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g_f1, cv2.CV_32F, 0, 1, ksize=3))
    sob_f2 = np.hypot(cv2.Sobel(g_f2, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g_f2, cv2.CV_32F, 0, 1, ksize=3))
    lab_grad_sq = np.zeros((wh, ww), dtype=np.float32)
    for _ch_g in range(3):
        _gx = cv2.Sobel(smooth_target_lab_w[:, :, _ch_g], cv2.CV_32F, 1, 0, ksize=3)
        _gy = cv2.Sobel(smooth_target_lab_w[:, :, _ch_g], cv2.CV_32F, 0, 1, ksize=3)
        lab_grad_sq += _gx * _gx + _gy * _gy
    lab_grad = np.sqrt(lab_grad_sq)
    _p78_s = max(84.0, float(np.percentile(sob_f1, 78.0)))
    _p80_c = max(40.0, float(np.percentile(lab_grad, 80.0)))
    _crisp_core = (((sob_f1 >= _p78_s) & (sob_f1 >= sob_f2 * 1.15)) | (lab_grad >= _p80_c) | (face_w >= 0.22)) & fg_work
    _n_fc, _fc_lbl, _fc_st, _ = cv2.connectedComponentsWithStats(_crisp_core.astype(np.uint8), connectivity=8)
    if _n_fc > 1:
        _k_fc = np.zeros(_n_fc, dtype=bool)
        _k_fc[1:] = _fc_st[1:, cv2.CC_STAT_AREA] >= 16
        _crisp_core = _k_fc[_fc_lbl]
    focal_crisp_w = (
        cv2.dilate(_crisp_core.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    ) & fg_work

    target_lab_w = smooth_target_lab_w if resolved_style == "glaze" else raw_target_lab_w
    target_f32_w = smooth_target_f32_w if resolved_style == "glaze" else raw_target_f32_w

    # Load RTX 3070 Paint Transformer++ if available (dramatically sharpens faces, hands, small details!)
    gpu_device = None
    transformer = None
    target_t_gpu = None
    if TORCH_AVAILABLE:
        try:
            gpu_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            transformer = _load_trained_transformer(gpu_device)
            if transformer is not None:
                target_t_gpu = torch.from_numpy((work_rgb_u8.astype(np.float32) / 255.0)).permute(2, 0, 1).to(gpu_device)
        except Exception:
            transformer = None

    # Synchronized float32 working canvas AND full-res preview canvas (1:1 per-stroke alpha blending!)
    canvas_w_f32 = np.full((wh, ww, 3), 255.0, dtype=np.float32)
    preview_f32 = np.full((dh, dw, 3), 255.0, dtype=np.float32)
    cur_lab_w = _rgb_array_to_lab(canvas_w_f32.astype(np.uint8)).astype(np.float32)
    cur_de_w = np.linalg.norm(target_lab_w - cur_lab_w, axis=2).astype(np.float32)

    layers: List[ColorLayer] = []
    min_smooth_px = (1.5 if allow_1px else 2.0) if is_ultra else (3.0 if (roblox_mode and not allow_1px) else 2.0)

    def _sync_work_from_preview(emit_live: bool = False) -> None:
        nonlocal canvas_w_f32, cur_lab_w, cur_de_w
        prev_u8 = np.clip(np.rint(preview_f32), 0, 255).astype(np.uint8)
        if emit_live and preview_cb is not None and not _cancelled():
            try:
                preview_cb(Image.fromarray(prev_u8))
            except Exception:
                pass
        w_u8 = cv2.resize(prev_u8, (ww, wh), interpolation=cv2.INTER_AREA)
        canvas_w_f32 = w_u8.astype(np.float32)
        cur_lab_w = _rgb_array_to_lab(w_u8).astype(np.float32)
        cur_de_w = np.linalg.norm(target_lab_w - cur_lab_w, axis=2).astype(np.float32)

    def _pts_w_to_canvas(pts_w: np.ndarray) -> Optional[Stroke]:
        st: Stroke = []
        for xw, yw in pts_w:
            cx = max(dx, min(dx + dw - 1, dx + int(round(float(xw) * scale_x))))
            cy = max(dy, min(dy + dh - 1, dy + int(round(float(yw) * scale_y))))
            if not st or abs(cx - st[-1][0]) + abs(cy - st[-1][1]) >= 2:
                st.append((cx, cy))
        return st if st else None

    def _commit_layer(
        strokes_c: List[Stroke],
        c_idx: int,
        brush_px: float,
        brush_lvl: Optional[float],
        opacity: float = 1.0,
        is_outline: bool = False,
        smooth_spline: bool = True,
        rgb_override: Optional[RGB] = None,
        swatch_override: Optional[Point] = None,
    ) -> None:
        if not strokes_c:
            return
        ordered = _sort_strokes_nearest(strokes_c)
        rgb_c = rgb_override if rgb_override is not None else (
            int(pal_rgb[c_idx][0]),
            int(pal_rgb[c_idx][1]),
            int(pal_rgb[c_idx][2]),
        )
        sw_c = swatch_override if rgb_override is not None else swatch_coords[c_idx]
        b_eff = max(min_smooth_px if not is_outline else 2.0, float(brush_px))
        op_eff = float(max(0.15, min(1.0, opacity)))
        layers.append(
            ColorLayer(
                rgb=rgb_c,
                hex_code=rgb_to_hex(rgb_c),
                swatch_xy=sw_c,
                strokes=ordered,
                is_outline=is_outline,
                is_detail=False,
                brush_level=brush_lvl if use_multi_brush else None,
                brush_px=b_eff,
                opacity=op_eff,
                tool="brush",
                smooth_spline=smooth_spline,
            )
        )
        blend_strokes_on_array(preview_f32, ordered, rgb_c, dx, dy, width_px=int(round(b_eff)), opacity=op_eff)

    def _try_accept_lasso_polygon(
        poly_w: np.ndarray,
        c_idx: int,
        alpha: float,
        min_mean_gain: float,
        min_tot_gain: float,
        own_mask_override: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Exact per-polygon Lasso Fill verification in OpenCV LAB:
        Rasterizes the closed filled polygon (`cv2.fillPoly`) and accepts ONLY if filling it
        at `alpha` strictly reduces CIELAB error (with optional enclosing-block `own_mask_override`
        strictly for broad back-to-front Band 1 blocks whose holes are painted right after).
        """
        pts_i = np.rint(poly_w).astype(np.int32)
        if len(pts_i) < 3:
            return False
        x0 = max(0, int(pts_i[:, 0].min()))
        y0 = max(0, int(pts_i[:, 1].min()))
        x1 = min(ww, int(pts_i[:, 0].max()) + 1)
        y1 = min(wh, int(pts_i[:, 1].max()) + 1)
        if x1 <= x0 or y1 <= y0:
            return False

        loc_m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        lp = pts_i.copy()
        lp[:, 0] -= x0
        lp[:, 1] -= y0
        cv2.fillPoly(loc_m, [lp.reshape(-1, 2)], 255, lineType=cv2.LINE_8)
        m = loc_m > 0
        n_m = int(np.sum(m))
        if n_m < 16:
            return False

        if protect_white_bg:
            fg_m = fg_work[y0:y1, x0:x1][m]
            if (1.0 - float(np.mean(fg_m))) > 0.14:
                return False

        old_rgb = canvas_w_f32[y0:y1, x0:x1][m]
        col_f = pal_f32[c_idx]
        old_de = cur_de_w[y0:y1, x0:x1][m]
        tgt_sub = target_lab_w[y0:y1, x0:x1][m]

        if alpha >= 0.995:
            new_lab_c = pal_cv_lab[c_idx]
            new_de = np.linalg.norm(tgt_sub - new_lab_c, axis=1)
            new_rgb = None
            new_lab = None
        else:
            new_rgb = old_rgb * (1.0 - alpha) + col_f * alpha
            tgt_rgb_sub = target_f32_w[y0:y1, x0:x1][m]
            d_old_rgb = old_rgb - tgt_rgb_sub
            d_new_rgb = new_rgb - tgt_rgb_sub
            old_w2 = 0.28 * d_old_rgb[:, 0] ** 2 + 0.56 * d_old_rgb[:, 1] ** 2 + 0.16 * d_old_rgb[:, 2] ** 2
            new_w2 = 0.28 * d_new_rgb[:, 0] ** 2 + 0.56 * d_new_rgb[:, 1] ** 2 + 0.16 * d_new_rgb[:, 2] ** 2
            if float(np.mean(old_w2 - new_w2)) <= 0.5:
                return False
            new_u8 = np.clip(np.rint(new_rgb), 0, 255).astype(np.uint8)
            new_lab = cv2.cvtColor(new_u8.reshape(1, -1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
            new_de = np.linalg.norm(tgt_sub - new_lab, axis=1)

        diff_de = old_de - new_de
        if own_mask_override is not None:
            own_sub = own_mask_override[y0:y1, x0:x1][m]
            own_frac = float(np.mean(own_sub))
            if own_frac < 0.42:
                return False
            # Evaluate primary gain on own region (smaller enclosed holes are filled next in painter order)
            mean_g = float(np.mean(diff_de[own_sub]))
            tot_g = float(np.sum(diff_de[own_sub]))
            if mean_g < min_mean_gain or tot_g < min_tot_gain:
                return False
        else:
            if protect_white_bg:
                w_pen = np.where(fg_m, 1.0, 2.6).astype(np.float32)
                diff_w = np.where(diff_de < 0.0, diff_de * w_pen, diff_de)
            else:
                diff_w = diff_de
            mean_g = float(np.mean(diff_w))
            tot_g = float(np.sum(diff_w))
            if mean_g < min_mean_gain or tot_g < min_tot_gain:
                return False

        if alpha >= 0.995:
            canvas_w_f32[y0:y1, x0:x1][m] = col_f
            cur_lab_w[y0:y1, x0:x1][m] = pal_cv_lab[c_idx]
        else:
            canvas_w_f32[y0:y1, x0:x1][m] = new_rgb
            cur_lab_w[y0:y1, x0:x1][m] = new_lab
        cur_de_w[y0:y1, x0:x1][m] = new_de
        return True

    def _extract_clean_lasso_contours(
        mask_w: np.ndarray,
        min_area_w: float,
        approx_eps_w: float = 1.6,
    ) -> List[Tuple[float, np.ndarray, Stroke]]:
        """Extract smooth closed outer Lasso polygons `(area_w, poly_w, poly_canvas_closed)`."""
        m_u8 = mask_w.astype(np.uint8) * 255
        if min_area_w >= 80.0:
            k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k3)
            m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k3)
        cnts, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        sx_c = (dw - 1) / float(max(1, ww - 1))
        sy_c = (dh - 1) / float(max(1, wh - 1))
        out_polys: List[Tuple[float, np.ndarray, Stroke]] = []
        for cnt in cnts:
            ar = float(cv2.contourArea(cnt))
            if ar < min_area_w or cv2.arcLength(cnt, True) < 16.0:
                continue
            approx = cv2.approxPolyDP(cnt, epsilon=approx_eps_w, closed=True).reshape(-1, 2)
            if len(approx) < 3:
                continue
            poly_c: Stroke = []
            for wx, wy in approx:
                pt = (
                    max(dx, min(dx + dw - 1, dx + int(round(float(wx) * sx_c)))),
                    max(dy, min(dy + dh - 1, dy + int(round(float(wy) * sy_c)))),
                )
                if not poly_c or abs(pt[0] - poly_c[-1][0]) + abs(pt[1] - poly_c[-1][1]) >= 2:
                    poly_c.append(pt)
            if len(poly_c) >= 3:
                poly_c.append(poly_c[0])
                out_polys.append((ar, approx.astype(np.int32), poly_c))
        return out_polys

    def _paint_lasso_base_blocks(
        max_tones: int = 24,
        min_area_broad: float = 850.0,
        min_area_med: float = 120.0,
        max_total_polys: int = 165,
    ) -> int:
        """
        Zero-spillover, razor-sharp Opaque Lasso Fill base blocking (Opaklık 100%):
          1. Seals 100% of foreground/canvas silhouette in dominant backdrop tone (1-3 Lasso shapes!).
          2. Lays broad -> medium color masses in true back-to-front area-descending painter's order
             so outer silhouettes never block inner shapes (hair -> face -> snake -> ornaments).
          3. Exact Z-order coalescing merges non-overlapping same-color Lasso shapes to minimize HEX switches!
        """
        if _cancelled() or not np.any(fg_work):
            return 0

        blur_w = cv2.bilateralFilter(work_rgb_u8, d=9, sigmaColor=24, sigmaSpace=7)
        idx_b = _quantize_to_palette(blur_w, pal_rgb, dither=False)
        idx_b = _heal_horizontal_speckles(idx_b, pal_rgb=pal_rgb)
        idx_b = _absorb_tiny_islands(idx_b, pal_rgb, min_area=max(16, int((ww * wh) / 9500)), contrast_thresh=20.0)

        # Preserve coherent pure-white interior features (teeth, eye sclera, white clothes) cleanly!
        _raw_pw_l = (np.min(blur_w, axis=2) >= 240) & (
            (np.max(blur_w, axis=2) - np.min(blur_w, axis=2)) <= 16
        )
        pure_white_l = (
            cv2.morphologyEx(_raw_pw_l.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        )
        fg_paint = fg_work & (~pure_white_l)
        if int(np.sum(fg_paint)) < 32:
            return 0

        reg_cnts = np.bincount(idx_b[fg_paint].ravel(), minlength=k_pal)
        pal_chroma = np.hypot(pal_cv_lab[:, 1] - 128.0, pal_cv_lab[:, 2] - 128.0)
        tone_prio = reg_cnts.astype(np.float64) * (1.0 + pal_chroma / 34.0)
        cand_cis = [
            ci for ci in np.argsort(-tone_prio).tolist()
            if int(reg_cnts[ci]) >= 32
            and not (no_white_color and ci in white_pal_set)
            and not (ci in white_pal_set)
        ][:max_tones]
        if not cand_cis:
            return 0

        sub_pal = pal_rgb[cand_cis]
        idx_sub = _quantize_to_palette(blur_w, sub_pal, dither=False)
        sub_cnts = np.bincount(idx_sub[fg_paint].ravel(), minlength=len(cand_cis))
        dom_si = int(np.argmax(sub_cnts))
        dom_ci = cand_cis[dom_si]
        dom_frac = float(sub_cnts[dom_si]) / float(max(1, int(np.sum(fg_paint))))

        lasso_layers: List[ColorLayer] = []
        acc_polys = 0

        # 1. ONLY lay a full backdrop polygon on genuine full-frame backdrops (>=62% single tone & no white BG);
        # NEVER dump a dark dominant color (e.g. hair brown) across an entire character cutout!
        if (not protect_white_bg) and dom_frac >= 0.62:
            dom_polys = _extract_clean_lasso_contours(fg_paint, min_area_w=48.0, approx_eps_w=1.8)
            if dom_polys:
                dom_c_list = [p_c for _ar, _pw, p_c in sorted(dom_polys, key=lambda t: t[0], reverse=True)[:8]]
                rgb_d: RGB = (int(pal_rgb[dom_ci][0]), int(pal_rgb[dom_ci][1]), int(pal_rgb[dom_ci][2]))
                lasso_layers.append(
                    ColorLayer(
                        rgb=rgb_d,
                        hex_code=rgb_to_hex(rgb_d),
                        swatch_xy=swatch_coords[dom_ci],
                        strokes=dom_c_list,
                        is_outline=False,
                        is_detail=False,
                        brush_level=None,
                        brush_px=None,
                        opacity=1.0,
                        tool="lasso",
                        smooth_spline=False,
                    )
                )
                blend_lasso_polygons_on_array(preview_f32, dom_c_list, rgb_d, dx, dy, opacity=1.0)
                acc_polys += len(dom_c_list)
                _sync_work_from_preview(emit_live=True)

        # 2. Extract broad & medium own-region shapes across all tones, Light -> Dark then largest-first
        # so bright skin/pastels never have dark brown/black shapes bleeding underneath them!
        broad_cands: List[Tuple[float, int, int, np.ndarray, Stroke]] = []
        med_cands: List[Tuple[float, int, int, np.ndarray, Stroke]] = []
        for si_c, ci in enumerate(cand_cis):
            if _cancelled():
                break
            own_m = (idx_sub == si_c) & fg_paint
            if int(np.sum(own_m)) < int(min_area_med):
                continue
            eps_c = 1.65 if int(sub_cnts[si_c]) >= 2000 else 1.35
            for ar, pw, pc in _extract_clean_lasso_contours(own_m, min_area_w=min_area_med, approx_eps_w=eps_c):
                if ar >= min_area_broad:
                    broad_cands.append((ar, si_c, ci, pw, pc))
                else:
                    med_cands.append((ar, si_c, ci, pw, pc))

        def _lasso_lum(ci_k: int) -> float:
            return 0.299 * float(pal_rgb[ci_k][0]) + 0.587 * float(pal_rgb[ci_k][1]) + 0.114 * float(pal_rgb[ci_k][2])

        broad_cands.sort(key=lambda t: (int(_lasso_lum(t[2]) // 48), t[0]), reverse=True)
        med_cands.sort(key=lambda t: t[0], reverse=True)

        # Band 1: Broad structural masses (strictly own-region polygons, zero cross-color brown flooding!)
        for ar, si_c, ci, pw, pc in broad_cands:
            if _cancelled() or acc_polys >= max_total_polys:
                break
            own_m = (idx_sub == si_c) & fg_paint
            if _try_accept_lasso_polygon(
                pw, c_idx=ci, alpha=1.0, min_mean_gain=1.6, min_tot_gain=140.0, own_mask_override=own_m
            ):
                rgb_c: RGB = (int(pal_rgb[ci][0]), int(pal_rgb[ci][1]), int(pal_rgb[ci][2]))
                lasso_layers.append(
                    ColorLayer(
                        rgb=rgb_c,
                        hex_code=rgb_to_hex(rgb_c),
                        swatch_xy=swatch_coords[ci],
                        strokes=[pc],
                        is_outline=False,
                        is_detail=False,
                        brush_level=None,
                        brush_px=None,
                        opacity=1.0,
                        tool="lasso",
                        smooth_spline=False,
                    )
                )
                blend_lasso_polygons_on_array(preview_f32, [pc], rgb_c, dx, dy, opacity=1.0)
                acc_polys += 1

        # Band 2: Medium interior shapes (strict full-interior LAB verification!)
        for ar, _si_c, ci, pw, pc in med_cands:
            if _cancelled() or acc_polys >= max_total_polys:
                break
            if _try_accept_lasso_polygon(pw, c_idx=ci, alpha=1.0, min_mean_gain=2.0, min_tot_gain=115.0):
                rgb_c: RGB = (int(pal_rgb[ci][0]), int(pal_rgb[ci][1]), int(pal_rgb[ci][2]))
                lasso_layers.append(
                    ColorLayer(
                        rgb=rgb_c,
                        hex_code=rgb_to_hex(rgb_c),
                        swatch_xy=swatch_coords[ci],
                        strokes=[pc],
                        is_outline=False,
                        is_detail=False,
                        brush_level=None,
                        brush_px=None,
                        opacity=1.0,
                        tool="lasso",
                        smooth_spline=False,
                    )
                )
                blend_lasso_polygons_on_array(preview_f32, [pc], rgb_c, dx, dy, opacity=1.0)
                acc_polys += 1

        if lasso_layers:
            layers.extend(_coalesce_color_layers_exact(lasso_layers, dx, dy, dw, dh, grid_n=128))
            _sync_work_from_preview(emit_live=True)
        return acc_polys

    def _run_lasso_translucent_glaze(
        stage_name: str,
        opacity: float,
        min_area_w: float,
        max_colors: int,
        max_polys: int,
        min_mean_gain: float,
        err_floor: float,
        pct_lo: float,
        pct_hi: float,
    ) -> int:
        """
        Zero-streak Translucent Lasso Glazing (`Opaklık` 34%..56%):
        Fills coherent shadow, blush, glow, and lighting zones as single smooth translucent
        Lasso polygons — completely eliminating circular brush-overlap stripes!
        """
        if _cancelled():
            return 0
        eff_op = float(opacity) if use_opacity_glaze else 1.0
        active_m = fg_work & (cur_de_w >= err_floor)
        if int(np.sum(active_m)) < max(48, int(min_area_w)):
            return 0

        best_ci = _best_forward_alpha_palette_idx(
            canvas_w_f32[active_m],
            target_f32_w[active_m],
            eff_op,
        )
        err_act = cur_de_w[active_m] * prio_w[active_m]
        col_scores = np.bincount(best_ci, weights=err_act, minlength=k_pal)
        pal_chr = np.hypot(pal_cv_lab[:, 1] - 128.0, pal_cv_lab[:, 2] - 128.0)
        col_rank_val = col_scores * (1.0 + pal_chr / 45.0)
        ranked_cis = [
            ci for ci in np.argsort(-col_rank_val).tolist()
            if col_scores[ci] > 140.0 and not (no_white_color and ci in white_pal_set)
        ][:max_colors]
        if not ranked_cis:
            return 0

        idx_map = np.full((wh, ww), -1, dtype=np.int16)
        idx_map[active_m] = best_ci.astype(np.int16)
        # Mild spatial smoothing coalesces speckled glaze pixels into clean Lasso shapes
        valid_u8 = (idx_map >= 0).astype(np.uint8)
        idx_shift = np.where(idx_map >= 0, idx_map + 1, 0).astype(np.uint8)
        idx_smooth = cv2.medianBlur(idx_shift, 5)
        idx_clean = np.where(valid_u8 > 0, idx_smooth.astype(np.int16) - 1, -1)

        stage_layers: List[ColorLayer] = []
        total_acc = 0
        min_tot = max(75.0, min_area_w * min_mean_gain * 0.72)

        for q_i, ci in enumerate(ranked_cis):
            if _cancelled() or total_acc >= max_polys:
                break
            cm = (idx_clean == ci) & fg_work
            if int(np.sum(cm)) < int(min_area_w):
                continue
            polys_c: List[Stroke] = []
            cands = sorted(
                _extract_clean_lasso_contours(cm, min_area_w=min_area_w, approx_eps_w=1.75),
                key=lambda t: t[0],
                reverse=True,
            )
            for _ar, pw, pc in cands[:14]:
                if total_acc >= max_polys:
                    break
                if _try_accept_lasso_polygon(
                    pw, c_idx=ci, alpha=eff_op, min_mean_gain=min_mean_gain, min_tot_gain=min_tot
                ):
                    polys_c.append(pc)
                    total_acc += 1
            if polys_c:
                rgb_c: RGB = (int(pal_rgb[ci][0]), int(pal_rgb[ci][1]), int(pal_rgb[ci][2]))
                ordered_p = _sort_strokes_nearest(polys_c)
                stage_layers.append(
                    ColorLayer(
                        rgb=rgb_c,
                        hex_code=rgb_to_hex(rgb_c),
                        swatch_xy=swatch_coords[ci],
                        strokes=ordered_p,
                        is_outline=False,
                        is_detail=False,
                        brush_level=None,
                        brush_px=None,
                        opacity=eff_op,
                        tool="lasso",
                        smooth_spline=False,
                    )
                )
                blend_lasso_polygons_on_array(preview_f32, ordered_p, rgb_c, dx, dy, opacity=eff_op)

            if progress_cb:
                pct = pct_lo + ((q_i + 1) / max(1, len(ranked_cis))) * (pct_hi - pct_lo)
                op_tag = f"Opaklık %{int(round(eff_op * 100))}"
                progress_cb(pct, f"🪄 Galeri Pro [Lasso • {style_tr}]: {stage_name} • {op_tag} ({q_i + 1}/{len(ranked_cis)})")

        if stage_layers:
            layers.extend(_coalesce_color_layers_exact(stage_layers, dx, dy, dw, dh, grid_n=128))
            _sync_work_from_preview(emit_live=True)
        return total_acc

    def _try_accept_alpha_stroke(
        pts_w: np.ndarray,
        c_idx: int,
        diam_w: int,
        alpha: float,
        min_mean_gain: float,
        min_tot_gain: float,
        protect_mask: Optional[np.ndarray] = None,
        max_pal_dist: Optional[float] = None,
        neg_pen: float = 1.0,
    ) -> bool:
        """
        Exact per-stroke alpha-composite verification in OpenCV LAB (~12 microseconds/stroke!):
        Accepts a curve ONLY if blending `alpha * pal[c_idx] + (1 - alpha) * canvas` strictly
        reduces weighted perceptual LAB error across the stroke's exact opaque binary mask!
        """
        pts_i = np.rint(pts_w).astype(np.int32)
        rad = max(1, diam_w // 2)
        x0 = max(0, int(pts_i[:, 0].min()) - rad - 1)
        y0 = max(0, int(pts_i[:, 1].min()) - rad - 1)
        x1 = min(ww, int(pts_i[:, 0].max()) + rad + 2)
        y1 = min(wh, int(pts_i[:, 1].max()) + rad + 2)
        if x1 <= x0 or y1 <= y0:
            return False

        loc_m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        lp = pts_i.copy()
        lp[:, 0] -= x0
        lp[:, 1] -= y0
        if len(lp) == 1:
            cv2.circle(loc_m, (int(lp[0, 0]), int(lp[0, 1])), rad, 255, -1, lineType=cv2.LINE_8)
        else:
            cv2.polylines(loc_m, [lp.reshape(-1, 1, 2)], False, 255, thickness=diam_w, lineType=cv2.LINE_8)
            cv2.circle(loc_m, (int(lp[0, 0]), int(lp[0, 1])), rad, 255, -1, lineType=cv2.LINE_8)
            cv2.circle(loc_m, (int(lp[-1, 0]), int(lp[-1, 1])), rad, 255, -1, lineType=cv2.LINE_8)

        m = loc_m > 0
        n_m = int(np.sum(m))
        if n_m < 4:
            return False

        # Never let broad translucent finishing glazes blur crisp eyes, lashes, or fine contours
        if protect_mask is not None:
            if float(np.mean(protect_mask[y0:y1, x0:x1][m])) > 0.22:
                return False

        # Protect pure-white studio background cleanly
        if protect_white_bg:
            fg_m = fg_work[y0:y1, x0:x1][m]
            bg_frac = 1.0 - float(np.mean(fg_m))
            if bg_frac > 0.22:
                return False

        tgt_sub = target_lab_w[y0:y1, x0:x1][m]
        # Anti-mud hue/color coherence check: never paint muddy dark brown over a bright yellow cheek!
        if max_pal_dist is not None:
            if float(np.median(np.linalg.norm(tgt_sub - pal_cv_lab[c_idx], axis=1))) > max_pal_dist:
                return False

        old_rgb = canvas_w_f32[y0:y1, x0:x1][m]
        col_f = pal_f32[c_idx]
        old_de = cur_de_w[y0:y1, x0:x1][m]

        if alpha >= 0.995:
            # Zero cv2.cvtColor overhead for opaque strokes!
            new_lab_c = pal_cv_lab[c_idx]
            new_de = np.linalg.norm(tgt_sub - new_lab_c, axis=1)
            new_rgb = None
            new_lab = None
        else:
            new_rgb = old_rgb * (1.0 - alpha) + col_f * alpha
            # Fast perceptual-RGB pre-filter rejects ~70% of losing glaze strokes in <4 us
            tgt_rgb_sub = target_f32_w[y0:y1, x0:x1][m]
            d_old_rgb = old_rgb - tgt_rgb_sub
            d_new_rgb = new_rgb - tgt_rgb_sub
            old_w2 = 0.28 * d_old_rgb[:, 0] ** 2 + 0.56 * d_old_rgb[:, 1] ** 2 + 0.16 * d_old_rgb[:, 2] ** 2
            new_w2 = 0.28 * d_new_rgb[:, 0] ** 2 + 0.56 * d_new_rgb[:, 1] ** 2 + 0.16 * d_new_rgb[:, 2] ** 2
            if float(np.mean(old_w2 - new_w2)) <= 0.5:
                return False
            new_u8 = np.clip(np.rint(new_rgb), 0, 255).astype(np.uint8)
            new_lab = cv2.cvtColor(new_u8.reshape(1, -1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
            new_de = np.linalg.norm(tgt_sub - new_lab, axis=1)

        diff_de = old_de - new_de  # > 0 means improvement
        if protect_white_bg:
            w_pen = np.where(fg_m, max(1.0, neg_pen), 2.4).astype(np.float32)
            # Penalize worsening on background strongly
            diff_w = np.where(diff_de < 0.0, diff_de * w_pen, diff_de)
        elif neg_pen > 1.01:
            diff_w = np.where(diff_de < 0.0, diff_de * neg_pen, diff_de)
        else:
            diff_w = diff_de

        mean_g = float(np.mean(diff_w))
        tot_g = float(np.sum(diff_w))
        if mean_g < min_mean_gain or tot_g < min_tot_gain:
            return False

        # Commit to working float32 canvas & LAB error map
        if alpha >= 0.995:
            canvas_w_f32[y0:y1, x0:x1][m] = col_f
            cur_lab_w[y0:y1, x0:x1][m] = pal_cv_lab[c_idx]
        else:
            canvas_w_f32[y0:y1, x0:x1][m] = new_rgb
            cur_lab_w[y0:y1, x0:x1][m] = new_lab
        cur_de_w[y0:y1, x0:x1][m] = new_de
        return True

    _rgb_w_vec = np.array([0.28, 0.56, 0.16], dtype=np.float32)

    def _best_forward_alpha_palette_idx(
        old_rgb_n: np.ndarray,
        tgt_rgb_n: np.ndarray,
        alpha: float,
    ) -> np.ndarray:
        """
        EXACT forward alpha-blend palette matching with Anti-Mud Same-Hue Regularization:
        Minimizes `d2(blended, tgt) + reg * d2(pal, tgt)` so translucent glazes unlock smooth
        intermediate tones WITHOUT ever picking muddy wrong-hue overshoot colors (e.g. dark brown
        to glaze a bright yellow cheek, or charcoal-purple over sunlit green trees!).
        """
        n_s = len(old_rgb_n)
        out = np.empty(n_s, dtype=np.int32)
        if alpha >= 0.99:
            tgt_u8 = np.clip(np.rint(tgt_rgb_n), 0, 255).astype(np.uint8)
            tgt_lab_n = cv2.cvtColor(tgt_u8.reshape(1, -1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
            for s0 in range(0, n_s, 8192):
                s1 = min(n_s, s0 + 8192)
                d2 = np.sum((tgt_lab_n[s0:s1, None, :] - pal_cv_lab[None, :, :]) ** 2, axis=2)
                out[s0:s1] = np.argmin(d2, axis=1)
            return out

        inv_a = float(1.0 - alpha)
        pal_a = (pal_f32 * float(alpha))[None, :, :]  # (1, K, 3)
        pal_e = pal_f32[None, :, :]                   # (1, K, 3)
        reg_w = 0.52 * inv_a
        for s0 in range(0, n_s, 4096):
            s1 = min(n_s, s0 + 4096)
            # residual target needed from `alpha * pal[c]`: `tgt - (1 - alpha) * old`
            rem = (tgt_rgb_n[s0:s1] - old_rgb_n[s0:s1] * inv_a)[:, None, :]  # (B, 1, 3)
            diff = pal_a - rem  # (B, K, 3) == blended - tgt!
            dp = pal_e - tgt_rgb_n[s0:s1, None, :]
            d2_b = (
                0.28 * diff[:, :, 0] ** 2
                + 0.56 * diff[:, :, 1] ** 2
                + 0.16 * diff[:, :, 2] ** 2
            )
            d2_p = (
                0.28 * dp[:, :, 0] ** 2
                + 0.56 * dp[:, :, 1] ** 2
                + 0.16 * dp[:, :, 2] ** 2
            )
            out[s0:s1] = np.argmin(d2_b + reg_w * d2_p, axis=1)
        return out

    def _paint_soft_imprimatura(r_base_norm: float, max_tones: int = 24, include_medium: bool = True) -> None:
        """
        Color-Family 3-Scale Zero-Gap Solid Underpainting (Opaklık 100%):
          1. Groups palette tones into 4-7 cohesive perceptual Color Families (e.g. Pink, Skin, Hair Brown,
             Red, Dark — NEVER merging contrasting hues like Pink + Brown Hair or Skin + Brown Hair!).
          2. Orders families Light -> Dark and paints EACH family as ONE continuous solid mass across
             3 tightly-overlapping scales (Broad ~19px -> Medium ~9px -> Fine 5px Crevice & Rim Sealer):
               - ZERO brown-under-pink / zero brown-under-skin / zero brown-over-white-teeth!
               - ZERO white cracks between light/mid/dark shades of the same object (hat, hair, skin)!
               - Generous light-under-dark seam overlap + dense spiral spacing (`0.65 * R`) guarantees
                 ZERO white gaps even on Roblox with ±25% brush variance and curve smoothing!
          3. Optionally lays clean medium opaque sub-tone blocks (shadows/mid-tones) on top of the
             already 100%-sealed solid family base before translucent glazing starts.
        """
        b_px_base = max(14, min(22, int(round(r_base_norm * min_dim_c * 1.75))))
        r_px_w = max(3.5, (b_px_base * 0.5) / max(1e-4, 0.5 * (scale_x + scale_y)))
        step_w = max(2, int(round(r_px_w * 0.60)))

        # Edge-preserving bilateral filter keeps vivid reds/greens/whites pure without noise speckles
        blur_w = smooth_rgb_w if resolved_style == "glaze" else cv2.bilateralFilter(work_rgb_u8, d=9, sigmaColor=30, sigmaSpace=7)
        idx_b = _quantize_to_palette(blur_w, pal_rgb, dither=False)
        idx_b = _heal_horizontal_speckles(idx_b, pal_rgb=pal_rgb)
        min_isl_base = max(28, int((ww * wh) / 5500)) if resolved_style == "glaze" else max(16, int((ww * wh) / 9000))
        idx_b = _absorb_tiny_islands(idx_b, pal_rgb, min_area=min_isl_base, contrast_thresh=20.0)

        # Preserve coherent interior pure-white zones (teeth, eye sclera, white clothes) untouched!
        _raw_pw = (np.min(blur_w, axis=2) >= 240) & (
            (np.max(blur_w, axis=2) - np.min(blur_w, axis=2)) <= 16
        )
        pure_white_m = (
            cv2.morphologyEx(_raw_pw.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        )
        reg_paint = fg_work & (~pure_white_m)
        if int(np.sum(reg_paint)) < 32:
            return

        reg_cnts = np.bincount(idx_b[reg_paint].ravel(), minlength=k_pal)
        pal_chroma = np.hypot(pal_cv_lab[:, 1] - 128.0, pal_cv_lab[:, 2] - 128.0)
        tone_prio = reg_cnts.astype(np.float64) * (1.0 + pal_chroma / 32.0)
        cand_cis = [
            ci for ci in np.argsort(-tone_prio).tolist()
            if int(reg_cnts[ci]) >= 20
            and not (no_white_color and ci in white_pal_set)
            and not (ci in white_pal_set)
        ][:max_tones]
        if not cand_cis:
            return

        sub_pal = pal_rgb[cand_cis]
        idx_sub = _quantize_to_palette(blur_w, sub_pal, dither=False)
        idx_sub = _heal_horizontal_speckles(idx_sub, pal_rgb=sub_pal)
        sub_cnts = np.bincount(idx_sub[reg_paint].ravel(), minlength=len(cand_cis))

        # --- Group tones into cohesive perceptual Color Families (same-hue shades merge -> 0 intra-object cracks!) ---
        sub_labs = pal_cv_lab[cand_cis]
        sub_lums = [
            0.299 * float(pal_rgb[ci][0]) + 0.587 * float(pal_rgb[ci][1]) + 0.114 * float(pal_rgb[ci][2])
            for ci in cand_cis
        ]
        by_cnt = sorted(range(len(cand_cis)), key=lambda i: int(sub_cnts[i]), reverse=True)
        families: List[List[int]] = []  # list of lists of `si` indices into `cand_cis`
        fam_anchors: List[int] = []
        for si in by_cnt:
            if int(sub_cnts[si]) < 16:
                continue
            best_f = -1
            best_d = 1e9
            for fi, anc_si in enumerate(fam_anchors):
                dl = float(sub_labs[si, 0] - sub_labs[anc_si, 0])
                da = float(sub_labs[si, 1] - sub_labs[anc_si, 1])
                db = float(sub_labs[si, 2] - sub_labs[anc_si, 2])
                d_ab = math.hypot(da, db)
                d_e = math.sqrt(dl * dl + da * da + db * db)
                # Strict hue-angle & chroma guard: NEVER merge dark forest green with warm brown-grey
                # or neutral grey with vivid colors!
                a1, b1 = float(sub_labs[si, 1]) - 128.0, float(sub_labs[si, 2]) - 128.0
                a2, b2 = float(sub_labs[anc_si, 1]) - 128.0, float(sub_labs[anc_si, 2]) - 128.0
                c1, c2 = math.hypot(a1, b1), math.hypot(a2, b2)
                hue_ok = True
                if c1 >= 4.0 and c2 >= 4.0:
                    if (a1 * a2 + b1 * b2) / (c1 * c2) < 0.72:
                        hue_ok = False
                elif abs(c1 - c2) >= 7.5:
                    hue_ok = False
                # Merge same-hue light/mid/dark shades while separating sunlit vs deep shadows cleanly in Glaze!
                _lim_ab = 13.0 if resolved_style == "glaze" else 19.0
                _lim_de = 24.0 if resolved_style == "glaze" else 38.0
                _lim_dl = 22.0 if resolved_style == "glaze" else 46.0
                if hue_ok and d_ab <= _lim_ab and d_e <= _lim_de and abs(dl) <= _lim_dl and d_e < best_d:
                    best_d = d_e
                    best_f = fi
            if best_f >= 0:
                families[best_f].append(si)
            else:
                families.append([si])
                fam_anchors.append(si)

        # Assign any tiny ungrouped tones to their closest family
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

        # Pick each family's representative base tone (brightest substantial member so darker shades layer cleanly on top!)
        fam_rep_ci: List[int] = []
        fam_lum: List[float] = []
        fam_cnt: List[int] = []
        for members in families:
            tot_m = sum(int(sub_cnts[s]) for s in members)
            major = [s for s in members if int(sub_cnts[s]) >= max(24, int(tot_m * 0.25))]
            pool = major if major else members
            if resolved_style == "glaze":
                # Pick dominant pure tone (never let a minor dull grey-brown hijack a large green/yellow family!)
                rep_si = max(pool, key=lambda s: int(sub_cnts[s]))
            else:
                rep_si = max(pool, key=lambda s: sub_lums[s])
            fam_rep_ci.append(cand_cis[rep_si])
            fam_lum.append(sub_lums[rep_si])
            fam_cnt.append(tot_m)

        fam_map = si_to_fam[idx_sub]
        tot_reg = float(max(1, int(np.sum(reg_paint))))
        fam_ord = sorted(
            range(len(families)),
            key=lambda fi: (fam_lum[fi] + 10.0 * math.log1p((float(fam_cnt[fi]) / tot_reg) * 16.0)),
            reverse=True,
        )
        fam_rank = np.full((wh, ww), len(fam_ord), dtype=np.int32)
        for rk_f, fi in enumerate(fam_ord):
            fam_rank[fam_map == fi] = rk_f

        sx_c = (dw - 1) / float(max(1, ww - 1))
        sy_c = (dh - 1) / float(max(1, wh - 1))

        def _scale_strokes(w_st_list: List[Stroke], min_len_c: float = 5.0) -> List[Stroke]:
            out_s: List[Stroke] = []
            for wst in w_st_list:
                sc: Stroke = []
                for wx, wy in wst:
                    pt = (
                        max(dx, min(dx + dw - 1, dx + int(round(wx * sx_c)))),
                        max(dy, min(dy + dh - 1, dy + int(round(wy * sy_c)))),
                    )
                    if not sc or sc[-1] != pt:
                        sc.append(pt)
                if sc and (len(sc) == 1 or _stroke_length(sc) >= min_len_c):
                    out_s.append(sc)
            return out_s

        def _safe_bounds_for_radius(r_px_sc: float, bg_mult: float, pw_mult: float) -> np.ndarray:
            if protect_white_bg:
                er_bg_sc = max(1, int(round(r_px_sc * bg_mult)))
                k_bg_sc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_bg_sc + 1, 2 * er_bg_sc + 1))
                safe_bg = cv2.erode(fg_work.astype(np.uint8) * 255, k_bg_sc) > 0
            else:
                pad_e = max(1, int(round(r_px_sc * 0.45)))
                safe_bg = np.zeros((wh, ww), dtype=bool)
                if wh > 2 * pad_e + 4 and ww > 2 * pad_e + 4:
                    safe_bg[pad_e : wh - pad_e, pad_e : ww - pad_e] = True
                else:
                    safe_bg[:] = True
            if np.any(pure_white_m):
                er_pw_sc = max(1, int(round(r_px_sc * pw_mult)))
                k_pw_sc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_pw_sc + 1, 2 * er_pw_sc + 1))
                safe_pw = ~(cv2.dilate(pure_white_m.astype(np.uint8) * 255, k_pw_sc) > 0)
            else:
                safe_pw = np.ones((wh, ww), dtype=bool)
            return safe_bg & safe_pw

        # --- Pass 1: Broad Solid Family Masses (~18-22px, dense overlap, Light -> Dark underlap!) ---
        safe_b1 = _safe_bounds_for_radius(r_px_w, bg_mult=0.88, pw_mult=0.82)
        er_a1 = max(1, int(round(r_px_w * 0.72)))
        k_er1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_a1 + 1, 2 * er_a1 + 1))
        seam_r1 = max(3, int(round(r_px_w * 0.96)))
        k_seam1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * seam_r1 + 1, 2 * seam_r1 + 1))
        min_ar1 = max(32, int(round(r_px_w * r_px_w * 0.9)))

        for rk_f, fi in enumerate(fam_ord):
            if _cancelled() or fam_cnt[fi] < min_ar1:
                continue
            own_f = (fam_map == fi) & reg_paint
            later_f = (fam_rank > rk_f) & reg_paint
            seam_later = (cv2.dilate(own_f.astype(np.uint8) * 255, k_seam1) > 0) & later_f
            allowed_f = own_f | seam_later
            core_f = (cv2.erode(allowed_f.astype(np.uint8) * 255, k_er1) > 0) & safe_b1
            if int(np.sum(core_f & own_f)) < max(16, min_ar1 // 2):
                continue
            w_st = _fill_mask_concentric_spirals(
                core_f, dx=0, dy=0, brush_step=step_w, min_area=max(16, min_ar1 // 2), max_spiral_len=860.0
            )
            c_st = _scale_strokes(w_st, min_len_c=7.0)
            if c_st:
                _commit_layer(c_st, fam_rep_ci[fi], float(b_px_base), 0.58, opacity=1.0, smooth_spline=False)
        _sync_work_from_preview(emit_live=True)

        # --- Pass 2: Medium Solid Family Fill (~9-10px) seals narrow hair strands, fur, pom-poms & seams! ---
        if not _cancelled():
            med_px = max(8.0, min(11.0, round(min_dim_c * 0.0115)))
            med_r_w = max(2.0, (med_px * 0.5) / max(1e-4, 0.5 * (scale_x + scale_y)))
            med_step = max(2, int(round(med_r_w * 0.62)))
            safe_b2 = _safe_bounds_for_radius(med_r_w, bg_mult=0.82, pw_mult=0.78)
            er_a2 = max(1, int(round(med_r_w * 0.68)))
            k_er2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_a2 + 1, 2 * er_a2 + 1))
            seam_r2 = max(2, int(round(med_r_w * 0.92)))
            k_seam2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * seam_r2 + 1, 2 * seam_r2 + 1))
            ov_r2 = max(2, int(round(med_r_w * 0.90)))
            k_ov2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ov_r2 + 1, 2 * ov_r2 + 1))

            unpainted_w = reg_paint & (np.min(canvas_w_f32, axis=2) >= 240.0)
            for rk_f, fi in enumerate(fam_ord):
                if _cancelled():
                    break
                own_f = (fam_map == fi) & reg_paint
                # When translucent glazing is active (Glaze & Ultra modes), Pass 2 seals ONLY bare unpainted
                # gaps — NEVER stamps thousands of hard 9px concentric spiral mazes across trees, skies & smoke!
                need_f = (
                    (own_f & unpainted_w)
                    if (use_opacity_glaze and resolved_style in ("glaze", "ultra_detail"))
                    else (own_f & (unpainted_w | (cur_de_w >= 16.0)))
                )
                if int(np.sum(need_f)) < 16:
                    continue
                later_f = (fam_rank > rk_f) & reg_paint
                seam_later = (cv2.dilate(own_f.astype(np.uint8) * 255, k_seam2) > 0) & later_f
                allowed_f = own_f | seam_later
                safe_er = (cv2.erode(allowed_f.astype(np.uint8) * 255, k_er2) > 0) & safe_b2
                # Dilate `need_f` generously so Pass 2 welds solidly onto Pass 1 with ZERO ring crack!
                core_f = safe_er & (cv2.dilate(need_f.astype(np.uint8) * 255, k_ov2) > 0)
                if int(np.sum(core_f)) < 12:
                    continue
                w_st = _fill_mask_concentric_spirals(
                    core_f, dx=0, dy=0, brush_step=med_step, min_area=10, max_spiral_len=780.0
                )
                c_st = _scale_strokes(w_st, min_len_c=5.5)
                if c_st:
                    _commit_layer(c_st, fam_rep_ci[fi], med_px, 0.20, opacity=1.0, smooth_spline=False)
            _sync_work_from_preview(emit_live=True)

        # --- Pass 3: Fine 5px Opaque Crevice & Silhouette Rim Sealer (100% Opaklık BEFORE glazes!) ---
        if not _cancelled():
            fine_px = max(4.5, min(6.0, round(min_dim_c * 0.0065)))
            fine_r_w = max(1.3, (fine_px * 0.5) / max(1e-4, 0.5 * (scale_x + scale_y)))
            fine_step = max(2, int(round(fine_r_w * 0.62)))
            safe_b3 = _safe_bounds_for_radius(fine_r_w, bg_mult=0.68, pw_mult=0.65)
            k_ov3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

            still_white = reg_paint & (np.min(canvas_w_f32, axis=2) >= 238.0)
            if int(np.sum(still_white)) >= 12:
                for rk_f, fi in enumerate(fam_ord):
                    if _cancelled():
                        break
                    own_f = (fam_map == fi) & reg_paint
                    need_w = still_white & own_f
                    if int(np.sum(need_w)) < 8:
                        continue
                    later_f = (fam_rank > rk_f) & reg_paint
                    allowed_3 = (own_f | (cv2.dilate(own_f.astype(np.uint8) * 255, k_ov3) > 0) & later_f) & safe_b3
                    core_3 = (cv2.dilate(need_w.astype(np.uint8) * 255, k_ov3) > 0) & allowed_3
                    if int(np.sum(core_3)) < 6:
                        core_3 = need_w & safe_b3
                    if int(np.sum(core_3)) < 6:
                        continue
                    w_st = _fill_mask_concentric_spirals(
                        core_3, dx=0, dy=0, brush_step=fine_step, min_area=4, max_spiral_len=520.0
                    )
                    c_st = _scale_strokes(w_st, min_len_c=4.0)
                    if c_st:
                        _commit_layer(c_st, fam_rep_ci[fi], fine_px, 0.08, opacity=1.0, smooth_spline=False)
                _sync_work_from_preview(emit_live=True)

        # --- Pass 4: Sub-Tone Opaque Shading Masses on top of the 100%-Sealed Solid Family Base ---
        if include_medium and not _cancelled():
            sub_px = max(9.0, min(12.0, round(min_dim_c * 0.0125)))
            sub_r_w = max(2.2, (sub_px * 0.5) / max(1e-4, 0.5 * (scale_x + scale_y)))
            sub_step = max(2, int(round(sub_r_w * 0.68)))
            er_s = max(1, int(round(sub_r_w * 0.72)))
            k_er_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_s + 1, 2 * er_s + 1))
            safe_bs = _safe_bounds_for_radius(sub_r_w, bg_mult=0.90, pw_mult=0.85)
            rep_set = set(fam_rep_ci)

            sub_ord_s = sorted(range(len(cand_cis)), key=lambda i: sub_lums[i], reverse=True)
            sub_rank_s = np.full((wh, ww), len(sub_ord_s), dtype=np.int32)
            for rk_s, si_s in enumerate(sub_ord_s):
                sub_rank_s[idx_sub == si_s] = rk_s

            for rk_s, si_s in enumerate(sub_ord_s):
                if _cancelled():
                    break
                ci = cand_cis[si_s]
                if ci in rep_set:
                    continue
                own_s = (idx_sub == si_s) & reg_paint
                need_s = own_s & (cur_de_w >= 14.5)
                if int(np.sum(need_s)) < 28:
                    continue
                later_s = (sub_rank_s > rk_s) & reg_paint
                allowed_s = own_s | ((cv2.dilate(own_s.astype(np.uint8) * 255, k_er_s) > 0) & later_s)
                core_s = (cv2.erode(allowed_s.astype(np.uint8) * 255, k_er_s) > 0) & need_s & safe_bs
                if int(np.sum(core_s)) < 20:
                    continue
                w_st = _fill_mask_concentric_spirals(
                    core_s, dx=0, dy=0, brush_step=sub_step, min_area=18, max_spiral_len=680.0
                )
                c_st = _scale_strokes(w_st, min_len_c=6.5)
                if c_st:
                    sub_op = 0.72 if (is_ultra and use_opacity_glaze) else 1.0
                    _commit_layer(c_st, ci, sub_px, 0.22, opacity=sub_op, smooth_spline=is_ultra)
            _sync_work_from_preview(emit_live=True)

    def _run_protected_smudge_pass() -> None:
        """
        Optional protected Smudge blending pass:
        Smooths ONLY artificial posterization steps inside flat/soft gradient regions
        (sky, clouds, water, soft skin) — NEVER touches sharp edges, faces, or silhouettes!
        """
        if not enable_smudge or _cancelled():
            return
        cur_gray = cv2.cvtColor(np.clip(np.rint(canvas_w_f32), 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        cur_g_b = cv2.GaussianBlur(cur_gray.astype(np.float32), (3, 3), 0.8)
        cur_edge = np.hypot(cv2.Sobel(cur_g_b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(cur_g_b, cv2.CV_32F, 0, 1, ksize=3))

        # Strictly protect real subject edges & faces!
        e_thr_soft = float(np.percentile(orig_edge_w, 58.0))
        hard_edge = cv2.dilate((orig_edge_w >= max(24.0, e_thr_soft * 1.45)).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        face_prot = cv2.dilate((face_w >= 0.25).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        soft_zone = fg_work & (~hard_edge) & (~face_prot)

        # False seams = edges on our painted base that do NOT exist in the original photo!
        false_seams = soft_zone & (cur_edge >= np.maximum(16.0, orig_edge_w * 2.1 + 10.0))
        if int(np.sum(false_seams)) < 36:
            return

        smudge_px = float(max(14, min(26, int(round(min_dim_c * 0.028)))))
        smudge_w = max(8.0, smudge_px / max(1e-4, 0.5 * (scale_x + scale_y)))
        peaks = _pick_gain_peaks(
            (cur_edge * false_seams.astype(np.float32)),
            count=55,
            min_dist_px=max(12, int(round(smudge_w * 1.1))),
            min_gain=16.0,
        )
        if not peaks:
            return

        sm_strokes: List[Stroke] = []
        half_l = max(8.0, smudge_w * 0.85)
        for sx_p, sy_p in peaks:
            # Blend along local tangent / soft cross-seam direction
            vx, vy = float(tx_broad[sy_p, sx_p]), float(ty_broad[sy_p, sx_p])
            vn = math.hypot(vx, vy)
            if vn < 1e-4:
                vx, vy = 1.0, 0.0
            else:
                vx /= vn
                vy /= vn
            # Slight diagonal sweep across seam
            pts_sm = np.array(
                [
                    [max(0.0, min(ww - 1.0, sx_p - vx * half_l)), max(0.0, min(wh - 1.0, sy_p - vy * half_l))],
                    [float(sx_p), float(sy_p)],
                    [max(0.0, min(ww - 1.0, sx_p + vx * half_l)), max(0.0, min(wh - 1.0, sy_p + vy * half_l))],
                ],
                dtype=np.float32,
            )
            st_c = _pts_w_to_canvas(pts_sm)
            if st_c and len(st_c) >= 2:
                sm_strokes.append(st_c)

        if not sm_strokes:
            return

        sm_strokes = _sort_strokes_nearest(sm_strokes)
        layers.append(
            ColorLayer(
                rgb=(180, 180, 180),
                hex_code="#B4B4B4",
                swatch_xy=None,
                strokes=sm_strokes,
                is_outline=False,
                is_detail=False,
                brush_level=0.45 if use_multi_brush else None,
                brush_px=smudge_px,
                opacity=0.65,
                tool="smudge",
                smooth_spline=True,
            )
        )
        # Simulate soft Gaussian smudge strictly inside the blended strokes on preview!
        sm_mask = np.zeros((dh, dw), dtype=np.uint8)
        lw_sm = max(4, int(round(smudge_px)))
        for st in sm_strokes:
            pts_cv = np.array([(p[0] - dx, p[1] - dy) for p in st], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(sm_mask, [pts_cv], False, 255, thickness=lw_sm, lineType=cv2.LINE_8)
        k_sm = max(7, (lw_sm // 2) | 1)
        blurred_prev = cv2.GaussianBlur(preview_f32, (k_sm, k_sm), 0)
        sm_alpha = (cv2.GaussianBlur(sm_mask.astype(np.float32) / 255.0, (5, 5), 0) * 0.55)[:, :, None]
        preview_f32[:] = preview_f32 * (1.0 - sm_alpha) + blurred_prev * sm_alpha
        _sync_work_from_preview(emit_live=True)

    def _run_glaze_flow_stage(
        stage_name: str,
        r_norm: float,
        brush_lvl: float,
        opacity: float,
        max_colors: int,
        strokes_per_round: int,
        rounds: int,
        len_frac: float,
        min_stroke_px_w: float,
        min_mean_gain: float,
        flow_scale: str,  # "broad" | "mid" | "fine"
        pct_lo: float,
        pct_hi: float,
        edge_stop_thr: float = 0.65,
        err_floor: float = 8.0,
        highlight_only: bool = False,
        avoid_sharp_edges: bool = False,
        max_pal_dist: Optional[float] = None,
        mask_gate: Optional[np.ndarray] = None,
        neg_pen: float = 1.0,
        allow_short_accent: bool = False,
    ) -> int:
        """
        Anti-mud translucent glazing + long smooth tangent-flow brushstroke stage!
        When `opacity < 1.0`, matches same-hue harmonious glaze colors so overlapping translucent
        passes build silky 3D gradients with ZERO muddy brown-on-yellow overshoot or chaotic scribbles!
        """
        if _cancelled():
            return 0
        eff_op = float(opacity) if use_opacity_glaze else 1.0
        b_px_stage = max(min_smooth_px, round(r_norm * min_dim_c * 2.0))
        diam_w = max(2, int(round(r_norm * min_dim_w * 2.0)))
        step_trace = max(1.5, diam_w * 0.46)
        max_half_steps = max(4, int(round((min_dim_w * len_frac * 0.5) / step_trace)))
        min_dist_peaks = max(2, int(round(diam_w * (0.76 if eff_op < 0.7 else 0.62))))
        min_tot_gain = max(6.0, float(diam_w) * min_mean_gain * (1.85 if eff_op < 0.7 else 2.0))

        tx_f, ty_f = (tx_broad, ty_broad) if flow_scale == "broad" else (
            (tx_mid, ty_mid) if flow_scale == "mid" else (tx_fine, ty_fine)
        )

        # Compute exact anti-mud alpha-blend ideal color map on active pixels!
        active_m = fg_work & (cur_de_w >= err_floor)
        if mask_gate is not None:
            active_m = active_m & mask_gate
        if avoid_sharp_edges:
            active_m = active_m & (~sharp_edge_prot_w)
        if highlight_only:
            orig_lum = 0.299 * target_f32_w[:, :, 0] + 0.587 * target_f32_w[:, :, 1] + 0.114 * target_f32_w[:, :, 2]
            cur_lum = 0.299 * canvas_w_f32[:, :, 0] + 0.587 * canvas_w_f32[:, :, 1] + 0.114 * canvas_w_f32[:, :, 2]
            active_m = active_m & ((orig_lum - cur_lum) >= 24.0) & (orig_lum >= 175.0)

        if int(np.sum(active_m)) < 20:
            return 0

        # Exact forward alpha-blend palette assignment with anti-mud same-hue regularizer!
        best_ci = _best_forward_alpha_palette_idx(
            canvas_w_f32[active_m],
            target_f32_w[active_m],
            eff_op,
        )

        # Weight each palette color by total error energy (boosted strongly on faces & vivid accents!)
        err_act = cur_de_w[active_m] * prio_w[active_m]
        col_scores = np.bincount(best_ci, weights=err_act, minlength=k_pal)
        pal_chr = np.hypot(pal_cv_lab[:, 1] - 128.0, pal_cv_lab[:, 2] - 128.0)
        col_rank_val = col_scores * (1.0 + pal_chr / 45.0)
        min_col_sc = 45.0 if (mask_gate is not None or eff_op < 0.65) else 65.0
        ranked_cis = [
            ci for ci in np.argsort(-col_rank_val).tolist()
            if col_scores[ci] > min_col_sc and not (no_white_color and ci in white_pal_set)
        ][:max_colors]
        if not ranked_cis:
            return 0

        # Order colors smoothly from largest area to accents so broad glazes lay down cleanly first
        stage_layers: List[ColorLayer] = []
        total_acc = 0
        total_c = len(ranked_cis)
        peak_min_g = max(0.85, min_mean_gain * (1.25 if eff_op < 0.55 else 1.85))
        cont_min_g = max(0.55, min_mean_gain * (0.50 if eff_op < 0.55 else 0.65))

        for q_i, c_idx in enumerate(ranked_cis):
            if _cancelled():
                break
            col_f = pal_f32[c_idx]
            col_strokes: List[Stroke] = []
            pal_compat = (
                (np.linalg.norm(target_lab_w - pal_cv_lab[c_idx].reshape(1, 1, 3), axis=2) <= max_pal_dist)
                if max_pal_dist is not None
                else None
            )

            for _rnd in range(rounds):
                if _cancelled():
                    break
                # Fast perceptual gain map across working grid (<0.4ms vs 18ms full-frame LAB!)
                # Every traced candidate stroke is still strictly verified in exact CIELAB!
                if eff_op < 0.99:
                    d_old = canvas_w_f32 - target_f32_w
                    old_prgb = np.sqrt(
                        0.28 * d_old[:, :, 0] ** 2 + 0.56 * d_old[:, :, 1] ** 2 + 0.16 * d_old[:, :, 2] ** 2
                    )
                    d_new = (canvas_w_f32 * (1.0 - eff_op) + col_f.reshape(1, 1, 3) * eff_op) - target_f32_w
                    new_prgb = np.sqrt(
                        0.28 * d_new[:, :, 0] ** 2 + 0.56 * d_new[:, :, 1] ** 2 + 0.16 * d_new[:, :, 2] ** 2
                    )
                    gain_map = np.maximum(0.0, (old_prgb - new_prgb) * 0.48) * fg_work.astype(np.float32)
                else:
                    after_de = np.linalg.norm(target_lab_w - pal_cv_lab[c_idx].reshape(1, 1, 3), axis=2)
                    gain_map = np.maximum(0.0, cur_de_w - after_de) * fg_work.astype(np.float32)
                if pal_compat is not None:
                    gain_map *= pal_compat.astype(np.float32)
                if mask_gate is not None:
                    gain_map *= mask_gate.astype(np.float32)
                if highlight_only:
                    gain_map *= active_m.astype(np.float32)
                elif avoid_sharp_edges:
                    gain_map *= (~sharp_edge_prot_w).astype(np.float32)

                seed_map = gain_map * prio_w
                peaks = _pick_gain_peaks(
                    seed_map,
                    count=strokes_per_round,
                    min_dist_px=min_dist_peaks,
                    min_gain=peak_min_g,
                )
                if not peaks:
                    break

                rnd_acc = 0
                for sx_p, sy_p in peaks:
                    pts_w = _trace_smooth_flow_curve(
                        sx_p,
                        sy_p,
                        tx_f,
                        ty_f,
                        gain_map=gain_map,
                        edge_wall=edge_norm_w,
                        max_half_steps=max_half_steps,
                        step_px=step_trace,
                        min_gain_continue=cont_min_g,
                        edge_stop_thr=edge_stop_thr,
                    )
                    is_micro_acc = False
                    if pts_w is None or float(np.sum(np.hypot(np.diff(pts_w[:, 0]), np.diff(pts_w[:, 1])))) < min_stroke_px_w:
                        if not allow_short_accent:
                            continue
                        # Small crisp focal feature (eyeball, pupil, goggle highlight, whistle, picket slat!)
                        vx_m = float(tx_f[sy_p, sx_p])
                        vy_m = float(ty_f[sy_p, sx_p])
                        vn_m = math.hypot(vx_m, vy_m)
                        if vn_m < 1e-4:
                            vx_m, vy_m = 1.0, 0.0
                        else:
                            vx_m /= vn_m
                            vy_m /= vn_m
                        hl = max(0.8, diam_w * 0.42)
                        pts_w = np.array(
                            [
                                [max(0.0, min(ww - 1.0, sx_p - vx_m * hl)), max(0.0, min(wh - 1.0, sy_p - vy_m * hl))],
                                [max(0.0, min(ww - 1.0, sx_p + vx_m * hl)), max(0.0, min(wh - 1.0, sy_p + vy_m * hl))],
                            ],
                            dtype=np.float32,
                        )
                        is_micro_acc = True
                    eff_m_g = (min_mean_gain * 1.15) if is_micro_acc else min_mean_gain
                    eff_t_g = (min_tot_gain * 0.72) if is_micro_acc else min_tot_gain
                    if _try_accept_alpha_stroke(
                        pts_w,
                        c_idx=c_idx,
                        diam_w=diam_w,
                        alpha=eff_op,
                        min_mean_gain=eff_m_g,
                        min_tot_gain=eff_t_g,
                        protect_mask=sharp_edge_prot_w if avoid_sharp_edges else None,
                        max_pal_dist=max_pal_dist,
                        neg_pen=neg_pen,
                    ):
                        st_c = _pts_w_to_canvas(pts_w)
                        if st_c:
                            col_strokes.append(st_c)
                            rnd_acc += 1
                            total_acc += 1
                if rnd_acc == 0:
                    break

            if col_strokes:
                rgb_c: RGB = (int(pal_rgb[c_idx][0]), int(pal_rgb[c_idx][1]), int(pal_rgb[c_idx][2]))
                ordered_c = _sort_strokes_nearest(col_strokes)
                stage_layers.append(
                    ColorLayer(
                        rgb=rgb_c,
                        hex_code=rgb_to_hex(rgb_c),
                        swatch_xy=swatch_coords[c_idx],
                        strokes=ordered_c,
                        is_outline=False,
                        is_detail=False,
                        brush_level=brush_lvl if use_multi_brush else None,
                        brush_px=float(b_px_stage),
                        opacity=eff_op,
                        tool="brush",
                        smooth_spline=True,
                    )
                )
                blend_strokes_on_array(
                    preview_f32, ordered_c, rgb_c, dx, dy, width_px=int(round(b_px_stage)), opacity=eff_op
                )

            if progress_cb:
                pct = pct_lo + ((q_i + 1) / max(1, total_c)) * (pct_hi - pct_lo)
                op_tag = f"Opaklık %{int(round(eff_op * 100))}"
                progress_cb(pct, f"✨ Galeri Pro [{style_tr}]: {stage_name} • {op_tag} ({q_i + 1}/{total_c})")

        if stage_layers:
            # Exact Z-order coalescing within this opacity tier keeps HEX switches compact!
            layers.extend(_coalesce_color_layers_exact(stage_layers, dx, dy, dw, dh, grid_n=128))
            _sync_work_from_preview(emit_live=True)
        return total_acc

    # Precomputed quadratic Bezier sampling weights for ultra-fast neural curve evaluation
    t_nb = np.linspace(0.0, 1.0, 9, dtype=np.float32)
    nb0 = (1.0 - t_nb) ** 2
    nb1 = 2.0 * (1.0 - t_nb) * t_nb
    nb2 = t_nb ** 2

    def _run_neural_glaze_tier(
        g_div: int,
        use_shift: bool,
        r_norm: float,
        brush_lvl: float,
        opacity: float,
        min_patch_de: float,
        min_mean_gain: float,
        max_active_patches: int = 380,
        max_c_cap: int = 56,
        avoid_sharp_edges: bool = False,
    ) -> int:
        """
        GPU-accelerated Paint Transformer++ Translucent Glazing Tier (RTX 3070 FP16, ~0.4s/tier!):
          - Predicts curved painterly strokes across shifted `(g_div x g_div)` tiles.
          - Samples the EXACT inverse-alpha glaze color `P* = clip(C_old + (T - C_old) / alpha)`
            right underneath each neural curve across ALL `k_pal` palette colors (never drops
            small faces, orange hair, eyes, or vivid accents!).
          - Strictly verifies every neural stroke via exact per-stroke alpha-composite LAB error reduction.
        """
        if transformer is None or target_t_gpu is None or gpu_device is None or _cancelled():
            return 0

        eff_op = float(opacity) if use_opacity_glaze else 1.0
        b_px_stage = max(min_smooth_px, round(r_norm * min_dim_c * 2.0))
        diam_w = max(2, int(round(r_norm * min_dim_w * 2.0)))
        min_tot_gain = max(6.0, float(diam_w) * min_mean_gain * 1.8)
        cell_w = ww / float(g_div)
        cell_h = wh / float(g_div)
        pad_x = max(0.002, min(0.05, (diam_w * 0.45) / max(1.0, float(ww - 1))))
        pad_y = max(0.002, min(0.05, (diam_w * 0.45) / max(1.0, float(wh - 1))))
        passes = (0.0, 0.5) if (use_shift and g_div >= 2) else (0.0,)

        stage_acc_by_c: Dict[int, List[Stroke]] = {}
        total_acc = 0
        use_amp = gpu_device.type == "cuda"

        for shift in passes:
            if _cancelled():
                break
            off_x = int(round(shift * cell_w))
            off_y = int(round(shift * cell_h))
            n_c = g_div - (1 if shift > 0.0 else 0)

            cand_boxes: List[Tuple[float, int, int, int, int]] = []
            for gy_i in range(n_c):
                y0 = int(round(gy_i * cell_h)) + off_y
                y1 = min(wh, int(round((gy_i + 1) * cell_h)) + off_y)
                if y1 - y0 < 5:
                    continue
                for gx_i in range(n_c):
                    x0 = int(round(gx_i * cell_w)) + off_x
                    x1 = min(ww, int(round((gx_i + 1) * cell_w)) + off_x)
                    if x1 - x0 < 5:
                        continue
                    if protect_white_bg and not np.any(fg_work[y0:y1, x0:x1]):
                        continue
                    p_err = float(np.mean(cur_de_w[y0:y1, x0:x1]))
                    p_prio = float(np.mean(prio_w[y0:y1, x0:x1]))
                    if p_err * min(1.8, p_prio) < min_patch_de:
                        continue
                    cand_boxes.append((p_err * p_prio, x0, y0, x1, y1))

            if not cand_boxes:
                continue
            if len(cand_boxes) > max_active_patches:
                cand_boxes.sort(key=lambda t: t[0], reverse=True)
                cand_boxes = cand_boxes[:max_active_patches]

            cur_u8_n = np.clip(np.rint(canvas_w_f32), 0, 255).astype(np.uint8)
            c_gpu = torch.from_numpy(cur_u8_n.astype(np.float32) / 255.0).permute(2, 0, 1).to(gpu_device)

            t_list, c_list, boxes = [], [], []
            for _sc, x0, y0, x1, y1 in cand_boxes:
                t_list.append(F.interpolate(target_t_gpu[:, y0:y1, x0:x1].unsqueeze(0), size=(64, 64), mode="bilinear", align_corners=False))
                c_list.append(F.interpolate(c_gpu[:, y0:y1, x0:x1].unsqueeze(0), size=(64, 64), mode="bilinear", align_corners=False))
                boxes.append((x0, y0, x1, y1))

            t_all = torch.cat(t_list, dim=0)
            c_all = torch.cat(c_list, dim=0)
            pr_parts, dl_parts = [], []
            amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else contextlib.nullcontext()
            with torch.no_grad():
                with amp_ctx:
                    for bi in range(0, len(boxes), 64):
                        pr_b, dl_b = transformer(t_all[bi : bi + 64], c_all[bi : bi + 64])
                        pr_parts.append(pr_b.float().cpu().numpy())
                        dl_parts.append(dl_b.float().cpu().numpy())
            all_pr = np.concatenate(pr_parts, axis=0)
            all_dl = np.concatenate(dl_parts, axis=0)

            cand_pts_list: List[np.ndarray] = []
            cand_old_rgb: List[np.ndarray] = []
            cand_tgt_rgb: List[np.ndarray] = []
            wn_f = float(max(1, ww - 1))
            hn_f = float(max(1, wh - 1))

            for p_i, (x0, y0, x1, y1) in enumerate(boxes):
                pw_n = (x1 - x0) / float(ww)
                ph_n = (y1 - y0) / float(wh)
                ox_n = x0 / float(ww)
                oy_n = y0 / float(wh)
                s_order = np.argsort(-all_dl[p_i])
                for s_i in s_order:
                    pr = all_pr[p_i, int(s_i)]
                    gx0 = float(np.clip(ox_n + pr[0] * pw_n, pad_x, 1.0 - pad_x))
                    gy0 = float(np.clip(oy_n + pr[1] * ph_n, pad_y, 1.0 - pad_y))
                    gcx = float(np.clip(ox_n + pr[2] * pw_n, pad_x, 1.0 - pad_x))
                    gcy = float(np.clip(oy_n + pr[3] * ph_n, pad_y, 1.0 - pad_y))
                    gx1 = float(np.clip(ox_n + pr[4] * pw_n, pad_x, 1.0 - pad_x))
                    gy1 = float(np.clip(oy_n + pr[5] * ph_n, pad_y, 1.0 - pad_y))

                    xs_f = (nb0 * gx0 + nb1 * gcx + nb2 * gx1) * wn_f
                    ys_f = (nb0 * gy0 + nb1 * gcy + nb2 * gy1) * hn_f
                    sxs = np.clip(np.rint(xs_f), 0, ww - 1).astype(np.int32)
                    sys_i = np.clip(np.rint(ys_f), 0, wh - 1).astype(np.int32)

                    if protect_white_bg:
                        fg_s = fg_work[sys_i, sxs]
                        if not np.any(fg_s):
                            continue
                        t_med = np.median(target_f32_w[sys_i[fg_s], sxs[fg_s]], axis=0)
                        c_med = np.median(canvas_w_f32[sys_i[fg_s], sxs[fg_s]], axis=0)
                    else:
                        t_med = np.median(target_f32_w[sys_i, sxs], axis=0)
                        c_med = np.median(canvas_w_f32[sys_i, sxs], axis=0)

                    cand_pts_list.append(np.stack([xs_f, ys_f], axis=1).astype(np.float32))
                    cand_old_rgb.append(c_med)
                    cand_tgt_rgb.append(t_med)

            if not cand_pts_list:
                continue

            c_ids = _best_forward_alpha_palette_idx(
                np.asarray(cand_old_rgb, dtype=np.float32),
                np.asarray(cand_tgt_rgb, dtype=np.float32),
                eff_op,
            )

            by_c: Dict[int, List[np.ndarray]] = {}
            for ci_v, pts_w in zip(c_ids.tolist(), cand_pts_list):
                by_c.setdefault(int(ci_v), []).append(pts_w)

            ranked_c = sorted(
                by_c.keys(),
                key=lambda k: (1 if k in stage_acc_by_c else 0, len(by_c[k])),
                reverse=True,
            )
            for ci in ranked_c:
                if ci not in stage_acc_by_c and len(stage_acc_by_c) >= max_c_cap:
                    continue
                if no_white_color and ci in white_pal_set:
                    continue
                if has_border_bg_w and g_div <= 4 and ci in white_pal_set:
                    continue
                for pts_w in by_c[ci]:
                    if _try_accept_alpha_stroke(
                        pts_w,
                        c_idx=ci,
                        diam_w=diam_w,
                        alpha=eff_op,
                        min_mean_gain=min_mean_gain,
                        min_tot_gain=min_tot_gain,
                        protect_mask=sharp_edge_prot_w if avoid_sharp_edges else None,
                    ):
                        st_c = _pts_w_to_canvas(pts_w)
                        if st_c:
                            stage_acc_by_c.setdefault(ci, []).append(st_c)
                            total_acc += 1

        if stage_acc_by_c:
            tier_layers: List[ColorLayer] = []
            for ci in sorted(stage_acc_by_c.keys(), key=lambda k: len(stage_acc_by_c[k]), reverse=True):
                ordered_c = _sort_strokes_nearest(stage_acc_by_c[ci])
                rgb_c: RGB = (int(pal_rgb[ci][0]), int(pal_rgb[ci][1]), int(pal_rgb[ci][2]))
                tier_layers.append(
                    ColorLayer(
                        rgb=rgb_c,
                        hex_code=rgb_to_hex(rgb_c),
                        swatch_xy=swatch_coords[ci],
                        strokes=ordered_c,
                        is_outline=False,
                        is_detail=False,
                        brush_level=brush_lvl if use_multi_brush else None,
                        brush_px=float(b_px_stage),
                        opacity=eff_op,
                        tool="brush",
                        smooth_spline=True,
                    )
                )
                blend_strokes_on_array(
                    preview_f32, ordered_c, rgb_c, dx, dy, width_px=int(round(b_px_stage)), opacity=eff_op
                )
            layers.extend(_coalesce_color_layers_exact(tier_layers, dx, dy, dw, dh, grid_n=128))
            _sync_work_from_preview(emit_live=True)

        return total_acc

    # =========================================================================
    # PIPELINE C: MUSEUM 1:1 ULTRA HYPER-DETAIL ("💎 Ultra Hiper-Detay")
    #   Zero printer scanlines / zero pixel noise!
    #   Smooth surfaces (smoke, skin, metal sheen) -> silky multi-layer translucent glazes.
    #   Fine structures (fishnet lattice, lettering, crests, rivets, wires) -> 1:1 smooth vectors!
    # =========================================================================
    if is_ultra:
        max_col_ultra = min(k_pal, 64)

        # --- Automatic Dense Dark-Lattice / Fishnet Separation ---
        # Detects dense thin black meshes over bright skin (e.g. fishnet stockings) so Stages 1-3 paint
        # 100% creamy, mud-free underlying skin first (while keeping solid dark leather garter straps
        # OUTSIDE mesh_zone!), then Stage 4A traces every crisp black mesh strand ON TOP!
        k_bh7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        k_cl9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        bh7_w = cv2.morphologyEx(work_gray, cv2.MORPH_BLACKHAT, k_bh7)
        close_g_w = cv2.morphologyEx(work_gray, cv2.MORPH_CLOSE, k_cl9)
        open_g_w = cv2.morphologyEx(work_gray, cv2.MORPH_OPEN, k_bh7)
        lat_dens_w = cv2.GaussianBlur((bh7_w >= 28).astype(np.float32), (21, 21), 0)
        raw_mesh_w = (
            (lat_dens_w >= 0.14)
            & ((close_g_w.astype(np.int16) - open_g_w.astype(np.int16)) >= 38)
            & (close_g_w >= 112)
            & fg_work
        )
        # Dilate gently to cover diamond edges, but NEVER swallow solid dark straps/shorts (`close_g_w < 105`)
        # OR metallic rings/studs touching a solid dark leather strap!
        solid_dark_strap_w = (close_g_w < 82) & fg_work
        strap_guard_w = cv2.dilate(solid_dark_strap_w.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
        # Bright metallic ring/stud inside/touching strap_guard stays outside mesh_zone!
        rgb_sat_w = np.max(work_rgb_u8, axis=2).astype(np.int16) - np.min(work_rgb_u8, axis=2).astype(np.int16)
        metal_in_strap_w = strap_guard_w & ((close_g_w < 105) | (rgb_sat_w <= 22))
        mesh_zone_w = (
            (cv2.dilate(raw_mesh_w.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0)
            & (close_g_w >= 105)
            & (~metal_in_strap_w)
            & fg_work
        )
        has_mesh_zone = int(np.sum(mesh_zone_w)) >= max(240, int(ww * wh * 0.004))

        orig_work_rgb_u8 = work_rgb_u8
        orig_target_lab_w = target_lab_w
        orig_target_f32_w = target_f32_w
        orig_target_t_gpu = target_t_gpu

        if has_mesh_zone:
            closed_rgb_w = cv2.morphologyEx(orig_work_rgb_u8, cv2.MORPH_CLOSE, k_cl9)
            smooth_under_w = cv2.bilateralFilter(closed_rgb_w, d=11, sigmaColor=40, sigmaSpace=10)
            work_rgb_u8 = np.where(mesh_zone_w[:, :, None], smooth_under_w, orig_work_rgb_u8)
            target_lab_w = _rgb_array_to_lab(work_rgb_u8).astype(np.float32)
            target_f32_w = work_rgb_u8.astype(np.float32)
            if target_t_gpu is not None and gpu_device is not None:
                target_t_gpu = torch.from_numpy((work_rgb_u8.astype(np.float32) / 255.0)).permute(2, 0, 1).to(gpu_device)
            cur_de_w = np.linalg.norm(target_lab_w - cur_lab_w, axis=2).astype(np.float32)

        # Stage 1: Zero-Gap Color-Family Solid Base (`include_medium=False` prevents polka-dot 10px blobs
        # on smooth carpets, smoke clouds & skin so Stage 2's long sweeping glazes stay 100% silky!)
        if enable_lasso:
            if progress_cb:
                progress_cb(6.0, f"💎 Galeri Pro [{style_tr}]: 1/6 — Temiz Lasso taban blokları...")
            _paint_lasso_base_blocks(
                max_tones=min(32, k_pal), min_area_broad=750.0, min_area_med=90.0, max_total_polys=200
            )
        else:
            if progress_cb:
                progress_cb(6.0, f"💎 Galeri Pro [{style_tr}]: 1/6 — Sıfır boşluklu ipek alt boya...")
            _paint_soft_imprimatura(r_base_norm=0.018, max_tones=min(28, k_pal), include_medium=False)

        if enable_smudge and not _cancelled():
            if progress_cb:
                progress_cb(15.0, f"👆 Galeri Pro [{style_tr}]: Yumuşak duman & fon geçişleri Smudge ile eritiliyor...")
            _run_protected_smudge_pass()

        # Stage 2: 4-Tier Long-Sweeping High-Contrast Airbrush Glazing (Opaklık %24 -> %38 -> %54 -> %76!)
        # Long directional Catmull-Rom curves create silky carpet waves, velvety smoke & rich metallic contrast!
        if progress_cb:
            progress_cb(17.0, f"💧 Galeri Pro [{style_tr}]: 2/6 — Opaklık %24 geniş atmosfer, duman & zemin akışı...")
        _run_neural_glaze_tier(
            g_div=4, use_shift=True, r_norm=0.0165, brush_lvl=0.46, opacity=0.24,
            min_patch_de=2.2, min_mean_gain=0.24, max_active_patches=96, max_c_cap=max_col_ultra,
        )
        _run_glaze_flow_stage(
            "Duman & Zemin Akışı (%24)",
            r_norm=0.0165,
            brush_lvl=0.46,
            opacity=0.24,
            max_colors=min(k_pal, 48),
            strokes_per_round=165,
            rounds=3,
            len_frac=0.30,
            min_stroke_px_w=7.0,
            min_mean_gain=0.24,
            flow_scale="broad",
            pct_lo=19.0,
            pct_hi=30.0,
            edge_stop_thr=0.66,
            err_floor=2.4,
        )

        if progress_cb:
            progress_cb(31.0, f"💧 Galeri Pro [{style_tr}]: 3/6 — Opaklık %38 ipek kontrast, buhar & parlama...")
        _run_neural_glaze_tier(
            g_div=8, use_shift=True, r_norm=0.0092, brush_lvl=0.25, opacity=0.38,
            min_patch_de=2.6, min_mean_gain=0.32, max_active_patches=220, max_c_cap=max_col_ultra,
        )
        _run_glaze_flow_stage(
            "İpek Kontrast & Buhar (%38)",
            r_norm=0.0092,
            brush_lvl=0.25,
            opacity=0.38,
            max_colors=min(k_pal, 56),
            strokes_per_round=165,
            rounds=3,
            len_frac=0.22,
            min_stroke_px_w=4.5,
            min_mean_gain=0.32,
            flow_scale="mid",
            pct_lo=33.0,
            pct_hi=45.0,
            edge_stop_thr=0.62,
            err_floor=2.6,
        )

        if progress_cb:
            progress_cb(46.0, f"💧 Galeri Pro [{style_tr}]: 4/6 — Opaklık %54 zengin metalik & kumaş dokusu...")
        _run_neural_glaze_tier(
            g_div=16, use_shift=True, r_norm=0.0048, brush_lvl=0.12, opacity=0.54,
            min_patch_de=3.4, min_mean_gain=0.46, max_active_patches=360, max_c_cap=max_col_ultra,
        )
        _run_glaze_flow_stage(
            "Metalik & Kumaş Hacmi (%54)",
            r_norm=0.0048,
            brush_lvl=0.12,
            opacity=0.54,
            max_colors=max_col_ultra,
            strokes_per_round=155,
            rounds=2,
            len_frac=0.14,
            min_stroke_px_w=3.0,
            min_mean_gain=0.46,
            flow_scale="fine",
            pct_lo=48.0,
            pct_hi=60.0,
            edge_stop_thr=0.58,
            err_floor=3.4,
        )

        if progress_cb:
            progress_cb(61.0, f"✨ Galeri Pro [{style_tr}]: 5/6 — Opaklık %78 net formlar & güçlü kontrast...")
        _run_neural_glaze_tier(
            g_div=24, use_shift=False, r_norm=0.0028, brush_lvl=0.06, opacity=0.78,
            min_patch_de=4.2, min_mean_gain=0.68, max_active_patches=460, max_c_cap=max_col_ultra,
        )
        _run_glaze_flow_stage(
            "Net Form & Kontrast (%78)",
            r_norm=0.0028,
            brush_lvl=0.06,
            opacity=0.78,
            max_colors=max_col_ultra,
            strokes_per_round=150,
            rounds=2,
            len_frac=0.085,
            min_stroke_px_w=2.0,
            min_mean_gain=0.70,
            flow_scale="fine",
            pct_lo=63.0,
            pct_hi=74.0,
            edge_stop_thr=0.52,
            err_floor=4.0,
        )

        # Stage 3: Smooth 2.5-3px Structural Edge Polish BEFORE restoring raw fishnet target!
        # That keeps `mesh_zone_w` 100% creamy peach skin (ZERO muddy 3px brownish blobs!) while
        # sharpening socks, leather garter strap, O-ring, boiler handrails & nameplate borders!
        if not _cancelled():
            if min(wh, ww) >= 340:
                _run_neural_glaze_tier(
                    g_div=32, use_shift=False, r_norm=0.0022, brush_lvl=0.04, opacity=1.0,
                    min_patch_de=6.0, min_mean_gain=0.95, max_active_patches=480, max_c_cap=max_col_ultra,
                )
            _run_glaze_flow_stage(
                "İnce Yapı & Kontur (3px)",
                r_norm=0.0022,
                brush_lvl=0.04,
                opacity=1.0,
                max_colors=max_col_ultra,
                strokes_per_round=135,
                rounds=2,
                len_frac=0.055,
                min_stroke_px_w=1.5,
                min_mean_gain=1.05,
                flow_scale="fine",
                pct_lo=75.0,
                pct_hi=83.0,
                edge_stop_thr=0.55,
                err_floor=5.5,
            )

        # NOW restore TRUE unmodified full-res target strictly for 1:1 crisp micro-vectors!
        if has_mesh_zone:
            work_rgb_u8 = orig_work_rgb_u8
            target_lab_w = orig_target_lab_w
            target_f32_w = orig_target_f32_w
            target_t_gpu = orig_target_t_gpu
            _sync_work_from_preview(emit_live=True)

        # Stage 4: 1:1 FULL-RESOLUTION MICRO-VECTOR PASS (Fishnet Strands + Lettering + Crest + Rivets!)
        # Strictly gated to genuine sharp geometric lines/details — NEVER adds pixel noise to smooth smoke/skin!
        if not _cancelled():
            if progress_cb:
                progress_cb(84.0, f"💎 Galeri Pro [{style_tr}]: 6/6 — 1:1 mikro-vektör (file ağı, yazı, arma, perçin)...")
            hi_gray = cv2.cvtColor(rgb_full_hi, cv2.COLOR_RGB2GRAY)
            hi_lab = _rgb_array_to_lab(rgb_full_hi).astype(np.float32)
            cur_hi_u8 = np.clip(np.rint(preview_f32), 0, 255).astype(np.uint8)
            cur_hi_lab = _rgb_array_to_lab(cur_hi_u8).astype(np.float32)
            cur_hi_de = np.linalg.norm(hi_lab - cur_hi_lab, axis=2).astype(np.float32)

            mesh_zone_hi = (
                cv2.resize(mesh_zone_w.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST) > 0
                if has_mesh_zone
                else np.zeros((dh, dw), dtype=bool)
            )
            k5_hi = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            k7_hi = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            k9_hi = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            bh5_hi = cv2.morphologyEx(hi_gray, cv2.MORPH_BLACKHAT, k5_hi)
            bh9_hi = cv2.morphologyEx(hi_gray, cv2.MORPH_BLACKHAT, k9_hi)
            th9_hi = cv2.morphologyEx(hi_gray, cv2.MORPH_TOPHAT, k9_hi)
            g_hi_b = cv2.GaussianBlur(hi_gray.astype(np.float32), (3, 3), 0.7)
            grad_hi = np.hypot(cv2.Sobel(g_hi_b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g_hi_b, cv2.CV_32F, 0, 1, ksize=3))

            # Exclude 3px outer border frame so crop lines are never traced
            inner_hi = np.zeros((dh, dw), dtype=bool)
            m_b = max(3, int(round(min(dh, dw) * 0.004)))
            if dh > 2 * m_b + 8 and dw > 2 * m_b + 8:
                inner_hi[m_b : dh - m_b, m_b : dw - m_b] = True
            else:
                inner_hi[:] = True
            fg_hi_in = fg_hi & inner_hi

            def _try_accept_hi_stroke(
                st_c: Stroke,
                c_idx: int,
                lw_px: int,
                min_mean_g: float,
                min_tot_g: float,
            ) -> bool:
                """Bit-exact 1:1 full-resolution CIELAB verifier matching `blend_strokes_on_array`."""
                if not st_c:
                    return False
                pts = np.array([(p[0] - dx, p[1] - dy) for p in st_c], dtype=np.int32)
                w_eff = max(1, int(lw_px))
                rad = max(1, w_eff // 2)
                x0 = max(0, int(pts[:, 0].min()) - rad - 1)
                y0 = max(0, int(pts[:, 1].min()) - rad - 1)
                x1 = min(dw, int(pts[:, 0].max()) + rad + 2)
                y1 = min(dh, int(pts[:, 1].max()) + rad + 2)
                if x1 <= x0 or y1 <= y0:
                    return False
                loc_m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
                lp = pts.copy()
                lp[:, 0] -= x0
                lp[:, 1] -= y0
                if len(lp) == 1:
                    if w_eff <= 1:
                        loc_m[int(lp[0, 1]), int(lp[0, 0])] = 255
                    else:
                        cv2.circle(loc_m, (int(lp[0, 0]), int(lp[0, 1])), rad, 255, -1, lineType=cv2.LINE_8)
                else:
                    cv2.polylines(loc_m, [lp.reshape(-1, 1, 2)], False, 255, thickness=w_eff, lineType=cv2.LINE_8)
                    if w_eff >= 2:
                        cv2.circle(loc_m, (int(lp[0, 0]), int(lp[0, 1])), rad, 255, -1, lineType=cv2.LINE_8)
                        cv2.circle(loc_m, (int(lp[-1, 0]), int(lp[-1, 1])), rad, 255, -1, lineType=cv2.LINE_8)
                m_b_loc = loc_m > 0
                n_m = int(np.sum(m_b_loc))
                if n_m < 1:
                    return False
                if protect_white_bg:
                    if (1.0 - float(np.mean(fg_hi[y0:y1, x0:x1][m_b_loc]))) > 0.15:
                        return False
                old_de = cur_hi_de[y0:y1, x0:x1][m_b_loc]
                tgt_l = hi_lab[y0:y1, x0:x1][m_b_loc]
                new_de = np.linalg.norm(tgt_l - pal_cv_lab[c_idx], axis=1)
                diff = old_de - new_de
                if float(np.mean(diff)) < min_mean_g or float(np.sum(diff)) < min_tot_g:
                    return False
                # Commit directly onto full-res preview_f32 & LAB map!
                preview_f32[y0:y1, x0:x1][m_b_loc] = pal_f32[c_idx]
                cur_hi_lab[y0:y1, x0:x1][m_b_loc] = pal_cv_lab[c_idx]
                cur_hi_de[y0:y1, x0:x1][m_b_loc] = new_de
                return True

            def _best_palette_idx_for_stroke(st_c: Stroke, prefer_dark: bool = False, dark_frac: float = 0.35) -> int:
                pts = np.array([(p[0] - dx, p[1] - dy) for p in st_c], dtype=np.int32)
                xs_p = np.clip(pts[:, 0], 0, dw - 1)
                ys_p = np.clip(pts[:, 1], 0, dh - 1)
                samp_lab = hi_lab[ys_p, xs_p]
                if prefer_dark and len(samp_lab) >= 2:
                    # Pick darkest percentile along dark mesh/wire centerline so anti-aliased skin NEVER turns black threads brown!
                    l_vals = samp_lab[:, 0]
                    k_keep = max(1, int(round(len(l_vals) * dark_frac)))
                    idx_d = np.argsort(l_vals)[:k_keep]
                    mean_l = np.mean(samp_lab[idx_d], axis=0)
                else:
                    mean_l = np.median(samp_lab, axis=0)
                d2 = np.sum((pal_cv_lab - mean_l.reshape(1, 3)) ** 2, axis=1)
                if no_white_color and white_pal_set:
                    for wi in white_pal_set:
                        d2[wi] = 1e9
                return int(np.argmin(d2))

            # --- Sub-Pass 4A: Continuous Smooth Vector Dark Lattice / Fishnet / Wires / Dark Ink ---
            cur_hi_gray = cv2.cvtColor(np.clip(np.rint(preview_f32), 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

            # 4A-1: Dense mesh / fishnet continuous cross-curves on untouched creamy peach skin!
            if has_mesh_zone and not _cancelled():
                close_hi_g = cv2.morphologyEx(hi_gray, cv2.MORPH_CLOSE, k9_hi)
                rel_dark = (close_hi_g.astype(np.int16) - hi_gray.astype(np.int16)) >= 20
                ratio_dark = hi_gray.astype(np.float32) <= np.maximum(95.0, close_hi_g.astype(np.float32) * 0.78)
                mesh_dark = fg_hi_in & mesh_zone_hi & rel_dark & ratio_dark & ((bh5_hi >= 12) | (bh9_hi >= 16))
                if int(np.sum(mesh_dark)) >= 40:
                    skel_m = _morphological_skeleton(mesh_dark.astype(np.uint8) * 255, max_iters=8)
                    raw_m_chains = _trace_open_edge_chains(skel_m, dx=dx, dy=dy, min_chain_len=2, simplify_eps=0.45)
                    # Connect collinear segments straight through fishnet X-junctions into long sweeping diagonals!
                    merged_m = merge_flowing_strokes(raw_m_chains, max_gap_px=6.5, min_cos_angle=0.62, max_merged_len=450.0)
                    merged_m.sort(key=_stroke_length, reverse=True)

                    mesh_by_c_2: Dict[int, List[Stroke]] = {}
                    mesh_by_c_1: Dict[int, List[Stroke]] = {}
                    acc_mesh = 0

                    def _try_mesh_seg(seg_st: Stroke) -> bool:
                        nonlocal acc_mesh
                        if len(seg_st) < 2 or acc_mesh >= 6500:
                            return False
                        ci_seg = _best_palette_idx_for_stroke(seg_st, prefer_dark=True, dark_frac=0.18)
                        # Hybrid bold-contrast fishnet: use crisp 2px ONLY where the real photo's thread is
                        # truly bold/thick (`min_mean_g >= 6.8` -> strong contrast without clogging tight holes!),
                        # and crisp 1px everywhere else so EVERY single diamond hole stays clean & sharp!
                        if allow_1px:
                            if _try_accept_hi_stroke(seg_st, ci_seg, lw_px=2, min_mean_g=6.8, min_tot_g=16.0):
                                mesh_by_c_2.setdefault(ci_seg, []).append(seg_st)
                                acc_mesh += 1
                                return True
                            if _try_accept_hi_stroke(seg_st, ci_seg, lw_px=1, min_mean_g=1.4, min_tot_g=2.8):
                                mesh_by_c_1.setdefault(ci_seg, []).append(seg_st)
                                acc_mesh += 1
                                return True
                            return False
                        if _try_accept_hi_stroke(seg_st, ci_seg, lw_px=2, min_mean_g=1.8, min_tot_g=5.0):
                            mesh_by_c_2.setdefault(ci_seg, []).append(seg_st)
                            acc_mesh += 1
                            return True
                        return False

                    for st_m in merged_m:
                        if _cancelled() or acc_mesh >= 6000:
                            break
                        if not _try_mesh_seg(st_m) and len(st_m) >= 4:
                            seg_sz = 4
                            for s0 in range(0, len(st_m) - 1, seg_sz - 1):
                                sub_st = st_m[s0 : min(len(st_m), s0 + seg_sz)]
                                _try_mesh_seg(sub_st)

                    for lw_emit, b_lvl_emit, bucket in ((2.0, 0.025, mesh_by_c_2), (1.0, 0.0, mesh_by_c_1)):
                        for ci_m, sts_m in sorted(bucket.items(), key=lambda kv: len(kv[1]), reverse=True)[:4]:
                            if sts_m:
                                rgb_m: RGB = (int(pal_rgb[ci_m][0]), int(pal_rgb[ci_m][1]), int(pal_rgb[ci_m][2]))
                                layers.append(
                                    ColorLayer(
                                        rgb=rgb_m,
                                        hex_code=rgb_to_hex(rgb_m),
                                        swatch_xy=swatch_coords[ci_m],
                                        strokes=_sort_strokes_nearest(sts_m),
                                        is_outline=True,
                                        is_detail=False,
                                        brush_level=b_lvl_emit if use_multi_brush else None,
                                        brush_px=lw_emit,
                                        opacity=1.0,
                                        tool="brush",
                                        smooth_spline=True,
                                    )
                                )
                    _sync_work_from_preview(emit_live=True)

            # 4A-2: Non-mesh crisp dark vector lines (wires, corrugated grooves, dark lettering borders, eyelashes)
            if not _cancelled():
                cur_hi_gray = cv2.cvtColor(np.clip(np.rint(preview_f32), 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
                dark_vec_m = (
                    fg_hi_in
                    & (~mesh_zone_hi)
                    & ((cur_hi_gray.astype(np.int16) - hi_gray.astype(np.int16)) >= 18)
                    & (cur_hi_de >= 14.0)
                    & ((bh5_hi >= 20) | (bh9_hi >= 26))
                )
                if int(np.sum(dark_vec_m)) >= 24:
                    skel_d = _morphological_skeleton(dark_vec_m.astype(np.uint8) * 255, max_iters=8)
                    raw_d = _trace_open_edge_chains(skel_d, dx=dx, dy=dy, min_chain_len=4, simplify_eps=0.90)
                    merged_d = merge_flowing_strokes(raw_d, max_gap_px=5.5, min_cos_angle=0.65, max_merged_len=360.0)
                    merged_d.sort(key=_stroke_length, reverse=True)
                    lw_dv = 2 if (not allow_1px or min_dim_c >= 650) else 1
                    b_lvl_dv = 0.025 if lw_dv >= 2 else 0.0
                    dark_by_c: Dict[int, List[Stroke]] = {}
                    acc_dv = 0
                    for st_d in merged_d:
                        if _cancelled() or acc_dv >= 1100:
                            break
                        if len(st_d) < 2:
                            continue
                        ci_d = _best_palette_idx_for_stroke(st_d, prefer_dark=True)
                        if _try_accept_hi_stroke(st_d, ci_d, lw_px=lw_dv, min_mean_g=2.4, min_tot_g=8.0):
                            dark_by_c.setdefault(ci_d, []).append(st_d)
                            acc_dv += 1
                    for ci_d, sts_d in sorted(dark_by_c.items(), key=lambda kv: len(kv[1]), reverse=True)[:8]:
                        if sts_d:
                            layers.append(
                                ColorLayer(
                                    rgb=(int(pal_rgb[ci_d][0]), int(pal_rgb[ci_d][1]), int(pal_rgb[ci_d][2])),
                                    hex_code=rgb_to_hex((int(pal_rgb[ci_d][0]), int(pal_rgb[ci_d][1]), int(pal_rgb[ci_d][2]))),
                                    swatch_xy=swatch_coords[ci_d],
                                    strokes=_sort_strokes_nearest(sts_d),
                                    is_outline=True,
                                    is_detail=False,
                                    brush_level=b_lvl_dv if use_multi_brush else None,
                                    brush_px=float(lw_dv),
                                    opacity=1.0,
                                    tool="brush",
                                    smooth_spline=True,
                                )
                            )

            # --- Sub-Pass 4B: Razor-Sharp High-Contrast Edge Contours + Typography (HOGWARTS EXPRESS / 5972),
            #     Hogwarts Crest, Boiler Rivets & Specular Glints ---
            # STRICT ANTI-PIXELATION GATE: Runs ONLY on genuine sharp boundaries, ridges & rivets —
            # NEVER touches smooth smoke, soft skin, or soft carpet gradients!
            if not _cancelled():
                if progress_cb:
                    progress_cb(90.0, f"💎 Galeri Pro [{style_tr}]: Keskin kenar, yazı, arma & perçin netleştirmesi...")
                grad_p70 = float(np.percentile(grad_hi[fg_hi_in], 70.0)) if np.any(fg_hi_in) else 22.0
                # RGB-channel color tophat catches shaded gold-on-maroon letters (`H O G`, `E X P`) & tiny colorful crest!
                rgb_th9 = np.max(
                    np.stack([cv2.morphologyEx(rgb_full_hi[:, :, ch_i], cv2.MORPH_TOPHAT, k9_hi) for ch_i in range(3)], axis=2),
                    axis=2,
                )
                sharp_ridge_hi = (th9_hi >= 10) | (rgb_th9 >= 12) | (bh5_hi >= 18) | (bh9_hi >= 24)
                sharp_edge_hi = (grad_hi >= max(18.0, grad_p70)) & (cur_hi_de >= 10.5)
                sharp_detail_hi = fg_hi_in & (~mesh_zone_hi) & (cur_hi_de >= 10.0) & (sharp_ridge_hi | sharp_edge_hi)

                if int(np.sum(sharp_detail_hi)) >= 24:
                    sd_idx = _quantize_to_palette(
                        rgb_full_hi[sharp_detail_hi].reshape(1, -1, 3), pal_rgb, dither=False
                    ).reshape(-1)
                    sd_map = np.full((dh, dw), -1, dtype=np.int32)
                    sd_map[sharp_detail_hi] = sd_idx
                    sd_scores = np.bincount(sd_idx, weights=cur_hi_de[sharp_detail_hi], minlength=k_pal)
                    pal_chr_hi = np.hypot(pal_cv_lab[:, 1] - 128.0, pal_cv_lab[:, 2] - 128.0)
                    sd_rank = sd_scores * (1.0 + pal_chr_hi / 28.0)
                    top_sd_cis = [
                        ci for ci in np.argsort(-sd_rank).tolist()
                        if sd_scores[ci] >= 28.0 and not (no_white_color and ci in white_pal_set)
                    ][:36]

                    lw_micro = 1 if allow_1px else 2
                    acc_micro_total = 0

                    for ci_sd in top_sd_cis:
                        if _cancelled() or acc_micro_total >= 4200:
                            break
                        cm_sd = (sd_map == ci_sd)
                        n_cc, cc_lbl, cc_st, cc_cen = cv2.connectedComponentsWithStats(cm_sd.astype(np.uint8) * 255, connectivity=8)
                        if n_cc <= 1:
                            continue

                        dot_strokes: List[Stroke] = []
                        vec_mask = np.zeros((dh, dw), dtype=np.uint8)
                        for cid in range(1, n_cc):
                            ar_c = int(cc_st[cid, cv2.CC_STAT_AREA])
                            bw_c = int(cc_st[cid, cv2.CC_STAT_WIDTH])
                            bh_c = int(cc_st[cid, cv2.CC_STAT_HEIGHT])
                            if ar_c < 2:
                                continue
                            if ar_c <= 36 and max(bw_c, bh_c) <= 9:
                                x0_c = int(cc_st[cid, cv2.CC_STAT_LEFT])
                                y0_c = int(cc_st[cid, cv2.CC_STAT_TOP])
                                cx_c = int(round(float(cc_cen[cid][0])))
                                cy_c = int(round(float(cc_cen[cid][1])))
                                loc_de_peak = float(np.max(cur_hi_de[y0_c : y0_c + bh_c, x0_c : x0_c + bw_c]))
                                if loc_de_peak < 15.0:
                                    continue
                                if max(bw_c, bh_c) >= 4:
                                    ys_loc, xs_loc = np.nonzero(cc_lbl[y0_c : y0_c + bh_c, x0_c : x0_c + bw_c] == cid)
                                    if len(xs_loc) >= 2:
                                        p_a = (dx + x0_c + int(xs_loc[0]), dy + y0_c + int(ys_loc[0]))
                                        p_b = (dx + x0_c + int(xs_loc[-1]), dy + y0_c + int(ys_loc[-1]))
                                        dot_strokes.append([p_a, p_b] if p_a != p_b else [p_a])
                                else:
                                    dot_strokes.append([(dx + cx_c, dy + cy_c)])
                            else:
                                vec_mask[cc_lbl == cid] = 255

                        acc_c_2px: List[Stroke] = []
                        acc_c_1px: List[Stroke] = []

                        # Trace razor-sharp edges (sock stripes, boiler rims, trim) + letter/crest skeletons!
                        if np.any(vec_mask):
                            skel_v = _morphological_skeleton(vec_mask, max_iters=8)
                            ch_v = _trace_open_edge_chains(skel_v, dx=dx, dy=dy, min_chain_len=3, simplify_eps=0.70)
                            ch_v = merge_flowing_strokes(ch_v, max_gap_px=4.0, min_cos_angle=0.58, max_merged_len=240.0)
                            ch_v.sort(key=_stroke_length, reverse=True)
                            for st_v in ch_v:
                                if _cancelled() or acc_micro_total >= 4200:
                                    break
                                if len(st_v) < 2:
                                    continue
                                if _try_accept_hi_stroke(st_v, ci_sd, lw_px=2, min_mean_g=1.7, min_tot_g=5.5):
                                    acc_c_2px.append(st_v)
                                    acc_micro_total += 1
                                elif lw_micro == 1 and _try_accept_hi_stroke(st_v, ci_sd, lw_px=1, min_mean_g=2.0, min_tot_g=3.8):
                                    acc_c_1px.append(st_v)
                                    acc_micro_total += 1

                        # Verify crisp rivets, crest highlights & specular glints
                        for st_dot in dot_strokes:
                            if _cancelled() or acc_micro_total >= 4200:
                                break
                            if _try_accept_hi_stroke(st_dot, ci_sd, lw_px=2, min_mean_g=2.4, min_tot_g=4.5):
                                acc_c_2px.append(st_dot)
                                acc_micro_total += 1
                            elif lw_micro == 1 and _try_accept_hi_stroke(st_dot, ci_sd, lw_px=1, min_mean_g=3.0, min_tot_g=3.2):
                                acc_c_1px.append(st_dot)
                                acc_micro_total += 1

                        rgb_sd: RGB = (int(pal_rgb[ci_sd][0]), int(pal_rgb[ci_sd][1]), int(pal_rgb[ci_sd][2]))
                        if acc_c_2px:
                            layers.append(
                                ColorLayer(
                                    rgb=rgb_sd,
                                    hex_code=rgb_to_hex(rgb_sd),
                                    swatch_xy=swatch_coords[ci_sd],
                                    strokes=_sort_strokes_nearest(acc_c_2px),
                                    is_outline=True,
                                    is_detail=False,
                                    brush_level=0.025 if use_multi_brush else None,
                                    brush_px=2.0,
                                    opacity=1.0,
                                    tool="brush",
                                    smooth_spline=True,
                                )
                            )
                        if acc_c_1px:
                            layers.append(
                                ColorLayer(
                                    rgb=rgb_sd,
                                    hex_code=rgb_to_hex(rgb_sd),
                                    swatch_xy=swatch_coords[ci_sd],
                                    strokes=_sort_strokes_nearest(acc_c_1px),
                                    is_outline=True,
                                    is_detail=False,
                                    brush_level=0.0 if use_multi_brush else None,
                                    brush_px=1.0,
                                    opacity=1.0,
                                    tool="brush",
                                    smooth_spline=True,
                                )
                            )
                _sync_work_from_preview(emit_live=True)

        # Stage 4C: Final Ultra-Soft Airbrush Silk Veil strictly on smooth non-edge, non-mesh areas (smoke/skin!)
        if use_opacity_glaze and (not enable_lasso) and not _cancelled():
            if progress_cb:
                progress_cb(95.0, f"💧 Galeri Pro [{style_tr}]: Son Opaklık %20 ipek duman & cilt cilası...")
            # Protect ONLY truly crisp edges + fishnet mesh so soft billowing smoke gets velvety airbrush blending!
            orig_prot_backup = sharp_edge_prot_w
            sharp_edge_prot_w = (
                cv2.dilate((edge_norm_w >= 0.56).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            ) | mesh_zone_w
            _run_glaze_flow_stage(
                "Son İpek Hava Fırçası (%20)",
                r_norm=0.0095,
                brush_lvl=0.25,
                opacity=0.20,
                max_colors=min(k_pal, 34),
                strokes_per_round=110,
                rounds=2,
                len_frac=0.16,
                min_stroke_px_w=4.0,
                min_mean_gain=0.28,
                flow_scale="broad",
                pct_lo=95.0,
                pct_hi=98.5,
                edge_stop_thr=0.64,
                err_floor=2.5,
                avoid_sharp_edges=True,
            )
            sharp_edge_prot_w = orig_prot_backup

    # =========================================================================
    # PIPELINE A: GPU NEURAL + LUMINOUS GLAZING ("✨ Işıklı Tablo — Opaklık Glazing")
    # =========================================================================
    elif resolved_style == "glaze":
        max_col_full = min(k_pal, 48)
        if enable_lasso:
            if progress_cb:
                progress_cb(6.0, f"🪄 Galeri Pro [Lasso • {style_tr}]: 1/5 — Jilet gibi temiz Lasso blok dolgu...")
            _paint_lasso_base_blocks(
                max_tones=min(24, k_pal), min_area_broad=850.0, min_area_med=120.0, max_total_polys=155
            )

            # Optional Protected Soft-Zone Smudge right after clean Lasso base (ONLY if user enabled Smudge!)
            if enable_smudge and not _cancelled():
                if progress_cb:
                    progress_cb(18.0, f"👆 Galeri Pro [{style_tr}]: Yumuşak fon geçişleri Smudge ile eritiliyor...")
                _run_protected_smudge_pass()

            # Tier 1 & 2 (HYBRID LASSO GLAZING): Glass-smooth translucent shadows, blush & glow (ZERO overlap streaks!)
            if use_opacity_glaze and not _cancelled():
                if progress_cb:
                    progress_cb(22.0, f"💧 Galeri Pro [Lasso • {style_tr}]: 2/5 — Opaklık %38 izsiz Lasso ışık & gölge...")
                _run_lasso_translucent_glaze(
                    "İzsiz Lasso Işık & Gölge",
                    opacity=0.38,
                    min_area_w=160.0,
                    max_colors=min(k_pal, 24),
                    max_polys=85,
                    min_mean_gain=0.95,
                    err_floor=5.0,
                    pct_lo=22.0,
                    pct_hi=38.0,
                )
                if progress_cb:
                    progress_cb(40.0, f"💧 Galeri Pro [Lasso • {style_tr}]: 3/5 — Opaklık %54 Lasso allık & yumuşak form...")
                _run_lasso_translucent_glaze(
                    "Lasso Allık & Form",
                    opacity=0.54,
                    min_area_w=85.0,
                    max_colors=min(k_pal, 26),
                    max_polys=95,
                    min_mean_gain=1.10,
                    err_floor=5.5,
                    pct_lo=40.0,
                    pct_hi=56.0,
                )
            else:
                # If opacity glazing is off, fill remaining medium-fine shapes cleanly with opaque Lasso
                _run_lasso_translucent_glaze(
                    "Orta Lasso Formlar",
                    opacity=1.0,
                    min_area_w=75.0,
                    max_colors=min(k_pal, 26),
                    max_polys=90,
                    min_mean_gain=2.0,
                    err_floor=8.0,
                    pct_lo=25.0,
                    pct_hi=52.0,
                )
        else:
            if progress_cb:
                progress_cb(6.0, f"✨ Galeri Pro [{style_tr}]: 1/6 — Pürüzsüz zemin & ana renk kütleleri...")
            # Clean tight color-family base from bilateral smooth target (0% white holes, ZERO 10px spiral mazes!)
            _paint_soft_imprimatura(r_base_norm=0.0155, max_tones=min(28, k_pal), include_medium=not use_opacity_glaze)

            # Optional Protected Soft-Zone Smudge right after solid base (ONLY if user enabled Smudge!)
            if enable_smudge and not _cancelled():
                if progress_cb:
                    progress_cb(16.0, f"👆 Galeri Pro [{style_tr}]: Yumuşak fon geçişleri Smudge ile eritiliyor...")
                _run_protected_smudge_pass()

            # Stage 2: Broad Silky Airbrush Glazing (Opaklık 34% — pure smooth flow, ZERO neural splatter, ZERO brown mud!)
            if progress_cb:
                progress_cb(18.0, f"💧 Galeri Pro [{style_tr}]: 2/6 — Opaklık %34 ipek atmosfer & yumuşak gölgeler...")
            _run_glaze_flow_stage(
                "Yumuşak Atmosfer & Gölge",
                r_norm=0.0092,
                brush_lvl=0.26,
                opacity=0.34,
                max_colors=min(k_pal, 40),
                strokes_per_round=135,
                rounds=3,
                len_frac=0.18,
                min_stroke_px_w=4.5,
                min_mean_gain=0.38,
                flow_scale="broad",
                pct_lo=20.0,
                pct_hi=34.0,
                edge_stop_thr=0.68,
                err_floor=3.4,
                max_pal_dist=36.0,
                neg_pen=1.15,
            )

            # Stage 3: Medium Silky 3D Form & Foliage Glazing (Opaklık 46% — smooth cheeks, clothes & lush green trees!)
            if progress_cb:
                progress_cb(35.0, f"💧 Galeri Pro [{style_tr}]: 3/6 — Opaklık %46 pürüzsüz 3D geçiş & hacim...")
            _run_glaze_flow_stage(
                "İpek 3D Geçiş & Hacim",
                r_norm=0.0058,
                brush_lvl=0.16,
                opacity=0.46,
                max_colors=min(k_pal, 44),
                strokes_per_round=140,
                rounds=3,
                len_frac=0.13,
                min_stroke_px_w=3.2,
                min_mean_gain=0.48,
                flow_scale="mid",
                pct_lo=36.0,
                pct_hi=50.0,
                edge_stop_thr=0.64,
                err_floor=3.8,
                max_pal_dist=34.0,
                neg_pen=1.18,
            )

            # Stage 4: Sculptural Soft Form Refinement (Opaklık 58% — still translucent so ZERO hard crooked edges!)
            if progress_cb:
                progress_cb(52.0, f"💧 Galeri Pro [{style_tr}]: 4/6 — Opaklık %58 temiz formlar & kontrast...")
            _run_glaze_flow_stage(
                "Temiz Form & Kontrast",
                r_norm=0.0040,
                brush_lvl=0.10,
                opacity=0.58,
                max_colors=min(k_pal, 46),
                strokes_per_round=135,
                rounds=2,
                len_frac=0.10,
                min_stroke_px_w=2.4,
                min_mean_gain=0.65,
                flow_scale="mid",
                pct_lo=53.0,
                pct_hi=64.0,
                edge_stop_thr=0.60,
                err_floor=4.8,
                max_pal_dist=34.0,
                neg_pen=1.22,
            )

        # Stage 5: STRICTLY FOCAL CRISP DETAILS on RAW SHARP target!
        # Gated by `focal_crisp_w | (cur_de_w >= 12.5)` so goggles, eyeballs, pupils, whistle, tennis net,
        # red card, fence pickets & hands become razor-sharp while smooth cheeks & blurry trees stay 100% silky!
        target_f32_w = raw_target_f32_w
        target_lab_w = raw_target_lab_w
        _sync_work_from_preview(emit_live=False)

        if progress_cb:
            progress_cb(66.0, f"✨ Galeri Pro [{style_tr}]: 5/6 — Keskin yüz, göz, gözlük & net detaylar...")
        focal_gate_4 = focal_crisp_w | (cur_de_w >= 12.0)
        _run_glaze_flow_stage(
            "Keskin Odak Detayları (4px)",
            r_norm=0.0029,
            brush_lvl=0.07,
            opacity=0.84,
            max_colors=min(k_pal, 54),
            strokes_per_round=165,
            rounds=3,
            len_frac=0.085,
            min_stroke_px_w=1.6,
            min_mean_gain=0.72,
            flow_scale="fine",
            pct_lo=68.0,
            pct_hi=80.0,
            edge_stop_thr=0.58,
            err_floor=5.0,
            max_pal_dist=None,
            mask_gate=focal_gate_4,
            neg_pen=1.18,
            allow_short_accent=True,
        )

        focal_gate_3 = focal_crisp_w | (cur_de_w >= 14.0)
        _run_glaze_flow_stage(
            "Keskin İnce Detaylar (3px)",
            r_norm=0.0020,
            brush_lvl=0.03,
            opacity=1.0,
            max_colors=min(k_pal, 56),
            strokes_per_round=175,
            rounds=3,
            len_frac=0.055,
            min_stroke_px_w=1.3,
            min_mean_gain=1.05,
            flow_scale="fine",
            pct_lo=81.0,
            pct_hi=90.0,
            edge_stop_thr=0.56,
            err_floor=6.0,
            max_pal_dist=None,
            mask_gate=focal_gate_3,
            neg_pen=1.22,
            allow_short_accent=True,
        )

        # Specular Luminous Highlights strictly on focal accents (eye catchlights, silver goggle glints, reflections!)
        _run_glaze_flow_stage(
            "Parıltı & Işık Vurguları",
            r_norm=0.0018,
            brush_lvl=0.03,
            opacity=1.0,
            max_colors=14,
            strokes_per_round=85,
            rounds=1,
            len_frac=0.040,
            min_stroke_px_w=1.2,
            min_mean_gain=1.65,
            flow_scale="fine",
            pct_lo=90.0,
            pct_hi=92.5,
            edge_stop_thr=0.55,
            err_floor=7.0,
            highlight_only=True,
            mask_gate=focal_crisp_w,
            allow_short_accent=True,
        )

        # Stage 6 (ONLY when Opaklık Glazing is ON and NOT already Lasso-glazed!):
        # Final Ultra-Silky Airbrush Polish strictly on smooth non-focal surfaces (`~focal_crisp_w`, Opaklık 32%!)
        if use_opacity_glaze and (not enable_lasso) and not _cancelled():
            if progress_cb:
                progress_cb(93.0, f"💧 Galeri Pro [{style_tr}]: 6/6 — Opaklık %32 son ipek geçiş & cila...")
            target_f32_w = smooth_target_f32_w
            target_lab_w = smooth_target_lab_w
            _sync_work_from_preview(emit_live=False)
            _run_glaze_flow_stage(
                "Son İpek Glaze Cila",
                r_norm=0.0056,
                brush_lvl=0.14,
                opacity=0.32,
                max_colors=min(k_pal, 28),
                strokes_per_round=60,
                rounds=1,
                len_frac=0.14,
                min_stroke_px_w=4.0,
                min_mean_gain=0.48,
                flow_scale="broad",
                pct_lo=93.5,
                pct_hi=96.5,
                edge_stop_thr=0.64,
                err_floor=4.0,
                avoid_sharp_edges=True,
                max_pal_dist=30.0,
                mask_gate=(~focal_crisp_w),
                neg_pen=1.20,
            )
            target_f32_w = raw_target_f32_w
            target_lab_w = raw_target_lab_w
            _sync_work_from_preview(emit_live=False)

    # =========================================================================
    # PIPELINE B: CLEAN CEL-SHADED ILLUSTRATION ("🖋️ Temiz İllüstrasyon — Zelda Tarzı")
    # =========================================================================
    else:
        if enable_lasso:
            if progress_cb:
                progress_cb(8.0, f"🪄 Galeri Pro [Lasso • {style_tr}]: 1/4 — Jilet gibi temiz Lasso cel blokları...")
            _paint_lasso_base_blocks(
                max_tones=min(32, k_pal), min_area_broad=680.0, min_area_med=58.0, max_total_polys=220
            )
            if use_opacity_glaze and not _cancelled():
                _run_lasso_translucent_glaze(
                    "Allık & Saç Işığı (Lasso Opaklık)",
                    opacity=0.34,
                    min_area_w=110.0,
                    max_colors=min(k_pal, 18),
                    max_polys=65,
                    min_mean_gain=1.0,
                    err_floor=4.6,
                    pct_lo=50.0,
                    pct_hi=68.0,
                )
        else:
            if progress_cb:
                progress_cb(8.0, f"🖋️ Galeri Pro [{style_tr}]: 1/4 — Pürüzsüz düz renk blokları hazırlanıyor...")

            # Single crisp edge-preserving bilateral pass keeps blush/shading intact with zero JPEG speckle!
            cel_smooth = cv2.bilateralFilter(work_rgb_u8, d=7, sigmaColor=20, sigmaSpace=6)

            idx_cel = _quantize_to_palette(cel_smooth, pal_rgb, dither=False)
            idx_cel = _heal_horizontal_speckles(idx_cel, pal_rgb=pal_rgb)
            absorb_ar = max(14, int(round((ww * wh) / 11000.0)))
            idx_cel = _absorb_tiny_islands(idx_cel, pal_rgb, min_area=absorb_ar, contrast_thresh=22.0)

            _raw_pw_c = (np.min(cel_smooth, axis=2) >= 240) & (
                (np.max(cel_smooth, axis=2) - np.min(cel_smooth, axis=2)) <= 16
            )
            pure_white_cel = (
                cv2.morphologyEx(_raw_pw_c.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
            )
            fg_cel = fg_work & (~pure_white_cel)
            cel_counts = np.bincount(idx_cel[fg_cel].ravel(), minlength=k_pal) if np.any(fg_cel) else np.zeros(k_pal, dtype=np.int64)
            tot_cel = float(max(1, int(np.sum(fg_cel))))
            cel_lums = [
                0.299 * float(pal_rgb[i][0]) + 0.587 * float(pal_rgb[i][1]) + 0.114 * float(pal_rgb[i][2])
                for i in range(k_pal)
            ]
            cel_order = sorted(
                range(k_pal),
                key=lambda i: (cel_lums[i] + 14.0 * math.log1p((float(cel_counts[i]) / tot_cel) * 18.0)),
                reverse=True,
            )
            cel_rank = np.full((wh, ww), len(cel_order), dtype=np.int32)
            for rk_i, ci in enumerate(cel_order):
                cel_rank[idx_cel == ci] = rk_i

            # 1. Localized zero-overflow broad + medium base fills (ZERO brown-under-pink flooding!)
            _paint_soft_imprimatura(r_base_norm=0.018, max_tones=min(28, k_pal), include_medium=True)

            # 2. Clean 5px eroded fine cel fills ONLY where error >= 12 + smooth polygon boundary edging!
            fine_cel_px = max(4.0, min(6.0, round(min_dim_c * 0.0062)))
            fine_r_w = max(1.2, (fine_cel_px * 0.5) / max(1e-4, 0.5 * (scale_x + scale_y)))
            fine_step_w = max(2, int(round(fine_r_w * 0.85)))
            er_fc = max(1, int(round(fine_r_w * 0.85)))
            k_er_fc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_fc + 1, 2 * er_fc + 1))
            seam_fc = max(1, int(round(fine_r_w * 0.45)))
            k_seam_fc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * seam_fc + 1, 2 * seam_fc + 1))
            if protect_white_bg:
                er_bg_fc = max(1, int(round(fine_r_w * 1.05)))
                k_bg_fc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_bg_fc + 1, 2 * er_bg_fc + 1))
                safe_bg_fc = cv2.erode(fg_work.astype(np.uint8) * 255, k_bg_fc) > 0
            else:
                safe_bg_fc = fg_work
            if np.any(pure_white_cel):
                er_pw_fc = max(1, int(round(fine_r_w * 0.90)))
                k_pw_fc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_pw_fc + 1, 2 * er_pw_fc + 1))
                safe_bg_fc = safe_bg_fc & (~(cv2.dilate(pure_white_cel.astype(np.uint8) * 255, k_pw_fc) > 0))
            sx_c = (dw - 1) / float(max(1, ww - 1))
            sy_c = (dh - 1) / float(max(1, wh - 1))

            cel_edge_layers: List[ColorLayer] = []
            active_cel_cis = [
                ci for ci in cel_order
                if int(cel_counts[ci]) >= 22
                and not (no_white_color and ci in white_pal_set)
                and not (ci in white_pal_set)
            ]

            for idx_ci, ci in enumerate(active_cel_cis):
                if _cancelled():
                    break
                own_m = (idx_cel == ci) & fg_cel
                need_m = own_m & (cur_de_w >= 11.5)
                if int(np.sum(need_m)) < 16:
                    continue
                rk_i = int(cel_rank[own_m][0])
                later_m = (cel_rank > rk_i) & fg_cel
                seam_later = (cv2.dilate(own_m.astype(np.uint8) * 255, k_seam_fc) > 0) & later_m
                allowed_m = own_m | seam_later
                safe_er = cv2.erode(allowed_m.astype(np.uint8) * 255, k_er_fc) > 0
                fill_m = need_m & safe_er & safe_bg_fc

                edge_st_c: List[Stroke] = []
                if int(np.sum(fill_m)) >= 12:
                    w_st = _fill_mask_concentric_spirals(
                        fill_m, dx=0, dy=0, brush_step=fine_step_w, min_area=12, max_spiral_len=650.0
                    )
                    for wst in w_st:
                        sc = [
                            (
                                max(dx, min(dx + dw - 1, dx + int(round(wx * sx_c)))),
                                max(dy, min(dy + dh - 1, dy + int(round(wy * sy_c)))),
                            )
                            for wx, wy in wst
                        ]
                        if sc and (len(sc) == 1 or _stroke_length(sc) >= 5.0):
                            edge_st_c.append(sc)

                # Smooth simplified polygon outline on significant cel borders (turns stairs into curves!)
                cnts, _ = cv2.findContours(fill_m.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                for cnt in cnts:
                    if cv2.arcLength(cnt, True) < 34.0 or cv2.contourArea(cnt) < 42.0:
                        continue
                    approx = cv2.approxPolyDP(cnt, epsilon=1.7, closed=True).reshape(-1, 2)
                    if len(approx) < 3:
                        continue
                    sc = []
                    for wx, wy in approx:
                        pt = (
                            max(dx, min(dx + dw - 1, dx + int(round(float(wx) * sx_c)))),
                            max(dy, min(dy + dh - 1, dy + int(round(float(wy) * sy_c)))),
                        )
                        if not sc or abs(pt[0] - sc[-1][0]) + abs(pt[1] - sc[-1][1]) >= 2:
                            sc.append(pt)
                    if len(sc) >= 2:
                        sc.append(sc[0])
                        edge_st_c.append(sc)

                if edge_st_c:
                    rgb_c: RGB = (int(pal_rgb[ci][0]), int(pal_rgb[ci][1]), int(pal_rgb[ci][2]))
                    cel_edge_layers.append(
                        ColorLayer(
                            rgb=rgb_c,
                            hex_code=rgb_to_hex(rgb_c),
                            swatch_xy=swatch_coords[ci],
                            strokes=_sort_strokes_nearest(edge_st_c),
                            brush_level=0.06 if use_multi_brush else None,
                            brush_px=fine_cel_px,
                            opacity=1.0,
                            tool="brush",
                            smooth_spline=True,
                        )
                    )
                    blend_strokes_on_array(preview_f32, edge_st_c, rgb_c, dx, dy, width_px=int(round(fine_cel_px)), opacity=1.0)

                if progress_cb:
                    pct = 24.0 + ((idx_ci + 1) / max(1, len(active_cel_cis))) * 28.0
                    progress_cb(pct, f"🖋️ Galeri Pro [{style_tr}]: Temiz renk blokları ({idx_ci + 1}/{len(active_cel_cis)})...")

            if cel_edge_layers:
                layers.extend(cel_edge_layers)
            _sync_work_from_preview(emit_live=True)

            # 3. Soft Translucent Blush / Hair Sheen / Lighting Glaze (Opaklık 34%)
            if use_opacity_glaze and not _cancelled():
                _run_glaze_flow_stage(
                    "Allık & Saç Işığı (Opaklık)",
                    r_norm=0.0082,
                    brush_lvl=0.22,
                    opacity=0.34,
                    max_colors=22,
                    strokes_per_round=68,
                    rounds=2,
                    len_frac=0.16,
                    min_stroke_px_w=3.5,
                    min_mean_gain=0.85,
                    flow_scale="mid",
                    pct_lo=54.0,
                    pct_hi=68.0,
                    edge_stop_thr=0.60,
                    err_floor=4.2,
                )

        # 4. Crisp Fine Color Accents (GPU 16x16 + Flow — eyes, gems, hair sheen, armor bevels — Opaklık 100%, 3px)
        _run_neural_glaze_tier(
            g_div=16, use_shift=False, r_norm=0.0030, brush_lvl=0.06, opacity=1.0,
            min_patch_de=6.0, min_mean_gain=1.10, max_active_patches=220, max_c_cap=min(k_pal, 36),
        )
        _run_glaze_flow_stage(
            "Göz & İnce Vurgu Detayları",
            r_norm=0.0025,
            brush_lvl=0.05,
            opacity=1.0,
            max_colors=min(k_pal, 26),
            strokes_per_round=76,
            rounds=2,
            len_frac=0.06,
            min_stroke_px_w=1.8,
            min_mean_gain=1.45,
            flow_scale="fine",
            pct_lo=70.0,
            pct_hi=84.0,
            edge_stop_thr=0.58,
            err_floor=6.0,
        )

        # 5. Signature Single-Centerline Vector Dark Ink Lineart ON TOP (Zelda style — ZERO jitter!)
        if not _cancelled():
            if progress_cb:
                progress_cb(86.0, f"🖋️ Galeri Pro [{style_tr}]: Akıcı vektör kontur (Lineart) çekiliyor...")
            ink_strokes, ink_rgb = _extract_clean_vector_lineart(
                work_rgb_u8,
                fg_mask=fg_work,
                dx=dx,
                dy=dy,
                scale_x=scale_x,
                scale_y=scale_y,
                min_chain_len=7,
                simplify_eps=1.30,
                max_strokes=260,
            )
            if ink_strokes:
                if mode == "palette" and palette_swatches:
                    darkest = min(
                        palette_swatches,
                        key=lambda s: 0.299 * s.rgb[0] + 0.587 * s.rgb[1] + 0.114 * s.rgb[2],
                    )
                    ink_rgb = darkest.rgb
                    ink_sw: Optional[Point] = (darkest.x, darkest.y)
                else:
                    ink_sw = None
                ink_px = max(2.0, min(3.0, round(min_dim_c * 0.0032)))
                _commit_layer(
                    ink_strokes,
                    c_idx=0,
                    brush_px=ink_px,
                    brush_lvl=0.03,
                    opacity=1.0,
                    is_outline=True,
                    smooth_spline=True,
                    rgb_override=ink_rgb,
                    swatch_override=ink_sw,
                )
                _sync_work_from_preview(emit_live=True)

    # =========================================================================
    # FINAL SEALER + OPTIONAL SURGICAL 1PX EYE CATCHLIGHTS + OPTIONAL INK OUTLINE
    # =========================================================================
    preview_img = Image.fromarray(np.clip(np.rint(preview_f32), 0, 255).astype(np.uint8))

    # Zero-gap white hole sealer (strictly unpainted raw white holes inside foreground)
    if not _cancelled():
        prev_u8_chk = np.array(preview_img, dtype=np.uint8)
        raw_holes = fg_hi & (np.min(prev_u8_chk, axis=2) >= 253) & (np.min(rgb_full_hi, axis=2) < 238)
        if int(np.sum(raw_holes)) >= 20:
            idx_h = _quantize_to_palette(rgb_full_hi[raw_holes].reshape(1, -1, 3), pal_rgb, dither=False).reshape(-1)
            idx_full_h = np.full((dh, dw), -1, dtype=np.int32)
            idx_full_h[raw_holes] = idx_h
            h_cnts = np.bincount(idx_h, minlength=k_pal)
            gap_w = max(min_smooth_px, 4.0)
            for ci in np.argsort(-h_cnts).tolist()[:10]:
                if int(h_cnts[ci]) < 6 or (no_white_color and ci in white_pal_set):
                    continue
                g_st = _fill_mask_concentric_spirals(
                    idx_full_h == ci, dx=dx, dy=dy, brush_step=2, min_area=3, max_spiral_len=240.0
                )
                if g_st:
                    _commit_layer(g_st, ci, gap_w, 0.06, opacity=1.0, smooth_spline=False)
            preview_img = Image.fromarray(np.clip(np.rint(preview_f32), 0, 255).astype(np.uint8))

    # Optional crisp dark outline if user explicitly ticked `add_outline` in Glaze mode
    if add_outline and resolved_style == "glaze" and not _cancelled():
        ink_st, ink_rgb = _extract_clean_vector_lineart(
            work_rgb_u8, fg_mask=fg_work, dx=dx, dy=dy, scale_x=scale_x, scale_y=scale_y, max_strokes=160
        )
        if ink_st:
            _commit_layer(
                ink_st, c_idx=0, brush_px=2.0, brush_lvl=0.03, opacity=1.0,
                is_outline=True, smooth_spline=True, rgb_override=ink_rgb, swatch_override=None,
            )
            preview_img = Image.fromarray(np.clip(np.rint(preview_f32), 0, 255).astype(np.uint8))

    # Full-res verified 2px precision pass (glaze/cel modes; Ultra Hiper-Detay already ran Stage 4 1:1 micro-vectors!)
    face_hi = cv2.resize(face_w, (dw, dh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    if (not is_ultra) and not _cancelled():
        if progress_cb:
            progress_cb(95.5, f"✨ Galeri Pro [{style_tr}]: Yüz, göz, kirpik, burun & ince doku 2px netleştirme...")
        preview_img, _ = run_precision_feature_linework_pass(
            preview=preview_img,
            rgb_full_hi=rgb_full_hi,
            pal_rgb=pal_rgb,
            swatch_coords=swatch_coords,
            fg_mask=fg_hi,
            dx=dx,
            dy=dy,
            target_layers=layers,
            white_pal_set=white_pal_set,
            no_white_color=no_white_color,
            use_multi_brush=use_multi_brush,
            max_dark_strokes=300 if resolved_style == "glaze" else 220,
            max_bright_strokes=120,
            cancel_check=cancel_check,
            face_boost_hi=face_hi,
            max_soft_strokes=340 if resolved_style == "glaze" else 220,
        )

    # Mandatory-only surgical 1px eye/catchlight finisher (skipped cleanly if `not allow_1px` or in Ultra mode!)
    if (not is_ultra) and use_multi_brush and allow_1px and not _cancelled():
        if progress_cb:
            progress_cb(96.0, f"✨ Galeri Pro [{style_tr}]: Zorunlu ince göz/parıltı netleştirmesi...")
        preview_img, _ = run_selective_1px_hd_pass(
            resized=resized,
            preview=preview_img,
            rgb_full_hi=rgb_full_hi,
            pal_rgb=pal_rgb,
            swatch_coords=swatch_coords,
            fg_mask=fg_hi,
            dx=dx,
            dy=dy,
            target_layers=layers,
            white_pal_set=white_pal_set,
            bg_halo_mask=bg_halo_hi,
            face_boost_hi=face_hi,
            no_white_color=no_white_color,
            roblox_mode=roblox_mode,
            allow_1px=allow_1px,
            max_hd_colors=6,
            cancel_check=cancel_check,
        )

    total_strokes = sum(len(l.strokes) for l in layers)
    total_points = sum(l.point_count for l in layers)
    est = _estimate_human_duration(
        layers,
        point_delay=point_delay,
        stroke_delay=stroke_delay,
        roblox_mode=roblox_mode,
        mode=mode,
    )
    sim = compute_similarity_score(resized, preview_img, mode="color")

    if progress_cb:
        progress_cb(
            100.0,
            f"✅ Galeri Pro [{style_tr}] hazır! Benzerlik %{sim:.1f} • {len(layers)} katman • {total_strokes} akıcı darbe",
        )

    plan = DrawPlan(
        layers=layers,
        preview_image=preview_img,
        canvas_rect=canvas_rect,
        draw_bounds=bounds,
        total_strokes=total_strokes,
        total_points=total_points,
        estimated_seconds=est,
        mode=mode,
        similarity_score=sim,
    )
    lasso_tag = " + Lasso" if enable_lasso else ""
    setattr(plan, "gallery_style", f"{style_tr}{lasso_tag}")
    setattr(plan, "ultra_detail", is_ultra)
    return plan
