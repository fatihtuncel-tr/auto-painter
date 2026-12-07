"""
Image processing and stroke planning engine for AutoPainter Studio.
Supports:
  1. Fast Outline / Lineart Mode (open 1-px edge-chain tracing -> single-pass polylines, no double retracing)
  2. Auto Palette Mode (full horizontal resolution + CIELAB matching + optional dithering + optional dark outline)
  3. Auto HEX Mode (K-Means optimal colors in CIELAB -> sharp horizontal brush strokes or pixel grid)
  4. Color Layer Mode (K-Means optimal colors -> manual color swap per layer, fast strokes)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw


RGB = Tuple[int, int, int]
Point = Tuple[int, int]
Stroke = List[Point]


@dataclass
class PaletteSwatch:
    x: int
    y: int
    rgb: RGB

    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "rgb": list(self.rgb)}

    @staticmethod
    def from_dict(d: dict) -> "PaletteSwatch":
        r, g, b = d["rgb"]
        return PaletteSwatch(x=int(d["x"]), y=int(d["y"]), rgb=(int(r), int(g), int(b)))


@dataclass
class ColorLayer:
    rgb: RGB
    hex_code: str
    swatch_xy: Optional[Point]  # None for outline / HEX / manual layer mode
    strokes: List[Stroke] = field(default_factory=list)
    is_outline: bool = False
    is_detail: bool = False  # True for 1px HD facial/detail finishing layers (pixel-exact drawing)
    brush_level: Optional[float] = None  # 0.0 (thin) .. 1.0 (thick), None = fixed brush
    brush_px: Optional[float] = None     # Exact target brush diameter in pixels on canvas
    opacity: float = 1.0                 # 0.15 .. 1.0 (1.0 = opaque, <1.0 = translucent glazing)
    tool: str = "brush"                  # "brush" | "smudge" | "lasso"
    smooth_spline: bool = False          # True -> zero-jitter centripetal Catmull-Rom spline in win_input

    @property
    def point_count(self) -> int:
        return sum(len(s) for s in self.strokes)


@dataclass
class DrawPlan:
    layers: List[ColorLayer]
    preview_image: Image.Image
    canvas_rect: Tuple[int, int, int, int]  # (x, y, w, h)
    draw_bounds: Tuple[int, int, int, int]  # fitted sub-rect inside canvas (x, y, w, h)
    total_strokes: int
    total_points: int
    estimated_seconds: float
    mode: str
    similarity_score: float = 0.0
    hd_detail_applied: bool = False


def rgb_to_hex(rgb: RGB) -> str:
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def flatten_image_to_rgb(img: Image.Image) -> Image.Image:
    """
    Composite ANY transparent image (RGBA, LA, PA, RGBa, or indexed P/L/RGB with `transparency`)
    cleanly onto pure white (255, 255, 255) so hidden matte/chroma colors under transparent pixels
    NEVER leak through!
    """
    has_alpha = (
        img.mode in ("RGBA", "LA", "PA", "RGBa")
        or "transparency" in img.info
    )
    if has_alpha:
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    return img.convert("RGB")


FIT_MODE_OPTIONS: List[Tuple[str, str]] = [
    ("fit", "Oranı Koru (Ortala)"),
    ("cover", "Tam Tuval — Akıllı Kırp (Yüz Odaklı)"),
    ("ambient", "Tam Tuval — Kenarları Genişlet (Yumuşak Fon)"),
    ("stretch", "Tam Tuval — Esnet (Stretch)"),
]

_HAAR_CASCADE_CACHE: dict[str, Optional[object]] = {}


def _get_haar_cascade(xml_name: str = "haarcascade_frontalface_default.xml"):
    """Load and cache any OpenCV Haar cascade XML once per session (zero repeated disk I/O)."""
    if xml_name not in _HAAR_CASCADE_CACHE:
        try:
            cas_path = os.path.join(cv2.data.haarcascades, xml_name)
            if os.path.isfile(cas_path):
                cas = cv2.CascadeClassifier(cas_path)
                _HAAR_CASCADE_CACHE[xml_name] = cas if not cas.empty() else None
            else:
                _HAAR_CASCADE_CACHE[xml_name] = None
        except Exception:
            _HAAR_CASCADE_CACHE[xml_name] = None
    return _HAAR_CASCADE_CACHE[xml_name]


def _get_face_cascade():
    return _get_haar_cascade("haarcascade_frontalface_default.xml")


def draw_strokes_on_preview(
    draw_ctx: ImageDraw.ImageDraw,
    strokes: Sequence[Stroke],
    rgb_col: RGB,
    dx: int,
    dy: int,
    width_px: int,
) -> None:
    """Shared exact round-endcap stroke rasterizer for preview images across all engines."""
    w_eff = max(1, int(width_px))
    r0 = (w_eff - 1) // 2
    r1 = w_eff // 2
    for st in strokes:
        if not st:
            continue
        pts = [(px - dx, py - dy) for (px, py) in st]
        if len(pts) == 1:
            cx_p, cy_p = pts[0]
            if w_eff <= 1:
                draw_ctx.point((cx_p, cy_p), fill=rgb_col)
            else:
                draw_ctx.ellipse((cx_p - r0, cy_p - r0, cx_p + r1, cy_p + r1), fill=rgb_col)
        else:
            if w_eff <= 1:
                draw_ctx.line(pts, fill=rgb_col, width=1)
            else:
                draw_ctx.line(pts, fill=rgb_col, width=w_eff, joint="curve")
                for ex, ey in (pts[0], pts[-1]):
                    draw_ctx.ellipse((ex - r0, ey - r0, ex + r1, ey + r1), fill=rgb_col)


def blend_strokes_on_array(
    canvas_f32: np.ndarray,
    strokes: Sequence[Stroke],
    rgb_col: RGB,
    dx: int,
    dy: int,
    width_px: int,
    opacity: float = 1.0,
) -> None:
    """
    Exact per-stroke alpha-compositing on float32 RGB canvas `(H, W, 3)` in [0..255].
    Rasterizes each individual stroke into a tight local binary mask BEFORE blending so
    round endcaps NEVER double-darken over the line segment (matches Roblox Opaklık 1:1!).
    """
    h, w = canvas_f32.shape[:2]
    w_eff = max(1, int(round(width_px)))
    rad = max(1, w_eff // 2)
    alpha = float(max(0.05, min(1.0, opacity)))
    inv_a = 1.0 - alpha
    col_f = np.array(rgb_col, dtype=np.float32)

    for st in strokes:
        if not st:
            continue
        pts = np.array([(int(px - dx), int(py - dy)) for (px, py) in st], dtype=np.int32)
        x0 = max(0, int(pts[:, 0].min()) - rad - 1)
        y0 = max(0, int(pts[:, 1].min()) - rad - 1)
        x1 = min(w, int(pts[:, 0].max()) + rad + 2)
        y1 = min(h, int(pts[:, 1].max()) + rad + 2)
        if x1 <= x0 or y1 <= y0:
            continue

        loc_m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        loc_pts = pts.copy()
        loc_pts[:, 0] -= x0
        loc_pts[:, 1] -= y0
        if len(loc_pts) == 1:
            if w_eff <= 1:
                loc_m[int(loc_pts[0, 1]), int(loc_pts[0, 0])] = 255
            else:
                cv2.circle(loc_m, (int(loc_pts[0, 0]), int(loc_pts[0, 1])), rad, 255, -1, lineType=cv2.LINE_8)
        else:
            cv2.polylines(loc_m, [loc_pts.reshape(-1, 1, 2)], False, 255, thickness=w_eff, lineType=cv2.LINE_8)
            if w_eff >= 2:
                cv2.circle(loc_m, (int(loc_pts[0, 0]), int(loc_pts[0, 1])), rad, 255, -1, lineType=cv2.LINE_8)
                cv2.circle(loc_m, (int(loc_pts[-1, 0]), int(loc_pts[-1, 1])), rad, 255, -1, lineType=cv2.LINE_8)

        m_bool = loc_m > 0
        patch = canvas_f32[y0:y1, x0:x1]
        if alpha >= 0.995:
            patch[m_bool] = col_f
        else:
            patch[m_bool] = patch[m_bool] * inv_a + col_f * alpha


def blend_lasso_polygons_on_array(
    canvas_f32: np.ndarray,
    polygons: Sequence[Stroke],
    rgb_col: RGB,
    dx: int,
    dy: int,
    opacity: float = 1.0,
) -> None:
    """
    Exact filled-polygon alpha-compositing on float32 RGB canvas `(H, W, 3)` in [0..255],
    matching Roblox `LASSO` (Lasso Fill) + `Opaklık` 1:1 with razor-sharp edges and zero spillover!
    """
    h, w = canvas_f32.shape[:2]
    alpha = float(max(0.05, min(1.0, opacity)))
    inv_a = 1.0 - alpha
    col_f = np.array(rgb_col, dtype=np.float32)

    for poly in polygons:
        if len(poly) < 3:
            continue
        pts = np.array([(int(px - dx), int(py - dy)) for (px, py) in poly], dtype=np.int32)
        x0 = max(0, int(pts[:, 0].min()))
        y0 = max(0, int(pts[:, 1].min()))
        x1 = min(w, int(pts[:, 0].max()) + 1)
        y1 = min(h, int(pts[:, 1].max()) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        loc_m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        loc_pts = pts.copy()
        loc_pts[:, 0] -= x0
        loc_pts[:, 1] -= y0
        cv2.fillPoly(loc_m, [loc_pts.reshape(-1, 2)], 255, lineType=cv2.LINE_8)
        m_bool = loc_m > 0
        patch = canvas_f32[y0:y1, x0:x1]
        if alpha >= 0.995:
            patch[m_bool] = col_f
        else:
            patch[m_bool] = patch[m_bool] * inv_a + col_f * alpha


def _find_smart_focal_point(rgb_np: np.ndarray) -> Tuple[float, float]:
    """
    Locate the visual subject center (fx, fy) in [0..1] for distortion-free smart cover cropping.
    Tries upright + 90°/270° OpenCV Haar face detection first (catches tilted portraits too!),
    then falls back to edge + border-contrast saliency centroid.
    """
    ih, iw = rgb_np.shape[:2]
    if iw <= 1 or ih <= 1:
        return 0.5, 0.5

    scale = min(1.0, 260.0 / float(max(iw, ih)))
    tw = max(24, int(round(iw * scale)))
    th = max(24, int(round(ih * scale)))
    small = cv2.resize(rgb_np, (tw, th), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb_np
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    gray_eq = cv2.equalizeHist(gray)

    cas = _get_face_cascade()
    if cas is not None:
        min_sz = max(18, int(round(min(tw, th) * 0.12)))

        def _detect_weighted(g_img: np.ndarray):
            try:
                faces = cas.detectMultiScale(
                    g_img,
                    scaleFactor=1.10,
                    minNeighbors=4,
                    minSize=(min_sz, min_sz),
                )
            except Exception:
                return None
            if faces is None or len(faces) == 0:
                return None
            tot_w = 0.0
            sx = 0.0
            sy = 0.0
            for (fx, fy, fw, fh) in faces[:6]:
                area = float(fw * fh)
                sx += (fx + 0.50 * fw) * area
                # Slight upward bias keeps forehead/eyes comfortably inside frame
                sy += (fy + 0.42 * fh) * area
                tot_w += area
            return (sx / tot_w, sy / tot_w) if tot_w > 0 else None

        hit0 = _detect_weighted(gray_eq)
        if hit0 is not None:
            return (
                max(0.05, min(0.95, hit0[0] / float(tw))),
                max(0.05, min(0.95, hit0[1] / float(th))),
            )

        # Also check 90° CW and 90° CCW for sideways/tilted portraits!
        g_cw = cv2.rotate(gray_eq, cv2.ROTATE_90_CLOCKWISE)
        hit_cw = _detect_weighted(g_cw)
        if hit_cw is not None:
            orig_x = hit_cw[1]
            orig_y = (th - 1.0) - hit_cw[0]
            return (
                max(0.05, min(0.95, orig_x / float(tw))),
                max(0.05, min(0.95, orig_y / float(th))),
            )

        g_ccw = cv2.rotate(gray_eq, cv2.ROTATE_90_COUNTERCLOCKWISE)
        hit_ccw = _detect_weighted(g_ccw)
        if hit_ccw is not None:
            orig_x = (tw - 1.0) - hit_ccw[1]
            orig_y = hit_ccw[0]
            return (
                max(0.05, min(0.95, orig_x / float(tw))),
                max(0.05, min(0.95, orig_y / float(th))),
            )

    # Fallback: Sobel detail energy + color contrast vs border median, mildly center-weighted
    gf = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0.8)
    gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.hypot(gx, gy)
    edge_norm = edge_mag / (float(np.percentile(edge_mag, 98.0)) + 1e-4)

    border_px = np.concatenate(
        [small[:2, :, :].reshape(-1, 3), small[-2:, :, :].reshape(-1, 3),
         small[:, :2, :].reshape(-1, 3), small[:, -2:, :].reshape(-1, 3)],
        axis=0,
    )
    bg_med = np.median(border_px.astype(np.float32), axis=0).reshape(1, 1, 3)
    col_diff = np.mean(np.abs(small.astype(np.float32) - bg_med), axis=2) / 128.0

    yy, xx = np.mgrid[0:th, 0:tw].astype(np.float32)
    nx = (xx + 0.5) / float(tw) - 0.5
    ny = (yy + 0.5) / float(th) - 0.5
    center_w = 0.45 + 0.55 * np.exp(-2.8 * (nx * nx + ny * ny))

    sal = np.clip(0.65 * edge_norm + 0.35 * col_diff, 0.0, 2.0) * center_w
    thr = float(np.percentile(sal, 78.0))
    sal_top = np.where(sal >= thr, sal, 0.0)
    tot = float(np.sum(sal_top))
    if tot <= 1e-5:
        return 0.5, 0.5
    cx_n = float(np.sum(sal_top * ((xx + 0.5) / float(tw))) / tot)
    cy_n = float(np.sum(sal_top * ((yy + 0.5) / float(th))) / tot)
    return max(0.10, min(0.90, cx_n)), max(0.10, min(0.90, cy_n))


def prepare_image_for_canvas(
    img: Image.Image,
    canvas_rect: Tuple[int, int, int, int],
    fit_mode: str = "fit",
    padding_px: int = 4,
) -> Image.Image:
    """
    Adapt `img` cleanly to `canvas_rect` according to `fit_mode` WITHOUT stretching/degrading quality:
      - "fit": untouched original (centered inside canvas with original aspect ratio).
      - "stretch": untouched original (downstream fit_image_to_canvas stretches when keep_aspect=False).
      - "cover": smart face/subject-centered full-resolution crop matching exact canvas aspect (0 distortion!).
      - "ambient": keeps 100% of original image uncropped & undistorted in the center while expanding empty
        side/top-bottom bands with a silky color-matched blurred backdrop and feathered seam!
    """
    if fit_mode not in ("cover", "ambient"):
        return img

    _cx, _cy, cw, ch = canvas_rect
    avail_w = max(8, int(cw) - 2 * padding_px)
    avail_h = max(8, int(ch) - 2 * padding_px)
    rgb_img = flatten_image_to_rgb(img)
    iw, ih = rgb_img.size
    if iw <= 1 or ih <= 1:
        return rgb_img

    target_ar = avail_w / float(avail_h)
    src_ar = iw / float(ih)
    if abs(src_ar - target_ar) / max(1e-4, target_ar) <= 0.015:
        return rgb_img

    if fit_mode == "cover":
        if src_ar > target_ar:
            crop_h = ih
            crop_w = max(4, min(iw, int(round(ih * target_ar))))
        else:
            crop_w = iw
            crop_h = max(4, min(ih, int(round(iw / target_ar))))

        fx, fy = _find_smart_focal_point(np.array(rgb_img, dtype=np.uint8))
        x0 = max(0, min(iw - crop_w, int(round(fx * iw - crop_w * 0.5))))
        y0 = max(0, min(ih - crop_h, int(round(fy * ih - crop_h * 0.5))))
        return rgb_img.crop((x0, y0, x0 + crop_w, y0 + crop_h))

    # fit_mode == "ambient": uncropped crisp center + velvety color-matched blurred edge expansion
    bg_scale = max(avail_w / float(iw), avail_h / float(ih))
    # Fast high-radius blur via 1/4-scale Gaussian (<8ms even on 1400px canvases, zero ringing!)
    q_w = max(32, avail_w // 4)
    q_h = max(32, avail_h // 4)
    bg_crop_w = max(4, min(iw, int(round(avail_w / bg_scale))))
    bg_crop_h = max(4, min(ih, int(round(avail_h / bg_scale))))
    bx0 = max(0, (iw - bg_crop_w) // 2)
    by0 = max(0, (ih - bg_crop_h) // 2)
    bg_src = rgb_img.crop((bx0, by0, bx0 + bg_crop_w, by0 + bg_crop_h)).resize(
        (q_w, q_h), Image.Resampling.BILINEAR
    )
    bg_small = np.array(bg_src, dtype=np.float32)
    sigma_q = max(3.5, min(q_w, q_h) * 0.065)
    bg_blur_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=sigma_q, sigmaY=sigma_q)
    bg_full = cv2.resize(bg_blur_small, (avail_w, avail_h), interpolation=cv2.INTER_CUBIC)
    bg_full = np.clip(bg_full * 0.95, 0.0, 255.0)

    fg_scale = min(avail_w / float(iw), avail_h / float(ih))
    fg_w = max(4, min(avail_w, int(round(iw * fg_scale))))
    fg_h = max(4, min(avail_h, int(round(ih * fg_scale))))
    fg_np = np.array(rgb_img.resize((fg_w, fg_h), Image.Resampling.LANCZOS), dtype=np.float32)

    ox = (avail_w - fg_w) // 2
    oy = (avail_h - fg_h) // 2
    alpha = np.ones((fg_h, fg_w), dtype=np.float32)
    feather = max(6, min(22, int(round(min(fg_w, fg_h) * 0.032))))
    if ox > 0 and fg_w > 2 * feather + 2:
        ramp_x = np.linspace(0.0, 1.0, feather, dtype=np.float32)
        ramp_x = ramp_x * ramp_x * (3.0 - 2.0 * ramp_x)  # smoothstep
        alpha[:, :feather] *= ramp_x[None, :]
        alpha[:, -feather:] *= ramp_x[::-1][None, :]
    if oy > 0 and fg_h > 2 * feather + 2:
        ramp_y = np.linspace(0.0, 1.0, feather, dtype=np.float32)
        ramp_y = ramp_y * ramp_y * (3.0 - 2.0 * ramp_y)
        alpha[:feather, :] *= ramp_y[:, None]
        alpha[-feather:, :] *= ramp_y[::-1][:, None]

    roi = bg_full[oy : oy + fg_h, ox : ox + fg_w]
    blended = fg_np * alpha[:, :, None] + roi * (1.0 - alpha[:, :, None])
    bg_full[oy : oy + fg_h, ox : ox + fg_w] = blended
    return Image.fromarray(np.clip(np.round(bg_full), 0, 255).astype(np.uint8), mode="RGB")


def fit_image_to_canvas(
    img: Image.Image,
    canvas_rect: Tuple[int, int, int, int],
    keep_aspect: bool = True,
    padding_px: int = 4,
) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    """Resize RGB image to fit cleanly inside canvas_rect and return (resized_img, (dx, dy, dw, dh))."""
    cx, cy, cw, ch = canvas_rect
    avail_w = max(8, cw - 2 * padding_px)
    avail_h = max(8, ch - 2 * padding_px)

    rgb_img = flatten_image_to_rgb(img)

    iw, ih = rgb_img.size
    if keep_aspect:
        scale = min(avail_w / max(1, iw), avail_h / max(1, ih))
        dw = max(4, int(round(iw * scale)))
        dh = max(4, int(round(ih * scale)))
    else:
        dw, dh = avail_w, avail_h

    dx = cx + (cw - dw) // 2
    dy = cy + (ch - dh) // 2
    resized = rgb_img.resize((dw, dh), Image.Resampling.LANCZOS)
    return resized, (dx, dy, dw, dh)


def _sort_strokes_nearest(strokes: List[Stroke]) -> List[Stroke]:
    """Greedy nearest-neighbor stroke ordering (also reverses strokes when closer)."""
    if len(strokes) <= 2:
        return strokes

    remaining = list(strokes)
    ordered: List[Stroke] = [remaining.pop(0)]
    while remaining:
        lx, ly = ordered[-1][-1]
        best_idx = 0
        best_dist = float("inf")
        best_rev = False

        scan_limit = len(remaining) if len(remaining) <= 400 else 300
        for idx in range(scan_limit):
            st = remaining[idx]
            d_start = (st[0][0] - lx) ** 2 + (st[0][1] - ly) ** 2
            if d_start < best_dist:
                best_dist = d_start
                best_idx = idx
                best_rev = False
            if len(st) > 1:
                d_end = (st[-1][0] - lx) ** 2 + (st[-1][1] - ly) ** 2
                if d_end < best_dist:
                    best_dist = d_end
                    best_idx = idx
                    best_rev = True

        nxt = remaining.pop(best_idx)
        if best_rev:
            nxt = list(reversed(nxt))
        ordered.append(nxt)
    return ordered


def _estimate_duration(
    layers: List[ColorLayer],
    point_delay: float,
    stroke_delay: float,
    roblox_mode: bool,
    mode: str,
) -> float:
    """Physics-calibrated wall-clock estimator mirroring win_input.py draw_polyline & color/brush switches."""
    total = 0.0
    if mode == "palette":
        color_switch_cost = 0.28 if roblox_mode else 0.10
    elif mode == "wheel":
        color_switch_cost = 0.70 if roblox_mode else 0.64
    elif mode == "hex":
        color_switch_cost = 1.45 if roblox_mode else 0.85
    elif mode == "layers":
        color_switch_cost = 2.0
    else:
        color_switch_cost = 0.0

    brush_switch_cost = 0.75 if roblox_mode else 0.20

    if roblox_mode:
        wake = 2.0 * max(0.0045, point_delay * 1.8) + max(0.0025, point_delay * 1.0)
        post_down = min(0.028, max(0.018, point_delay * 5.2))
        end_settle = min(0.022, max(0.012, point_delay * 4.0))
        post_up = (
            max(0.005, stroke_delay * 0.35)
            + max(0.0022, point_delay * 0.85)
            + max(0.006, stroke_delay * 0.45)
        )
        min_drag = min(0.034, max(0.022, point_delay * 6.5))
        dot_hold = 2.0 * max(0.009, point_delay * 2.5) + max(0.004, point_delay * 1.4)
        seg_lim_2 = 32 if point_delay >= 0.005 else (44 if point_delay >= 0.003 else 56)
        seg_lim_m = 14 if point_delay >= 0.005 else 18
        step_wait = max(0.0025, point_delay)
        fixed_stroke = wake + post_down + end_settle + post_up + 0.0020
        same_hex_hover = 0.081 if mode == "hex" else 0.0
    else:
        pre_down = max(0.0012, min(0.004, point_delay * 0.9))
        post_down = max(0.0018, min(0.005, point_delay * 1.2))
        end_settle = max(0.0015, min(0.004, point_delay * 0.9))
        post_up = stroke_delay
        min_drag = 0.0
        dot_hold = max(0.0025, point_delay * 1.2)
        seg_lim_2 = 140
        seg_lim_m = 60
        step_wait = max(0.0008, point_delay * 0.65)
        fixed_stroke = pre_down + post_down + end_settle + post_up + 0.0015
        same_hex_hover = 0.0

    last_hex: Optional[str] = None
    last_brush: Optional[float] = None

    for layer in layers:
        if not layer.strokes:
            continue
        b_cur = layer.brush_px if layer.brush_px is not None else layer.brush_level
        if b_cur is not None and (last_brush is None or abs(float(b_cur) - last_brush) >= 0.5):
            total += brush_switch_cost
            last_brush = float(b_cur)
        if mode == "hex":
            if layer.hex_code != last_hex:
                total += color_switch_cost
                last_hex = layer.hex_code
            else:
                total += same_hex_hover
        else:
            total += color_switch_cost

        for st in layer.strokes:
            n_raw = len(st)
            if n_raw == 1:
                total += (wake + dot_hold + post_up + 0.0020) if roblox_mode else (pre_down + dot_hold + post_up + 0.0015)
            else:
                seg_lim = seg_lim_2 if n_raw == 2 else seg_lim_m
                loop_t = 0.0
                for i in range(1, n_raw):
                    dist = math.hypot(st[i][0] - st[i - 1][0], st[i][1] - st[i - 1][1])
                    if dist > seg_lim or (roblox_mode and n_raw == 2 and dist >= 3.0):
                        steps = max(2, int(math.ceil(dist / max(6.0, seg_lim))))
                        loop_t += steps * step_wait
                    else:
                        loop_t += step_wait if roblox_mode else point_delay
                total += fixed_stroke + max(min_drag, loop_t)
    if total > 0.0 and mode != "outline":
        total += 6.0 if roblox_mode else 3.0
    return max(0.5, total)


# --- Single-Pass Open Edge-Chain Tracer (No Double-Back Retracing!) ---
_NEIGHBORS_8 = (
    (0, 1),
    (1, 0),
    (0, -1),
    (-1, 0),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
)


def _trace_open_edge_chains(
    edges: np.ndarray,
    dx: int,
    dy: int,
    min_chain_len: int = 5,
    simplify_eps: float = 1.4,
) -> List[Stroke]:
    """
    Trace 1-pixel edge chains cleanly without closed-loop retracing.
    Each line is drawn ONCE from end to end.
    """
    h, w = edges.shape
    rem = (edges > 0).copy()
    if not np.any(rem):
        return []

    # Compute 8-neighbor degree using fast padded array sum
    pad = np.pad(rem.astype(np.uint8), 1, mode="constant", constant_values=0)
    deg = (
        pad[0:h, 0:w]
        + pad[0:h, 1 : w + 1]
        + pad[0:h, 2 : w + 2]
        + pad[1 : h + 1, 0:w]
        + pad[1 : h + 1, 2 : w + 2]
        + pad[2 : h + 2, 0:w]
        + pad[2 : h + 2, 1 : w + 1]
        + pad[2 : h + 2, 2 : w + 2]
    )

    # Start from endpoints (degree == 1) first so open curves trace end-to-end cleanly
    endpoints = np.argwhere(rem & (deg == 1))
    others = np.argwhere(rem & (deg != 1))
    starts = np.vstack((endpoints, others)) if len(endpoints) and len(others) else (endpoints if len(endpoints) else others)

    def _walk(sy: int, sx: int) -> List[Tuple[int, int]]:
        chain: List[Tuple[int, int]] = []
        cy, cx = sy, sx
        while True:
            found = False
            for oy, ox in _NEIGHBORS_8:
                ny, nx = cy + oy, cx + ox
                if 0 <= ny < h and 0 <= nx < w and rem[ny, nx]:
                    rem[ny, nx] = False
                    chain.append((nx, ny))
                    cy, cx = ny, nx
                    found = True
                    break
            if not found:
                break
        return chain

    strokes: List[Stroke] = []
    eps = max(0.6, float(simplify_eps))

    for sy, sx in starts:
        iy, ix = int(sy), int(sx)
        if not rem[iy, ix]:
            continue
        rem[iy, ix] = False
        forward = _walk(iy, ix)
        backward = _walk(iy, ix)
        full_pts = list(reversed(backward)) + [(ix, iy)] + forward
        if len(full_pts) < min_chain_len:
            continue

        cnt = np.array(full_pts, dtype=np.int32).reshape(-1, 1, 2)
        approx = cv2.approxPolyDP(cnt, epsilon=eps, closed=False)
        pts: Stroke = []
        for p in approx:
            px = dx + int(p[0][0])
            py = dy + int(p[0][1])
            if not pts or pts[-1] != (px, py):
                pts.append((px, py))
        if len(pts) >= 2:
            strokes.append(pts)

    return _sort_strokes_nearest(strokes)


def _diagonal_hatches(
    mask: np.ndarray,
    dx: int,
    dy: int,
    spacing: int,
    angle: int = 45,  # 45 | -45 | 26 | -26 | 0
    min_run: int = 4,
) -> List[Stroke]:
    """Generate clean 2-point angled or horizontal pencil hatch strokes inside `mask`."""
    h, w = mask.shape
    spacing = max(2, int(spacing))
    strokes: List[Stroke] = []

    def _emit_runs(xs: np.ndarray, ys: np.ndarray, flip: bool) -> None:
        line_vals = mask[ys, xs]
        if not np.any(line_vals):
            return
        padded = np.concatenate(([False], line_vals, [False]))
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:]) - 1
        seg_st: List[Stroke] = []
        for s, e in zip(starts, ends):
            if (int(e) - int(s) + 1) < min_run:
                continue
            seg_st.append([(dx + int(xs[s]), dy + int(ys[s])), (dx + int(xs[e]), dy + int(ys[e]))])
        if flip:
            seg_st = [list(reversed(st)) for st in reversed(seg_st)]
        strokes.extend(seg_st)

    if angle == 0:
        for idx, y in enumerate(range(0, h, spacing)):
            row = mask[y]
            if not np.any(row):
                continue
            padded = np.concatenate(([False], row, [False]))
            starts = np.flatnonzero(~padded[:-1] & padded[1:])
            ends = np.flatnonzero(padded[:-1] & ~padded[1:]) - 1
            row_st: List[Stroke] = []
            for s, e in zip(starts, ends):
                if (int(e) - int(s) + 1) < min_run:
                    continue
                row_st.append([(dx + int(s), dy + y), (dx + int(e), dy + y)])
            if idx % 2 == 1:
                row_st = [list(reversed(st)) for st in reversed(row_st)]
            strokes.extend(row_st)
        return strokes

    if angle == 45:
        for idx, k in enumerate(range(0, w + h - 1, spacing)):
            x_min = max(0, k - (h - 1))
            x_max = min(w - 1, k)
            if x_max - x_min + 1 < min_run:
                continue
            xs = np.arange(x_min, x_max + 1, dtype=np.int32)
            ys = k - xs
            _emit_runs(xs, ys, flip=(idx % 2 == 1))
        return strokes

    if angle == -45:
        for idx, k in enumerate(range(-(w - 1), h, spacing)):
            x_min = max(0, -k)
            x_max = min(w - 1, (h - 1) - k)
            if x_max - x_min + 1 < min_run:
                continue
            xs = np.arange(x_min, x_max + 1, dtype=np.int32)
            ys = xs + k
            _emit_runs(xs, ys, flip=(idx % 2 == 1))
        return strokes

    if angle == 26:
        # Shallow -26.5° artist hatch: 2*y + x = k -> y = (k - x) // 2
        step_k = max(3, int(round(spacing * 2.2)))
        max_k = (2 * (h - 1)) + (w - 1)
        for idx, k in enumerate(range(0, max_k + 1, step_k)):
            x_min = max(0, k - (2 * h - 1))
            x_max = min(w - 1, k)
            if x_max - x_min + 1 < min_run:
                continue
            xs = np.arange(x_min, x_max + 1, dtype=np.int32)
            ys = (k - xs) // 2
            _emit_runs(xs, ys, flip=(idx % 2 == 1))
        return strokes

    # angle == -26: shallow +26.5° artist hatch: 2*y - x = k -> y = (k + x) // 2
    step_k = max(3, int(round(spacing * 2.2)))
    for idx, k in enumerate(range(-(w - 1), 2 * h, step_k)):
        x_min = max(0, -k)
        x_max = min(w - 1, (2 * h - 1) - k)
        if x_max - x_min + 1 < min_run:
            continue
        xs = np.arange(x_min, x_max + 1, dtype=np.int32)
        ys = (k + xs) // 2
        _emit_runs(xs, ys, flip=(idx % 2 == 1))
    return strokes


def _extract_sketch_strokes(
    source_rgb: Image.Image,
    resized_rgb: Image.Image,
    dx: int,
    dy: int,
    detail_level: int = 68,
    simplify_eps: float = 1.1,
    min_chain_len: int = 4,
    ultra: bool = False,
) -> List[Stroke]:
    """
    Studio-quality graphite pencil sketch generator:
      1. Extracts crisp fine contours at 2x HD resolution directly from `source_rgb` using
         XDoG (Extended Difference of Gaussians) + Color-Dodge + Distance-Transform ridge thinning.
         Preserves eyes, eyelashes, lips, flowing hair strands, fingers, and delicate chains!
      2. Suppresses flat uniform border-connected studio walls so background stays clean white paper.
      3. Adds multi-angle graphite cross-hatching (3 levels in 'sketch', 5 velvety levels in 'ultra_sketch').
    """
    dw, dh = resized_rgb.size
    rgb_np = np.array(resized_rgb)
    gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY)

    # --- 1. 2x Super-Resolution XDoG + Color-Dodge Pencil Contours ---
    scale_up = 2.0 if max(dw, dh) < 900 else 1.0
    uw = max(8, int(round(dw * scale_up)))
    uh = max(8, int(round(dh * scale_up)))

    hd_rgb = flatten_image_to_rgb(source_rgb).resize((uw, uh), Image.Resampling.LANCZOS)

    hd_gray = cv2.cvtColor(np.array(hd_rgb), cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0 if ultra else 1.7, tileGridSize=(8, 8))
    hd_eq = clahe.apply(hd_gray)

    # XDoG captures delicate hair waves, eyelids, pupils, lip contours & chains cleanly
    g_f = hd_eq.astype(np.float32) / 255.0
    g1 = cv2.GaussianBlur(g_f, (0, 0), sigmaX=1.0 if ultra else 1.2)
    g2 = cv2.GaussianBlur(g_f, (0, 0), sigmaX=1.8 if ultra else 2.1)
    xdog = g1 - 0.985 * g2
    tau = max(0.0035, (0.020 if ultra else 0.024) - (detail_level / 100.0) * 0.0155)
    xdog_mask = (xdog < -tau).astype(np.uint8) * 255

    # Color-Dodge reinforces strong artistic pencil outlines
    inv = 255 - hd_eq
    sigma_d = max(5.0, min(16.0, min(uw, uh) / 42.0))
    blur_inv = cv2.GaussianBlur(inv, (0, 0), sigmaX=sigma_d)
    dodge = cv2.divide(hd_eq, np.maximum(1, 255 - blur_inv), scale=256)
    d_thresh = int(max(175, min(242, (186 if ultra else 178) + detail_level * 0.56)))
    dodge_mask = (dodge < d_thresh).astype(np.uint8) * 255

    raw_lines = cv2.bitwise_or(xdog_mask, dodge_mask)
    # Remove single-pixel speckle noise, then thin to crisp 1-pixel pencil centerlines
    if not ultra:
        raw_lines = cv2.morphologyEx(raw_lines, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    dist = cv2.distanceTransform(raw_lines, cv2.DIST_L2, 3)
    dil = cv2.dilate(dist, np.ones((3, 3), np.uint8))
    ridge = ((dist > 0) & (dist >= dil - 0.12)).astype(np.uint8) * 255

    hd_smooth = cv2.bilateralFilter(hd_gray, d=5, sigmaColor=24, sigmaSpace=5)
    med = float(np.median(hd_smooth))
    sens = max(0.10, 1.0 - (detail_level / 115.0))
    c_low = int(max(18, min(155, med * sens * 0.72)))
    c_high = int(max(c_low + 28, min(230, med * (1.0 + sens) * 1.15)))
    canny_hd = cv2.Canny(hd_smooth, c_low, c_high)

    combined_hd = cv2.bitwise_or(ridge, canny_hd)
    hd_strokes = _trace_open_edge_chains(
        combined_hd,
        dx=0,
        dy=0,
        min_chain_len=max(4, int(round(min_chain_len * scale_up))),
        simplify_eps=max(0.7, simplify_eps * scale_up * 0.85),
    )

    # Map HD contour strokes cleanly back to exact screen coordinates (dx..dx+dw-1, dy..dy+dh-1)
    contour_strokes: List[Stroke] = []
    max_sx = dx + dw - 1
    max_sy = dy + dh - 1
    for st in hd_strokes:
        mapped: Stroke = []
        for hx, hy in st:
            sx = min(max_sx, dx + int(round(hx / scale_up)))
            sy = min(max_sy, dy + int(round(hy / scale_up)))
            if not mapped or mapped[-1] != (sx, sy):
                mapped.append((sx, sy))
        if len(mapped) >= 2:
            contour_strokes.append(mapped)

    # --- 2. Exclude Smooth Flat Studio Walls Connected to Outer Borders ---
    smooth_g = cv2.bilateralFilter(gray, d=5, sigmaColor=24, sigmaSpace=5)
    gx = cv2.Sobel(smooth_g.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth_g.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.GaussianBlur(np.hypot(gx, gy), (9, 9), 0)
    flat_cand = ((smooth_g >= 112) & (grad_mag < 16.0)).astype(np.uint8)
    bg_wall = np.zeros((dh, dw), dtype=bool)
    n_lbl, lbls = cv2.connectedComponents(flat_cand, connectivity=4)
    if n_lbl > 1:
        b_set = set(np.unique(lbls[0, :]).tolist())
        b_set.update(np.unique(lbls[dh - 1, :]).tolist())
        b_set.update(np.unique(lbls[:, 0]).tolist())
        b_set.update(np.unique(lbls[:, dw - 1]).tolist())
        b_set.discard(0)
        if b_set:
            bg_wall = np.isin(lbls, list(b_set))

    # --- 3. Multi-Level Artist Cross-Hatch Shading ---
    tone = cv2.GaussianBlur(gray, (5, 5), 0)
    fg = ~bg_wall
    hatch_strokes: List[Stroke] = []

    if ultra:
        # 5-level dense velvety graphite shading (tight fine strokes, solid rich blacks)
        base = max(3, int(round(min(dw, dh) / 115.0)))
        s1 = max(4, int(round(base * 1.35)))
        s2 = max(3, int(round(base * 1.15)))
        s3 = max(3, base)
        s4 = max(2, int(round(base * 0.80)))
        s5 = max(2, int(round(base * 0.55)))

        t1 = int(max(125, min(202, 118 + detail_level * 0.84)))  # soft skin/hair shadows
        t2 = int(max(95, min(168, 90 + detail_level * 0.78)))    # medium shadows
        t3 = int(max(68, min(132, 62 + detail_level * 0.68)))    # deeper shadows
        t4 = int(max(45, min(96, 40 + detail_level * 0.52)))     # dark leather/folds
        t5 = int(max(26, min(68, 22 + detail_level * 0.42)))     # solid charcoal blacks

        min_h = max(2, int(round(min(dw, dh) / 140.0)))
        hatch_strokes.extend(_diagonal_hatches(fg & (tone < t1), dx, dy, spacing=s1, angle=45, min_run=min_h))
        hatch_strokes.extend(_diagonal_hatches(fg & (tone < t2), dx, dy, spacing=s2, angle=-26, min_run=min_h))
        hatch_strokes.extend(_diagonal_hatches(fg & (tone < t3), dx, dy, spacing=s3, angle=-45, min_run=min_h))
        hatch_strokes.extend(_diagonal_hatches(fg & (tone < t4), dx, dy, spacing=s4, angle=26, min_run=max(2, min_h - 1)))
        hatch_strokes.extend(_diagonal_hatches(fg & (tone < t5), dx, dy, spacing=s5, angle=0, min_run=max(2, min_h - 1)))
    else:
        # Balanced 4-level graphite sketch (fast & clean)
        base = max(3, int(round(min(dw, dh) / 90.0)))
        s_light = max(4, int(round(base * 1.30)))
        s_mid = max(3, base)
        s_dark = max(2, int(round(base * 0.65)))
        s_black = 2

        t_light = int(max(110, min(185, 100 + detail_level * 0.85)))
        t_mid = int(max(72, min(138, 64 + detail_level * 0.72)))
        t_dark = int(max(44, min(92, 38 + detail_level * 0.50)))
        t_black = int(max(24, min(60, 20 + detail_level * 0.36)))

        min_h = max(3, int(round(min(dw, dh) / 110.0)))
        hatch_strokes.extend(_diagonal_hatches(fg & (tone < t_light), dx, dy, spacing=s_light, angle=45, min_run=min_h))
        hatch_strokes.extend(_diagonal_hatches(fg & (tone < t_mid), dx, dy, spacing=s_mid, angle=-45, min_run=min_h))
        hatch_strokes.extend(_diagonal_hatches(fg & (tone < t_dark), dx, dy, spacing=s_dark, angle=26, min_run=max(2, min_h - 1)))
        hatch_strokes.extend(_diagonal_hatches(fg & (tone < t_black), dx, dy, spacing=s_black, angle=0, min_run=2))

    return hatch_strokes + contour_strokes


def _extract_manga_strokes(
    source_rgb: Image.Image,
    resized_rgb: Image.Image,
    dx: int,
    dy: int,
    detail_level: int = 70,
    simplify_eps: float = 1.0,
    min_chain_len: int = 4,
) -> List[Stroke]:
    """
    Clean stripe-free Manga / Comic Ink illustration style:
      - ZERO diagonal hatch stripes on face, skin, or bright hair!
      - 2x HD bilateral-cleaned XDoG + Color-Dodge ink lineart (crisp eyes, lips, hair waves, chains).
      - Smooth solid velvety black fill ONLY on genuinely dark/black regions (black clothing, belts, pupils).
    """
    dw, dh = resized_rgb.size
    rgb_np = np.array(resized_rgb)
    gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY)

    # --- 1. 2x HD Clean Ink Lineart (skin-smoothed so face/body stay spotless!) ---
    scale_up = 2.0 if max(dw, dh) < 900 else 1.0
    uw = max(8, int(round(dw * scale_up)))
    uh = max(8, int(round(dh * scale_up)))

    hd_rgb = flatten_image_to_rgb(source_rgb).resize((uw, uh), Image.Resampling.LANCZOS)

    hd_gray = cv2.cvtColor(np.array(hd_rgb), cv2.COLOR_RGB2GRAY)
    # Edge-preserving smooth removes skin pores/noise while preserving eyes, lips, hair & chains
    hd_clean = cv2.bilateralFilter(hd_gray, d=7, sigmaColor=28, sigmaSpace=7)

    # XDoG crisp ink lines
    g_f = hd_clean.astype(np.float32) / 255.0
    g1 = cv2.GaussianBlur(g_f, (0, 0), sigmaX=1.1)
    g2 = cv2.GaussianBlur(g_f, (0, 0), sigmaX=2.0)
    xdog = g1 - 0.985 * g2
    tau = max(0.0045, 0.024 - (detail_level / 100.0) * 0.017)
    xdog_mask = (xdog < -tau).astype(np.uint8) * 255

    # Color-Dodge reinforces expressive ink curves
    inv = 255 - hd_clean
    sigma_d = max(5.0, min(14.0, min(uw, uh) / 45.0))
    blur_inv = cv2.GaussianBlur(inv, (0, 0), sigmaX=sigma_d)
    dodge = cv2.divide(hd_clean, np.maximum(1, 255 - blur_inv), scale=256)
    d_thresh = int(max(170, min(236, 174 + detail_level * 0.58)))
    dodge_mask = (dodge < d_thresh).astype(np.uint8) * 255

    raw_lines = cv2.bitwise_or(xdog_mask, dodge_mask)
    raw_lines = cv2.morphologyEx(raw_lines, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    dist = cv2.distanceTransform(raw_lines, cv2.DIST_L2, 3)
    dil = cv2.dilate(dist, np.ones((3, 3), np.uint8))
    ridge = ((dist > 0) & (dist >= dil - 0.12)).astype(np.uint8) * 255

    med = float(np.median(hd_clean))
    sens = max(0.12, 1.0 - (detail_level / 115.0))
    c_low = int(max(20, min(160, med * sens * 0.72)))
    c_high = int(max(c_low + 30, min(235, med * (1.0 + sens) * 1.15)))
    canny_hd = cv2.Canny(hd_clean, c_low, c_high)

    combined_hd = cv2.bitwise_or(ridge, canny_hd)
    hd_strokes = _trace_open_edge_chains(
        combined_hd,
        dx=0,
        dy=0,
        min_chain_len=max(5, int(round((min_chain_len + 1) * scale_up))),
        simplify_eps=max(0.7, simplify_eps * scale_up * 0.85),
    )

    contour_strokes: List[Stroke] = []
    max_sx = dx + dw - 1
    max_sy = dy + dh - 1
    for st in hd_strokes:
        mapped: Stroke = []
        for hx, hy in st:
            sx = min(max_sx, dx + int(round(hx / scale_up)))
            sy = min(max_sy, dy + int(round(hy / scale_up)))
            if not mapped or mapped[-1] != (sx, sy):
                mapped.append((sx, sy))
        if len(mapped) >= 2:
            contour_strokes.append(mapped)

    # --- 2. Smooth Solid Black Fill ONLY on True Deep Blacks (ZERO diagonal stripes!) ---
    tone = cv2.GaussianBlur(gray, (5, 5), 0)
    t_black = int(max(26, min(72, 22 + detail_level * 0.45)))
    dark_u8 = (tone < t_black).astype(np.uint8) * 255
    # Clean tiny noisy specks so filled dark regions have smooth silky silhouettes
    k3 = np.ones((3, 3), np.uint8)
    dark_u8 = cv2.morphologyEx(dark_u8, cv2.MORPH_CLOSE, k3)
    dark_u8 = cv2.morphologyEx(dark_u8, cv2.MORPH_OPEN, k3)
    dark_mask = dark_u8 > 0

    # Tight 2px horizontal fill merges cleanly into solid velvety black with any 3px+ pen/brush
    fill_strokes = _diagonal_hatches(dark_mask, dx, dy, spacing=2, angle=0, min_run=2)
    return fill_strokes + contour_strokes


def _extract_outline_strokes(
    resized_rgb: Image.Image,
    dx: int,
    dy: int,
    outline_style: str = "manga",
    detail_level: int = 70,
    simplify_eps: float = 1.1,
    min_chain_len: int = 5,
    source_rgb: Optional[Image.Image] = None,
) -> List[Stroke]:
    if outline_style == "manga":
        return _extract_manga_strokes(
            source_rgb=source_rgb or resized_rgb,
            resized_rgb=resized_rgb,
            dx=dx,
            dy=dy,
            detail_level=detail_level,
            simplify_eps=simplify_eps,
            min_chain_len=min_chain_len,
        )
    if outline_style in ("sketch", "ultra_sketch"):
        return _extract_sketch_strokes(
            source_rgb=source_rgb or resized_rgb,
            resized_rgb=resized_rgb,
            dx=dx,
            dy=dy,
            detail_level=detail_level,
            simplify_eps=simplify_eps,
            min_chain_len=min_chain_len,
            ultra=(outline_style == "ultra_sketch"),
        )

    rgb_np = np.array(resized_rgb)
    gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    if outline_style == "lineart":
        block = 15
        c_val = max(2, int(round(18 - (detail_level / 100.0) * 14)))
        binary = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, c_val
        )
        # Convert thick dark regions to crisp thin edges
        kernel = np.ones((2, 2), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        edges = cv2.Canny(cleaned, 50, 150)
    else:
        med = float(np.median(blur))
        sensitivity = max(0.08, 1.0 - (detail_level / 110.0))
        low = int(max(12, min(190, med * sensitivity * 0.65)))
        high = int(max(low + 28, min(245, med * (1.0 + sensitivity) * 1.15)))
        edges = cv2.Canny(blur, low, high)

    return _trace_open_edge_chains(edges, dx, dy, min_chain_len=min_chain_len, simplify_eps=simplify_eps)


# --- Mode 1: Fast Outline / Lineart ---
def build_outline_plan(
    img: Image.Image,
    canvas_rect: Tuple[int, int, int, int],
    outline_style: str = "canny",
    detail_level: int = 58,
    simplify_eps: float = 1.4,
    min_contour_len: int = 5,
    keep_aspect: bool = True,
    point_delay: float = 0.0025,
    stroke_delay: float = 0.008,
    roblox_mode: bool = False,
) -> DrawPlan:
    resized, bounds = fit_image_to_canvas(img, canvas_rect, keep_aspect=keep_aspect)
    dx, dy, dw, dh = bounds

    strokes = _extract_outline_strokes(
        resized,
        dx=dx,
        dy=dy,
        outline_style=outline_style,
        detail_level=detail_level,
        simplify_eps=simplify_eps,
        min_chain_len=min_contour_len,
        source_rgb=img,
    )

    preview = Image.new("RGB", (dw, dh), (255, 255, 255))
    draw = ImageDraw.Draw(preview)
    for st in strokes:
        rel = [(p[0] - dx, p[1] - dy) for p in st]
        if len(rel) >= 2:
            draw.line(rel, fill=(20, 20, 25), width=1)
        elif len(rel) == 1:
            draw.point(rel[0], fill=(20, 20, 25))

    layer = ColorLayer(rgb=(0, 0, 0), hex_code="#000000", swatch_xy=None, strokes=strokes, is_outline=True, brush_px=1.0)
    est = _estimate_duration([layer], point_delay, stroke_delay, roblox_mode, mode="outline")
    sim_mode = "sketch" if outline_style in ("manga", "sketch", "ultra_sketch") else "outline"
    sim = compute_similarity_score(resized, preview, mode=sim_mode)
    return DrawPlan(
        layers=[layer] if strokes else [],
        preview_image=preview,
        canvas_rect=canvas_rect,
        draw_bounds=bounds,
        total_strokes=len(strokes),
        total_points=layer.point_count,
        estimated_seconds=est,
        mode="outline",
        similarity_score=sim,
    )


# --- Color Helpers (Perceptual CIELAB + Dithering + K-Means) ---
def _rgb_array_to_lab(rgb_uint8: np.ndarray) -> np.ndarray:
    shape = rgb_uint8.shape
    flat = rgb_uint8.reshape(-1, 1, 3).astype(np.uint8)
    lab = cv2.cvtColor(flat, cv2.COLOR_RGB2LAB).astype(np.float32)
    return lab.reshape(shape)


def _rgb_array_to_true_lab(rgb_uint8: np.ndarray) -> np.ndarray:
    """
    Convert uint8 RGB to TRUE perceptual CIELAB scale: L* in [0, 100], a* and b* in [-128, 127].
    Prevents OpenCV's 2.55x L* inflation from mapping neutral light-gray shadows onto vivid
    high-lightness palette colors like Cyan/Yellow/Pink!
    """
    lab = _rgb_array_to_lab(rgb_uint8)
    out = np.empty_like(lab, dtype=np.float32)
    out[..., 0] = lab[..., 0] * (100.0 / 255.0)
    out[..., 1] = lab[..., 1] - 128.0
    out[..., 2] = lab[..., 2] - 128.0
    return out


def _perceptual_palette_dist2(src_tlab: np.ndarray, pal_tlab: np.ndarray) -> np.ndarray:
    """
    Perceptual squared distance between `src_tlab` (N, 3) and `pal_tlab` (K, 3) in TRUE CIELAB,
    with CIEDE2000-style neutral-gray chroma-bleed protection so achromatic white/gray manga
    shading NEVER snaps onto vivid Cyan/Pink/Yellow swatches in limited palettes!
    """
    diff = src_tlab[:, None, :] - pal_tlab[None, :, :]
    dl2 = diff[:, :, 0] ** 2
    dc2 = diff[:, :, 1] ** 2 + diff[:, :, 2] ** 2

    c_src = np.hypot(src_tlab[:, 1], src_tlab[:, 2])
    c_pal = np.hypot(pal_tlab[:, 1], pal_tlab[:, 2])
    gray_fac = np.clip((12.0 - c_src) / 12.0, 0.0, 1.0)[:, None]
    pal_vivid = np.clip((c_pal - 10.0) / 25.0, 0.0, 1.0)[None, :]
    chroma_w = 1.0 + 0.90 * gray_fac * pal_vivid
    return dl2 + (chroma_w * chroma_w) * dc2


def _quantize_to_palette(
    rgb_grid: np.ndarray,
    palette_rgb: np.ndarray,
    dither: bool = False,
) -> np.ndarray:
    h, w, _ = rgb_grid.shape
    n_pal = len(palette_rgb)
    if n_pal <= 1:
        return np.zeros((h, w), dtype=np.int32)

    if not dither:
        pal_tlab = _rgb_array_to_true_lab(palette_rgb)
        img_tlab = _rgb_array_to_true_lab(rgb_grid).reshape(-1, 3)
        out = np.empty(h * w, dtype=np.int32)
        chunk = 8192 if n_pal > 64 else 16384
        for i in range(0, h * w, chunk):
            dists = _perceptual_palette_dist2(img_tlab[i : i + chunk], pal_tlab)
            out[i : i + chunk] = np.argmin(dists, axis=1)
        return out.reshape(h, w)

    # C-speed Pillow Floyd-Steinberg dithering (~3ms vs 1900ms Python loop!)
    if n_pal <= 256:
        pal_img = Image.new("P", (1, 1))
        pal_flat = palette_rgb.astype(np.uint8).reshape(-1).tolist()
        last_rgb = palette_rgb[-1].astype(np.uint8).tolist()
        if n_pal < 256:
            pal_flat.extend(last_rgb * (256 - n_pal))
        pal_img.putpalette(pal_flat)
        src_img = Image.fromarray(rgb_grid.astype(np.uint8), mode="RGB")
        q_img = src_img.quantize(palette=pal_img, dither=Image.Dither.FLOYDSTEINBERG)
        return np.clip(np.array(q_img, dtype=np.int32), 0, n_pal - 1)

    # Fallback if >256 colors
    pal_tlab = _rgb_array_to_true_lab(palette_rgb)
    img_tlab = _rgb_array_to_true_lab(rgb_grid).reshape(-1, 3)
    out = np.empty(h * w, dtype=np.int32)
    for i in range(0, h * w, 16384):
        out[i : i + 16384] = np.argmin(_perceptual_palette_dist2(img_tlab[i : i + 16384], pal_tlab), axis=1)
    return out.reshape(h, w)


def _deterministic_kmeans_lab(
    sample_lab: np.ndarray,
    k: int,
    seed: int = 42,
    attempts: int = 2,
    max_iter: int = 25,
) -> np.ndarray:
    """
    Thread-safe, 100% deterministic CIELAB K-Means:
      1. Seeded vectorized K-Means++ initialization via local `np.random.default_rng` (never touches global RNG).
      2. Exact C++ SIMD Lloyd refinement via `cv2.kmeans(..., flags=cv2.KMEANS_USE_INITIAL_LABELS)`.
    """
    n = len(sample_lab)
    k = max(1, min(int(k), n))
    if k == 1:
        return np.mean(sample_lab, axis=0, keepdims=True).astype(np.float32)

    data = np.ascontiguousarray(sample_lab, dtype=np.float32)
    rng = np.random.default_rng(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, max_iter, 0.5)

    best_compact = float("inf")
    best_centers: Optional[np.ndarray] = None

    for _ in range(max(1, attempts)):
        # Vectorized seeded K-Means++ center selection
        c_idxs = np.empty(k, dtype=np.int32)
        c_idxs[0] = int(rng.integers(0, n))
        min_d2 = np.sum((data - data[c_idxs[0]]) ** 2, axis=1)
        for ci in range(1, k):
            tot = float(np.sum(min_d2))
            if tot <= 1e-8:
                c_idxs[ci] = int(rng.integers(0, n))
            else:
                r_val = float(rng.random()) * tot
                cdf = np.cumsum(min_d2)
                nxt = int(np.searchsorted(cdf, r_val))
                c_idxs[ci] = min(n - 1, nxt)
            d2_new = np.sum((data - data[c_idxs[ci]]) ** 2, axis=1)
            min_d2 = np.minimum(min_d2, d2_new)

        init_centers = data[c_idxs]
        # Assign initial labels (chunked so memory stays tiny even for large k)
        labels = np.empty((n, 1), dtype=np.int32)
        for i in range(0, n, 8192):
            diff = data[i : i + 8192, None, :] - init_centers[None, :, :]
            labels[i : i + 8192, 0] = np.argmin(np.sum(diff * diff, axis=2), axis=1)

        compact, _, centers = cv2.kmeans(
            data, k, labels, criteria, 1, cv2.KMEANS_USE_INITIAL_LABELS
        )
        if float(compact) < best_compact:
            best_compact = float(compact)
            best_centers = centers

    assert best_centers is not None
    order = np.lexsort((best_centers[:, 2], best_centers[:, 1], best_centers[:, 0]))
    return best_centers[order]


def _extract_kmeans_palette(
    rgb_grid: np.ndarray,
    num_colors: int,
    skip_white: bool = True,
    seed: int = 42,
) -> np.ndarray:
    """
    Find `num_colors` optimal representative RGB colors using deterministic CIELAB K-Means +
    Perceptual Accent Preservation so tiny high-contrast / vivid features (emerald eyes, coral lips,
    crisp pupils, bright sclera/teeth) NEVER get swallowed by dominant skin/hair/background clusters!
    """
    num_colors = max(2, int(num_colors))
    pixels_rgb = rgb_grid.reshape(-1, 3)
    if skip_white:
        p_min = np.min(pixels_rgb, axis=1)
        p_max = np.max(pixels_rgb, axis=1)
        non_white_mask = ~((p_min >= 232) & ((p_max - p_min) <= 14))
        fg_pixels = pixels_rgb[non_white_mask]
        if len(fg_pixels) > 200:
            work_pixels = fg_pixels
            add_white = True
        else:
            work_pixels = pixels_rgb
            add_white = False
    else:
        work_pixels = pixels_rgb
        add_white = False

    if len(work_pixels) > 28000:
        step = len(work_pixels) // 28000
        sample_rgb = work_pixels[::step]
    else:
        sample_rgb = work_pixels

    # Ultra-fast uint32 packed unique count (<0.5ms vs 20ms axis=0!)
    s32 = sample_rgb.astype(np.uint32)
    packed = (s32[:, 0] << 16) | (s32[:, 1] << 8) | s32[:, 2]
    uniq_packed = np.unique(packed)
    uniq_cnt = len(uniq_packed)

    k_budget = max(1, num_colors - (1 if add_white else 0))

    # Exact low-color short-circuit (fixes uniq_cnt==1 crash & gives 0.0 error on clean logos/pixel art!)
    if uniq_cnt <= k_budget:
        exact_rgb = np.stack(
            [(uniq_packed >> 16) & 255, (uniq_packed >> 8) & 255, uniq_packed & 255], axis=1
        ).astype(np.uint8)
        if add_white:
            white_row = np.array([[255, 255, 255]], dtype=np.uint8)
            exact_rgb = np.vstack((exact_rgb, white_row))
        return exact_rgb

    k = max(1, min(k_budget, uniq_cnt))
    # Reserve a few slots for tiny vivid/high-contrast accent features (eyes, lips, lamps, highlights)
    n_accent = min(8, max(2, k // 10)) if (k >= 10 and len(work_pixels) >= 500) else 0
    k_main = max(1, k - n_accent)

    sample_lab = _rgb_array_to_lab(sample_rgb)
    centers_lab = _deterministic_kmeans_lab(sample_lab, k_main, seed=seed, attempts=2, max_iter=25)
    centers_lab_u8 = np.clip(np.round(centers_lab), 0, 255).astype(np.uint8).reshape(-1, 1, 3)
    centers_rgb = cv2.cvtColor(centers_lab_u8, cv2.COLOR_LAB2RGB).reshape(-1, 3)

    if add_white:
        white_row = np.array([[255, 255, 255]], dtype=np.uint8)
        centers_rgb = np.vstack((centers_rgb, white_row))

    if n_accent > 0:
        if len(work_pixels) > 80000:
            p_step = len(work_pixels) // 80000
            pool_rgb = work_pixels[::p_step]
        else:
            pool_rgb = work_pixels
        pool_lab = _rgb_array_to_lab(pool_rgb)
        cur_lab = _rgb_array_to_lab(centers_rgb)

        min_d2 = np.full(len(pool_lab), 1e9, dtype=np.float32)
        for c_row in cur_lab:
            diff = pool_lab - c_row
            d2 = np.sum(diff * diff, axis=1)
            min_d2 = np.minimum(min_d2, d2)

        chroma = np.hypot(pool_lab[:, 1] - 128.0, pool_lab[:, 2] - 128.0)
        vivid_w = (1.0 + 0.025 * chroma) ** 2
        # Slightly stricter support avoids wasting accent slots on 4-px JPEG edge artifacts
        min_support = max(8, len(pool_lab) // 10000)

        picked_accents: List[np.ndarray] = []
        for _ in range(n_accent * 3):
            if len(picked_accents) >= n_accent:
                break
            scores = min_d2 * vivid_w
            best_i = int(np.argmax(scores))
            if float(min_d2[best_i]) < 290.0:  # already covered within ΔE ~17
                break
            seed_lab = pool_lab[best_i]
            diff_s = pool_lab - seed_lab
            d2_s = np.sum(diff_s * diff_s, axis=1)
            near_mask = d2_s <= 210.0
            if int(np.sum(near_mask)) < min_support:
                min_d2[near_mask] = 0.0
                continue
            med_rgb = np.clip(np.round(np.median(pool_rgb[near_mask], axis=0)), 0, 255).astype(np.uint8)
            med_lab = _rgb_array_to_lab(med_rgb.reshape(1, 3))[0]
            picked_accents.append(med_rgb)
            diff_new = pool_lab - med_lab
            min_d2 = np.minimum(min_d2, np.sum(diff_new * diff_new, axis=1))

        if picked_accents:
            centers_rgb = np.vstack((centers_rgb, np.array(picked_accents, dtype=np.uint8)))

    # Canonical deterministic RGB ordering (deduping identical entries cleanly)
    c32 = centers_rgb.astype(np.uint32)
    c_pack = (c32[:, 0] << 16) | (c32[:, 1] << 8) | c32[:, 2]
    _, keep_idx = np.unique(c_pack, return_index=True)
    centers_rgb = centers_rgb[np.sort(keep_idx)]
    return centers_rgb


def _is_near_white(rgb: RGB, threshold: int = 242) -> bool:
    """Return True for near-pure white colors."""
    c_min = min(rgb)
    c_max = max(rgb)
    return c_min >= threshold and (c_max - c_min) <= 12


def _border_background_mask(rgb_grid: np.ndarray, threshold: int = 232) -> np.ndarray:
    """
    Identify only white/light-paper background pixels connected to the outer border of the image,
    so interior white highlights (eyes, teeth, shirts, skin shine) are NEVER punched out!
    """
    h, w, _ = rgb_grid.shape
    c_min = np.min(rgb_grid, axis=2)
    c_max = np.max(rgb_grid, axis=2)
    candidate = ((c_min >= threshold) & ((c_max - c_min) <= 16)).astype(np.uint8)
    if not np.any(candidate):
        return np.zeros((h, w), dtype=bool)

    num_labels, labels = cv2.connectedComponents(candidate, connectivity=4)
    if num_labels <= 1:
        return np.zeros((h, w), dtype=bool)

    border_labels = set(np.unique(labels[0, :]).tolist())
    border_labels.update(np.unique(labels[h - 1, :]).tolist())
    border_labels.update(np.unique(labels[:, 0]).tolist())
    border_labels.update(np.unique(labels[:, w - 1]).tolist())
    border_labels.discard(0)
    if not border_labels:
        return np.zeros((h, w), dtype=bool)

    return np.isin(labels, list(border_labels))


def _heal_horizontal_speckles(idx_map: np.ndarray, pal_rgb: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Merge isolated 1-px horizontal noise speckles (`A-B-A` and low-contrast `A-B-C` gradient slivers)
    into the closest adjacent color in CIELAB — eliminates white gaps at high K while keeping sharp
    high-contrast 1-px eyes, eyelashes, and jewelry intact!
    """
    out = idx_map.copy()
    _, w = out.shape
    if w >= 4:
        left = out[:, :-2]
        mid = out[:, 1:-1]
        right = out[:, 2:]
        m1 = (left == right) & (mid != left)
        out[:, 1:-1] = np.where(m1, left, mid)

        if pal_rgb is not None and len(pal_rgb) >= 3:
            left = out[:, :-2]
            mid = out[:, 1:-1]
            right = out[:, 2:]
            m2 = (mid != left) & (mid != right) & (left != right)
            if np.any(m2):
                pal_lab = _rgb_array_to_lab(pal_rgb)
                d_l = np.linalg.norm(pal_lab[mid] - pal_lab[left], axis=2)
                d_r = np.linalg.norm(pal_lab[mid] - pal_lab[right], axis=2)
                min_d = np.minimum(d_l, d_r)
                # Only merge low-contrast 1-px gradient transition slivers (< 22 ΔE), keep sharp lines!
                heal_m2 = m2 & (min_d < 22.0)
                if np.any(heal_m2):
                    pick_left = d_l <= d_r
                    repl = np.where(pick_left, left, right)
                    out[:, 1:-1] = np.where(heal_m2, repl, mid)
    return out


def _extract_smooth_region_contours(
    mask: np.ndarray,
    dx: int,
    dy: int,
    dw: int,
    dh: int,
    min_area: float = 40.0,
) -> List[Stroke]:
    """
    Smoothly upscale a color layer's binary mask to full (dw, dh) resolution and trace
    curved boundary strokes in the same color to eliminate horizontal stair-stepping on diagonals.
    """
    u8 = mask.astype(np.uint8) * 255
    if u8.shape[1] != dw or u8.shape[0] != dh:
        up = cv2.resize(u8, (dw, dh), interpolation=cv2.INTER_LINEAR)
    else:
        up = u8
    up = cv2.GaussianBlur(up, (3, 3), 0)
    _, bin_mask = cv2.threshold(up, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(bin_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    strokes: List[Stroke] = []
    for cnt in contours:
        if abs(cv2.contourArea(cnt)) < min_area:
            continue
        approx = cv2.approxPolyDP(cnt, epsilon=1.5, closed=True)
        pts: Stroke = []
        for p in approx:
            px = dx + int(p[0][0])
            py = dy + int(p[0][1])
            if not pts or pts[-1] != (px, py):
                pts.append((px, py))
        if len(pts) >= 3:
            pts.append(pts[0])
            strokes.append(pts)
    return _sort_strokes_nearest(strokes)


def _build_color_plan_common(
    img: Image.Image,
    canvas_rect: Tuple[int, int, int, int],
    mode: str,  # "palette" | "hex" | "layers"
    palette_swatches: Optional[Sequence[PaletteSwatch]] = None,
    num_colors: int = 12,
    brush_step: int = 3,
    dither: bool = False,
    skip_white: bool = True,
    no_white_color: bool = False,
    add_outline: bool = False,
    smooth_edges: bool = True,
    pixel_grid_mode: bool = False,
    grid_cols: int = 32,
    grid_rows: int = 32,
    keep_aspect: bool = True,
    point_delay: float = 0.0016,
    stroke_delay: float = 0.0045,
    roblox_mode: bool = False,
) -> DrawPlan:
    if pixel_grid_mode:
        cx, cy, cw, ch = canvas_rect
        resized, bounds = fit_image_to_canvas(img, canvas_rect, keep_aspect=False, padding_px=0)
        gw = max(4, int(grid_cols))
        gh = max(4, int(grid_rows))
        small = resized.resize((gw, gh), Image.Resampling.LANCZOS)
        cell_w = cw / gw
        cell_h = ch / gh
        dx, dy, dw, dh = cx, cy, cw, ch
        rgb_grid = np.array(small, dtype=np.uint8)
    else:
        resized, bounds = fit_image_to_canvas(img, canvas_rect, keep_aspect=keep_aspect)
        dx, dy, dw, dh = bounds
        step_y = max(1, int(brush_step))
        # KEEP FULL HORIZONTAL RESOLUTION so edges stay razor-sharp (zero blocky pixelation!)
        gw = max(8, dw)
        gh = max(4, int(round(dh / step_y)))
        small = resized.resize((gw, gh), Image.Resampling.LANCZOS)
        cell_w = dw / gw
        cell_h = dh / gh
        rgb_grid = np.array(small, dtype=np.uint8)
        if not dither:
            if smooth_edges:
                # Gentle edge-preserving filter removes JPEG grain while keeping eyes, lips & sharp edges crisp
                rgb_grid = cv2.bilateralFilter(rgb_grid, d=5, sigmaColor=18, sigmaSpace=3)
            else:
                rgb_grid = cv2.bilateralFilter(rgb_grid, d=3, sigmaColor=14, sigmaSpace=2)

    if mode == "palette":
        if not palette_swatches:
            raise ValueError("Palet modu için en az 1 renk tanımlanmalı.")
        pal_rgb = np.array([s.rgb for s in palette_swatches], dtype=np.uint8)
        swatch_coords: List[Optional[Point]] = [(s.x, s.y) for s in palette_swatches]
    else:
        pal_rgb = _extract_kmeans_palette(rgb_grid, num_colors, skip_white=(skip_white or no_white_color))
        swatch_coords = [None] * len(pal_rgb)

    idx_map = _quantize_to_palette(rgb_grid, pal_rgb, dither=dither)

    if smooth_edges and not pixel_grid_mode and not dither:
        idx_map = _heal_horizontal_speckles(idx_map, pal_rgb=pal_rgb)

    bg_skip_mask = _border_background_mask(rgb_grid, threshold=232) if skip_white else None
    raw_white_mask = (
        (np.min(rgb_grid, axis=2) >= 236) & ((np.max(rgb_grid, axis=2) - np.min(rgb_grid, axis=2)) <= 16)
        if no_white_color
        else None
    )

    # Sort colors from largest area to smallest (paints big base areas first, fine details last)
    counts = np.bincount(idx_map.ravel(), minlength=len(pal_rgb))
    color_order = sorted(range(len(pal_rgb)), key=lambda i: int(counts[i]), reverse=True)

    # Never drop 1-px runs (healing already merged low-contrast noise -> zero white slivers at high K!)
    min_run = 1

    layers: List[ColorLayer] = []
    for c_idx in color_order:
        if counts[c_idx] == 0:
            continue
        rgb: RGB = (int(pal_rgb[c_idx][0]), int(pal_rgb[c_idx][1]), int(pal_rgb[c_idx][2]))

        if no_white_color and _is_near_white(rgb, threshold=236):
            continue

        strokes: List[Stroke] = []
        mask = idx_map == c_idx
        if raw_white_mask is not None:
            mask = mask & (~raw_white_mask)
            if not np.any(mask):
                continue
        if bg_skip_mask is not None:
            mask = mask & (~bg_skip_mask)
            if not np.any(mask):
                continue
        elif skip_white and _is_near_white(rgb):
            continue

        if pixel_grid_mode:
            for gy in range(gh):
                xs = np.flatnonzero(mask[gy])
                if len(xs) == 0:
                    continue
                if gy % 2 == 1:
                    xs = xs[::-1]
                py = int(round(dy + (gy + 0.5) * cell_h))
                for gx in xs:
                    px = int(round(dx + (int(gx) + 0.5) * cell_w))
                    strokes.append([(px, py)])
        else:
            max_x = dx + dw - 1
            for gy in range(gh):
                row = mask[gy]
                if not np.any(row):
                    continue
                py = int(round(dy + (gy + 0.5) * cell_h))
                padded = np.concatenate(([False], row, [False]))
                starts = np.flatnonzero(~padded[:-1] & padded[1:])
                ends = np.flatnonzero(padded[:-1] & ~padded[1:]) - 1

                row_strokes: List[Stroke] = []
                for s_col, e_col in zip(starts, ends):
                    if (int(e_col) - int(s_col) + 1) < min_run:
                        continue
                    x1 = int(round(dx + (int(s_col) + 0.5) * cell_w))
                    # 1px overlap closes seam gaps between adjacent color boundaries
                    x2 = min(max_x, int(round(dx + (int(e_col) + 0.5) * cell_w)) + 1)
                    if x1 == x2:
                        row_strokes.append([(x1, py)])
                    else:
                        row_strokes.append([(x1, py), (x2, py)])

                if gy % 2 == 1:
                    row_strokes = [list(reversed(st)) for st in reversed(row_strokes)]
                strokes.extend(row_strokes)

            # Smooth diagonal/curved borders in MS Paint/browsers (skip extra closed loops in Roblox to stay fast & glitch-free)
            if smooth_edges and not dither and not roblox_mode and step_y >= 2:
                edge_strokes = _extract_smooth_region_contours(mask, dx=dx, dy=dy, dw=dw, dh=dh, min_area=65.0)
                strokes.extend(edge_strokes)

        if strokes:
            scan_brush_px = (
                None
                if pixel_grid_mode
                else float(max(3, int(math.ceil(cell_h)) + 1) if roblox_mode else max(2, int(math.ceil(cell_h))))
            )
            layers.append(
                ColorLayer(
                    rgb=rgb,
                    hex_code=rgb_to_hex(rgb),
                    swatch_xy=swatch_coords[c_idx],
                    strokes=strokes,
                    brush_px=scan_brush_px,
                )
            )

    # Optional crisp dark outline layer on top of color fill!
    if add_outline and not pixel_grid_mode:
        outline_strokes = _extract_outline_strokes(
            resized, dx=dx, dy=dy, outline_style="canny", detail_level=52, simplify_eps=1.6, min_chain_len=6
        )
        if outline_strokes:
            if mode == "palette" and palette_swatches:
                darkest = min(
                    palette_swatches,
                    key=lambda s: 0.299 * s.rgb[0] + 0.587 * s.rgb[1] + 0.114 * s.rgb[2],
                )
                layers.append(
                    ColorLayer(
                        rgb=darkest.rgb,
                        hex_code=rgb_to_hex(darkest.rgb),
                        swatch_xy=(darkest.x, darkest.y),
                        strokes=outline_strokes,
                        is_outline=True,
                        brush_px=1.0,
                    )
                )
            else:
                layers.append(
                    ColorLayer(
                        rgb=(20, 20, 24),
                        hex_code="#141418",
                        swatch_xy=None,
                        strokes=outline_strokes,
                        is_outline=True,
                        brush_px=1.0,
                    )
                )

    # Render accurate stroke-based preview at full canvas resolution
    if pixel_grid_mode:
        grid_rgb = pal_rgb[idx_map].copy()
        if no_white_color:
            w_ids = [
                i for i in range(len(pal_rgb))
                if _is_near_white((int(pal_rgb[i][0]), int(pal_rgb[i][1]), int(pal_rgb[i][2])), threshold=236)
            ]
            if w_ids:
                grid_rgb[np.isin(idx_map, w_ids)] = 255
        if raw_white_mask is not None:
            grid_rgb[raw_white_mask] = 255
        if bg_skip_mask is not None:
            grid_rgb[bg_skip_mask] = 255
        preview_small = Image.fromarray(grid_rgb, mode="RGB")
        preview = preview_small.resize((max(1, dw), max(1, dh)), Image.Resampling.NEAREST)
    else:
        preview = Image.new("RGB", (max(1, dw), max(1, dh)), (255, 255, 255))
        draw = ImageDraw.Draw(preview)
        line_w = max(1, int(math.ceil(cell_h)))
        for layer in layers:
            w_draw = 1 if layer.is_outline else line_w
            for st in layer.strokes:
                rel = [(p[0] - dx, p[1] - dy) for p in st]
                if len(rel) >= 2:
                    draw.line(rel, fill=layer.rgb, width=w_draw)
                elif len(rel) == 1:
                    rx, ry = rel[0]
                    r = max(1, w_draw // 2)
                    draw.rectangle([rx - r, ry - r, rx + r, ry + r], fill=layer.rgb)

    total_strokes = sum(len(l.strokes) for l in layers)
    total_points = sum(l.point_count for l in layers)
    est = _estimate_duration(
        layers,
        point_delay=point_delay,
        stroke_delay=stroke_delay,
        roblox_mode=roblox_mode,
        mode=mode,
    )
    sim = compute_similarity_score(resized, preview, mode="color")
    return DrawPlan(
        layers=layers,
        preview_image=preview,
        canvas_rect=canvas_rect,
        draw_bounds=bounds,
        total_strokes=total_strokes,
        total_points=total_points,
        estimated_seconds=est,
        mode=mode,
        similarity_score=sim,
    )


def build_palette_plan(
    img: Image.Image,
    canvas_rect: Tuple[int, int, int, int],
    palette_swatches: Sequence[PaletteSwatch],
    brush_step: int = 3,
    dither: bool = False,
    skip_white: bool = True,
    no_white_color: bool = False,
    add_outline: bool = False,
    smooth_edges: bool = True,
    pixel_grid_mode: bool = False,
    grid_cols: int = 32,
    grid_rows: int = 32,
    keep_aspect: bool = True,
    point_delay: float = 0.0016,
    stroke_delay: float = 0.0045,
    roblox_mode: bool = False,
) -> DrawPlan:
    return _build_color_plan_common(
        img=img,
        canvas_rect=canvas_rect,
        mode="palette",
        palette_swatches=palette_swatches,
        brush_step=brush_step,
        dither=dither,
        skip_white=skip_white,
        no_white_color=no_white_color,
        add_outline=add_outline,
        smooth_edges=smooth_edges,
        pixel_grid_mode=pixel_grid_mode,
        grid_cols=grid_cols,
        grid_rows=grid_rows,
        keep_aspect=keep_aspect,
        point_delay=point_delay,
        stroke_delay=stroke_delay,
        roblox_mode=roblox_mode,
    )


def map_rgb_to_wheel_and_bar(
    rgb: RGB,
    wheel_samples: Sequence[PaletteSwatch],
    val_bar_rect: Optional[Tuple[int, int, int, int]] = None,
    val_top_bright: bool = True,
    wheel_rect: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[Point, Optional[Point]]:
    """
    Convert any target RGB color into (wheel_xy, val_bar_xy) for an HSV Color Wheel + Value Bar.
    Uses exact geometric center for neutral grays/blacks/whites and perceptual CIELAB matching
    against the sampled wheel screenshot for chromatic colors.
    """
    if not wheel_samples:
        raise ValueError("Renk çemberi henüz kalibre edilmedi.")

    r, g, b = int(rgb[0]), int(rgb[1]), int(rgb[2])
    c_max = max(r, g, b)
    c_min = min(r, g, b)
    v = c_max / 255.0
    sat = (c_max - c_min) / max(1, c_max)

    if (v < 0.05 or sat < 0.06) and wheel_rect is not None:
        # Neutral black / gray / white -> exact dead center of the color wheel!
        wx, wy, ww, wh = wheel_rect
        wheel_xy = (wx + ww // 2, wy + wh // 2)
    else:
        if v < 0.03:
            full_v_rgb = np.array([[255, 255, 255]], dtype=np.uint8)
        else:
            full_v_rgb = np.array(
                [[min(255, int(round(r / v))), min(255, int(round(g / v))), min(255, int(round(b / v)))]],
                dtype=np.uint8,
            )
        pal_rgb = np.array([s.rgb for s in wheel_samples], dtype=np.uint8)
        pal_lab = _rgb_array_to_lab(pal_rgb)
        tgt_lab = _rgb_array_to_lab(full_v_rgb)[0]
        dists = np.sum((pal_lab - tgt_lab) ** 2, axis=1)
        best_sw = wheel_samples[int(np.argmin(dists))]
        wheel_xy = (best_sw.x, best_sw.y)

    val_xy: Optional[Point] = None
    if val_bar_rect is not None:
        bx, by, bw, bh = val_bar_rect
        pad = max(6, int(round(bh * 0.08)))
        usable_h = max(1, bh - 2 * pad)
        vx_pt = bx + bw // 2
        if val_top_bright:
            vy_pt = by + pad + int(round((1.0 - v) * usable_h))
        else:
            vy_pt = by + pad + int(round(v * usable_h))
        val_xy = (vx_pt, vy_pt)

    return wheel_xy, val_xy


def build_hex_or_layer_plan(
    img: Image.Image,
    canvas_rect: Tuple[int, int, int, int],
    mode: str,  # "hex" | "layers"
    num_colors: int = 12,
    brush_step: int = 3,
    dither: bool = False,
    skip_white: bool = True,
    no_white_color: bool = False,
    add_outline: bool = False,
    smooth_edges: bool = True,
    pixel_grid_mode: bool = False,
    grid_cols: int = 32,
    grid_rows: int = 32,
    keep_aspect: bool = True,
    point_delay: float = 0.0016,
    stroke_delay: float = 0.0045,
    roblox_mode: bool = False,
) -> DrawPlan:
    return _build_color_plan_common(
        img=img,
        canvas_rect=canvas_rect,
        mode=mode,
        num_colors=num_colors,
        brush_step=brush_step,
        dither=dither,
        skip_white=skip_white,
        no_white_color=no_white_color,
        add_outline=add_outline,
        smooth_edges=smooth_edges,
        pixel_grid_mode=pixel_grid_mode,
        grid_cols=grid_cols,
        grid_rows=grid_rows,
        keep_aspect=keep_aspect,
        point_delay=point_delay,
        stroke_delay=stroke_delay,
        roblox_mode=roblox_mode,
    )


# --- Perceptual Similarity & Auto-Optimizer ---
def _white_border_ratio(img: Image.Image) -> float:
    """Return fraction [0..1] of outer 4-px border pixels that are near-white paper."""
    rgb = flatten_image_to_rgb(img)
    small = np.array(rgb.resize((120, 120), Image.Resampling.BILINEAR), dtype=np.uint8)
    border = np.concatenate(
        [
            small[:4, :, :].reshape(-1, 3),
            small[-4:, :, :].reshape(-1, 3),
            small[:, :4, :].reshape(-1, 3),
            small[:, -4:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    b_min = np.min(border, axis=1)
    b_max = np.max(border, axis=1)
    return float(np.mean((b_min >= 232) & ((b_max - b_min) <= 14)))


def detect_white_background(img: Image.Image) -> bool:
    """
    Return True ONLY if the image borders are predominantly uniform white/light paper
    (like cutout characters/stickers on white), NOT full-bleed photos with bright walls.
    """
    return _white_border_ratio(img) >= 0.65


def compute_similarity_score(
    orig_rgb: Image.Image,
    preview_rgb: Image.Image,
    mode: str = "color",
) -> float:
    """
    Compute a perceptual similarity score (0.0 - 99.9%) between the original fitted image
    and the generated drawing preview using CIELAB color fidelity + Sobel edge structure.
    """
    ow, oh = orig_rgb.size
    if ow <= 0 or oh <= 0:
        return 0.0

    # Evaluate on a compact normalized size (~300px max side) so scoring takes ~2-3ms
    scale = min(1.0, 300.0 / max(ow, oh))
    ew = max(16, int(round(ow * scale)))
    eh = max(16, int(round(oh * scale)))

    o_np = np.array(orig_rgb.convert("RGB").resize((ew, eh), Image.Resampling.BILINEAR), dtype=np.uint8)
    p_np = np.array(preview_rgb.convert("RGB").resize((ew, eh), Image.Resampling.BILINEAR), dtype=np.uint8)

    o_gray = cv2.cvtColor(o_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
    p_gray = cv2.cvtColor(p_np, cv2.COLOR_RGB2GRAY).astype(np.float32)

    if mode == "sketch":
        # Blended grayscale shading fidelity (55%) + structural Sobel edge fidelity (45%)
        o_tone = cv2.GaussianBlur(o_gray, (7, 7), 0)
        p_tone = cv2.GaussianBlur(p_gray, (7, 7), 0)
        # Normalize local brightness range to compare pencil shading tones fairly against photos
        o_dark = np.clip((255.0 - o_tone) / 255.0, 0.0, 1.0)
        p_dark = np.clip((255.0 - p_tone) / 255.0, 0.0, 1.0)
        t_num = float(np.sum(o_dark * p_dark))
        t_den = float(np.linalg.norm(o_dark) * np.linalg.norm(p_dark)) + 1e-6
        tone_sim = max(0.0, t_num / t_den) * 100.0

        gx = cv2.Sobel(o_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(o_gray, cv2.CV_32F, 0, 1, ksize=3)
        ref_edge = np.hypot(gx, gy)
        ref_max = float(np.percentile(ref_edge, 99.0)) + 1e-5
        ref_edge = np.clip(ref_edge / ref_max, 0.0, 1.0)
        ink = np.clip((255.0 - p_gray) / 255.0, 0.0, 1.0)
        ref_s = cv2.GaussianBlur(ref_edge, (5, 5), 0)
        ink_s = cv2.GaussianBlur(ink, (5, 5), 0)
        e_num = float(np.sum(ref_s * ink_s))
        e_den = float(np.linalg.norm(ref_s) * np.linalg.norm(ink_s)) + 1e-6
        edge_sim = max(0.0, e_num / e_den) * 100.0
        return round(max(0.0, min(99.9, 0.55 * tone_sim + 0.45 * edge_sim)), 1)

    if mode == "outline":
        # Reference structural edges vs drawn dark ink
        gx = cv2.Sobel(o_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(o_gray, cv2.CV_32F, 0, 1, ksize=3)
        ref_edge = np.hypot(gx, gy)
        ref_max = float(np.percentile(ref_edge, 99.0)) + 1e-5
        ref_edge = np.clip(ref_edge / ref_max, 0.0, 1.0)
        ink = np.clip((255.0 - p_gray) / 255.0, 0.0, 1.0)

        ink_density = float(np.mean(ink > 0.25))
        if ink_density < 0.004:
            return 5.0

        ref_s = cv2.GaussianBlur(ref_edge, (5, 5), 0)
        ink_s = cv2.GaussianBlur(ink, (5, 5), 0)

        num = float(np.sum(ref_s * ink_s))
        den = float(np.linalg.norm(ref_s) * np.linalg.norm(ink_s)) + 1e-6
        cos_sim = max(0.0, num / den)
        # Penalize overly dense noisy blobs (>28% ink)
        clutter_pen = 1.0 if ink_density <= 0.24 else max(0.5, 1.0 - (ink_density - 0.24) * 1.8)
        return round(max(0.0, min(99.9, cos_sim * clutter_pen * 100.0)), 1)

    # Color mode: 72% perceptual CIELAB fidelity + 28% perceptual structural fidelity (3x3 anti-alias
    # normalized Sobel so hard-edged 1px Pillow preview strokes aren't falsely punished vs soft photos,
    # while genuinely blurry, dithered, or misplaced strokes still score honestly lower!)
    o_lab = _rgb_array_to_lab(o_np)
    p_lab = _rgb_array_to_lab(p_np)
    delta_e = np.sqrt(np.sum((o_lab - p_lab) ** 2, axis=2))
    mean_de = float(np.mean(delta_e))
    color_sim = 100.0 * math.exp(-mean_de / 32.0)

    o_gs = cv2.GaussianBlur(o_gray, (3, 3), 0.8)
    p_gs = cv2.GaussianBlur(p_gray, (3, 3), 0.8)
    ox = cv2.Sobel(o_gs, cv2.CV_32F, 1, 0, ksize=3)
    oy = cv2.Sobel(o_gs, cv2.CV_32F, 0, 1, ksize=3)
    px = cv2.Sobel(p_gs, cv2.CV_32F, 1, 0, ksize=3)
    py = cv2.Sobel(p_gs, cv2.CV_32F, 0, 1, ksize=3)
    o_mag = np.hypot(ox, oy)
    p_mag = np.hypot(px, py)

    o_norm = float(np.linalg.norm(o_mag)) + 1e-6
    p_norm = float(np.linalg.norm(p_mag)) + 1e-6
    cos_struct = max(0.0, float(np.sum(o_mag * p_mag)) / (o_norm * p_norm))
    energy_ratio = min(o_norm / p_norm, p_norm / o_norm)
    struct_sim = 100.0 * cos_struct * (0.65 + 0.35 * energy_ratio)

    combined = 0.72 * color_sim + 0.28 * struct_sim
    return round(max(0.0, min(99.9, combined)), 1)


@dataclass
class ImageComplexityProfile:
    exact_unique_colors: int
    significant_lab_bins: int
    elbow_k: int
    white_border_ratio: float
    ambiguous_white_bg: bool
    edge_density: float
    chroma_90: float
    image_kind: str  # "flat_graphic" | "anime_clean" | "portrait_smooth" | "complex_photo"


def analyze_image_complexity(img: Image.Image) -> ImageComplexityProfile:
    """
    Fast (~8ms) deterministic intrinsic color & edge complexity profiler.
    Uses integer-strided sampling (never invents bilinear colors on flat graphics/logos) +
    5-bit CIELAB weighted histogram + warm-started weighted Lloyd elbow matching
    compute_similarity_score's exact perceptual curve `100 * exp(-mean_dE / 32)`.
    """
    rgb_img = flatten_image_to_rgb(img)

    # 1. White border ratio (reuses shared _white_border_ratio — zero duplicate code!)
    white_border_ratio = _white_border_ratio(rgb_img)
    ambiguous_white_bg = 0.25 <= white_border_ratio < 0.65

    # 2. Edge density on compact 160x160 grayscale thumbnail (Sobel gradient magnitude)
    sm_edge = np.array(rgb_img.resize((160, 160), Image.Resampling.BILINEAR), dtype=np.uint8)
    sm_gray = cv2.cvtColor(sm_edge, cv2.COLOR_RGB2GRAY).astype(np.float32)
    fg_edge = (np.min(sm_edge, axis=2) < 236) if white_border_ratio >= 0.55 else np.ones((160, 160), dtype=bool)
    fg_edge_cnt = max(1, int(np.sum(fg_edge)))
    gx = cv2.Sobel(sm_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sm_gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    edge_density = float(np.sum((gmag >= 52.0) & fg_edge)) / float(fg_edge_cnt)

    # 3. Native integer-strided pixel sample (preserves exact discrete colors on logos & pixel art!)
    arr = np.array(rgb_img, dtype=np.uint8)
    h, w, _ = arr.shape
    total_px = h * w
    if total_px > 26000:
        stride = max(1, int(math.sqrt(total_px / 26000.0)))
        flat = arr[::stride, ::stride].reshape(-1, 3)
    else:
        flat = arr.reshape(-1, 3)

    if white_border_ratio >= 0.40:
        p_min = np.min(flat, axis=1)
        p_max = np.max(flat, axis=1)
        fg_mask = ~((p_min >= 232) & ((p_max - p_min) <= 14))
        fg = flat[fg_mask]
        if len(fg) < 120:
            fg = flat
    else:
        fg = flat

    # Exact unique foreground colors
    f32 = fg.astype(np.uint32)
    packed = (f32[:, 0] << 16) | (f32[:, 1] << 8) | f32[:, 2]
    exact_unique = int(len(np.unique(packed)))

    if len(fg) == 0:
        return ImageComplexityProfile(
            exact_unique_colors=1,
            significant_lab_bins=1,
            elbow_k=2,
            white_border_ratio=white_border_ratio,
            ambiguous_white_bg=ambiguous_white_bg,
            edge_density=edge_density,
            chroma_90=0.0,
            image_kind="flat_graphic",
        )

    # 4. 5-bit CIELAB weighted histogram (32x32x32 perceptual bins)
    fg_lab = _rgb_array_to_lab(fg)
    chroma_90 = float(np.percentile(np.hypot(fg_lab[:, 1] - 128.0, fg_lab[:, 2] - 128.0), 90.0))

    q_lab = np.clip((fg_lab / 8.0).astype(np.int32), 0, 31)
    bin_keys = (q_lab[:, 0] << 10) | (q_lab[:, 1] << 5) | q_lab[:, 2]
    _u_keys, inv_idx, b_counts = np.unique(bin_keys, return_inverse=True, return_counts=True)
    b_counts_f = b_counts.astype(np.float64)
    n_bins = len(b_counts)
    bin_lab = np.empty((n_bins, 3), dtype=np.float32)
    for ch_i in range(3):
        bin_lab[:, ch_i] = (
            np.bincount(inv_idx, weights=fg_lab[:, ch_i].astype(np.float64), minlength=n_bins) / b_counts_f
        ).astype(np.float32)

    order = np.argsort(-b_counts)
    bin_lab = bin_lab[order]
    bin_w = b_counts_f[order].astype(np.float32)
    cum = np.cumsum(bin_w)
    tot_w_all = float(cum[-1])
    sig_cut = int(np.searchsorted(cum, tot_w_all * 0.994)) + 1
    sig_bins = max(1, min(n_bins, sig_cut))

    # Keep top weighted bins (max 420 -> elbow curve runs in ~2-3ms!)
    m_keep = max(1, min(420, max(sig_bins, min(n_bins, 64))))
    w_lab = bin_lab[:m_keep]
    w_cnt = bin_w[:m_keep]
    tot_w = float(np.sum(w_cnt)) + 1e-6

    white_bonus = 1 if white_border_ratio >= 0.55 else 0

    if exact_unique <= 14:
        elbow_k = max(2, min(64, exact_unique + white_bonus))
    elif m_keep <= 4:
        elbow_k = max(2, min(64, m_keep + white_bonus))
    else:
        # Warm-started deterministic weighted Lloyd curve across K_grid
        k_grid = (4, 6, 10, 14, 20, 28, 38, 50, 62)
        centers = w_lab[:1].copy()
        min_d2 = np.sum((w_lab - centers[0]) ** 2, axis=1)
        curve: List[Tuple[int, float, float]] = []

        for k_t in k_grid:
            k_eff = min(k_t, m_keep)
            if curve and k_eff <= curve[-1][0]:
                break
            while len(centers) < k_eff:
                nxt = int(np.argmax(min_d2 * w_cnt))
                new_c = w_lab[nxt : nxt + 1]
                centers = np.vstack((centers, new_c))
                d2_new = np.sum((w_lab - new_c[0]) ** 2, axis=1)
                min_d2 = np.minimum(min_d2, d2_new)

            # 4 vectorized weighted Lloyd refinement iterations
            k_now = len(centers)
            dists2 = np.sum((w_lab[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            for _ in range(4):
                lbl = np.argmin(dists2, axis=1)
                w_sum = np.bincount(lbl, weights=w_cnt, minlength=k_now)
                non_empty = w_sum > 1e-6
                for ch_i in range(3):
                    ch_sum = np.bincount(lbl, weights=w_cnt * w_lab[:, ch_i], minlength=k_now)
                    centers[non_empty, ch_i] = (ch_sum[non_empty] / w_sum[non_empty]).astype(np.float32)
                dists2 = np.sum((w_lab[:, None, :] - centers[None, :, :]) ** 2, axis=2)

            min_d2 = np.min(dists2, axis=1)
            mean_de = float(np.sum(w_cnt * np.sqrt(np.maximum(0.0, min_d2))) / tot_w)
            sim_k = 100.0 * math.exp(-mean_de / 32.0)
            curve.append((k_eff, mean_de, sim_k))

        elbow_k = curve[-1][0]
        for idx_c in range(len(curve)):
            k_cur, de_cur, sim_cur = curve[idx_c]
            if de_cur <= 2.7:
                elbow_k = k_cur
                break
            if idx_c + 1 < len(curve):
                k_nxt, _de_nxt, sim_nxt = curve[idx_c + 1]
                slope = (sim_nxt - sim_cur) / max(1, k_nxt - k_cur)
                if sim_cur >= 91.5 and slope < 0.055:
                    elbow_k = k_cur
                    break
        elbow_k = max(2, min(64, elbow_k + white_bonus))

    if exact_unique <= 16 or (elbow_k <= 10 and edge_density < 0.14):
        kind = "flat_graphic"
    elif elbow_k <= 20:
        kind = "anime_clean"
    elif elbow_k <= 34:
        kind = "portrait_smooth"
    else:
        kind = "complex_photo"

    return ImageComplexityProfile(
        exact_unique_colors=exact_unique,
        significant_lab_bins=sig_bins,
        elbow_k=elbow_k,
        white_border_ratio=white_border_ratio,
        ambiguous_white_bg=ambiguous_white_bg,
        edge_density=edge_density,
        chroma_90=chroma_90,
        image_kind=kind,
    )


def _build_k_candidates(
    profile: ImageComplexityProfile,
    mode: str,
    for_ai: bool = False,
) -> List[int]:
    """
    Build a compact adaptive list of 4-6 color counts K centered around the image's true
    perceptual elbow, never bloating low-color graphics with unnecessary high K.
    """
    max_k = 36 if mode == "layers" else 64
    white_bonus = 1 if profile.white_border_ratio >= 0.55 else 0
    exact_k: Optional[int] = None
    if profile.exact_unique_colors <= max_k:
        exact_k = max(2, min(max_k, profile.exact_unique_colors + white_bonus))
        cap_k = min(max_k, max(exact_k, profile.elbow_k + 4))
    else:
        cap_k = max_k

    ek = max(3, min(cap_k, profile.elbow_k))
    factors = (0.55, 0.78, 1.0, 1.28, 1.58) if not for_ai else (0.55, 0.80, 1.0, 1.30, 1.60)
    raw = [max(2, min(cap_k, int(round(ek * f)))) for f in factors]
    if exact_k is not None:
        raw.append(exact_k)
    if ek >= 18 and not for_ai:
        raw.append(max(6, int(round(ek * 0.42))))

    # Deduplicate and thin out near-identical K values while preserving exact_k and ek
    anchors = {ek}
    if exact_k is not None:
        anchors.add(exact_k)

    uniq = sorted(set(raw))
    pruned: List[int] = []
    for k_val in uniq:
        if not pruned:
            pruned.append(k_val)
            continue
        min_gap = 2 if k_val <= 12 else 4
        if k_val - pruned[-1] < min_gap:
            if k_val in anchors and pruned[-1] not in anchors:
                pruned[-1] = k_val
        else:
            pruned.append(k_val)

    max_len = 5 if for_ai else 6
    if len(pruned) > max_len:
        # Keep lowest, highest, and values closest to elbow_k
        keep = {pruned[0], pruned[-1]}
        for a in anchors:
            if a in pruned:
                keep.add(a)
        for k_val in sorted(pruned, key=lambda v: abs(v - ek)):
            if len(keep) >= max_len:
                break
            keep.add(k_val)
        pruned = sorted(keep)

    return pruned or [max(2, min(max_k, ek))]


def recommend_ai_settings(
    img: Image.Image,
    mode: str,
    palette_swatches: Optional[Sequence[PaletteSwatch]] = None,
    keep_aspect: bool = True,
    cancel_check: Optional[Callable[[], bool]] = None,
    current_ai_quality: Optional[str] = None,
) -> dict:
    """
    Fast (<180ms) AI Ressam (GPU) auto-settings recommender across ALL modes.
    Replaces broken Canny edge-density heuristics with true perceptual color-elbow +
    real-palette verification + bidirectional ai_quality ('hizli' / 'dengeli' / 'monalisa').
    Preserves explicit 'monalisa_v2' selection when user chose AI Ressam v2.
    """
    def _cancelled() -> bool:
        return bool(cancel_check and cancel_check())

    profile = analyze_image_complexity(img)
    if _cancelled():
        return {"cancelled": True, "settings": {}, "summary": ""}

    # Smart skip_white decision (border connectedness check for ambiguous borders)
    if mode == "outline":
        skip_white = True
    elif profile.white_border_ratio >= 0.65:
        skip_white = True
    elif profile.ambiguous_white_bg:
        resized_chk, _ = fit_image_to_canvas(img, (0, 0, 220, 220), keep_aspect=keep_aspect)
        bm = _border_background_mask(np.array(resized_chk, dtype=np.uint8), threshold=232)
        skip_white = float(np.mean(bm)) >= 0.16
    else:
        skip_white = False

    # Preserve AI Ressam v2 if user explicitly selected it; otherwise pick best v1 tier bidirectionally
    if current_ai_quality == "monalisa_v2":
        ai_q = "monalisa_v2"
    elif mode == "outline":
        ai_q = "monalisa" if profile.edge_density >= 0.085 else "dengeli"
    elif profile.image_kind == "flat_graphic" and profile.edge_density < 0.032:
        ai_q = "hizli"
    elif profile.image_kind == "complex_photo" and profile.edge_density >= 0.068:
        ai_q = "monalisa"
    elif profile.elbow_k >= 34 and profile.edge_density >= 0.082:
        ai_q = "monalisa"
    else:
        ai_q = "dengeli"

    q_names = {
        "hizli": "Hızlı",
        "dengeli": "Dengeli",
        "monalisa": "Mona Lisa Ultra",
        "monalisa_v2": "AI v2 Ultra",
    }
    cfg: dict = {"skip_white": skip_white, "ai_quality": ai_q}

    if mode in ("hex", "wheel", "layers"):
        k_cands = _build_k_candidates(profile, mode=mode, for_ai=True)
        resized_v, _ = fit_image_to_canvas(img, (0, 0, 260, 260), keep_aspect=keep_aspect)
        rgb_v = np.array(resized_v, dtype=np.uint8)
        bg_v = _border_background_mask(rgb_v, threshold=232) if skip_white else None
        has_wb = bool(bg_v is not None and np.any(bg_v))

        best_score = -1e9
        best_k = k_cands[0]
        best_ceil = 0.0
        k_pen_rate = 0.032 if mode == "layers" else 0.014

        for k_val in k_cands:
            if _cancelled():
                return {"cancelled": True, "settings": {}, "summary": ""}
            pal_rgb = _extract_kmeans_palette(rgb_v, k_val, skip_white=has_wb)
            idx_q = _quantize_to_palette(rgb_v, pal_rgb, dither=False)
            q_rgb = pal_rgb[idx_q]
            if has_wb and bg_v is not None:
                q_rgb = q_rgb.copy()
                q_rgb[bg_v] = 255
            q_img = Image.fromarray(q_rgb, mode="RGB")
            sim_ceil = compute_similarity_score(resized_v, q_img, mode="color")
            k_pen = min(0.65, k_pen_rate * float(k_val))
            score = sim_ceil - k_pen
            if score > best_score:
                best_score = score
                best_k = k_val
                best_ceil = sim_ceil

        cfg["num_colors"] = best_k
        bg_txt = "Beyaz Atla" if skip_white else "Tam Arka Plan"
        summary = (
            f"AI Oto-Ayar: {best_k} renk (palet tavanı %{best_ceil:.1f}), {bg_txt}, "
            f"{q_names[ai_q]} seçildi — GPU hesaplıyor..."
        )
    elif mode == "palette":
        bg_txt = "Beyaz Atla" if skip_white else "Tam Arka Plan"
        n_pal = len(palette_swatches) if palette_swatches else 0
        summary = (
            f"AI Oto-Ayar (Palet • {n_pal} renk): {bg_txt}, {q_names[ai_q]} seçildi — GPU hesaplıyor..."
        )
    else:
        summary = f"AI Oto-Ayar (Çizgi/Eskiz): {q_names[ai_q]} seçildi — GPU hesaplıyor..."

    return {"cancelled": False, "settings": cfg, "summary": summary, "profile": profile}


def auto_optimize_settings(
    img: Image.Image,
    canvas_rect: Tuple[int, int, int, int],
    mode: str,  # "outline" | "palette" | "wheel" | "hex" | "layers"
    palette_swatches: Optional[Sequence[PaletteSwatch]] = None,
    keep_aspect: bool = True,
    pixel_grid_mode: bool = False,
    grid_cols: int = 32,
    grid_rows: int = 32,
    point_delay: float = 0.0016,
    stroke_delay: float = 0.0045,
    roblox_mode: bool = False,
    artist_mode: bool = False,
    fast_smart_mode: bool = False,
    hd_detail_pass: bool = True,
    no_white_color: bool = False,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """
    Two-Stage Real-Canvas Tournament Auto-Optimizer:
      - Stage 0: Fast (~8ms) intrinsic perceptual color-elbow & complexity analysis.
      - Stage 1: Fast 360px proxy sweep over adaptive low-to-high K, step, smooth, dither,
        outline, and (when ambiguous) skip_white — with cancellation support.
      - Stage 2: Re-evaluates the Top 3 distinct finalists directly on the REAL `canvas_rect`
        so proxy downscaling can NEVER invert rankings or pick bloated color counts!
    Returns dict with keys: 'settings', 'plan', 'summary' (and optional 'cancelled': True).
    """
    def _cancelled() -> bool:
        return bool(cancel_check and cancel_check())

    def _emit_prog(pct: float, msg: str) -> None:
        if progress_cb and not _cancelled():
            progress_cb(pct, msg)

    def _cancel_ret() -> dict:
        return {"cancelled": True, "settings": {}, "plan": None, "summary": ""}

    cx, cy, cw, ch = canvas_rect
    # Compact 360px proxy speeds Stage 1 by ~3x, letting Stage 2 verify Top-3 on REAL canvas_rect!
    proxy_scale = min(1.0, 360.0 / max(1, cw, ch))
    proxy_rect = (0, 0, max(64, int(round(cw * proxy_scale))), max(64, int(round(ch * proxy_scale))))

    use_fast_smart = bool(fast_smart_mode) and not bool(pixel_grid_mode)
    use_artist = (bool(artist_mode) or use_fast_smart) and not bool(pixel_grid_mode)
    summary_prefix = "⚡ Hızlı Akıllı Oto-Ayar" if use_fast_smart else ("Ressam Oto-Ayar" if use_artist else "Oto-Ayar")

    if use_fast_smart:
        from artist_engine import build_fast_smart_color_plan, build_fast_smart_outline_plan
    elif use_artist:
        from artist_engine import build_artist_color_plan, build_artist_outline_plan

    _emit_prog(4.0, "🔍 Görsel renk ve detay karmaşıklığı ölçülüyor...")
    profile = analyze_image_complexity(img)
    if _cancelled():
        return _cancel_ret()

    skip_white_default = profile.white_border_ratio >= 0.65

    # =========================================================================
    # 1. OUTLINE MODE
    # =========================================================================
    if mode == "outline":
        def _make_outline(target_rect, style: str, det: int, eps: float) -> DrawPlan:
            if use_fast_smart:
                return build_fast_smart_outline_plan(
                    img,
                    canvas_rect=target_rect,
                    outline_style=style,
                    detail_level=det,
                    simplify_eps=eps,
                    keep_aspect=keep_aspect,
                    point_delay=point_delay,
                    stroke_delay=stroke_delay,
                    roblox_mode=roblox_mode,
                )
            if use_artist:
                return build_artist_outline_plan(
                    img,
                    canvas_rect=target_rect,
                    outline_style=style,
                    detail_level=det,
                    simplify_eps=eps,
                    keep_aspect=keep_aspect,
                    point_delay=point_delay,
                    stroke_delay=stroke_delay,
                    roblox_mode=roblox_mode,
                )
            return build_outline_plan(
                img,
                canvas_rect=target_rect,
                outline_style=style,
                detail_level=det,
                simplify_eps=eps,
                keep_aspect=keep_aspect,
                point_delay=point_delay,
                stroke_delay=stroke_delay,
                roblox_mode=roblox_mode,
            )

        style_grid: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
            (("manga", (58, 72, 85)), ("ultra_sketch", (55, 70, 82)), ("sketch", (55, 70, 82)), ("canny", (55, 75)))
            if use_artist
            else (
                ("manga", (58, 72, 85)),
                ("ultra_sketch", (55, 70, 82)),
                ("sketch", (55, 70, 82)),
                ("lineart", (55, 72)),
                ("canny", (55, 75)),
            )
        )

        outline_cands: List[Tuple[float, dict]] = []
        total_s1 = sum(len(ds) for _, ds in style_grid) + 3
        done_s1 = 0
        for style, details in style_grid:
            for det in details:
                if _cancelled():
                    return _cancel_ret()
                p = _make_outline(proxy_rect, style, det, 1.0)
                sc = p.similarity_score - min(0.15, p.total_strokes * 0.000015)
                outline_cands.append((sc, {"outline_style": style, "detail_level": det, "simplify_eps": 1.0}))
                done_s1 += 1
                _emit_prog(8.0 + (done_s1 / max(1, total_s1)) * 52.0, f"🔍 Eskiz stilleri test ediliyor ({done_s1}/{total_s1})...")

        outline_cands.sort(key=lambda x: x[0], reverse=True)
        top_s1 = outline_cands[0][1]
        for eps in (0.8, 1.2, 1.8):
            if _cancelled():
                return _cancel_ret()
            p = _make_outline(proxy_rect, top_s1["outline_style"], top_s1["detail_level"], eps)
            sc = p.similarity_score - min(0.15, p.total_strokes * 0.000015)
            outline_cands.append(
                (sc, {"outline_style": top_s1["outline_style"], "detail_level": top_s1["detail_level"], "simplify_eps": eps})
            )
            done_s1 += 1
            _emit_prog(8.0 + (done_s1 / max(1, total_s1)) * 52.0, "🔍 Çizgi sadeleştirmesi ayarlanıyor...")

        # Pick Top 3 distinct finalists (prefer distinct styles so real canvas resolves true winner)
        outline_cands.sort(key=lambda x: x[0], reverse=True)
        finalists: List[dict] = []
        seen_keys = set()
        for _sc, cfg_c in outline_cands:
            key_c = (cfg_c["outline_style"], cfg_c["detail_level"], cfg_c["simplify_eps"])
            if key_c in seen_keys:
                continue
            seen_keys.add(key_c)
            finalists.append(cfg_c)
            if len(finalists) >= 3:
                break

        best_real_sc = -1e9
        best_cfg = finalists[0]
        final_plan: Optional[DrawPlan] = None
        for fi, cfg_f in enumerate(finalists, start=1):
            if _cancelled():
                return _cancel_ret()
            _emit_prog(62.0 + (fi / max(1, len(finalists))) * 34.0, f"🎯 Gerçek tuvalde finalist {fi}/{len(finalists)} doğrulanıyor...")
            p_real = _make_outline(
                canvas_rect,
                cfg_f["outline_style"],
                cfg_f["detail_level"],
                cfg_f["simplify_eps"],
            )
            sc_real = p_real.similarity_score - min(0.15, p_real.total_strokes * 0.000015)
            if sc_real > best_real_sc:
                best_real_sc = sc_real
                best_cfg = dict(cfg_f)
                final_plan = p_real

        assert final_plan is not None
        style_map = {
            "manga": "Çizgisiz (Manga / Mürekkep)",
            "ultra_sketch": "Ultra Portre (Akış Gölgeli)",
            "sketch": "Karakalem (Akış Gölgeli)",
            "lineart": "Anime",
            "canny": "Kenar",
        }
        style_tr = style_map.get(best_cfg["outline_style"], "Çizgisiz (Manga)")
        summary = (
            f"{summary_prefix}: {style_tr}, Detay {best_cfg['detail_level']}, "
            f"Sadeleştirme {best_cfg['simplify_eps']:.1f} • Benzerlik %{final_plan.similarity_score:.1f}"
        )
        return {"settings": best_cfg, "plan": final_plan, "summary": summary}

    # =========================================================================
    # 2. PALETTE MODE
    # =========================================================================
    if mode == "palette":
        if not palette_swatches:
            raise ValueError("Palet modunda otomatik optimizasyon için önce renk paletini tanıtın.")

        def _make_palette(
            target_rect,
            stp: int,
            sm: bool,
            dith: bool,
            outline: bool,
            sw_flag: bool,
            hd_min_gain: float = 0.0,
        ) -> DrawPlan:
            if use_fast_smart:
                return build_fast_smart_color_plan(
                    img,
                    canvas_rect=target_rect,
                    mode="palette",
                    palette_swatches=palette_swatches,
                    brush_step=stp,
                    skip_white=sw_flag,
                    no_white_color=no_white_color,
                    add_outline=outline,
                    smooth_edges=sm,
                    hd_detail_pass=hd_detail_pass,
                    keep_aspect=keep_aspect,
                    point_delay=point_delay,
                    stroke_delay=stroke_delay,
                    roblox_mode=roblox_mode,
                )
            if use_artist:
                return build_artist_color_plan(
                    img,
                    canvas_rect=target_rect,
                    mode="palette",
                    palette_swatches=palette_swatches,
                    brush_step=stp,
                    skip_white=sw_flag,
                    no_white_color=no_white_color,
                    add_outline=outline,
                    smooth_edges=sm,
                    hd_detail_pass=hd_detail_pass,
                    keep_aspect=keep_aspect,
                    point_delay=point_delay,
                    stroke_delay=stroke_delay,
                    roblox_mode=roblox_mode,
                    hd_min_gain=hd_min_gain,
                )
            return build_palette_plan(
                img,
                canvas_rect=target_rect,
                palette_swatches=palette_swatches,
                brush_step=stp,
                dither=dith,
                skip_white=sw_flag,
                no_white_color=no_white_color,
                add_outline=outline,
                smooth_edges=sm,
                pixel_grid_mode=pixel_grid_mode,
                grid_cols=grid_cols,
                grid_rows=grid_rows,
                keep_aspect=keep_aspect,
                point_delay=point_delay,
                stroke_delay=stroke_delay,
                roblox_mode=roblox_mode,
            )

        if pixel_grid_mode or use_fast_smart:
            steps_to_try = [3] if use_fast_smart else [2]
        elif use_artist:
            steps_to_try = [2, 3] if ch <= 820 else [2, 3, 4]
        else:
            steps_to_try = [1, 2, 3] if ch <= 760 else [2, 3]

        base_cands: List[dict] = []
        for stp in steps_to_try:
            base_cands.append({"brush_step": stp, "smooth_edges": True, "dither": False, "skip_white": skip_white_default, "add_outline": False})
            base_cands.append({"brush_step": stp, "smooth_edges": False, "dither": False, "skip_white": skip_white_default, "add_outline": False})
            if not use_artist:
                base_cands.append({"brush_step": stp, "smooth_edges": False, "dither": True, "skip_white": skip_white_default, "add_outline": False})

        scored_pal: List[Tuple[float, dict]] = []
        eval_rect_s1 = canvas_rect if pixel_grid_mode else proxy_rect
        for ci, cfg_c in enumerate(base_cands, start=1):
            if _cancelled():
                return _cancel_ret()
            p = _make_palette(
                eval_rect_s1,
                cfg_c["brush_step"],
                cfg_c["smooth_edges"],
                cfg_c["dither"],
                False,
                cfg_c["skip_white"],
            )
            sc = p.similarity_score - min(0.15, p.total_strokes * 0.000004)
            scored_pal.append((sc, cfg_c))
            _emit_prog(10.0 + (ci / max(1, len(base_cands))) * 45.0, f"🔍 Palet ayarları taranıyor ({ci}/{len(base_cands)})...")

        scored_pal.sort(key=lambda x: x[0], reverse=True)
        top_p = scored_pal[0][1]

        if profile.ambiguous_white_bg and not _cancelled():
            alt_sw = dict(top_p, skip_white=not top_p["skip_white"])
            p_sw = _make_palette(eval_rect_s1, alt_sw["brush_step"], alt_sw["smooth_edges"], alt_sw["dither"], False, alt_sw["skip_white"])
            scored_pal.append((p_sw.similarity_score - min(0.15, p_sw.total_strokes * 0.000004), alt_sw))

        if not pixel_grid_mode and not roblox_mode and not _cancelled():
            alt_out = dict(top_p, add_outline=True)
            p_out = _make_palette(eval_rect_s1, alt_out["brush_step"], alt_out["smooth_edges"], alt_out["dither"], True, alt_out["skip_white"])
            scored_pal.append((p_out.similarity_score - min(0.15, p_out.total_strokes * 0.000004) - 0.35, alt_out))

        scored_pal.sort(key=lambda x: x[0], reverse=True)
        finalists_p: List[dict] = []
        seen_p = set()
        for _sc, cfg_c in scored_pal:
            key_p = (cfg_c["brush_step"], cfg_c["smooth_edges"], cfg_c["dither"], cfg_c["skip_white"], cfg_c["add_outline"])
            if key_p in seen_p:
                continue
            seen_p.add(key_p)
            finalists_p.append(cfg_c)
            if len(finalists_p) >= (1 if pixel_grid_mode else 3):
                break

        best_real_sc = -1e9
        best_cfg = finalists_p[0]
        final_plan = None
        for fi, cfg_f in enumerate(finalists_p, start=1):
            if _cancelled():
                return _cancel_ret()
            _emit_prog(60.0 + (fi / max(1, len(finalists_p))) * 36.0, f"🎯 Gerçek tuvalde finalist {fi}/{len(finalists_p)} doğrulanıyor...")
            p_real = _make_palette(
                canvas_rect,
                cfg_f["brush_step"],
                cfg_f["smooth_edges"],
                cfg_f["dither"],
                cfg_f["add_outline"],
                cfg_f["skip_white"],
                hd_min_gain=0.35 if (use_artist and hd_detail_pass) else 0.0,
            )
            out_pen = 0.35 if cfg_f["add_outline"] else 0.0
            sc_real = p_real.similarity_score - min(0.15, p_real.total_strokes * 0.000004) - out_pen
            if sc_real > best_real_sc:
                best_real_sc = sc_real
                best_cfg = dict(cfg_f)
                final_plan = p_real

        assert final_plan is not None
        if use_artist and hd_detail_pass:
            best_cfg["hd_detail_pass"] = bool(final_plan.hd_detail_applied)
        extras = []
        if best_cfg["dither"]:
            extras.append("Dithering")
        if best_cfg["smooth_edges"]:
            extras.append("Pürüzsüz")
        if best_cfg["add_outline"]:
            extras.append("+Kontur")
        if best_cfg["skip_white"]:
            extras.append("Beyaz Atla")
        if no_white_color:
            extras.append("Beyaz Yok")
        extra_txt = (", " + ", ".join(extras)) if extras else ""
        summary = (
            f"{summary_prefix}: {best_cfg['brush_step']} px aralık{extra_txt} • "
            f"Benzerlik %{final_plan.similarity_score:.1f}"
        )
        return {"settings": best_cfg, "plan": final_plan, "summary": summary}

    # =========================================================================
    # 3. COLOR MODES: "hex" | "wheel" | "layers"
    # =========================================================================
    k_candidates = _build_k_candidates(profile, mode=mode, for_ai=False)
    if use_fast_smart:
        k_candidates = sorted({min(20, k) for k in k_candidates if k >= 12} | {14, 18, 20})
    k_pen_rate = 0.025 if mode == "layers" else 0.008

    def _make_color(
        target_rect,
        k_val: int,
        stp: int,
        sm: bool,
        dith: bool,
        outline: bool,
        sw_flag: bool,
        hd_min_gain: float = 0.0,
    ) -> DrawPlan:
        if use_fast_smart:
            return build_fast_smart_color_plan(
                img,
                canvas_rect=target_rect,
                mode=mode,
                num_colors=k_val,
                brush_step=stp,
                skip_white=sw_flag,
                no_white_color=no_white_color,
                add_outline=outline,
                smooth_edges=sm,
                hd_detail_pass=hd_detail_pass,
                keep_aspect=keep_aspect,
                point_delay=point_delay,
                stroke_delay=stroke_delay,
                roblox_mode=roblox_mode,
            )
        if use_artist:
            return build_artist_color_plan(
                img,
                canvas_rect=target_rect,
                mode=mode,
                num_colors=k_val,
                brush_step=stp,
                skip_white=sw_flag,
                no_white_color=no_white_color,
                add_outline=outline,
                smooth_edges=sm,
                hd_detail_pass=hd_detail_pass,
                keep_aspect=keep_aspect,
                point_delay=point_delay,
                stroke_delay=stroke_delay,
                roblox_mode=roblox_mode,
                hd_min_gain=hd_min_gain,
            )
        return build_hex_or_layer_plan(
            img,
            canvas_rect=target_rect,
            mode=mode,
            num_colors=k_val,
            brush_step=stp,
            dither=dith,
            skip_white=sw_flag,
            no_white_color=no_white_color,
            add_outline=outline,
            smooth_edges=sm,
            pixel_grid_mode=pixel_grid_mode,
            grid_cols=grid_cols,
            grid_rows=grid_rows,
            keep_aspect=keep_aspect,
            point_delay=point_delay,
            stroke_delay=stroke_delay,
            roblox_mode=roblox_mode,
        )

    def _score_color(plan: DrawPlan, k_val: int, add_outline: bool = False) -> float:
        # Pure perceptual similarity minus gentle parsimony tie-breaker so redundant high K
        # never wins on noise/ties, while genuine similarity gains ALWAYS win!
        k_pen = min(0.45, k_pen_rate * float(k_val))
        stroke_tie = min(0.15, float(plan.total_strokes) * 0.000004)
        out_pen = 0.35 if add_outline else 0.0
        return plan.similarity_score - k_pen - stroke_tie - out_pen

    # Fast path for Pixel Grid (Starving Artists): grid is tiny -> evaluate directly on real canvas_rect!
    if pixel_grid_mode:
        best_sc = -1e9
        best_cfg = {
            "num_colors": k_candidates[0],
            "brush_step": 2,
            "smooth_edges": False,
            "dither": False,
            "skip_white": skip_white_default,
            "add_outline": False,
        }
        final_plan = None
        grid_cands = [(kv, sm) for kv in k_candidates for sm in (False, True)]
        for gi, (kv, sm) in enumerate(grid_cands, start=1):
            if _cancelled():
                return _cancel_ret()
            p = _make_color(canvas_rect, kv, 2, sm, False, False, skip_white_default)
            sc = _score_color(p, kv, False)
            if sc > best_sc:
                best_sc = sc
                best_cfg.update({"num_colors": kv, "smooth_edges": sm})
                final_plan = p
            _emit_prog(15.0 + (gi / max(1, len(grid_cands))) * 80.0, f"🔍 Piksel ızgara renk sayısı aranıyor ({gi}/{len(grid_cands)})...")

        assert final_plan is not None
        summary = (
            f"{summary_prefix} (Piksel): {best_cfg['num_colors']} renk • "
            f"Benzerlik %{final_plan.similarity_score:.1f}"
        )
        return {"settings": best_cfg, "plan": final_plan, "summary": summary}

    # --- Stage 1A: Fast Adaptive K Sweep on 360px Proxy ---
    stage1_step = 2
    k_stage_results: List[Tuple[float, int, DrawPlan]] = []
    all_proxy_cands: List[Tuple[float, dict]] = []

    for ki, k_val in enumerate(k_candidates, start=1):
        if _cancelled():
            return _cancel_ret()
        _emit_prog(
            8.0 + (ki / max(1, len(k_candidates))) * 30.0,
            f"🔍 Renk sayısı test ediliyor: {k_val} renk ({ki}/{len(k_candidates)})...",
        )
        p = _make_color(proxy_rect, k_val, stage1_step, True, False, False, skip_white_default)
        sc = _score_color(p, k_val, False)
        k_stage_results.append((sc, k_val, p))
        all_proxy_cands.append(
            (
                sc,
                {
                    "num_colors": k_val,
                    "brush_step": stage1_step,
                    "smooth_edges": True,
                    "dither": False,
                    "skip_white": skip_white_default,
                    "add_outline": False,
                },
            )
        )

    k_stage_results.sort(key=lambda x: x[0], reverse=True)
    best_k_proxy = k_stage_results[0][1]
    best_k_sc = k_stage_results[0][0]

    # --- Stage 1B: Refine brush_step, smooth_edges, dither, skip_white, add_outline on Proxy ---
    if use_fast_smart:
        steps_to_try = [stage1_step]  # Fast Smart auto-sizes its 3 brushes; brush_step is unused (3x faster auto-opt!)
    elif use_artist:
        steps_to_try = [2, 3] if ch <= 820 else [2, 3, 4]
    else:
        steps_to_try = [1, 2, 3] if ch <= 760 else [2, 3]

    refine_list: List[dict] = []
    for stp in steps_to_try:
        for sm in (True, False):
            if stp == stage1_step and sm is True:
                continue  # already evaluated in Stage 1A
            refine_list.append(
                {
                    "num_colors": best_k_proxy,
                    "brush_step": stp,
                    "smooth_edges": sm,
                    "dither": False,
                    "skip_white": skip_white_default,
                    "add_outline": False,
                }
            )

    # Allow Classic Floyd-Steinberg dither test on smooth/complex photos with modest K (C-speed Pillow ~3ms!)
    if not use_artist and profile.image_kind in ("portrait_smooth", "complex_photo") and best_k_proxy <= 28:
        refine_list.append(
            {
                "num_colors": best_k_proxy,
                "brush_step": stage1_step,
                "smooth_edges": False,
                "dither": True,
                "skip_white": skip_white_default,
                "add_outline": False,
            }
        )

    for ri, cfg_r in enumerate(refine_list, start=1):
        if _cancelled():
            return _cancel_ret()
        _emit_prog(
            40.0 + (ri / max(1, len(refine_list))) * 22.0,
            f"🔍 Fırça & pürüzsüzlük ayarları taranıyor ({ri}/{len(refine_list)})...",
        )
        p_r = _make_color(
            proxy_rect,
            cfg_r["num_colors"],
            cfg_r["brush_step"],
            cfg_r["smooth_edges"],
            cfg_r["dither"],
            cfg_r["add_outline"],
            cfg_r["skip_white"],
        )
        all_proxy_cands.append((_score_color(p_r, cfg_r["num_colors"], False), cfg_r))

    all_proxy_cands.sort(key=lambda x: x[0], reverse=True)
    top_cfg = all_proxy_cands[0][1]

    # Check ambiguous white background & optional outline on best proxy config
    if profile.ambiguous_white_bg and not _cancelled():
        alt_sw = dict(top_cfg, skip_white=not top_cfg["skip_white"])
        p_sw = _make_color(
            proxy_rect,
            alt_sw["num_colors"],
            alt_sw["brush_step"],
            alt_sw["smooth_edges"],
            alt_sw["dither"],
            False,
            alt_sw["skip_white"],
        )
        all_proxy_cands.append((_score_color(p_sw, alt_sw["num_colors"], False), alt_sw))

    if not roblox_mode and not _cancelled():
        alt_out = dict(top_cfg, add_outline=True)
        p_out = _make_color(
            proxy_rect,
            alt_out["num_colors"],
            alt_out["brush_step"],
            alt_out["smooth_edges"],
            alt_out["dither"],
            True,
            alt_out["skip_white"],
        )
        all_proxy_cands.append((_score_color(p_out, alt_out["num_colors"], True), alt_out))

    # --- Build Diverse Top-3 Finalists for Real-Canvas Verification ---
    # Guarantee we test: (1) #1 overall proxy winner, (2) best runner-up with a DIFFERENT K
    # (using the winning step/smooth/skip_white!), and (3) next distinct best config — so proxy
    # downscaling can NEVER cause rank inversion between low-K and high-K on the real canvas!
    all_proxy_cands.sort(key=lambda x: x[0], reverse=True)
    winner_p = dict(all_proxy_cands[0][1])
    finalists_c: List[dict] = [winner_p]
    seen_c = {
        (
            winner_p["num_colors"],
            winner_p["brush_step"],
            winner_p["smooth_edges"],
            winner_p["dither"],
            winner_p["skip_white"],
            winner_p["add_outline"],
        )
    }

    # Include strong runner-up K values (especially a leaner lower K if close!) with winning step/smooth
    for sc_k, kv, _pk in k_stage_results[1:]:
        if len(finalists_c) >= 3:
            break
        if best_k_sc - sc_k <= 1.8:
            cand_k = dict(winner_p, num_colors=kv)
            key_k = (
                cand_k["num_colors"],
                cand_k["brush_step"],
                cand_k["smooth_edges"],
                cand_k["dither"],
                cand_k["skip_white"],
                cand_k["add_outline"],
            )
            if key_k not in seen_c:
                seen_c.add(key_k)
                finalists_c.append(cand_k)

    # Fill remaining finalist slot (up to 3) from top overall proxy candidates
    for _sc, cfg_c in all_proxy_cands[1:]:
        if len(finalists_c) >= 3:
            break
        key_c = (
            cfg_c["num_colors"],
            cfg_c["brush_step"],
            cfg_c["smooth_edges"],
            cfg_c["dither"],
            cfg_c["skip_white"],
            cfg_c["add_outline"],
        )
        if key_c not in seen_c:
            seen_c.add(key_c)
            finalists_c.append(dict(cfg_c))

    # --- Stage 2: REAL-CANVAS TOURNAMENT (Ground-Truth Similarity Winner!) ---
    best_real_sc = -1e9
    best_cfg = finalists_c[0]
    final_plan = None
    for fi, cfg_f in enumerate(finalists_c, start=1):
        if _cancelled():
            return _cancel_ret()
        _emit_prog(
            64.0 + (fi / max(1, len(finalists_c))) * 33.0,
            f"🎯 Gerçek tuvalde finalist {fi}/{len(finalists_c)} doğrulanıyor ({cfg_f['num_colors']} renk, {cfg_f['brush_step']} px)...",
        )
        p_real = _make_color(
            canvas_rect,
            cfg_f["num_colors"],
            cfg_f["brush_step"],
            cfg_f["smooth_edges"],
            cfg_f["dither"],
            cfg_f["add_outline"],
            cfg_f["skip_white"],
            hd_min_gain=0.35 if (use_artist and hd_detail_pass) else 0.0,
        )
        sc_real = _score_color(p_real, cfg_f["num_colors"], cfg_f["add_outline"])
        if sc_real > best_real_sc:
            best_real_sc = sc_real
            best_cfg = dict(cfg_f)
            final_plan = p_real

    assert final_plan is not None
    if use_artist and hd_detail_pass:
        best_cfg["hd_detail_pass"] = bool(final_plan.hd_detail_applied)

    extras = []
    if best_cfg["smooth_edges"]:
        extras.append("Pürüzsüz")
    if best_cfg["dither"]:
        extras.append("Dithering")
    if best_cfg["add_outline"]:
        extras.append("+Kontur")
    if best_cfg["skip_white"]:
        extras.append("Beyaz Atla")
    if no_white_color:
        extras.append("Beyaz Yok")
    if use_artist and hd_detail_pass and best_cfg.get("hd_detail_pass"):
        extras.append("1px HD")
    extra_txt = (", " + ", ".join(extras)) if extras else ""
    summary = (
        f"{summary_prefix}: {best_cfg['num_colors']} renk (görsel optimal: ~{profile.elbow_k}), "
        f"{best_cfg['brush_step']} px aralık{extra_txt} • Benzerlik %{final_plan.similarity_score:.1f}"
    )
    return {"settings": best_cfg, "plan": final_plan, "summary": summary}
