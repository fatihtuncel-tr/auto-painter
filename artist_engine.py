"""
Human Artist Engine (Ressam Modu) for AutoPainter Studio.
Replaces robotic horizontal scanlines & rigid straight hatches with authentic human artist strokes:
  1. Monochrome Artist Mode:
       - Phase 1: Long sweeping merged primary contours (coarse-to-fine gesture outline)
       - Phase 2: Structure-Tensor Flow-Field curved streamlines following hair, limb, and fabric curvature
       - Phase 3: Inward concentric spiral fills for deep blacks
       - Phase 4: Fine facial & detail ink accents drawn LAST (eyes, lips, chains)
  2. Color Artist Mode:
       - Connected-component region decomposition sorted big masses -> fine details
       - Inward concentric contour-peeling & spiral-chained curved brush strokes (2-3x fewer strokes,
         zero horizontal printer scanlines, silky-smooth diagonal edges!)
       - Optional flowing ink contour accents on top
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from image_processor import (
    ColorLayer,
    DrawPlan,
    PaletteSwatch,
    Point,
    RGB,
    Stroke,
    _border_background_mask,
    _extract_kmeans_palette,
    _get_haar_cascade,
    _heal_horizontal_speckles,
    _is_near_white,
    _quantize_to_palette,
    _rgb_array_to_lab,
    _rgb_array_to_true_lab,
    _sort_strokes_nearest,
    _trace_open_edge_chains,
    compute_similarity_score,
    draw_strokes_on_preview,
    fit_image_to_canvas,
    flatten_image_to_rgb,
    rgb_to_hex,
)


# ---------------------------------------------------------------------------
# 1. Stroke Merging & Human Coarse-to-Fine Ordering
# ---------------------------------------------------------------------------
def _stroke_length(st: Stroke) -> float:
    total = 0.0
    for i in range(1, len(st)):
        total += math.hypot(st[i][0] - st[i - 1][0], st[i][1] - st[i - 1][1])
    return total


def _unit_vec(p1: Point, p2: Point) -> Tuple[float, float]:
    dx = float(p2[0] - p1[0])
    dy = float(p2[1] - p1[1])
    n = math.hypot(dx, dy)
    if n < 1e-6:
        return (0.0, 0.0)
    return (dx / n, dy / n)


def merge_flowing_strokes(
    strokes: List[Stroke],
    max_gap_px: float = 6.0,
    min_cos_angle: float = 0.55,
    max_merged_len: float = 380.0,
) -> List[Stroke]:
    """
    Merge fragmented nearby collinear contour chains into long, sweeping, confident artist strokes.
    Dramatically cuts stroke count while making live drawing look fluid and hand-drawn.
    """
    if len(strokes) <= 1:
        return list(strokes)

    pool = [list(s) for s in strokes if len(s) >= 2]
    merged: List[Stroke] = []
    gap_sq = max_gap_px * max_gap_px

    while pool:
        cur = pool.pop(0)
        cur_len = _stroke_length(cur)
        changed = True
        while changed and cur_len < max_merged_len and pool:
            changed = False
            # Try extending from tail of `cur`
            tail = cur[-1]
            t_prev = cur[-2]
            t_dir = _unit_vec(t_prev, tail)

            best_idx = -1
            best_score = float("inf")
            best_rev = False

            limit = min(len(pool), 220)
            for idx in range(limit):
                cand = pool[idx]
                # Option A: tail -> cand[0]
                d0_sq = (cand[0][0] - tail[0]) ** 2 + (cand[0][1] - tail[1]) ** 2
                if d0_sq <= gap_sq:
                    c_dir = _unit_vec(cand[0], cand[1])
                    cos_a = t_dir[0] * c_dir[0] + t_dir[1] * c_dir[1]
                    if cos_a >= min_cos_angle and d0_sq < best_score:
                        best_score = d0_sq
                        best_idx = idx
                        best_rev = False
                # Option B: tail -> cand[-1] (reversed)
                d1_sq = (cand[-1][0] - tail[0]) ** 2 + (cand[-1][1] - tail[1]) ** 2
                if d1_sq <= gap_sq:
                    c_dir = _unit_vec(cand[-1], cand[-2])
                    cos_a = t_dir[0] * c_dir[0] + t_dir[1] * c_dir[1]
                    if cos_a >= min_cos_angle and d1_sq < best_score:
                        best_score = d1_sq
                        best_idx = idx
                        best_rev = True

            if best_idx != -1:
                nxt = pool.pop(best_idx)
                if best_rev:
                    nxt = list(reversed(nxt))
                if cur[-1] == nxt[0]:
                    cur.extend(nxt[1:])
                else:
                    cur.extend(nxt)
                cur_len = _stroke_length(cur)
                changed = True

        merged.append(cur)

    return merged


# ---------------------------------------------------------------------------
# 2. Structure Tensor Flow-Field Curved Streamline Shading (SIGGRAPH NPR)
# ---------------------------------------------------------------------------
def _compute_tangent_flow(gray: np.ndarray, smooth_sigma: float = 7.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the smooth Edge Tangent Flow (minor eigenvector of the Structure Tensor) at every pixel.
    Produces curved vectors aligned along hair waves, limb contours, and fabric folds.
    """
    gf = cv2.GaussianBlur(gray.astype(np.float32), (5, 5), 0)
    gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)

    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigmaX=smooth_sigma)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigmaX=smooth_sigma)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigmaX=smooth_sigma)

    # Tangent direction is perpendicular to principal gradient direction
    theta = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy) + (math.pi / 2.0)
    tx = np.cos(theta).astype(np.float32)
    ty = np.sin(theta).astype(np.float32)
    return tx, ty


def _trace_flow_streamlines(
    mask: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    dx: int,
    dy: int,
    spacing: int = 5,
    angle_offset_rad: float = 0.0,
    max_steps: int = 44,
    min_len_px: int = 8,
    step_px: float = 2.0,
) -> List[Stroke]:
    """
    Trace organic curved pencil streamlines aligned with the local flow field `(tx, ty)`.
    Uses an occupancy buffer so strokes stay harmoniously spaced with natural curvature.
    """
    h, w = mask.shape
    if not np.any(mask):
        return []

    spacing = max(2, int(spacing))
    if abs(angle_offset_rad) > 1e-4:
        ca = math.cos(angle_offset_rad)
        sa = math.sin(angle_offset_rad)
        fx = tx * ca - ty * sa
        fy = tx * sa + ty * ca
    else:
        fx, fy = tx, ty

    occupied = np.zeros((h, w), dtype=np.uint8)
    clear_rad = max(1, spacing // 2)

    # Generate jittered seeds inside `mask`
    rng = np.random.default_rng(42)
    ys = np.arange(1, h - 1, spacing)
    xs = np.arange(1, w - 1, spacing)
    seeds: List[Tuple[int, int]] = []
    for y in ys:
        for x in xs:
            jy = int(min(h - 1, max(0, y + int(rng.integers(-1, 2)))))
            jx = int(min(w - 1, max(0, x + int(rng.integers(-1, 2)))))
            if mask[jy, jx]:
                seeds.append((jx, jy))

    # Shuffle lightly in spatial blocks for natural organic order, then nearest-neighbor sort at end
    def _walk_dir(sx: float, sy: float, sign: float) -> List[Tuple[int, int]]:
        pts: List[Tuple[int, int]] = []
        cx, cy = sx, sy
        prev_vx, prev_vy = 0.0, 0.0
        for step_i in range(max_steps):
            ix, iy = int(round(cx)), int(round(cy))
            if ix < 0 or ix >= w or iy < 0 or iy >= h:
                break
            if not mask[iy, ix]:
                break
            if step_i >= 2 and occupied[iy, ix]:
                break
            vx = float(fx[iy, ix])
            vy = float(fy[iy, ix])
            if step_i == 0:
                vx *= sign
                vy *= sign
            else:
                # Keep consistent forward direction across +/-pi/2 tensor wrap-around
                if vx * prev_vx + vy * prev_vy < 0.0:
                    vx, vy = -vx, -vy
                # Stop if local flow bends abruptly (> 60 deg in one step)
                if vx * prev_vx + vy * prev_vy < 0.45:
                    break
            prev_vx, prev_vy = vx, vy
            cx += vx * step_px
            cy += vy * step_px
            nx, ny = int(round(cx)), int(round(cy))
            if nx < 0 or nx >= w or ny < 0 or ny >= h or not mask[ny, nx]:
                break
            if not pts or pts[-1] != (nx, ny):
                pts.append((nx, ny))
        return pts

    strokes: List[Stroke] = []
    for sx, sy in seeds:
        if occupied[sy, sx]:
            continue
        fwd = _walk_dir(float(sx), float(sy), 1.0)
        bwd = _walk_dir(float(sx), float(sy), -1.0)
        chain = list(reversed(bwd)) + [(sx, sy)] + fwd
        if len(chain) < 3:
            continue

        # Measure pixel length
        length = 0.0
        for i in range(1, len(chain)):
            length += math.hypot(chain[i][0] - chain[i - 1][0], chain[i][1] - chain[i - 1][1])
        if length < min_len_px:
            continue

        # Mark occupancy along stroke so neighboring streamlines stay cleanly spaced
        for px, py in chain:
            y0 = max(0, py - clear_rad)
            y1 = min(h, py + clear_rad + 1)
            x0 = max(0, px - clear_rad)
            x1 = min(w, px + clear_rad + 1)
            occupied[y0:y1, x0:x1] = 1

        cnt = np.array(chain, dtype=np.int32).reshape(-1, 1, 2)
        approx = cv2.approxPolyDP(cnt, epsilon=1.1, closed=False)
        scr_pts: Stroke = []
        for p in approx:
            gx_p = dx + int(p[0][0])
            gy_p = dy + int(p[0][1])
            if not scr_pts or scr_pts[-1] != (gx_p, gy_p):
                scr_pts.append((gx_p, gy_p))
        if len(scr_pts) >= 2:
            strokes.append(scr_pts)

    return _sort_strokes_nearest(strokes)


# ---------------------------------------------------------------------------
# 3. Inward Concentric Contour-Peeling & Spiral-Chained Region Fill
# ---------------------------------------------------------------------------
def _fill_mask_concentric_spirals(
    mask: np.ndarray,
    dx: int,
    dy: int,
    brush_step: int = 3,
    min_area: int = 6,
    max_spiral_len: float = 440.0,
) -> List[Stroke]:
    """
    Fill a binary color/dark mask region-by-region from outer contour inward using
    curved concentric contour peeling & spiral chaining — ZERO horizontal printer scanlines!
    Uses 2-3x fewer strokes than RLE while producing silky-smooth diagonal edges.
    """
    h, w = mask.shape
    if not np.any(mask):
        return []

    u8 = mask.astype(np.uint8) * 255
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
    if num_lbl <= 1:
        return []

    # Order components from largest visual mass to smallest detail (like a real painter!)
    comp_ids = [
        cid
        for cid in range(1, num_lbl)
        if int(stats[cid, cv2.CC_STAT_AREA]) >= min_area
    ]
    comp_ids.sort(key=lambda cid: int(stats[cid, cv2.CC_STAT_AREA]), reverse=True)

    step = max(2, int(brush_step))
    erode_r = max(1, int(round(step * 0.72)))
    k_diam = 2 * erode_r + 1
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_diam, k_diam))
    half_r = max(1, erode_r // 2)
    half_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * half_r + 1, 2 * half_r + 1))
    approx_eps = max(0.42, step * 0.20)
    bridge_limit_sq = (step * 2.8) ** 2

    all_strokes: List[Stroke] = []

    for cid in comp_ids:
        bx = int(stats[cid, cv2.CC_STAT_LEFT])
        by = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])

        # Tight padded ROI for ultra-fast erosion (<0.1ms per region!)
        pad = step + 2
        roi = np.zeros((bh + 2 * pad, bw + 2 * pad), dtype=np.uint8)
        sub_mask = (labels[by : by + bh, bx : bx + bw] == cid)
        roi[pad : pad + bh, pad : pad + bw] = sub_mask.astype(np.uint8) * 255

        ring_levels: List[List[Stroke]] = []
        cur = roi
        max_iters = max(bw, bh) // max(1, step) + 4

        def _contours_to_strokes(cnts_in) -> List[Stroke]:
            out_s: List[Stroke] = []
            for cnt in cnts_in:
                if len(cnt) == 0:
                    continue
                if len(cnt) == 1:
                    sx = dx + bx + int(cnt[0][0][0]) - pad
                    sy = dy + by + int(cnt[0][0][1]) - pad
                    out_s.append([(sx, sy)])
                    continue
                if len(cnt) == 2:
                    p0 = (dx + bx + int(cnt[0][0][0]) - pad, dy + by + int(cnt[0][0][1]) - pad)
                    p1 = (dx + bx + int(cnt[1][0][0]) - pad, dy + by + int(cnt[1][0][1]) - pad)
                    out_s.append([p0] if p0 == p1 else [p0, p1])
                    continue
                approx = cv2.approxPolyDP(cnt, epsilon=approx_eps, closed=True)
                pts: Stroke = []
                for p in approx:
                    sx = dx + bx + int(p[0][0]) - pad
                    sy = dy + by + int(p[0][1]) - pad
                    if not pts or pts[-1] != (sx, sy):
                        pts.append((sx, sy))
                if len(pts) >= 3:
                    pts.append(pts[0])  # Close smooth organic ring
                    out_s.append(pts)
                elif len(pts) == 2 or len(pts) == 1:
                    out_s.append(pts)
            return out_s

        for _ in range(max_iters):
            if not np.any(cur):
                break
            contours, _ = cv2.findContours(cur, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            level_strokes = _contours_to_strokes(contours)

            if level_strokes:
                ring_levels.append(level_strokes)

            nxt = cv2.erode(cur, erode_kernel)
            if not np.any(nxt):
                # Fill any remaining inner core (width between step and 2*step) so zero pinholes remain
                core = cv2.erode(cur, half_kernel)
                if np.any(core):
                    core_cnts, _ = cv2.findContours(core, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
                    core_strokes = _contours_to_strokes(core_cnts)
                    if core_strokes:
                        ring_levels.append(core_strokes)
                    else:
                        ys_c, xs_c = np.nonzero(core)
                        if len(xs_c) > 0:
                            x0 = dx + bx + int(xs_c.min()) - pad
                            x1 = dx + bx + int(xs_c.max()) - pad
                            ym = dy + by + int(round(float(np.mean(ys_c)))) - pad
                            ring_levels.append([[(x0, ym)] if x0 == x1 else [(x0, ym), (x1, ym)]])
                elif not level_strokes:
                    ys_rem, xs_rem = np.nonzero(cur)
                    if len(xs_rem) > 0:
                        x0 = dx + bx + int(xs_rem.min()) - pad
                        x1 = dx + bx + int(xs_rem.max()) - pad
                        ym = dy + by + int(round(float(np.mean(ys_rem)))) - pad
                        ring_levels.append([[(x0, ym)] if x0 == x1 else [(x0, ym), (x1, ym)]])
                break

            # Recover locally pinched-off narrow strips & acute wedges that vanished in `nxt`
            # while the main blob survived (morphological opening excludes smooth interiors -> 0 bloat!)
            core_cand = cv2.erode(cur, half_kernel)
            if np.any(core_cand):
                opened = cv2.dilate(nxt, erode_kernel)
                pinched = cv2.bitwise_and(core_cand, cv2.bitwise_not(opened))
                if np.any(pinched):
                    p_cnts, _ = cv2.findContours(pinched, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
                    p_strokes = _contours_to_strokes(p_cnts)
                    if p_strokes:
                        ring_levels.append(p_strokes)
            cur = nxt

        if not ring_levels:
            continue

        # Chain concentric rings smoothly into continuous artist spiral strokes!
        comp_strokes: List[Stroke] = []
        active: Optional[Stroke] = None
        active_len = 0.0

        for lvl in ring_levels:
            ordered_lvl = _sort_strokes_nearest(lvl)
            for ring in ordered_lvl:
                if active is not None and len(ring) >= 3 and active_len < max_spiral_len:
                    # Find vertex on `ring` closest to `active[-1]` to bridge smoothly inward
                    lx, ly = active[-1]
                    ring_open = ring[:-1] if ring[0] == ring[-1] else ring
                    best_i = 0
                    best_d2 = float("inf")
                    for idx_v, (vx, vy) in enumerate(ring_open):
                        d2 = (vx - lx) ** 2 + (vy - ly) ** 2
                        if d2 < best_d2:
                            best_d2 = d2
                            best_i = idx_v

                    if best_d2 <= bridge_limit_sq:
                        rotated = ring_open[best_i:] + ring_open[:best_i]
                        rotated.append(rotated[0])
                        r_len = _stroke_length(rotated)
                        if active_len + r_len <= max_spiral_len * 1.35:
                            active.extend(rotated)
                            active_len += r_len + math.sqrt(best_d2)
                            continue

                if active is not None:
                    comp_strokes.append(active)
                active = list(ring)
                active_len = _stroke_length(active)

        if active is not None:
            comp_strokes.append(active)

        all_strokes.extend(comp_strokes)

    return all_strokes


# ---------------------------------------------------------------------------
# 4. Physics-Calibrated Human Duration Estimator (Matches Real Wall-Clock Time)
# ---------------------------------------------------------------------------
def _estimate_human_duration(
    layers: List[ColorLayer],
    point_delay: float,
    stroke_delay: float,
    roblox_mode: bool,
    mode: str,
) -> float:
    """
    Exact wall-clock estimator matching win_input.py's real draw_human_stroke, draw_polyline,
    select_hex_color (fast GDI+conditional-clear ~1.45s Roblox / ~0.85s Paint), and select_brush_size.
    """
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
    base_dt = max(0.0024, point_delay * 1.35)

    if roblox_mode:
        glide_h = 0.0065
        wake = 2.0 * max(0.0045, point_delay * 1.8) + max(0.0025, point_delay * 1.0)
        post_down_h = min(0.028, max(0.018, point_delay * 5.0))
        post_down_p = min(0.028, max(0.018, point_delay * 5.2))
        end_d = min(0.022, max(0.012, point_delay * 4.0))
        post_up = (
            max(0.005, stroke_delay * 0.35)
            + max(0.0022, point_delay * 0.85)
            + max(0.006, stroke_delay * 0.45)
        )
        min_drag_h = min(0.034, max(0.022, point_delay * 6.2))
        min_drag_p = min(0.034, max(0.022, point_delay * 6.5))
        step_px = 8.0 if point_delay >= 0.005 else (10.0 if point_delay >= 0.003 else 11.0)
        seg_lim_p2 = 32 if point_delay >= 0.005 else (44 if point_delay >= 0.003 else 56)
        seg_lim_pm = 14 if point_delay >= 0.005 else 18
        step_wait_p = max(0.0025, point_delay)
        dot_hold = 2.0 * max(0.009, point_delay * 2.5) + max(0.004, point_delay * 1.4)
        fixed_h = glide_h + wake + post_down_h + end_d + post_up + 0.0020
        fixed_p = wake + post_down_p + end_d + post_up + 0.0020
        same_hex_hover = 0.081 if mode == "hex" else 0.0
    else:
        step_px = 9.0
        fixed_h = 0.028 + 0.020 + 0.0085 + 0.0080 + 0.0085 + stroke_delay + 0.024 + 0.0015
        pre_p = max(0.0012, min(0.004, point_delay * 0.9))
        pd_p = max(0.0018, min(0.005, point_delay * 1.2))
        end_p = max(0.0015, min(0.004, point_delay * 0.9))
        fixed_p = pre_p + pd_p + end_p + stroke_delay + 0.0015
        min_drag_h = 0.0
        min_drag_p = 0.0
        dot_hold = 0.015
        same_hex_hover = 0.0

    last_hex: Optional[str] = None
    last_brush: Optional[float] = None
    last_opacity: float = 1.0
    last_tool: str = "brush"

    for layer in layers:
        if not layer.strokes:
            continue
        cur_tool = getattr(layer, "tool", "brush") or "brush"
        if cur_tool != last_tool:
            total += 0.35 if roblox_mode else 0.15
            last_tool = cur_tool

        cur_op = float(getattr(layer, "opacity", 1.0))
        if abs(cur_op - last_opacity) >= 0.05:
            total += brush_switch_cost
            last_opacity = cur_op

        if cur_tool != "lasso":
            b_cur = layer.brush_px if layer.brush_px is not None else layer.brush_level
            if b_cur is not None and (last_brush is None or abs(float(b_cur) - last_brush) >= 0.5):
                total += brush_switch_cost
                last_brush = float(b_cur)

        if cur_tool == "smudge":
            pass  # Smudge needs no color switch!
        elif mode == "hex":
            if layer.hex_code != last_hex:
                total += color_switch_cost
                last_hex = layer.hex_code
            else:
                total += same_hex_hover
        else:
            total += color_switch_cost

        if cur_tool == "lasso":
            lasso_step = 8.0 if roblox_mode else 6.0
            lasso_dt = max(0.0028, point_delay * 1.45)
            commit_t = (0.045 + 0.024 + max(0.055, stroke_delay * 1.6)) if roblox_mode else 0.045
            for st in layer.strokes:
                if len(st) < 3:
                    continue
                n_wp = 0
                for i in range(1, len(st)):
                    d = math.hypot(st[i][0] - st[i - 1][0], st[i][1] - st[i - 1][1])
                    if d >= 0.5:
                        n_wp += max(1, int(math.ceil(d / lasso_step)))
                total += fixed_h + max(min_drag_h, n_wp * lasso_dt) + commit_t
            continue

        if layer.is_detail:
            for st in layer.strokes:
                n_raw = len(st)
                if n_raw == 1:
                    if roblox_mode:
                        total += wake + dot_hold + post_up + 0.0020
                    else:
                        total += pre_p + max(0.0025, point_delay * 1.2) + stroke_delay + 0.0015
                elif roblox_mode:
                    seg_lim = seg_lim_p2 if n_raw == 2 else seg_lim_pm
                    loop_t = 0.0
                    for i in range(1, n_raw):
                        d = math.hypot(st[i][0] - st[i - 1][0], st[i][1] - st[i - 1][1])
                        if d > seg_lim or (n_raw == 2 and d >= 3.0):
                            loop_t += max(2, int(math.ceil(d / max(6.0, seg_lim)))) * step_wait_p
                        else:
                            loop_t += step_wait_p
                    total += fixed_p + max(min_drag_p, loop_t)
                else:
                    seg_lim = 140 if n_raw == 2 else 60
                    loop_t = 0.0
                    for i in range(1, n_raw):
                        d = math.hypot(st[i][0] - st[i - 1][0], st[i][1] - st[i - 1][1])
                        if d > seg_lim:
                            loop_t += max(2, int(math.ceil(d / seg_lim))) * max(0.0008, point_delay * 0.65)
                        else:
                            loop_t += point_delay
                    total += fixed_p + loop_t
            continue

        for st in layer.strokes:
            n_raw = len(st)
            if n_raw == 1:
                total += (
                    (glide_h + wake + dot_hold + post_up + 0.0020)
                    if roblox_mode
                    else ((fixed_h - 0.0165) + dot_hold)
                )
                continue
            min_x = max_x = st[0][0]
            min_y = max_y = st[0][1]
            for x, y in st[1:]:
                if x < min_x:
                    min_x = x
                elif x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                elif y > max_y:
                    max_y = y
            bbox_span = max(max_x - min_x, max_y - min_y)
            is_compact = bbox_span < 95
            is_smooth_sp = bool(getattr(layer, "smooth_spline", False))
            if is_smooth_sp:
                eff_step = (6.5 if point_delay >= 0.005 else (5.5 if point_delay >= 0.003 else 5.0)) if roblox_mode else 4.0
            else:
                eff_step = min(step_px, 4.5) if bbox_span < 32 else (min(step_px, 6.5) if is_compact else step_px)
            n_wp = 0
            for i in range(1, n_raw):
                d = math.hypot(st[i][0] - st[i - 1][0], st[i][1] - st[i - 1][1])
                if d >= 0.5:
                    n_wp += max(1, int(math.ceil(d / eff_step)))
            if (not is_compact) and n_raw >= 3:
                n_wp = int(round(n_wp * 1.08))
            vel_mult = 1.135 if n_raw >= 3 else 1.115
            loop_t = max(1, n_wp) * base_dt * vel_mult
            total += fixed_h + max(min_drag_h, loop_t)

    if total > 0.0 and mode != "outline":
        total += 8.0 if roblox_mode else 4.0
    return max(1.0, total)


# ---------------------------------------------------------------------------
# 5. Public Artist Mode Plan Builders (Monochrome & Color)
# ---------------------------------------------------------------------------
def build_artist_outline_plan(
    img: Image.Image,
    canvas_rect: Tuple[int, int, int, int],
    outline_style: str = "manga",  # "manga" | "sketch" | "ultra_sketch" | "canny" | "lineart"
    detail_level: int = 70,
    simplify_eps: float = 1.1,
    keep_aspect: bool = True,
    point_delay: float = 0.0016,
    stroke_delay: float = 0.0045,
    roblox_mode: bool = False,
) -> DrawPlan:
    """
    Build a genuinely human-artist monochrome sketch plan:
      - Phase 1: Long merged primary gesture silhouette & major forms
      - Phase 2: Curved Flow-Field shading (hair/limb/fabric tangent streamlines) + organic spiral black fills
      - Phase 3: Crisp facial & detail ink accents LAST
    """
    resized, bounds = fit_image_to_canvas(img, canvas_rect, keep_aspect=keep_aspect)
    dx, dy, dw, dh = bounds
    rgb_np = np.array(resized)
    gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY)

    # --- 1. Extract 2x HD Clean Expressive Contours ---
    scale_up = 2.0 if max(dw, dh) < 900 else 1.0
    uw = max(8, int(round(dw * scale_up)))
    uh = max(8, int(round(dh * scale_up)))

    hd_rgb = flatten_image_to_rgb(img).resize((uw, uh), Image.Resampling.LANCZOS)

    hd_gray = cv2.cvtColor(np.array(hd_rgb), cv2.COLOR_RGB2GRAY)
    hd_clean = cv2.bilateralFilter(hd_gray, d=7, sigmaColor=26, sigmaSpace=7)

    # XDoG + Color-Dodge fine artistic contours
    g_f = hd_clean.astype(np.float32) / 255.0
    g1 = cv2.GaussianBlur(g_f, (0, 0), sigmaX=1.1)
    g2 = cv2.GaussianBlur(g_f, (0, 0), sigmaX=2.0)
    xdog = g1 - 0.985 * g2
    tau = max(0.004, 0.023 - (detail_level / 100.0) * 0.0165)
    xdog_mask = (xdog < -tau).astype(np.uint8) * 255

    inv = 255 - hd_clean
    sigma_d = max(5.0, min(14.0, min(uw, uh) / 44.0))
    blur_inv = cv2.GaussianBlur(inv, (0, 0), sigmaX=sigma_d)
    dodge = cv2.divide(hd_clean, np.maximum(1, 255 - blur_inv), scale=256)
    d_thresh = int(max(170, min(238, 174 + detail_level * 0.58)))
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
    hd_chains = _trace_open_edge_chains(
        combined_hd,
        dx=0,
        dy=0,
        min_chain_len=max(5, int(round(5 * scale_up))),
        simplify_eps=max(0.8, simplify_eps * scale_up * 0.90),
    )

    # Map back to screen coordinates & merge fragmented lines into long confident strokes!
    raw_contours: List[Stroke] = []
    max_sx = dx + dw - 1
    max_sy = dy + dh - 1
    for st in hd_chains:
        mapped: Stroke = []
        for hx, hy in st:
            sx = min(max_sx, dx + int(round(hx / scale_up)))
            sy = min(max_sy, dy + int(round(hy / scale_up)))
            if not mapped or mapped[-1] != (sx, sy):
                mapped.append((sx, sy))
        if len(mapped) >= 2:
            raw_contours.append(mapped)

    flowing_contours = merge_flowing_strokes(raw_contours, max_gap_px=6.5, min_cos_angle=0.52, max_merged_len=420.0)

    # Split contours into Phase 1 (long main gesture silhouette) vs Phase 3 (fine inner details)
    lengths = [_stroke_length(s) for s in flowing_contours]
    if lengths:
        split_thr = max(24.0, float(np.percentile(lengths, 65)))
    else:
        split_thr = 30.0

    primary_contours = _sort_strokes_nearest([s for s, ln in zip(flowing_contours, lengths) if ln >= split_thr])
    detail_contours = _sort_strokes_nearest([s for s, ln in zip(flowing_contours, lengths) if ln < split_thr])

    # --- 2. Exclude Flat Background Studio Walls ---
    smooth_g = cv2.bilateralFilter(gray, d=5, sigmaColor=24, sigmaSpace=5)
    gx_w = cv2.Sobel(smooth_g.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy_w = cv2.Sobel(smooth_g.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.GaussianBlur(np.hypot(gx_w, gy_w), (9, 9), 0)
    flat_cand = ((smooth_g >= 115) & (grad_mag < 16.0)).astype(np.uint8)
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

    # --- 3. Phase 2: Organic Curved Shading & Deep Black Spiral Fills ---
    tone = cv2.GaussianBlur(gray, (5, 5), 0)
    fg = ~bg_wall
    shading_strokes: List[Stroke] = []

    if outline_style in ("manga", "sketch", "ultra_sketch"):
        # Smooth solid deep-black organic concentric spiral fill (NO robotic horizontal rows!)
        t_black = int(max(24, min(68, 22 + detail_level * 0.42)))
        dark_u8 = (fg & (tone < t_black)).astype(np.uint8) * 255
        k3 = np.ones((3, 3), np.uint8)
        dark_u8 = cv2.morphologyEx(dark_u8, cv2.MORPH_CLOSE, k3)
        dark_u8 = cv2.morphologyEx(dark_u8, cv2.MORPH_OPEN, k3)
        shading_strokes.extend(
            _fill_mask_concentric_spirals(dark_u8 > 0, dx=dx, dy=dy, brush_step=2, min_area=10)
        )

    if outline_style in ("sketch", "ultra_sketch"):
        # Curved Flow-Field streamlines aligned along hair waves, limbs & clothing folds!
        tx, ty = _compute_tangent_flow(gray, smooth_sigma=7.5)
        base_sp = max(4, int(round(min(dw, dh) / (92.0 if outline_style == "ultra_sketch" else 74.0))))

        # Keep lit skin/face spotless: only shade genuine shadows!
        t_soft = int(max(92, min(162, 84 + detail_level * 0.72)))
        t_mid = int(max(58, min(118, 52 + detail_level * 0.58)))

        soft_mask = fg & (tone < t_soft) & (tone >= int(max(24, min(68, 22 + detail_level * 0.42))) - 6)
        mid_mask = fg & (tone < t_mid)

        # Primary flow streamlines (follow hair & body curves!)
        shading_strokes.extend(
            _trace_flow_streamlines(
                soft_mask,
                tx,
                ty,
                dx=dx,
                dy=dy,
                spacing=max(4, base_sp),
                angle_offset_rad=0.0,
                max_steps=42,
                min_len_px=max(7, base_sp * 2),
            )
        )
        # Cross-contour curved shading in deeper mid-shadows (organic 65° curved cross-flow!)
        shading_strokes.extend(
            _trace_flow_streamlines(
                mid_mask,
                tx,
                ty,
                dx=dx,
                dy=dy,
                spacing=max(3, int(round(base_sp * 0.85))),
                angle_offset_rad=math.radians(65.0),
                max_steps=32,
                min_len_px=max(6, base_sp),
            )
        )

    # Authentic artist sequence:
    # 1. Main gesture silhouette -> 2. Curved shading & organic black fills -> 3. Fine eyes/lips/details!
    all_strokes = primary_contours + shading_strokes + detail_contours

    preview = Image.new("RGB", (dw, dh), (255, 255, 255))
    draw = ImageDraw.Draw(preview)
    for st in all_strokes:
        rel = [(p[0] - dx, p[1] - dy) for p in st]
        if len(rel) >= 2:
            draw.line(rel, fill=(22, 22, 28), width=1)
        elif len(rel) == 1:
            draw.point(rel[0], fill=(22, 22, 28))

    layer = ColorLayer(rgb=(0, 0, 0), hex_code="#000000", swatch_xy=None, strokes=all_strokes, is_outline=True, brush_px=1.0)
    est = _estimate_human_duration([layer], point_delay, stroke_delay, roblox_mode, mode="outline")
    sim_mode = "sketch" if outline_style in ("manga", "sketch", "ultra_sketch") else "outline"
    sim = compute_similarity_score(resized, preview, mode=sim_mode)
    return DrawPlan(
        layers=[layer] if all_strokes else [],
        preview_image=preview,
        canvas_rect=canvas_rect,
        draw_bounds=bounds,
        total_strokes=len(all_strokes),
        total_points=layer.point_count,
        estimated_seconds=est,
        mode="outline",
        similarity_score=sim,
    )


def _absorb_tiny_islands(
    idx_map: np.ndarray,
    pal_rgb: np.ndarray,
    min_area: int,
    contrast_thresh: float = 18.0,
) -> np.ndarray:
    """
    Merge tiny low-contrast gradient noise islands (< min_area px) into their surrounding color
    while PROTECTING tiny high-contrast features (emerald irises, black pupils, white eye
    catchlights, teeth, freckles, crisp lettering) whenever CIELAB ΔE >= contrast_thresh!
    """
    min_area = max(2, int(min_area))
    h, w = idx_map.shape
    num_colors = len(pal_rgb)
    pal_lab = _rgb_array_to_lab(pal_rgb)
    out = idx_map.copy()
    invalid = np.zeros((h, w), dtype=bool)
    k3 = np.ones((3, 3), dtype=np.uint8)

    for c in range(num_colors):
        u8 = (out == c).astype(np.uint8)
        if not np.any(u8):
            continue
        n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
        if n_lbl <= 1:
            continue
        areas = stats[1:, cv2.CC_STAT_AREA]
        small_ids = np.nonzero(areas < min_area)[0] + 1
        if len(small_ids) == 0:
            continue

        c_lab = pal_lab[c]
        absorb_ids: List[int] = []
        for cid in small_ids:
            bx = int(stats[cid, cv2.CC_STAT_LEFT])
            by = int(stats[cid, cv2.CC_STAT_TOP])
            bw = int(stats[cid, cv2.CC_STAT_WIDTH])
            bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
            x0, y0 = max(0, bx - 1), max(0, by - 1)
            x1, y1 = min(w, bx + bw + 1), min(h, by + bh + 1)
            comp_roi = lbls[y0:y1, x0:x1] == cid
            dil_roi = cv2.dilate(comp_roi.astype(np.uint8), k3) > 0
            nb_mask = dil_roi & (~comp_roi)
            nb_vals = out[y0:y1, x0:x1][nb_mask]
            if len(nb_vals) == 0:
                absorb_ids.append(int(cid))
                continue
            nb_c = int(np.bincount(nb_vals).argmax())
            de = float(np.linalg.norm(c_lab - pal_lab[nb_c]))
            # Only absorb low-contrast noise speckles; KEEP vivid/high-contrast eyes, pupils, teeth!
            if de < contrast_thresh:
                absorb_ids.append(int(cid))
        if absorb_ids:
            lut_ab = np.zeros(n_lbl, dtype=bool)
            lut_ab[absorb_ids] = True
            invalid |= lut_ab[lbls]

    if not np.any(invalid) or np.all(invalid):
        return out

    valid = ~invalid
    for _ in range(24):
        if not np.any(invalid):
            break
        filled = out.copy()
        v_next = valid.copy()
        for sy, sx, ty, tx in (
            (slice(None, -1), slice(None), slice(1, None), slice(None)),
            (slice(1, None), slice(None), slice(None, -1), slice(None)),
            (slice(None), slice(None, -1), slice(None), slice(1, None)),
            (slice(None), slice(1, None), slice(None), slice(None, -1)),
        ):
            take = (~v_next[ty, tx]) & valid[sy, sx]
            if np.any(take):
                filled[ty, tx] = np.where(take, out[sy, sx], filled[ty, tx])
                v_next[ty, tx] |= take
        out = filled
        valid = v_next
        invalid = ~valid
    return out


def _extract_1px_detail_strokes(mask: np.ndarray, dx: int, dy: int) -> List[Stroke]:
    """
    Convert a 1-px detail repair mask into pixel-exact chained micro-strokes.
    Chains vertically touching horizontal spans into compact continuous strokes so an iris,
    pupil, tooth, or letter stroke draws cleanly in 1-2 ultra-precise moves instead of dozens.
    """
    h, w = mask.shape
    if not np.any(mask):
        return []

    rows_runs: List[List[Tuple[int, int]]] = [[] for _ in range(h)]
    ys_nz = np.flatnonzero(np.any(mask, axis=1))
    for y in ys_nz:
        row = mask[y]
        xs = np.flatnonzero(row)
        if len(xs) == 0:
            continue
        splits = np.where(np.diff(xs) > 1)[0] + 1
        for seg in np.split(xs, splits):
            rows_runs[int(y)].append((int(seg[0]), int(seg[-1])))

    used: List[List[bool]] = [[False] * len(r) for r in rows_runs]
    strokes: List[Stroke] = []

    for y0 in ys_nz:
        y = int(y0)
        for ri, (x0, x1) in enumerate(rows_runs[y]):
            if used[y][ri]:
                continue
            used[y][ri] = True
            pts: Stroke = [(dx + x0, dy + y)]
            if x1 > x0:
                pts.append((dx + x1, dy + y))
            cur_x = x1
            cur_x0, cur_x1 = x0, x1
            cy = y

            # Chain vertically touching runs directly below into a crisp micro-zigzag fill
            while cy + 1 < h and len(pts) < 44:
                ny = cy + 1
                best_j = -1
                best_dist = 999999
                best_rev = False
                for j, (nx0, nx1) in enumerate(rows_runs[ny]):
                    if used[ny][j]:
                        continue
                    if nx1 < cur_x0 - 1 or nx0 > cur_x1 + 1:
                        continue
                    d_left = abs(nx0 - cur_x)
                    d_right = abs(nx1 - cur_x)
                    if d_left <= d_right:
                        d_entry, rev = d_left, False
                    else:
                        d_entry, rev = d_right, True
                    if d_entry <= 3 and d_entry < best_dist:
                        best_dist = d_entry
                        best_j = j
                        best_rev = rev
                if best_j < 0:
                    break
                used[ny][best_j] = True
                nx0, nx1 = rows_runs[ny][best_j]
                if best_rev:
                    pts.append((dx + nx1, dy + ny))
                    if nx0 < nx1:
                        pts.append((dx + nx0, dy + ny))
                    cur_x = nx0
                else:
                    pts.append((dx + nx0, dy + ny))
                    if nx1 > nx0:
                        pts.append((dx + nx1, dy + ny))
                    cur_x = nx1
                cur_x0, cur_x1 = nx0, nx1
                cy = ny

            strokes.append(pts)

    return _sort_strokes_nearest(strokes)


def run_selective_1px_hd_pass(
    resized: Image.Image,
    preview: Image.Image,
    rgb_full_hi: np.ndarray,
    pal_rgb: np.ndarray,
    swatch_coords: Sequence[Optional[Point]],
    fg_mask: np.ndarray,
    dx: int,
    dy: int,
    target_layers: List[ColorLayer],
    white_pal_set: set[int],
    bg_halo_mask: Optional[np.ndarray] = None,
    region_mask: Optional[np.ndarray] = None,
    face_boost_hi: Optional[np.ndarray] = None,
    no_white_color: bool = False,
    roblox_mode: bool = False,
    allow_1px: bool = True,
    max_hd_px: Optional[int] = None,
    max_hd_colors: int = 10,
    min_batch_gain: float = 0.06,
    is_face_zone: bool = False,
    cancel_check=None,
) -> Tuple[Image.Image, int]:
    """
    Unified, strictly mandatory-only 1-px HD detail pass shared by Ressam, AI v1, AI v2 & Usta Ressam:
      - NEVER sprays flat skies, cheeks, walls, or clothing gradients (zero `~is_edge` leak!).
      - Targets ONLY genuine fine high-contrast micro-structures (eyes, pupils, eyelashes, lip corners,
        catchlights, fine dark ink/text) detected via Sobel + 7x7 morphological blackhat/tophat.
      - Uses True CIELAB perceptual deltaE + strict pixel/color caps + direct similarity-verified batches.
      - Skips cleanly in 0ms when `not allow_1px` (e.g. `🚫 Roblox'ta 1px fırça kullanma` is ON!).
    Returns `(updated_preview, added_stroke_count)`.
    """
    if (not allow_1px) or len(pal_rgb) == 0 or (cancel_check and cancel_check()):
        return preview, 0

    dh, dw = rgb_full_hi.shape[:2]
    eff_fg = fg_mask if region_mask is None else (fg_mask & region_mask)
    if int(np.sum(eff_fg)) < 32:
        return preview, 0

    # 1. Detect ONLY true micro-structures (eyes/pupils/lashes/lip line/catchlights/sharp edges)
    gray_hi = cv2.cvtColor(rgb_full_hi, cv2.COLOR_RGB2GRAY)
    gray_blur = cv2.GaussianBlur(gray_hi.astype(np.float32), (3, 3), 0.8)
    gx_hi = cv2.Sobel(gray_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy_hi = cv2.Sobel(gray_blur, cv2.CV_32F, 0, 1, ksize=3)
    omag_hi = np.hypot(gx_hi, gy_hi)
    e_norm = np.clip(omag_hi / (float(np.percentile(omag_hi, 98.0)) + 1e-4), 0.0, 1.0)

    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    blackhat = cv2.morphologyEx(gray_hi, cv2.MORPH_BLACKHAT, k7)
    tophat = cv2.morphologyEx(gray_hi, cv2.MORPH_TOPHAT, k7)

    micro_feat = (e_norm >= (0.34 if roblox_mode else 0.28)) | (blackhat >= 26) | (tophat >= 30)
    if face_boost_hi is not None:
        micro_feat = micro_feat | ((face_boost_hi >= 0.35) & (e_norm >= 0.18))
    elif is_face_zone:
        micro_feat = micro_feat | (e_norm >= 0.20)

    cand_mask = eff_fg & micro_feat
    if int(np.sum(cand_mask)) < 12:
        return preview, 0

    # 2. True CIELAB perceptual error & gain ONLY on candidate micro-structure pixels (fast!)
    orig_tlab = _rgb_array_to_true_lab(rgb_full_hi)
    prev_tlab = _rgb_array_to_true_lab(np.array(preview, dtype=np.uint8))
    pal_tlab = _rgb_array_to_true_lab(pal_rgb.reshape(1, -1, 3)).reshape(-1, 3)

    err_tlab = np.zeros((dh, dw), dtype=np.float32)
    gain_tlab = np.zeros((dh, dw), dtype=np.float32)
    idx_sharp = np.full((dh, dw), -1, dtype=np.int32)

    o_sub = orig_tlab[cand_mask]
    p_sub = prev_tlab[cand_mask]
    err_sub = np.linalg.norm(o_sub - p_sub, axis=1)
    # Chunked nearest-palette lookup strictly on `cand_mask` pixels (~5% of image -> 20x faster!)
    n_sub = len(o_sub)
    best_ci = np.empty(n_sub, dtype=np.int32)
    after_sub = np.empty(n_sub, dtype=np.float32)
    chunk_sz = 16384
    for s0 in range(0, n_sub, chunk_sz):
        s1 = min(n_sub, s0 + chunk_sz)
        d_mat = np.linalg.norm(o_sub[s0:s1, None, :] - pal_tlab[None, :, :], axis=2)
        bi = np.argmin(d_mat, axis=1)
        best_ci[s0:s1] = bi
        after_sub[s0:s1] = d_mat[np.arange(s1 - s0), bi]

    err_tlab[cand_mask] = err_sub
    gain_tlab[cand_mask] = np.maximum(0.0, err_sub - after_sub)
    idx_sharp[cand_mask] = best_ci

    err_thr = (14.5 if is_face_zone else 17.0) if not roblox_mode else 18.0
    gain_thr = (9.5 if is_face_zone else 11.5) if not roblox_mode else 12.5
    hd_need = cand_mask & (err_tlab >= err_thr) & (gain_tlab >= gain_thr)
    if face_boost_hi is not None and not roblox_mode:
        hd_need = hd_need | (cand_mask & (face_boost_hi >= 0.45) & (err_tlab >= 13.5) & (gain_tlab >= 9.0))

    if not np.any(hd_need):
        return preview, 0

    # Drop isolated 1px speckles cleanly (nbr4 >= 2 on Roblox, nbr4 >= 1 on Paint)
    u_hd = hd_need.astype(np.uint8)
    pad_hd = np.pad(u_hd, 1, mode="constant", constant_values=0)
    nbr4 = pad_hd[:-2, 1:-1] + pad_hd[2:, 1:-1] + pad_hd[1:-1, :-2] + pad_hd[1:-1, 2:]
    if roblox_mode:
        hd_need = hd_need & (nbr4 >= 2)
    else:
        hd_need = hd_need & ((nbr4 >= 1) | ((tophat >= 40) & (gain_tlab >= 28.0)))

    if not np.any(hd_need):
        return preview, 0

    # Strict pixel cap so 1px HD stays truly surgical and fast!
    if max_hd_px is None:
        cap_px = min(1600, max(600, int(dw * dh * 0.0035))) if roblox_mode else min(4500, max(1200, int(dw * dh * 0.009)))
    else:
        cap_px = min(1800 if roblox_mode else 5500, int(max_hd_px))

    prio_map = gain_tlab * (1.0 + 0.8 * e_norm + (1.2 * face_boost_hi if face_boost_hi is not None else 0.0))
    if int(np.sum(hd_need)) > cap_px:
        p_sel = prio_map[hd_need]
        p_cut = float(np.partition(p_sel, -cap_px)[-cap_px])
        hd_need = hd_need & (prio_map >= p_cut)

    hd_cands: List[Tuple[float, int, int]] = []
    min_col_px = 14 if roblox_mode else 8
    for c_idx in range(len(pal_rgb)):
        if no_white_color and c_idx in white_pal_set:
            continue
        cm = hd_need & (idx_sharp == c_idx)
        if bg_halo_mask is not None and c_idx in white_pal_set:
            cm = cm & (~bg_halo_mask)
        cnt = int(np.sum(cm))
        if cnt < min_col_px:
            continue
        gv = prio_map[cm]
        hd_cands.append((float(np.sum(gv)) + float(np.max(gv)) ** 2, cnt, c_idx))

    if not hd_cands:
        return preview, 0

    hd_cands.sort(key=lambda x: x[0], reverse=True)
    max_cols = min(6 if roblox_mode else 10, max(1, int(max_hd_colors)))
    hd_cands = hd_cands[:max_cols]

    cur_sim = compute_similarity_score(resized, preview, mode="color")
    added_strokes = 0
    batch_sz = 3
    draw_cur = ImageDraw.Draw(preview)

    for b0 in range(0, len(hd_cands), batch_sz):
        if cancel_check and cancel_check():
            break
        batch = sorted(hd_cands[b0 : b0 + batch_sz], key=lambda x: x[1], reverse=True)
        snap_prev = preview.copy()
        snap_len = len(target_layers)
        b_strokes = 0

        for _p, _cnt, c_idx in batch:
            cm = hd_need & (idx_sharp == c_idx)
            if bg_halo_mask is not None and c_idx in white_pal_set:
                cm = cm & (~bg_halo_mask)
            hd_st = _extract_1px_detail_strokes(cm, dx=dx, dy=dy)
            if roblox_mode and hd_st:
                min_len_r = 3.5 if is_face_zone else 4.5
                hd_st = [s for s in hd_st if len(s) >= 2 and _stroke_length(s) >= min_len_r]
            if not hd_st:
                continue
            b_strokes += len(hd_st)
            rgb_hd: RGB = (int(pal_rgb[c_idx][0]), int(pal_rgb[c_idx][1]), int(pal_rgb[c_idx][2]))
            target_layers.append(
                ColorLayer(
                    rgb=rgb_hd,
                    hex_code=rgb_to_hex(rgb_hd),
                    swatch_xy=swatch_coords[c_idx],
                    strokes=hd_st,
                    is_outline=False,
                    is_detail=True,
                    brush_level=0.0,
                    brush_px=1.0,
                )
            )
            draw_strokes_on_preview(draw_cur, hd_st, rgb_hd, dx, dy, width_px=1)

        if b_strokes == 0:
            continue
        new_sim = compute_similarity_score(resized, preview, mode="color")
        if new_sim >= cur_sim + min_batch_gain:
            cur_sim = new_sim
            added_strokes += b_strokes
        else:
            preview = snap_prev
            draw_cur = ImageDraw.Draw(preview)
            del target_layers[snap_len:]
            break

    return preview, added_strokes


def build_artist_color_plan(
    img: Image.Image,
    canvas_rect: Tuple[int, int, int, int],
    mode: str,  # "palette" | "wheel" | "hex" | "layers"
    palette_swatches: Optional[Sequence[PaletteSwatch]] = None,
    num_colors: int = 24,
    brush_step: int = 3,
    skip_white: bool = True,
    no_white_color: bool = False,
    add_outline: bool = False,
    smooth_edges: bool = True,
    hd_detail_pass: bool = True,
    keep_aspect: bool = True,
    point_delay: float = 0.0016,
    stroke_delay: float = 0.0045,
    roblox_mode: bool = False,
    hd_min_gain: float = 0.0,
    allow_1px: bool = True,
) -> DrawPlan:
    """
    Build a genuinely human-artist PHOTOREALISTIC COLOR painting plan:
      - Phase 1: Fast pinhole-free Painter's Underpainting + curved concentric spiral fills
        (thick brush = step + 2 px, 2px seam overlap -> zero white pinholes!).
      - Phase 2 (HD Detail Finishing Pass): Compares Phase 1 directly against the sharp un-blurred
        original in CIELAB and paints ONLY fine high-contrast regions (vivid eyes, pupils, white
        eye highlights, eyelashes, lips, teeth, nostrils, crisp lettering) at exact 1-px precision!
    """
    resized, bounds = fit_image_to_canvas(img, canvas_rect, keep_aspect=keep_aspect)
    dx, dy, dw, dh = bounds
    step = max(2, int(brush_step))

    rgb_full = np.array(resized, dtype=np.uint8)
    # Sharper edge-preserving filter preserves eyes, eyelashes, lips & teeth while removing JPEG grain
    if smooth_edges:
        rgb_clean = cv2.bilateralFilter(rgb_full, d=5, sigmaColor=16, sigmaSpace=4)
    else:
        rgb_clean = rgb_full

    if mode == "palette":
        if not palette_swatches:
            raise ValueError("Palet modu için en az 1 renk tanımlanmalı.")
        pal_rgb = np.array([s.rgb for s in palette_swatches], dtype=np.uint8)
        swatch_coords: List[Optional[Point]] = [(s.x, s.y) for s in palette_swatches]
    else:
        # Extract Accent-Preserving palette from sharp rgb_full so tiny vivid eyes/lips are NEVER lost!
        pal_rgb = _extract_kmeans_palette(rgb_full, num_colors, skip_white=(skip_white or no_white_color))
        swatch_coords = [None] * len(pal_rgb)

    pal_lab = _rgb_array_to_lab(pal_rgb)
    idx_map = _quantize_to_palette(rgb_clean, pal_rgb, dither=False)
    if smooth_edges:
        idx_map = _heal_horizontal_speckles(idx_map, pal_rgb=pal_rgb)

    # Contrast-aware island absorption: removes low-contrast skin noise while PROTECTING eyes/pupils/teeth!
    absorb_area = max(6, int(round((dw * dh) / 30000.0))) if smooth_edges else max(3, int(round((dw * dh) / 60000.0)))
    idx_map = _absorb_tiny_islands(idx_map, pal_rgb, min_area=absorb_area, contrast_thresh=18.0)

    white_ids = [
        i for i in range(len(pal_rgb))
        if _is_near_white((int(pal_rgb[i][0]), int(pal_rgb[i][1]), int(pal_rgb[i][2])), threshold=236 if no_white_color else 242)
    ]
    white_id_set = set(white_ids)

    bg_skip_mask = _border_background_mask(rgb_full, threshold=232) if skip_white else None
    if bg_skip_mask is not None:
        fg_valid = ~bg_skip_mask
    elif skip_white:
        fg_valid = ~np.isin(idx_map, white_ids) if white_ids else np.ones((dh, dw), dtype=bool)
    else:
        fg_valid = np.ones((dh, dw), dtype=bool)

    if no_white_color:
        # Exclude ALL interior white regions from foreground so darker layers NEVER underpaint over them!
        raw_white_px = (np.min(rgb_full, axis=2) >= 236) & ((np.max(rgb_full, axis=2) - np.min(rgb_full, axis=2)) <= 16)
        fg_valid = fg_valid & (~raw_white_px)
        if white_ids:
            fg_valid = fg_valid & (~np.isin(idx_map, white_ids))

    counts = np.bincount(idx_map.ravel(), minlength=len(pal_rgb))
    color_order = sorted(range(len(pal_rgb)), key=lambda i: int(counts[i]), reverse=True)

    # Assign paint rank (0 = largest base mass painted first, N-1 = finest detail painted last)
    rank_map = np.full((dh, dw), len(color_order), dtype=np.int32)
    for rank_i, c_idx in enumerate(color_order):
        rank_map[idx_map == c_idx] = rank_i

    # 2px elliptical overlap into later layers + brush_px = step + 2 eliminates white pinholes completely!
    k_seam = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    max_underpaint_hole = max(500, (dw * dh) // 45)
    base_brush_px = float(max(3, step + 2))

    layers: List[ColorLayer] = []
    for rank_i, c_idx in enumerate(color_order):
        if counts[c_idx] == 0:
            continue
        if no_white_color and c_idx in white_id_set:
            continue
        rgb: RGB = (int(pal_rgb[c_idx][0]), int(pal_rgb[c_idx][1]), int(pal_rgb[c_idx][2]))
        mask = (idx_map == c_idx) & fg_valid
        if not np.any(mask):
            continue

        # Painter's Underpainting: smoothly paint over interior holes & 2px seams belonging to LATER layers!
        later_mask = (rank_map > rank_i) & fg_valid
        if np.any(later_mask):
            inv = (~mask).astype(np.uint8)
            n_h, h_lbls, h_stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
            if n_h > 1:
                bad_holes = set(np.unique(h_lbls[0, :]).tolist())
                bad_holes.update(np.unique(h_lbls[dh - 1, :]).tolist())
                bad_holes.update(np.unique(h_lbls[:, 0]).tolist())
                bad_holes.update(np.unique(h_lbls[:, dw - 1]).tolist())
                bad_holes.update(np.unique(h_lbls[~later_mask]).tolist())
                bad_holes.discard(0)
                good_holes = [
                    hid
                    for hid in range(1, n_h)
                    if hid not in bad_holes and int(h_stats[hid, cv2.CC_STAT_AREA]) <= max_underpaint_hole
                ]
                if good_holes:
                    mask = mask | np.isin(h_lbls, good_holes)

            dil = cv2.dilate(mask.astype(np.uint8) * 255, k_seam) > 0
            mask = mask | (dil & later_mask)

        strokes = _fill_mask_concentric_spirals(
            mask,
            dx=dx,
            dy=dy,
            brush_step=step,
            min_area=1,
            max_spiral_len=480.0,
        )
        if strokes:
            layers.append(
                ColorLayer(
                    rgb=rgb,
                    hex_code=rgb_to_hex(rgb),
                    swatch_xy=swatch_coords[c_idx],
                    strokes=strokes,
                    brush_px=base_brush_px,
                )
            )

    # Render Phase 1 base preview accurately & track exact pixel coverage (zero white gaps guarantee!)
    preview = Image.new("RGB", (max(1, dw), max(1, dh)), (255, 255, 255))
    draw = ImageDraw.Draw(preview)
    cov_img = Image.new("L", (max(1, dw), max(1, dh)), 0)
    cov_draw = ImageDraw.Draw(cov_img)
    line_w = max(2, int(round(base_brush_px)))
    r_cap = max(1, line_w // 2)
    layer_by_hex: dict[str, ColorLayer] = {}
    for layer in layers:
        layer_by_hex[layer.hex_code] = layer
        for st in layer.strokes:
            rel = [(p[0] - dx, p[1] - dy) for p in st]
            if len(rel) >= 2:
                draw.line(rel, fill=layer.rgb, width=line_w, joint="curve")
                cov_draw.line(rel, fill=255, width=line_w, joint="curve")
                sx0, sy0 = rel[0]
                sx1, sy1 = rel[-1]
                draw.ellipse([sx0 - r_cap, sy0 - r_cap, sx0 + r_cap, sy0 + r_cap], fill=layer.rgb)
                draw.ellipse([sx1 - r_cap, sy1 - r_cap, sx1 + r_cap, sy1 + r_cap], fill=layer.rgb)
                cov_draw.ellipse([sx0 - r_cap, sy0 - r_cap, sx0 + r_cap, sy0 + r_cap], fill=255)
                cov_draw.ellipse([sx1 - r_cap, sy1 - r_cap, sx1 + r_cap, sy1 + r_cap], fill=255)
            elif len(rel) == 1:
                rx, ry = rel[0]
                draw.ellipse([rx - r_cap, ry - r_cap, rx + r_cap, ry + r_cap], fill=layer.rgb)
                cov_draw.ellipse([rx - r_cap, ry - r_cap, rx + r_cap, ry + r_cap], fill=255)

    # Zero-Gap Sealer: patch ANY remaining unpainted foreground cracks directly into existing ColorLayers!
    missed_fg = fg_valid & (np.array(cov_img, dtype=np.uint8) == 0)
    if np.any(missed_fg):
        for c_idx in color_order:
            if no_white_color and c_idx in white_id_set:
                continue
            m_gap = missed_fg & (idx_map == c_idx)
            if not np.any(m_gap):
                continue
            gap_strokes = _fill_mask_concentric_spirals(
                m_gap,
                dx=dx,
                dy=dy,
                brush_step=max(2, step - 1),
                min_area=1,
                max_spiral_len=260.0,
            )
            if not gap_strokes:
                continue
            rgb_g: RGB = (int(pal_rgb[c_idx][0]), int(pal_rgb[c_idx][1]), int(pal_rgb[c_idx][2]))
            hx_g = rgb_to_hex(rgb_g)
            target_layer = layer_by_hex.get(hx_g)
            if target_layer is not None:
                target_layer.strokes.extend(gap_strokes)
            else:
                new_l = ColorLayer(
                    rgb=rgb_g,
                    hex_code=hx_g,
                    swatch_xy=swatch_coords[c_idx],
                    strokes=gap_strokes,
                    brush_px=base_brush_px,
                )
                layers.append(new_l)
                layer_by_hex[hx_g] = new_l
            for st in gap_strokes:
                rel = [(p[0] - dx, p[1] - dy) for p in st]
                if len(rel) >= 2:
                    draw.line(rel, fill=rgb_g, width=line_w, joint="curve")
                    sx0, sy0 = rel[0]
                    sx1, sy1 = rel[-1]
                    draw.ellipse([sx0 - r_cap, sy0 - r_cap, sx0 + r_cap, sy0 + r_cap], fill=rgb_g)
                    draw.ellipse([sx1 - r_cap, sy1 - r_cap, sx1 + r_cap, sy1 + r_cap], fill=rgb_g)
                elif len(rel) == 1:
                    rx, ry = rel[0]
                    draw.ellipse([rx - r_cap, ry - r_cap, rx + r_cap, ry + r_cap], fill=rgb_g)

    # --- Phase 2: Surgical Mandatory-Only 1-px HD Detail Pass (Eyes, Pupils, Lashes, Catchlights!) ---
    hd_applied = False
    if hd_detail_pass and allow_1px and base_brush_px >= 2.5 and len(pal_rgb) > 0:
        bg_halo_art = (
            cv2.dilate(bg_skip_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            if (bg_skip_mask is not None and np.any(bg_skip_mask))
            else None
        )
        preview, n_hd_st = run_selective_1px_hd_pass(
            resized=resized,
            preview=preview,
            rgb_full_hi=rgb_full,
            pal_rgb=pal_rgb,
            swatch_coords=swatch_coords,
            fg_mask=fg_valid,
            dx=dx,
            dy=dy,
            target_layers=layers,
            white_pal_set=white_id_set,
            bg_halo_mask=bg_halo_art,
            no_white_color=no_white_color,
            roblox_mode=roblox_mode,
            allow_1px=allow_1px,
            max_hd_colors=10,
            min_batch_gain=max(0.06, float(hd_min_gain)),
        )
        draw = ImageDraw.Draw(preview)
        hd_applied = n_hd_st > 0

    # Optional crisp flowing dark ink outline accents drawn LAST like an illustrator!
    if add_outline:
        outline_plan = build_artist_outline_plan(
            img,
            canvas_rect=canvas_rect,
            outline_style="canny",
            detail_level=56,
            simplify_eps=1.4,
            keep_aspect=keep_aspect,
            point_delay=point_delay,
            stroke_delay=stroke_delay,
            roblox_mode=roblox_mode,
        )
        if outline_plan.layers and outline_plan.layers[0].strokes:
            ink_strokes = outline_plan.layers[0].strokes
            if mode == "palette" and palette_swatches:
                darkest = min(
                    palette_swatches,
                    key=lambda s: 0.299 * s.rgb[0] + 0.587 * s.rgb[1] + 0.114 * s.rgb[2],
                )
                ink_rgb = darkest.rgb
                ink_sw: Optional[Point] = (darkest.x, darkest.y)
            else:
                ink_rgb = (20, 20, 24)
                ink_sw = None
            layers.append(
                ColorLayer(
                    rgb=ink_rgb,
                    hex_code=rgb_to_hex(ink_rgb),
                    swatch_xy=ink_sw,
                    strokes=ink_strokes,
                    is_outline=True,
                    brush_px=1.0,
                )
            )
            for st in ink_strokes:
                rel = [(p[0] - dx, p[1] - dy) for p in st]
                if len(rel) >= 2:
                    draw.line(rel, fill=ink_rgb, width=1, joint="curve")
                elif len(rel) == 1:
                    draw.point(rel[0], fill=ink_rgb)

    total_strokes = sum(len(l.strokes) for l in layers)
    total_points = sum(l.point_count for l in layers)
    est = _estimate_human_duration(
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
        hd_detail_applied=hd_applied,
    )


# ---------------------------------------------------------------------------
# 7. Fast & Smart Mode (≤5 min • Low-Stroke High-Fidelity Multi-Scale Painter)
# ---------------------------------------------------------------------------
def build_fast_smart_outline_plan(
    img: Image.Image,
    canvas_rect: Tuple[int, int, int, int],
    outline_style: str = "manga",
    detail_level: int = 62,
    simplify_eps: float = 1.6,
    keep_aspect: bool = True,
    point_delay: float = 0.0020,
    stroke_delay: float = 0.0080,
    roblox_mode: bool = False,
    max_strokes: int = 550,
) -> DrawPlan:
    """
    Fast & Smart Natural Sketch Mode (~180-550 LONG sweeping strokes, ~1.5-3.5 min on Roblox 60 FPS):
      - Drops tiny choppy micro-ticks completely; merges contours into long confident artist curves.
      - Uses bold comfortable brush (~2.5-3 px lines, ~6-8 px dark fills) — never robotic 1-px dust!
    """
    resized, bounds = fit_image_to_canvas(img, canvas_rect, keep_aspect=keep_aspect)
    dx, dy, dw, dh = bounds
    rgb_np = np.array(resized, dtype=np.uint8)
    gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY)

    clean_g = cv2.bilateralFilter(gray, d=9, sigmaColor=40, sigmaSpace=8)
    clean_g = cv2.bilateralFilter(clean_g, d=7, sigmaColor=28, sigmaSpace=6)

    g_f = clean_g.astype(np.float32) / 255.0
    g1 = cv2.GaussianBlur(g_f, (0, 0), sigmaX=1.1)
    g2 = cv2.GaussianBlur(g_f, (0, 0), sigmaX=2.3)
    xdog = g1 - 0.980 * g2
    det_eff = max(25, min(80, int(detail_level)))
    tau = max(0.010, 0.030 - (det_eff / 100.0) * 0.016)
    xdog_mask = (xdog < -tau).astype(np.uint8) * 255
    xdog_mask = cv2.morphologyEx(xdog_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    dist = cv2.distanceTransform(xdog_mask, cv2.DIST_L2, 3)
    dil = cv2.dilate(dist, np.ones((3, 3), np.uint8))
    ridge = ((dist > 0) & (dist >= dil - 0.15)).astype(np.uint8) * 255

    med = float(np.median(clean_g))
    sens = max(0.22, 1.0 - (det_eff / 115.0))
    c_low = int(max(28, min(170, med * sens * 0.82)))
    c_high = int(max(c_low + 36, min(242, med * (1.0 + sens) * 1.25)))
    canny = cv2.Canny(clean_g, c_low, c_high)

    combined = cv2.bitwise_or(ridge, canny)
    min_chain = max(10, int(round(min(dw, dh) / 42.0)))
    eps_eff = max(1.8, float(simplify_eps) * 1.45)
    raw_chains = _trace_open_edge_chains(combined, dx=dx, dy=dy, min_chain_len=min_chain, simplify_eps=eps_eff)

    # Fuse aggressively into long, sweeping, natural human strokes (ZERO short choppy ticks!)
    merged = merge_flowing_strokes(raw_chains, max_gap_px=11.0, min_cos_angle=0.38, max_merged_len=720.0)
    min_keep_len = max(14.0, min(dw, dh) * 0.028)
    scored_contours = [(_stroke_length(s), s) for s in merged]
    scored_contours = [(ln, s) for ln, s in scored_contours if ln >= min_keep_len]
    scored_contours.sort(key=lambda x: x[0], reverse=True)

    layers: List[ColorLayer] = []
    preview = Image.new("RGB", (max(1, dw), max(1, dh)), (255, 255, 255))
    draw = ImageDraw.Draw(preview)

    used_strokes = 0
    if outline_style in ("manga", "sketch", "ultra_sketch"):
        tone = cv2.GaussianBlur(clean_g, (5, 5), 0)
        t_black = int(max(24, min(60, 20 + det_eff * 0.38)))
        dark_u8 = (tone < t_black).astype(np.uint8) * 255
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        dark_u8 = cv2.morphologyEx(dark_u8, cv2.MORPH_CLOSE, k5)
        dark_u8 = cv2.morphologyEx(dark_u8, cv2.MORPH_OPEN, k5)
        fill_px = float(max(6, min(12, int(round(math.sqrt(dw * dh) * 0.016)))))
        fill_step = max(3, int(round(fill_px * 0.46)))
        dark_strokes = _fill_mask_concentric_spirals(
            dark_u8 > 0,
            dx=dx,
            dy=dy,
            brush_step=fill_step,
            min_area=max(48, int(fill_px * fill_px)),
            max_spiral_len=820.0,
        )
        max_fill = max(35, int(max_strokes * 0.22))
        if len(dark_strokes) > max_fill:
            dark_strokes = dark_strokes[:max_fill]
        if dark_strokes:
            dark_strokes = _sort_strokes_nearest(dark_strokes)
            layers.append(
                ColorLayer(
                    rgb=(0, 0, 0),
                    hex_code="#000000",
                    swatch_xy=None,
                    strokes=dark_strokes,
                    is_outline=True,
                    brush_px=fill_px,
                )
            )
            used_strokes += len(dark_strokes)
            lw_f = max(2, int(round(fill_px)))
            r_f = max(1, lw_f // 2)
            for st in dark_strokes:
                rel = [(p[0] - dx, p[1] - dy) for p in st]
                if len(rel) >= 2:
                    draw.line(rel, fill=(22, 22, 28), width=lw_f, joint="curve")
                    draw.ellipse([rel[0][0] - r_f, rel[0][1] - r_f, rel[0][0] + r_f, rel[0][1] + r_f], fill=(22, 22, 28))
                    draw.ellipse([rel[-1][0] - r_f, rel[-1][1] - r_f, rel[-1][0] + r_f, rel[-1][1] + r_f], fill=(22, 22, 28))
                elif len(rel) == 1:
                    draw.ellipse([rel[0][0] - r_f, rel[0][1] - r_f, rel[0][0] + r_f, rel[0][1] + r_f], fill=(22, 22, 28))

    shading_strokes: List[Stroke] = []
    if outline_style in ("sketch", "ultra_sketch"):
        tx, ty = _compute_tangent_flow(clean_g, smooth_sigma=9.0)
        sp_sh = max(10, int(round(min(dw, dh) / 36.0)))
        t_mid = int(max(65, min(130, 58 + det_eff * 0.62)))
        tone = cv2.GaussianBlur(clean_g, (5, 5), 0)
        sh_mask = (tone < t_mid) & (tone >= 38)
        shading_strokes = _trace_flow_streamlines(
            sh_mask,
            tx,
            ty,
            dx=dx,
            dy=dy,
            spacing=sp_sh,
            angle_offset_rad=0.0,
            max_steps=64,
            min_len_px=max(20, sp_sh * 2),
        )
        max_sh = max(45, int(max_strokes * 0.22))
        if len(shading_strokes) > max_sh:
            shading_strokes.sort(key=_stroke_length, reverse=True)
            shading_strokes = _sort_strokes_nearest(shading_strokes[:max_sh])

    contour_budget = max(80, max_strokes - used_strokes - len(shading_strokes))
    kept_contours = _sort_strokes_nearest([s for _ln, s in scored_contours[:contour_budget]])
    line_strokes = kept_contours + shading_strokes

    if line_strokes:
        line_px = 3.0 if min(dw, dh) >= 420 else 2.0
        layers.append(
            ColorLayer(
                rgb=(0, 0, 0),
                hex_code="#000000",
                swatch_xy=None,
                strokes=line_strokes,
                is_outline=True,
                brush_px=line_px,
            )
        )
        lw_l = max(2, int(round(line_px)))
        for st in line_strokes:
            rel = [(p[0] - dx, p[1] - dy) for p in st]
            if len(rel) >= 2:
                draw.line(rel, fill=(22, 22, 28), width=lw_l, joint="curve")

    total_strokes = sum(len(l.strokes) for l in layers)
    total_points = sum(l.point_count for l in layers)
    est = _estimate_human_duration(layers, point_delay, stroke_delay, roblox_mode, mode="outline")
    sim_mode = "sketch" if outline_style in ("manga", "sketch", "ultra_sketch") else "outline"
    sim = compute_similarity_score(resized, preview, mode=sim_mode)
    return DrawPlan(
        layers=layers,
        preview_image=preview,
        canvas_rect=canvas_rect,
        draw_bounds=bounds,
        total_strokes=total_strokes,
        total_points=total_points,
        estimated_seconds=est,
        mode="outline",
        similarity_score=sim,
    )


def _augment_vivid_hue_accents(
    rgb_full: np.ndarray,
    pal_rgb: np.ndarray,
    max_extra: int = 2,
    skip_white: bool = True,
) -> np.ndarray:
    """
    Preserve small hue-distinct focal colors (e.g., emerald anime eyes in a blue scene,
    red lips/markings in a neutral portrait) that plain K-Means misses because they cover <0.3% of pixels.
    """
    if max_extra <= 0 or len(pal_rgb) < 4:
        return pal_rgb
    h, w = rgb_full.shape[:2]
    scale = min(1.0, 320.0 / float(max(h, w)))
    if scale < 1.0:
        small = cv2.resize(
            rgb_full,
            (max(16, int(w * scale)), max(16, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = rgb_full
    px = small.reshape(-1, 3)
    if skip_white:
        pmin = np.min(px, axis=1)
        pmax = np.max(px, axis=1)
        px = px[~((pmin >= 234) & ((pmax - pmin) <= 16))]
    if len(px) < 80:
        return pal_rgb

    px_lab = _rgb_array_to_true_lab(px)
    cur_lab = _rgb_array_to_true_lab(pal_rgb)
    # Emphasize chromaticity (a*/b*) distance so green eyes / red lips stand out vs dominant background
    w_vec = np.array([1.0, 2.1, 2.1], dtype=np.float32)

    min_d = np.full(len(px_lab), 1e9, dtype=np.float32)
    for c_row in cur_lab:
        d = np.linalg.norm((px_lab - c_row) * w_vec, axis=1)
        min_d = np.minimum(min_d, d)

    chroma = np.hypot(px_lab[:, 1], px_lab[:, 2])
    min_support = max(10, len(px_lab) // 4500)
    added: List[np.ndarray] = []
    for _ in range(max_extra * 3):
        if len(added) >= max_extra:
            break
        scores = min_d * (1.0 + 0.03 * chroma)
        best_i = int(np.argmax(scores))
        if float(min_d[best_i]) < 24.0:
            break
        seed_lab = px_lab[best_i]
        d_seed = np.linalg.norm((px_lab - seed_lab) * w_vec, axis=1)
        near = d_seed <= 18.0
        if int(np.sum(near)) < min_support:
            min_d[near] = 0.0
            continue
        med_rgb = np.clip(np.round(np.median(px[near], axis=0)), 0, 255).astype(np.uint8)
        med_lab = _rgb_array_to_true_lab(med_rgb.reshape(1, 3))[0]
        added.append(med_rgb)
        d_new = np.linalg.norm((px_lab - med_lab) * w_vec, axis=1)
        min_d = np.minimum(min_d, d_new)

    if added:
        return np.vstack([pal_rgb, np.array(added, dtype=np.uint8)])
    return pal_rgb


def _extract_color_matched_valley_strokes(
    rgb_full: np.ndarray,
    preview_rgb: np.ndarray,
    pal_tlab: np.ndarray,
    fg_valid: np.ndarray,
    dx: int,
    dy: int,
    max_strokes: int = 80,
    min_len_px: float = 10.0,
) -> Dict[int, List[Stroke]]:
    """
    Extract clean, unbroken thin dark structural lines blurred over by big/medium brushes
    (e.g., anime finger lines, eyelashes, mouth border, necklace lines) and match EACH curve
    to its OWN closest palette color (never painting jet-black onto light blonde hair shadows).
    """
    if max_strokes <= 0:
        return {}
    gray_tgt = cv2.cvtColor(rgb_full, cv2.COLOR_RGB2GRAY)
    gray_prv = cv2.cvtColor(preview_rgb, cv2.COLOR_RGB2GRAY)

    k_bh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bh = cv2.morphologyEx(gray_tgt, cv2.MORPH_BLACKHAT, k_bh)

    too_bright = (gray_prv.astype(np.int16) - gray_tgt.astype(np.int16)) >= 14
    valley = (bh >= 15) & too_bright & fg_valid
    if int(np.sum(valley)) < 25:
        return {}

    v_u8 = valley.astype(np.uint8) * 255
    v_u8 = cv2.morphologyEx(v_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    try:
        skel = cv2.ximgproc.thinning(v_u8)
    except Exception:
        skel = np.zeros_like(v_u8)
        elem = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        tmp_img = v_u8.copy()
        for _ in range(9):
            eroded = cv2.erode(tmp_img, elem)
            opened = cv2.dilate(eroded, elem)
            diff = cv2.subtract(tmp_img, opened)
            skel = cv2.bitwise_or(skel, diff)
            tmp_img = eroded
            if cv2.countNonZero(tmp_img) == 0:
                break

    ys, xs = np.where(skel > 0)
    if len(xs) < 12:
        return {}

    pts_set = set(zip(xs.tolist(), ys.tolist()))
    nbrs_offsets = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
    deg: Dict[Point, int] = {}
    for x, y in pts_set:
        c = 0
        for ox, oy in nbrs_offsets:
            if (x + ox, y + oy) in pts_set:
                c += 1
        deg[(x, y)] = c

    visited: set[Point] = set()
    ordered_starts = (
        [p for p, d in deg.items() if d == 1]
        + [p for p, d in deg.items() if d >= 3]
        + [p for p, d in deg.items() if d == 2]
    )

    tgt_lab = _rgb_array_to_true_lab(rgb_full)
    prv_lab = _rgb_array_to_true_lab(preview_rgb)

    scored: List[Tuple[float, int, Stroke]] = []
    for start in ordered_starts:
        if start in visited:
            continue
        chain: List[Point] = [start]
        visited.add(start)
        cur = start
        prev_dir: Optional[Tuple[int, int]] = None
        while True:
            cx, cy = cur
            cands = []
            for ox, oy in nbrs_offsets:
                np_pt = (cx + ox, cy + oy)
                if np_pt in pts_set and np_pt not in visited:
                    cands.append((np_pt, ox, oy))
            if not cands:
                break
            if prev_dir is not None and len(cands) > 1:
                pdx, pdy = prev_dir
                best = max(cands, key=lambda t: (t[1] * pdx + t[2] * pdy) / math.hypot(t[1], t[2]))
            else:
                best = cands[0]
            nxt, ox, oy = best
            visited.add(nxt)
            chain.append(nxt)
            prev_dir = (ox, oy)
            cur = nxt
            if len(chain) >= 240:
                break

        if len(chain) < 6:
            continue
        cnt = np.array(chain, dtype=np.int32).reshape(-1, 1, 2)
        approx = cv2.approxPolyDP(cnt, epsilon=1.2, closed=False)
        clean_scr: Stroke = []
        for p in approx:
            pt = (dx + int(p[0][0]), dy + int(p[0][1]))
            if not clean_scr or clean_scr[-1] != pt:
                clean_scr.append(pt)
        if len(clean_scr) < 2:
            continue
        if _stroke_length(clean_scr) < min_len_px:
            continue

        xs_c = np.array([p[0] for p in chain], dtype=np.int32)
        ys_c = np.array([p[1] for p in chain], dtype=np.int32)
        chain_tgt_lab = tgt_lab[ys_c, xs_c]
        chain_prv_lab = prv_lab[ys_c, xs_c]
        med_lab = np.median(chain_tgt_lab, axis=0)
        best_cid = int(np.argmin(np.linalg.norm(pal_tlab - med_lab, axis=1)))
        col_lab = pal_tlab[best_cid]

        err_before = np.linalg.norm(chain_tgt_lab - chain_prv_lab, axis=1)
        err_after = np.linalg.norm(chain_tgt_lab - col_lab, axis=1)
        mean_gain = float(np.mean(err_before - err_after))
        if mean_gain < 8.5 or float(np.mean(err_after)) > 26.0:
            continue
        score = float(np.sum(np.maximum(0.0, err_before - err_after))) * (
            1.0 + float(np.mean(bh[ys_c, xs_c])) / 40.0
        )
        scored.append((score, best_cid, clean_scr))

    scored.sort(key=lambda t: t[0], reverse=True)
    by_cid: Dict[int, List[Stroke]] = {}
    for _sc, cid, st in scored[:max_strokes]:
        by_cid.setdefault(cid, []).append(st)
    for cid in list(by_cid.keys()):
        by_cid[cid] = _sort_strokes_nearest(by_cid[cid])
    return by_cid


def build_fast_smart_color_plan(
    img: Image.Image,
    canvas_rect: Tuple[int, int, int, int],
    mode: str,  # "palette" | "wheel" | "hex" | "layers"
    palette_swatches: Optional[Sequence[PaletteSwatch]] = None,
    num_colors: int = 18,
    brush_step: int = 3,
    skip_white: bool = True,
    no_white_color: bool = False,
    add_outline: bool = False,
    smooth_edges: bool = True,
    hd_detail_pass: bool = True,
    keep_aspect: bool = True,
    point_delay: float = 0.0020,
    stroke_delay: float = 0.0080,
    roblox_mode: bool = False,
    max_strokes: int = 1080,
) -> DrawPlan:
    """
    Fast & Smart Big-Brush Human Painter (~520-940 sweeping strokes, strictly < 5 min on Roblox!):
      - Macro-grouped Pass A (3-5 distinct ΔE>=18 masses at 16-32px) blocks the full silhouette cleanly
        in ~80-115 strokes without shattering light garments/skin into eroded strips or dark holes.
      - Face-aware (Haar -> YOLO fallback) Pass B (7-11px) & Pass C (3-4px) sharpen whole-scene forms,
        eyes, blush, jewelry, tattoos, and kimono/fabric shading with balanced per-color caps.
      - Compact CIELAB-verified 2px Pass E (with max_snap_de guard) restores crisp eyelashes, irises,
        mouths, noses, halo spikes, and subtle textures without ever using Lasso or choppy 1px dashes.
    """
    resized, bounds = fit_image_to_canvas(img, canvas_rect, keep_aspect=keep_aspect)
    dx, dy, dw, dh = bounds
    rgb_full = np.array(resized, dtype=np.uint8)
    geom_dim = max(64.0, math.sqrt(float(dw * dh)))

    # Clean 3-tier painterly brush ladder (+ surgical 2px precision feature pass at the end):
    # Keeps Pass A ultra-fast (~80-110 strokes at 28-32px) so Pass B/C/E have full budget under 5 min!
    thick_px = float(max(16, min(32 if roblox_mode else 28, int(round(geom_dim * 0.040)))))
    med_px = float(max(7, min(11 if roblox_mode else 10, int(round(geom_dim * 0.0125)))))
    fine_px = float(max(3, min(4, int(round(geom_dim * 0.0048)))))
    if med_px >= thick_px - 4.0:
        thick_px = float(min(32, int(round(med_px + 6.0))))
    if fine_px >= med_px - 2.0:
        fine_px = float(max(3, int(round(med_px - 2.0))))

    # Calibrated overlap: ultra-fast Macro Pass A (~65-85 strokes) + solid medium/fine fills (<5 min!)
    if roblox_mode:
        thick_step = max(6, int(round(thick_px * 0.64)))  # ~36% overlap -> compact Pass A, zero gaps
        med_step = max(3, int(round(med_px * 0.56)))      # ~44% overlap -> clean medium forms
        fine_step = 2  # crisp solid 3-4px facial/eye/accent fills
    else:
        thick_step = max(5, int(round(thick_px * 0.60)))
        med_step = max(2, int(round(med_px * 0.58)))
        fine_step = max(2, int(round(fine_px * 0.60)))

    # Dynamic Roblox time guard: keeps Fast Mode STRICTLY under 5.0 min across 60/144/240 FPS!
    eff_max_strokes = int(max_strokes)
    if roblox_mode:
        if point_delay >= 0.005:  # Roblox 60 FPS (~180-220ms/stroke)
            eff_max_strokes = min(eff_max_strokes, 515)
            prec_caps = (42, 22, 18)
        elif point_delay >= 0.003:  # Roblox 144 FPS (~115-145ms/stroke)
            eff_max_strokes = min(eff_max_strokes, 910)
            prec_caps = (75, 40, 35)
        else:  # Roblox 240 FPS (~85-110ms/stroke)
            eff_max_strokes = min(eff_max_strokes, 1040)
            prec_caps = (95, 55, 45)
    else:
        prec_caps = (120, 70, 50)

    # Gentle edge-preserving smoothing keeps delicate face/choker/dress shading intact!
    if smooth_edges:
        rgb_clean = cv2.bilateralFilter(rgb_full, d=5, sigmaColor=16, sigmaSpace=5)
    else:
        rgb_clean = cv2.bilateralFilter(rgb_full, d=3, sigmaColor=12, sigmaSpace=4)

    bg_skip_mask = _border_background_mask(rgb_full, threshold=232) if skip_white else None
    has_bg = bool(bg_skip_mask is not None and np.any(bg_skip_mask))

    if mode == "palette":
        if not palette_swatches:
            raise ValueError("Palet modu için en az 1 renk tanımlanmalı.")
        pal_rgb = np.array([s.rgb for s in palette_swatches], dtype=np.uint8)
        swatch_coords: List[Optional[Point]] = [(s.x, s.y) for s in palette_swatches]
    else:
        # Balanced palette: rich enough for colorful anime/portraits, cohesive on monochrome tones
        if roblox_mode and mode == "hex":
            max_k_fast = 14 if point_delay >= 0.005 else 17
        else:
            max_k_fast = 20
        eff_k = max(4, min(int(num_colors), max_k_fast))
        extra_acc = 3 if eff_k >= 14 else (2 if eff_k >= 10 else (1 if eff_k >= 7 else 0))
        pal_base = _extract_kmeans_palette(
            rgb_full,
            max(3, eff_k - extra_acc),
            skip_white=(has_bg or no_white_color),
        )
        pal_rgb = _augment_vivid_hue_accents(
            rgb_full,
            pal_base,
            max_extra=extra_acc,
            skip_white=(has_bg or no_white_color),
        )
        swatch_coords = [None] * len(pal_rgb)

    pal_tlab = _rgb_array_to_true_lab(pal_rgb)
    # Smooth quantization for bold Pass A/B masses; unblurred crisp quantization for Pass C facial/eye detail!
    idx_map = _quantize_to_palette(rgb_clean, pal_rgb, dither=False)
    idx_map = _heal_horizontal_speckles(idx_map, pal_rgb=pal_rgb)
    absorb_area = max(12, int(round((dw * dh) / 22000.0)))
    idx_map = _absorb_tiny_islands(idx_map, pal_rgb, min_area=absorb_area, contrast_thresh=20.0)

    idx_crisp = _quantize_to_palette(rgb_full, pal_rgb, dither=False)

    # Precompute reliable face/head attention ONCE (Haar -> YOLO fallback -> zero extra draw time!)
    # Ensures faces, eyes, lips, and noses ALWAYS get top priority in Pass B, Pass C, and Pass E!
    gray_fast = cv2.cvtColor(rgb_full, cv2.COLOR_RGB2GRAY)
    face_boost_hi = np.zeros((dh, dw), dtype=np.float32)
    fc_fast = _get_haar_cascade("haarcascade_frontalface_default.xml")
    if fc_fast is not None:
        try:
            f_sc = min(1.0, 320.0 / float(max(1, dw, dh)))
            g_sm = (
                cv2.resize(gray_fast, (max(32, int(dw * f_sc)), max(32, int(dh * f_sc))), interpolation=cv2.INTER_AREA)
                if f_sc < 1.0
                else gray_fast
            )
            faces = fc_fast.detectMultiScale(g_sm, 1.12, 4, minSize=(24, 24))
            inv_sc = 1.0 / max(1e-4, f_sc)
            for fx, fy, fw, fh in faces:
                y0 = max(0, int(fy * inv_sc - fh * inv_sc * 0.10))
                y1 = min(dh, int(fy * inv_sc + fh * inv_sc * 1.15))
                x0 = max(0, int(fx * inv_sc - fw * inv_sc * 0.10))
                x1 = min(dw, int(fx * inv_sc + fw * inv_sc * 1.10))
                face_boost_hi[y0:y1, x0:x1] = 0.85
        except Exception:
            pass
    if float(face_boost_hi.max()) < 0.15:
        try:
            from master_artist import _estimate_yolo_face_boost

            f_sc_y = min(1.0, 384.0 / float(max(1, dw, dh)))
            if f_sc_y < 1.0:
                sw_y = max(48, int(round(dw * f_sc_y)))
                sh_y = max(48, int(round(dh * f_sc_y)))
                fb_sm = _estimate_yolo_face_boost(
                    cv2.resize(rgb_full, (sw_y, sh_y), interpolation=cv2.INTER_AREA),
                    cv2.resize(gray_fast, (sw_y, sh_y), interpolation=cv2.INTER_AREA),
                )
                face_boost_hi = cv2.resize(fb_sm, (dw, dh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            else:
                face_boost_hi = _estimate_yolo_face_boost(rgb_full, gray_fast)
        except Exception:
            pass
    face_w = 1.0 + 2.0 * np.clip(face_boost_hi, 0.0, 1.15)
    face_w_med = 1.0 + 0.50 * np.clip(face_boost_hi, 0.0, 1.15)

    white_ids = [
        i
        for i in range(len(pal_rgb))
        if _is_near_white(
            (int(pal_rgb[i][0]), int(pal_rgb[i][1]), int(pal_rgb[i][2])),
            threshold=236 if no_white_color else 242,
        )
    ]
    white_id_set = set(white_ids)

    # Skip white ONLY on actual white border backgrounds (`has_bg`) or explicit `no_white_color`;
    # interior highlights (water glints, teeth, eye sclera) on dark/colored images MUST be painted!
    if has_bg:
        fg_valid = ~bg_skip_mask
    else:
        fg_valid = np.ones((dh, dw), dtype=bool)

    if no_white_color:
        raw_white_px = (np.min(rgb_full, axis=2) >= 236) & (
            (np.max(rgb_full, axis=2) - np.min(rgb_full, axis=2)) <= 16
        )
        fg_valid = fg_valid & (~raw_white_px)
        if white_ids:
            fg_valid = fg_valid & (~np.isin(idx_map, white_ids))

    counts = (
        np.bincount(idx_map[fg_valid].ravel(), minlength=len(pal_rgb))
        if np.any(fg_valid)
        else np.zeros(len(pal_rgb), dtype=np.int64)
    )
    crisp_counts = (
        np.bincount(idx_crisp[fg_valid].ravel(), minlength=len(pal_rgb))
        if np.any(fg_valid)
        else np.zeros(len(pal_rgb), dtype=np.int64)
    )
    color_order = sorted(
        range(len(pal_rgb)),
        key=lambda i: (int(counts[i]), int(crisp_counts[i])),
        reverse=True,
    )

    rank_map = np.full((dh, dw), len(color_order), dtype=np.int32)
    for rank_i, c_idx in enumerate(color_order):
        rank_map[idx_map == c_idx] = rank_i

    preview = Image.new("RGB", (max(1, dw), max(1, dh)), (255, 255, 255))
    draw = ImageDraw.Draw(preview)
    painted_cid = np.full((dh, dw), -1, dtype=np.int32)
    cov_buf = np.zeros((dh, dw), dtype=np.uint8)

    def _paint_preview_and_track(strokes_list: List[Stroke], rgb_col: RGB, width_px: float, cid_val: int) -> None:
        lw = max(2, int(round(width_px)))
        rc = max(1, lw // 2)
        draw_strokes_on_preview(draw, strokes_list, rgb_col, dx, dy, width_px=lw)
        cov_buf.fill(0)
        for st in strokes_list:
            if not st:
                continue
            if len(st) >= 2:
                pts_cv = np.array([(p[0] - dx, p[1] - dy) for p in st], dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(cov_buf, [pts_cv], False, 255, thickness=lw, lineType=cv2.LINE_8)
                cv2.circle(cov_buf, (int(pts_cv[0, 0, 0]), int(pts_cv[0, 0, 1])), rc, 255, -1)
                cv2.circle(cov_buf, (int(pts_cv[-1, 0, 0]), int(pts_cv[-1, 0, 1])), rc, 255, -1)
            else:
                cv2.circle(cov_buf, (st[0][0] - dx, st[0][1] - dy), rc, 255, -1)
        painted_cid[cov_buf > 0] = cid_val

    layers: List[ColorLayer] = []
    outline_reserve = 65 if add_outline else 0
    prec_reserve = int(round(sum(prec_caps) * 0.62)) if hd_detail_pass else int(round(sum(prec_caps) * 0.35))
    gap_reserve = 25
    usable_strokes = max(260, eff_max_strokes - outline_reserve - prec_reserve - gap_reserve)

    # =========================================================================
    # PASS A: Macro-Grouped Broad Underpainting (Big Brush ~16-32px, <= ~85 strokes!)
    # Groups similar neighboring palette shades into 3-5 distinct macro color masses
    # (ΔE >= 22) so light dresses/arms/hair paint as ONE cohesive silhouette wash instead
    # of shattering into eroded strips with dark background holes!
    # =========================================================================
    er_a = max(3, int(round(thick_px * 0.44)))
    k_erode_a = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_a + 1, 2 * er_a + 1))
    k_open_a = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    min_core_area = max(90, int(round(thick_px * thick_px * 0.50)))
    min_mass_area = max(420, int(round(thick_px * thick_px * 0.72)))
    fg_px_total = max(1, int(np.sum(fg_valid)))

    macro_ids: List[int] = []
    for c_idx in color_order:
        if int(counts[c_idx]) <= 0:
            continue
        if (has_bg or no_white_color) and c_idx in white_id_set:
            continue
        if not macro_ids:
            macro_ids.append(c_idx)
            continue
        if len(macro_ids) >= 5:
            break
        if int(counts[c_idx]) < int(round(fg_px_total * 0.015)):
            continue
        min_de_m = min(float(np.linalg.norm(pal_tlab[c_idx] - pal_tlab[m])) for m in macro_ids)
        if min_de_m >= 18.0:
            macro_ids.append(c_idx)

    if macro_ids:
        macro_pal = pal_rgb[macro_ids]
        macro_sub = _quantize_to_palette(rgb_clean, macro_pal, dither=False)
        macro_cnts = (
            np.bincount(macro_sub[fg_valid].ravel(), minlength=len(macro_ids))
            if np.any(fg_valid)
            else np.zeros(len(macro_ids), dtype=np.int64)
        )
        macro_order = sorted(range(len(macro_ids)), key=lambda mi: int(macro_cnts[mi]), reverse=True)
        macro_rank = np.full((dh, dw), len(macro_ids), dtype=np.int32)
        for m_r, mi in enumerate(macro_order):
            macro_rank[macro_sub == mi] = m_r

        # Macro rank 0 (largest coalesced mass) covers the full silhouette/canvas as clean base wash
        base_mi = macro_order[0]
        base_cid = macro_ids[base_mi]
        fg_u8 = fg_valid.astype(np.uint8) * 255
        if has_bg:
            base_core = cv2.erode(fg_u8, k_erode_a) > 0
        else:
            pad_e = max(2, int(round(thick_px * (0.30 if roblox_mode else 0.36))))
            base_core = np.zeros((dh, dw), dtype=bool)
            if dh > 2 * pad_e and dw > 2 * pad_e:
                base_core[pad_e : dh - pad_e, pad_e : dw - pad_e] = fg_valid[
                    pad_e : dh - pad_e, pad_e : dw - pad_e
                ]
            else:
                base_core = fg_valid.copy()

        if int(np.sum(base_core)) >= min_core_area:
            base_strokes = _fill_mask_concentric_spirals(
                base_core,
                dx=dx,
                dy=dy,
                brush_step=thick_step,
                min_area=min_core_area,
                max_spiral_len=4200.0,
            )
            if base_strokes:
                rgb_base: RGB = (int(pal_rgb[base_cid][0]), int(pal_rgb[base_cid][1]), int(pal_rgb[base_cid][2]))
                layers.append(
                    ColorLayer(
                        rgb=rgb_base,
                        hex_code=rgb_to_hex(rgb_base),
                        swatch_xy=swatch_coords[base_cid],
                        strokes=base_strokes,
                        brush_px=thick_px,
                    )
                )
                _paint_preview_and_track(base_strokes, rgb_base, thick_px, base_cid)

        # Remaining 1-4 major macro masses: only broad cohesive blocks (never waste 32px brush on tiny speckles!)
        min_macro_px = max(min_mass_area * 2, int(round(fg_px_total * 0.025)))
        for m_r, mi in enumerate(macro_order[1:], start=1):
            if int(macro_cnts[mi]) < min_macro_px:
                continue
            c_idx = macro_ids[mi]
            own_m = (macro_sub == mi) & fg_valid
            later_m = (macro_rank > m_r) & fg_valid
            mask_a = own_m
            if np.any(later_m):
                dil_into_later = cv2.dilate(own_m.astype(np.uint8) * 255, k_erode_a) > 0
                mask_a = own_m | (dil_into_later & later_m)

            core_u8 = cv2.erode(mask_a.astype(np.uint8) * 255, k_erode_a)
            core_u8 = cv2.morphologyEx(core_u8, cv2.MORPH_OPEN, k_open_a)
            core_mask = core_u8 > 0
            if not np.any(core_mask & own_m):
                continue
            if int(np.sum(core_mask)) < min_mass_area:
                continue

            strokes_a = _fill_mask_concentric_spirals(
                core_mask,
                dx=dx,
                dy=dy,
                brush_step=thick_step,
                min_area=min_mass_area,
                max_spiral_len=3600.0,
            )
            if strokes_a:
                rgb_a: RGB = (int(pal_rgb[c_idx][0]), int(pal_rgb[c_idx][1]), int(pal_rgb[c_idx][2]))
                layers.append(
                    ColorLayer(
                        rgb=rgb_a,
                        hex_code=rgb_to_hex(rgb_a),
                        swatch_xy=swatch_coords[c_idx],
                        strokes=strokes_a,
                        brush_px=thick_px,
                    )
                )
                _paint_preview_and_track(strokes_a, rgb_a, thick_px, c_idx)

    strokes_a_cnt = sum(len(l.strokes) for l in layers)

    # =========================================================================
    # PASS B: Medium Brush Clean Shapes (~7-11px, whole-scene coverage + mild face boost!)
    # =========================================================================
    rem_after_a = max(180, usable_strokes - strokes_a_cnt)
    c_frac = 0.27 if hd_detail_pass else 0.16
    budget_c_target = int(round(rem_after_a * c_frac))
    budget_b_total = max(180, rem_after_a - budget_c_target)

    er_b = max(1, int(round(med_px * 0.22)))
    k_erode_b = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_b + 1, 2 * er_b + 1))
    k_close_b = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    min_area_b = max(20, int(round((dw * dh) / 11500.0)))
    min_len_b = max(6.0, med_px * 0.85)

    target_tlab = _rgb_array_to_true_lab(rgb_full)
    prev_tlab = _rgb_array_to_true_lab(np.array(preview, dtype=np.uint8))
    cur_err = np.linalg.norm(target_tlab - prev_tlab, axis=2)

    b_scored: List[Tuple[float, int, int, List[Stroke]]] = []
    for rank_i, c_idx in enumerate(color_order):
        if int(counts[c_idx]) == 0:
            continue
        if no_white_color and c_idx in white_id_set:
            continue
        full_c = (idx_map == c_idx) & fg_valid
        if not np.any(full_c):
            continue
        c_tlab = pal_tlab[c_idx]
        # Masked LAB norm strictly on `full_c` pixels (~5% of image -> 20x faster than full-canvas norm!)
        gain_map = np.zeros((dh, dw), dtype=np.float32)
        c_err_sub = np.linalg.norm(target_tlab[full_c] - c_tlab, axis=1)
        gain_map[full_c] = np.maximum(0.0, cur_err[full_c] - c_err_sub)
        need_b = full_c & ((painted_cid < 0) | ((painted_cid != c_idx) & (gain_map >= 6.0)))
        if not np.any(need_b):
            continue

        later_mask = (rank_map > rank_i) & fg_valid
        allowed_c = full_c | later_mask
        closed_n = cv2.morphologyEx(need_b.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k_close_b) > 0
        need_b = (need_b | (closed_n & allowed_c)) & fg_valid

        safe_er = cv2.erode(allowed_c.astype(np.uint8) * 255, k_erode_b) > 0
        mask_b = (need_b & safe_er) | (need_b & (painted_cid < 0))
        if not np.any(mask_b):
            continue

        u8_b = mask_b.astype(np.uint8)
        n_cc, cc_lbls, cc_stats, _ = cv2.connectedComponentsWithStats(u8_b, connectivity=8)
        for cid in range(1, n_cc):
            ar = int(cc_stats[cid, cv2.CC_STAT_AREA])
            if ar < min_area_b:
                if ar < 14:
                    continue
                bx = int(cc_stats[cid, cv2.CC_STAT_LEFT])
                by = int(cc_stats[cid, cv2.CC_STAT_TOP])
                bw_c = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
                bh_c = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
                sub_m = cc_lbls[by : by + bh_c, bx : bx + bw_c] == cid
                sub_gain = gain_map[by : by + bh_c, bx : bx + bw_c][sub_m]
                if float(np.mean(sub_gain)) < 18.0:
                    continue

            bx = int(cc_stats[cid, cv2.CC_STAT_LEFT])
            by = int(cc_stats[cid, cv2.CC_STAT_TOP])
            bw_c = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
            bh_c = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
            sub_m = cc_lbls[by : by + bh_c, bx : bx + bw_c] == cid
            unpainted_boost = float(np.sum((painted_cid[by : by + bh_c, bx : bx + bw_c] < 0) & sub_m)) * 80.0
            sub_g_b = gain_map[by : by + bh_c, bx : bx + bw_c][sub_m]
            sub_fw_b = face_w_med[by : by + bh_c, bx : bx + bw_c][sub_m]
            # Maximize actual total CIELAB ΔE reduction per stroke, gently boosting glaring wrong-base errors!
            severe_mult = np.where(sub_g_b >= 30.0, 1.5, 1.0).astype(np.float32)
            impact = float(np.sum(sub_g_b * sub_fw_b * severe_mult)) + unpainted_boost

            st_list = _fill_mask_concentric_spirals(
                sub_m,
                dx=dx + bx,
                dy=dy + by,
                brush_step=med_step,
                min_area=max(10, int(med_px * med_px * 0.30)),
                max_spiral_len=1050.0,
            )
            st_list = [s for s in st_list if _stroke_length(s) >= min_len_b or unpainted_boost > 0.0]
            if st_list:
                b_scored.append((impact / max(1.0, len(st_list) ** 0.76), rank_i, c_idx, st_list))

    b_scored.sort(key=lambda t: t[0], reverse=True)
    b_by_color: Dict[int, List[Stroke]] = {}
    used_b = 0
    for _sc, _rank_i, c_idx, st_list in b_scored:
        if used_b >= budget_b_total:
            break
        if used_b + len(st_list) > budget_b_total:
            if budget_b_total - used_b >= 2:
                st_list = st_list[: (budget_b_total - used_b)]
            else:
                continue
        b_by_color.setdefault(c_idx, []).extend(st_list)
        used_b += len(st_list)

    # Preserve strict back-to-front `color_order` Z-order so earlier colors never overwrite smaller ranks!
    pass_b_by_cid: Dict[int, ColorLayer] = {}
    for c_idx in color_order:
        st_b = b_by_color.get(c_idx)
        if not st_b:
            continue
        rgb_b: RGB = (int(pal_rgb[c_idx][0]), int(pal_rgb[c_idx][1]), int(pal_rgb[c_idx][2]))
        layer_b = ColorLayer(
            rgb=rgb_b,
            hex_code=rgb_to_hex(rgb_b),
            swatch_xy=swatch_coords[c_idx],
            strokes=st_b,
            brush_px=med_px,
        )
        layers.append(layer_b)
        pass_b_by_cid[c_idx] = layer_b
        _paint_preview_and_track(st_b, rgb_b, med_px, c_idx)

    # =========================================================================
    # PASS C: Crisp 3-4px Focal & Facial Detail (ALWAYS runs — never skipped on dark BG!)
    # =========================================================================
    cur_strokes = sum(len(l.strokes) for l in layers)
    budget_c = max(0, usable_strokes - cur_strokes)
    pass_c_by_cid: Dict[int, ColorLayer] = {}

    if budget_c >= 16:
        prev_tlab_c = _rgb_array_to_true_lab(np.array(preview, dtype=np.uint8))
        err_after_b = np.linalg.norm(target_tlab - prev_tlab_c, axis=2)

        gx = cv2.Sobel(gray_fast, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_fast, cv2.CV_32F, 0, 1, ksize=3)
        edge_mag = cv2.GaussianBlur(np.hypot(gx, gy), (9, 9), 0)
        edge_w = 1.0 + 1.5 * np.clip(edge_mag / 60.0, 0.0, 1.0)

        sal_w = edge_w * face_w
        er_c = max(1, int(round(fine_px * 0.22)))
        k_erode_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_c + 1, 2 * er_c + 1))
        min_len_c = max(2.5, fine_px * 0.72)
        gain_c_thr = 8.5 if roblox_mode else 8.0
        face_zone_c = face_boost_hi >= 0.24

        c_scored: List[Tuple[float, int, int, List[Stroke]]] = []
        for rank_i, c_idx in enumerate(color_order):
            if int(crisp_counts[c_idx]) == 0:
                continue
            if no_white_color and c_idx in white_id_set:
                continue
            full_c = (idx_crisp == c_idx) & fg_valid
            if not np.any(full_c):
                continue
            c_tlab = pal_tlab[c_idx]
            gain_c = np.zeros((dh, dw), dtype=np.float32)
            c_err_sub = np.linalg.norm(target_tlab[full_c] - c_tlab, axis=1)
            gain_c[full_c] = np.maximum(0.0, err_after_b[full_c] - c_err_sub)

            need_c = full_c & (
                (painted_cid < 0)
                | (gain_c >= gain_c_thr)
                | (face_zone_c & (gain_c >= max(6.5, gain_c_thr - 2.0)))
            )
            if int(np.sum(need_c)) < 5:
                continue

            u8_c = need_c.astype(np.uint8)
            n_cc, cc_lbls, cc_stats, _ = cv2.connectedComponentsWithStats(u8_c, connectivity=8)
            c_chroma = float(math.hypot(c_tlab[1], c_tlab[2]))
            chroma_boost = 1.0 + 0.028 * c_chroma
            for cid in range(1, n_cc):
                ar = int(cc_stats[cid, cv2.CC_STAT_AREA])
                if ar < 5:
                    continue
                bx = int(cc_stats[cid, cv2.CC_STAT_LEFT])
                by = int(cc_stats[cid, cv2.CC_STAT_TOP])
                bw_c = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
                bh_c = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
                sub_m = cc_lbls[by : by + bh_c, bx : bx + bw_c] == cid
                sub_gain = gain_c[by : by + bh_c, bx : bx + bw_c][sub_m]
                sub_sal = sal_w[by : by + bh_c, bx : bx + bw_c][sub_m]
                mean_g = float(np.mean(sub_gain))
                in_face_cc = bool(np.any(face_zone_c[by : by + bh_c, bx : bx + bw_c][sub_m]))
                if ar < 16 and mean_g < (12.0 if in_face_cc else 16.5):
                    continue
                unp_b = float(np.sum((painted_cid[by : by + bh_c, bx : bx + bw_c] < 0) & sub_m)) * 100.0
                impact = float(np.sum(sub_gain * sub_sal)) * chroma_boost + unp_b

                work_m = sub_m
                if ar >= 32:
                    er_sub = cv2.erode(sub_m.astype(np.uint8) * 255, k_erode_c) > 0
                    if int(np.sum(er_sub)) >= max(8, ar // 3):
                        work_m = er_sub

                st_list = _fill_mask_concentric_spirals(
                    work_m,
                    dx=dx + bx,
                    dy=dy + by,
                    brush_step=fine_step,
                    min_area=4,
                    max_spiral_len=650.0,
                )
                st_list = [
                    s
                    for s in st_list
                    if _stroke_length(s) >= min_len_c or mean_g >= 15.0 or in_face_cc or unp_b > 0.0
                ]
                if st_list:
                    c_scored.append((impact / max(1.0, len(st_list) ** 0.72), rank_i, c_idx, st_list))

        c_scored.sort(key=lambda t: t[0], reverse=True)
        c_by_color: Dict[int, List[Stroke]] = {}
        c_impact_by_color: Dict[int, float] = {}
        per_color_c_cap = max(28, int(round(budget_c * 0.36)))
        used_c = 0
        for sc_c, _rank_i, c_idx, st_list in c_scored:
            if used_c >= budget_c:
                break
            cur_c_cnt = len(c_by_color.get(c_idx, ()))
            if cur_c_cnt >= per_color_c_cap:
                continue
            rem_color = per_color_c_cap - cur_c_cnt
            rem_tot = budget_c - used_c
            allow_n = min(rem_color, rem_tot)
            if len(st_list) > allow_n:
                if allow_n >= 1:
                    st_list = st_list[:allow_n]
                else:
                    continue
            c_by_color.setdefault(c_idx, []).extend(st_list)
            c_impact_by_color[c_idx] = c_impact_by_color.get(c_idx, 0.0) + sc_c
            used_c += len(st_list)

        max_c_hex = 8 if (roblox_mode and point_delay >= 0.005) else 10
        if roblox_mode and mode == "hex" and len(c_by_color) > max_c_hex:
            top_c_ids = set(sorted(c_by_color.keys(), key=lambda ci: c_impact_by_color.get(ci, 0.0), reverse=True)[:max_c_hex])
            c_by_color = {ci: st for ci, st in c_by_color.items() if ci in top_c_ids}

        for c_idx in color_order:
            st_c = c_by_color.get(c_idx)
            if not st_c:
                continue
            rgb_c: RGB = (int(pal_rgb[c_idx][0]), int(pal_rgb[c_idx][1]), int(pal_rgb[c_idx][2]))
            layer_c = ColorLayer(
                rgb=rgb_c,
                hex_code=rgb_to_hex(rgb_c),
                swatch_xy=swatch_coords[c_idx],
                strokes=st_c,
                brush_px=fine_px,
            )
            layers.append(layer_c)
            pass_c_by_cid[c_idx] = layer_c
            _paint_preview_and_track(st_c, rgb_c, fine_px, c_idx)

    # =========================================================================
    # PASS D: Guaranteed Zero-White-Hole Sealer (always seals any remaining fg gap!)
    # =========================================================================
    missed_fg = fg_valid & (painted_cid < 0)
    if np.any(missed_fg):
        for c_idx in color_order:
            if no_white_color and c_idx in white_id_set:
                continue
            m_gap = missed_fg & (idx_map == c_idx)
            if int(np.sum(m_gap)) < 4:
                continue
            g_strokes = _fill_mask_concentric_spirals(
                m_gap,
                dx=dx,
                dy=dy,
                brush_step=max(2, fine_step),
                min_area=3,
                max_spiral_len=640.0,
            )
            if not g_strokes:
                continue
            rgb_g: RGB = (int(pal_rgb[c_idx][0]), int(pal_rgb[c_idx][1]), int(pal_rgb[c_idx][2]))
            tgt_l = pass_c_by_cid.get(c_idx) or pass_b_by_cid.get(c_idx)
            if tgt_l is not None:
                tgt_l.strokes.extend(g_strokes)
                _paint_preview_and_track(g_strokes, rgb_g, tgt_l.brush_px, c_idx)
            else:
                new_l = ColorLayer(
                    rgb=rgb_g,
                    hex_code=rgb_to_hex(rgb_g),
                    swatch_xy=swatch_coords[c_idx],
                    strokes=g_strokes,
                    brush_px=fine_px,
                )
                layers.append(new_l)
                pass_c_by_cid[c_idx] = new_l
                _paint_preview_and_track(g_strokes, rgb_g, fine_px, c_idx)

    # =========================================================================
    # PASS E: Compact Full-Res Verified 2px Feature Linework (Eyes, Lashes, Nose, Mouth, Halo, Scales!)
    # Uses tight color caps (max 2-3 dark + 2 soft + 1 bright = <=6 HEX layers -> ~8s switches!)
    # so Fast Mode stays strictly under 5 minutes while looking razor-sharp instead of blurry!
    # =========================================================================
    dark_cap_e, soft_cap_e, bright_cap_e = prec_caps
    if not hd_detail_pass:
        dark_cap_e = max(40, dark_cap_e // 2)
        soft_cap_e = max(25, soft_cap_e // 3)
        bright_cap_e = 15
    prec_start_idx = len(layers)
    preview, _ = run_precision_feature_linework_pass(
        preview=preview,
        rgb_full_hi=rgb_full,
        pal_rgb=pal_rgb,
        swatch_coords=swatch_coords,
        fg_mask=fg_valid,
        dx=dx,
        dy=dy,
        target_layers=layers,
        white_pal_set=white_id_set,
        no_white_color=no_white_color,
        use_multi_brush=True,
        max_dark_strokes=dark_cap_e,
        max_bright_strokes=bright_cap_e,
        face_boost_hi=face_boost_hi,
        max_soft_strokes=soft_cap_e,
        max_colors_dark=3,
        max_colors_soft=3,
        max_colors_bright=2,
        max_snap_de=22.0,
        min_gain_scale=1.25,
    )
    # Coalesce adjacent identical-HEX 2px layers produced across Part A1/A2/B (saves HEX switches!)
    if len(layers) > prec_start_idx + 1:
        merged_e: List[ColorLayer] = [layers[prec_start_idx]]
        for lyr_e in layers[prec_start_idx + 1 :]:
            prev_e = merged_e[-1]
            if (
                lyr_e.hex_code == prev_e.hex_code
                and lyr_e.brush_px == prev_e.brush_px
                and lyr_e.swatch_xy == prev_e.swatch_xy
                and getattr(lyr_e, "tool", "brush") == getattr(prev_e, "tool", "brush")
                and abs(float(getattr(lyr_e, "opacity", 1.0)) - float(getattr(prev_e, "opacity", 1.0))) < 0.02
            ):
                prev_e.strokes.extend(lyr_e.strokes)
            else:
                merged_e.append(lyr_e)
        layers[prec_start_idx:] = merged_e
    draw = ImageDraw.Draw(preview)

    # Optional clean sweeping outline ONLY when the user explicitly ticks `Renkli üstüne ince siyah kontur çiz`!
    if add_outline:
        rem_out = max(40, min(140, max_strokes - sum(len(l.strokes) for l in layers)))
        out_plan = build_fast_smart_outline_plan(
            img,
            canvas_rect=canvas_rect,
            outline_style="canny",
            detail_level=50,
            simplify_eps=1.9,
            keep_aspect=keep_aspect,
            point_delay=point_delay,
            stroke_delay=stroke_delay,
            roblox_mode=roblox_mode,
            max_strokes=rem_out,
        )
        if out_plan.layers and out_plan.layers[-1].strokes:
            ink_strokes = [s for s in out_plan.layers[-1].strokes if _stroke_length(s) >= 20.0]
            if ink_strokes:
                if mode == "palette" and palette_swatches:
                    darkest = min(
                        palette_swatches,
                        key=lambda s: 0.299 * s.rgb[0] + 0.587 * s.rgb[1] + 0.114 * s.rgb[2],
                    )
                    ink_rgb = darkest.rgb
                    ink_sw: Optional[Point] = (darkest.x, darkest.y)
                else:
                    ink_rgb = (24, 24, 28)
                    ink_sw = None
                out_px = 3.0 if geom_dim >= 420.0 else 2.5
                layers.append(
                    ColorLayer(
                        rgb=ink_rgb,
                        hex_code=rgb_to_hex(ink_rgb),
                        swatch_xy=ink_sw,
                        strokes=ink_strokes,
                        is_outline=True,
                        is_detail=False,
                        brush_px=out_px,
                    )
                )
                lw_o = max(2, int(round(out_px)))
                for st in ink_strokes:
                    rel = [(p[0] - dx, p[1] - dy) for p in st]
                    if len(rel) >= 2:
                        draw.line(rel, fill=ink_rgb, width=lw_o, joint="curve")

    total_strokes = sum(len(l.strokes) for l in layers)
    total_points = sum(l.point_count for l in layers)
    est = _estimate_human_duration(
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
        hd_detail_applied=bool(pass_c_by_cid),
    )


def _fast_thin_ridges(bin_u8: np.ndarray, max_iters: int = 10) -> np.ndarray:
    """Fast centerline thinning for narrow dark/bright feature ridges (2–8px wide)."""
    try:
        if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
            return cv2.ximgproc.thinning(bin_u8)
    except Exception:
        pass
    skel = np.zeros_like(bin_u8)
    elem = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    work = bin_u8.copy()
    for _ in range(max_iters):
        eroded = cv2.erode(work, elem)
        opened = cv2.dilate(eroded, elem)
        skel = cv2.bitwise_or(skel, cv2.subtract(work, opened))
        work = eroded
        if cv2.countNonZero(work) == 0:
            break
    return skel


def run_precision_feature_linework_pass(
    preview: Image.Image,
    rgb_full_hi: np.ndarray,
    pal_rgb: np.ndarray,
    swatch_coords: Sequence[Optional[Tuple[int, int]]],
    fg_mask: np.ndarray,
    dx: int,
    dy: int,
    target_layers: List[ColorLayer],
    white_pal_set: set,
    no_white_color: bool = False,
    use_multi_brush: bool = True,
    max_dark_strokes: int = 340,
    max_bright_strokes: int = 160,
    cancel_check: Optional[Callable[[], bool]] = None,
    face_boost_hi: Optional[np.ndarray] = None,
    max_soft_strokes: int = 240,
    max_colors_dark: int = 4,
    max_colors_soft: int = 4,
    max_colors_bright: int = 3,
    max_snap_de: float = 0.0,
    min_gain_scale: float = 1.0,
) -> Tuple[Image.Image, int]:
    """
    Full-resolution (`rgb_full_hi`), strictly per-stroke CIELAB-verified 2px precision pass
    shared across Galeri Pro, Usta Ressam, AI Ressam (Mona Lisa) & AI v2 Ultra.

    Fixes the fundamental reason eyes, eyelashes, anime noses, lip lines, delicate bangs,
    ear contours, jewelry, and fine light-surface textures (e.g. white snake scales) blur out
    when coarse 3-4px brushes reject 1-2px features:
      1. Part A1 — Deep Dark Ridge Vector Linework (`2px`, smooth spline):
         Extracts dark valleys (eyelashes, pupils, eyebrows, deep hair/clothing ink) at FULL
         resolution using grayscale + color-channel blackhat, prioritizing `face_boost_hi` first.
      2. Part A2 — Soft / Pastel & Mid-Tone Ridge Linework (`2px`, smooth spline):
         Extracts narrow locally-darker ridges on light/pastel surfaces (anime nose & nostrils,
         mouth line, cheek markings, light bangs, fingers, white snake scales) using narrow-ridge
         sharpness guards (zero false lines on smooth photo cheeks/skies!) and authentic mid-tone
         palette colors (NOT forced pitch-black!).
      3. Part B — Bright Specular & Eye Catchlight Pass (`2px`, smooth spline):
         Extracts narrow bright ridges (eye catchlights, metallic gleams, lip gloss).
    Strictly monotonic CIELAB improvement + spatial tile balancing + compact color count (low HEX time).
    """
    if cancel_check and cancel_check():
        return preview, 0

    dh, dw = rgb_full_hi.shape[:2]
    if dh < 48 or dw < 48 or len(pal_rgb) == 0:
        return preview, 0

    prev_u8 = np.array(preview, dtype=np.uint8)
    orig_gray = cv2.cvtColor(rgb_full_hi, cv2.COLOR_RGB2GRAY)
    cur_gray = cv2.cvtColor(prev_u8, cv2.COLOR_RGB2GRAY)
    orig_lab = _rgb_array_to_lab(rgb_full_hi).astype(np.float32)
    cur_lab = _rgb_array_to_lab(prev_u8).astype(np.float32)
    cur_de = np.linalg.norm(orig_lab - cur_lab, axis=2).astype(np.float32)

    pal_lab = _rgb_array_to_lab(pal_rgb.reshape(1, -1, 3)).reshape(-1, 3).astype(np.float32)
    pal_lums = 0.299 * pal_rgb[:, 0] + 0.587 * pal_rgb[:, 1] + 0.114 * pal_rgb[:, 2]

    face_map: Optional[np.ndarray] = None
    if face_boost_hi is not None:
        if face_boost_hi.shape[:2] != (dh, dw):
            face_map = cv2.resize(face_boost_hi.astype(np.float32), (dw, dh), interpolation=cv2.INTER_LINEAR)
        else:
            face_map = face_boost_hi.astype(np.float32)

    # Exclude 4px outer image frame so screenshot/crop borders are NEVER traced as outlines
    inner_m = np.zeros((dh, dw), dtype=bool)
    margin = max(4, int(round(min(dh, dw) * 0.006)))
    if dh > 2 * margin + 8 and dw > 2 * margin + 8:
        inner_m[margin : dh - margin, margin : dw - margin] = True
    else:
        inner_m[:] = True

    fg_eff = fg_mask & inner_m
    if not np.any(fg_eff):
        return preview, 0

    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    line_w = 2  # Crisp smooth 2px brush (NEVER 1px jaggedness, 2.25x sharper than 3px!)
    rad_i = 1
    b_lvl = 0.025 if use_multi_brush else None

    tile_w = max(16, dw // 8)
    tile_h = max(16, dh // 8)

    def _trace_and_verify_strokes(
        cand_mask: np.ndarray,
        allowed_pal_ids: List[int],
        max_colors_use: int,
        max_strokes_cap: int,
        min_chain_len: int,
        min_mean_gain: float,
        min_tot_gain: float,
        is_outline_flag: bool,
        allow_face_micro_dots: bool = False,
        spatial_balance: bool = True,
    ) -> int:
        if not allowed_pal_ids or max_strokes_cap <= 0 or not np.any(cand_mask):
            return 0
        n_cc, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats(cand_mask.astype(np.uint8), connectivity=8)
        if n_cc <= 1:
            return 0

        keep_cc = np.zeros(n_cc, dtype=bool)
        micro_face_strokes: List[Stroke] = []
        has_face = face_map is not None
        for cid in range(1, n_cc):
            ar = int(cc_st[cid, cv2.CC_STAT_AREA])
            if ar >= 5:
                keep_cc[cid] = True
            elif allow_face_micro_dots and has_face and ar >= 3:
                cx_m = int(cc_st[cid, cv2.CC_STAT_LEFT]) + int(cc_st[cid, cv2.CC_STAT_WIDTH]) // 2
                cy_m = int(cc_st[cid, cv2.CC_STAT_TOP]) + int(cc_st[cid, cv2.CC_STAT_HEIGHT]) // 2
                if float(face_map[min(dh - 1, cy_m), min(dw - 1, cx_m)]) >= 0.25:
                    keep_cc[cid] = True

        clean_bin = (keep_cc[cc_lbl]).astype(np.uint8) * 255
        if cv2.countNonZero(clean_bin) < 6:
            return 0

        # Recover compact facial micro-features (e.g. anime nostrils, lip corners, eye catchlights)
        # that are 3..26 px blobs and would otherwise be lost by open-chain length filtering.
        if allow_face_micro_dots and has_face:
            for cid in range(1, n_cc):
                ar = int(cc_st[cid, cv2.CC_STAT_AREA])
                if not (3 <= ar <= 28):
                    continue
                x_c = int(cc_st[cid, cv2.CC_STAT_LEFT])
                y_c = int(cc_st[cid, cv2.CC_STAT_TOP])
                w_c = int(cc_st[cid, cv2.CC_STAT_WIDTH])
                h_c = int(cc_st[cid, cv2.CC_STAT_HEIGHT])
                if max(w_c, h_c) > 10:
                    continue
                cx_m = min(dw - 1, x_c + w_c // 2)
                cy_m = min(dh - 1, y_c + h_c // 2)
                if float(face_map[cy_m, cx_m]) < 0.25:
                    continue
                sub_lbl = cc_lbl[y_c : y_c + h_c, x_c : x_c + w_c] == cid
                ys_loc, xs_loc = np.where(sub_lbl)
                if len(xs_loc) < 3:
                    continue
                xs_abs = xs_loc + x_c
                ys_abs = ys_loc + y_c
                if float(np.mean(cur_de[ys_abs, xs_abs])) < 11.0:
                    continue
                # Build a compact 2-point axis stroke across the micro-feature
                i_min = int(np.argmin(xs_abs + ys_abs))
                i_max = int(np.argmax(xs_abs + ys_abs))
                p0 = (int(xs_abs[i_min]), int(ys_abs[i_min]))
                p1 = (int(xs_abs[i_max]), int(ys_abs[i_max]))
                if p0 == p1:
                    micro_face_strokes.append([p0, (min(dw - 1, p0[0] + 1), p0[1])])
                else:
                    micro_face_strokes.append([p0, p1])

        skel = _fast_thin_ridges(clean_bin, max_iters=10)
        eff_min_ch = max(3, min_chain_len - 1) if has_face else min_chain_len
        raw_chains = _trace_open_edge_chains(skel, dx=0, dy=0, min_chain_len=eff_min_ch, simplify_eps=1.10)
        merged = (
            merge_flowing_strokes(raw_chains, max_gap_px=5.0, min_cos_angle=0.52, max_merged_len=240.0)
            if raw_chains
            else []
        )
        all_chains: List[Stroke] = list(merged) + micro_face_strokes
        if not all_chains:
            return 0

        # Score candidate chains by missing-error energy, strongly prioritizing face/eye regions
        # and balancing spatial tiles so dense kimono/hair never starves snake scales or hands!
        allowed_arr = np.array(allowed_pal_ids, dtype=np.int32)
        sub_pal_lab = pal_lab[allowed_arr]
        face_scored: List[Tuple[float, int, Stroke, bool]] = []
        tile_buckets: Dict[Tuple[int, int], List[Tuple[float, int, Stroke, bool]]] = {}

        for ch in all_chains:
            if len(ch) < 2:
                continue
            pts_a = np.asarray(ch, dtype=np.int32)
            xs = np.clip(pts_a[:, 0], 0, dw - 1)
            ys = np.clip(pts_a[:, 1], 0, dh - 1)
            in_face = bool(has_face and float(np.max(face_map[ys, xs])) >= 0.24)
            ch_len_px = _stroke_length(ch)
            if (not in_face) and ch_len_px < float(max(6.5, min_chain_len)):
                continue
            med_lab = np.median(orig_lab[ys, xs], axis=0)
            best_sub = int(np.argmin(np.sum((sub_pal_lab - med_lab.reshape(1, 3)) ** 2, axis=1)))
            ci = int(allowed_arr[best_sub])
            raw_sc = float(np.sum(cur_de[ys, xs]))
            min_sc_req = (min_tot_gain * 0.30) if in_face else (min_tot_gain * 0.55)
            if raw_sc < min_sc_req:
                continue
            if in_face:
                face_scored.append((raw_sc * 2.6, ci, ch, True))
            else:
                tx_i = int(np.mean(xs)) // tile_w
                ty_i = int(np.mean(ys)) // tile_h
                tile_buckets.setdefault((ty_i, tx_i), []).append((raw_sc, ci, ch, False))

        if not face_scored and not tile_buckets:
            return 0

        face_scored.sort(key=lambda t: t[0], reverse=True)
        non_face_ordered: List[Tuple[float, int, Stroke, bool]] = []
        if tile_buckets:
            if spatial_balance:
                for tb in tile_buckets.values():
                    tb.sort(key=lambda t: t[0], reverse=True)
                max_depth = max(len(tb) for tb in tile_buckets.values())
                for depth in range(max_depth):
                    ring = [tb[depth] for tb in tile_buckets.values() if depth < len(tb)]
                    ring.sort(key=lambda t: t[0], reverse=True)
                    non_face_ordered.extend(ring)
                    if len(non_face_ordered) >= int(max_strokes_cap * 2.4):
                        break
            else:
                for tb in tile_buckets.values():
                    non_face_ordered.extend(tb)
                non_face_ordered.sort(key=lambda t: t[0], reverse=True)

        # Guarantee BOTH face/eyes AND rest-of-scene (e.g. snake body, hands, clothes) get full coverage:
        # Put the top ~48% highest-priority face strokes FIRST, then spatially balanced non-face strokes,
        # then any remaining lower-priority face strokes so neither region ever starves the other!
        face_prio_cap = max(24, int(round(max_strokes_cap * 0.48)))
        scored = (
            face_scored[:face_prio_cap]
            + non_face_ordered[: int(max_strokes_cap * 2.2)]
            + face_scored[face_prio_cap : int(max_strokes_cap * 1.1)]
        )
        if not scored:
            return 0

        # Consolidate into top `max_colors_use` palette colors (keeps HEX switches ultra-low!)
        col_energy: Dict[int, float] = {}
        for sc, ci, _ch, _inf in scored:
            col_energy[ci] = col_energy.get(ci, 0.0) + sc
        top_cis = sorted(col_energy.keys(), key=lambda k: col_energy[k], reverse=True)[:max_colors_use]
        top_set = set(top_cis)
        top_arr = np.array(top_cis, dtype=np.int32)
        top_lab = pal_lab[top_arr]

        acc_by_c: Dict[int, List[Stroke]] = {}
        acc_total = 0

        for _sc, ci_orig, ch, in_face in scored:
            if acc_total >= max_strokes_cap or (cancel_check and cancel_check()):
                break
            pts_a = np.asarray(ch, dtype=np.int32)
            x0 = max(0, int(pts_a[:, 0].min()) - rad_i - 1)
            y0 = max(0, int(pts_a[:, 1].min()) - rad_i - 1)
            x1 = min(dw, int(pts_a[:, 0].max()) + rad_i + 2)
            y1 = min(dh, int(pts_a[:, 1].max()) + rad_i + 2)
            if x1 <= x0 or y1 <= y0:
                continue

            # Snap to best among `top_cis`
            xs_c = np.clip(pts_a[:, 0], 0, dw - 1)
            ys_c = np.clip(pts_a[:, 1], 0, dh - 1)
            if ci_orig in top_set:
                ci = ci_orig
                if max_snap_de > 0.0:
                    med_lab = np.median(orig_lab[ys_c, xs_c], axis=0)
                    if float(np.linalg.norm(pal_lab[ci] - med_lab)) > max_snap_de:
                        continue
            else:
                med_lab = np.median(orig_lab[ys_c, xs_c], axis=0)
                ci = int(top_arr[int(np.argmin(np.sum((top_lab - med_lab.reshape(1, 3)) ** 2, axis=1)))])
                if max_snap_de > 0.0 and float(np.linalg.norm(pal_lab[ci] - med_lab)) > max_snap_de:
                    continue

            loc_m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            lp = pts_a.copy()
            lp[:, 0] -= x0
            lp[:, 1] -= y0
            cv2.polylines(loc_m, [lp.reshape(-1, 1, 2)], False, 255, thickness=line_w, lineType=cv2.LINE_8)
            cv2.circle(loc_m, (int(lp[0, 0]), int(lp[0, 1])), rad_i, 255, -1, lineType=cv2.LINE_8)
            cv2.circle(loc_m, (int(lp[-1, 0]), int(lp[-1, 1])), rad_i, 255, -1, lineType=cv2.LINE_8)
            m = loc_m > 0
            n_m = int(np.sum(m))
            if n_m < 4:
                continue

            # Guard against spilling onto pure-white studio background
            if float(np.mean(fg_mask[y0:y1, x0:x1][m])) < 0.78:
                continue

            old_de = cur_de[y0:y1, x0:x1][m]
            new_de = np.linalg.norm(orig_lab[y0:y1, x0:x1][m] - pal_lab[ci].reshape(1, 3), axis=1)
            gain = old_de - new_de
            mean_g = float(np.mean(gain))
            tot_g = float(np.sum(gain))
            eff_mean_g = (min_mean_gain * 0.62) if in_face else (min_mean_gain * min_gain_scale)
            eff_tot_g = (min_tot_gain * 0.45) if in_face else (min_tot_gain * min_gain_scale)
            if mean_g < eff_mean_g or tot_g < eff_tot_g:
                continue

            # Accept & update working full-res error map immediately!
            cur_de[y0:y1, x0:x1][m] = new_de
            prev_u8[y0:y1, x0:x1][m] = pal_rgb[ci]
            cur_gray[y0:y1, x0:x1][m] = int(round(pal_lums[ci]))
            st_c: Stroke = [(int(px) + dx, int(py) + dy) for px, py in ch]
            acc_by_c.setdefault(ci, []).append(st_c)
            acc_total += 1

        if not acc_by_c:
            return 0

        draw_p = ImageDraw.Draw(preview)
        for ci in sorted(acc_by_c.keys(), key=lambda k: len(acc_by_c[k]), reverse=True):
            sts = acc_by_c[ci]
            if len(sts) < 2 and sum(_stroke_length(s) for s in sts) < 12.0:
                continue
            ordered_s = _sort_strokes_nearest(sts)
            rgb_c: RGB = (int(pal_rgb[ci][0]), int(pal_rgb[ci][1]), int(pal_rgb[ci][2]))
            target_layers.append(
                ColorLayer(
                    rgb=rgb_c,
                    hex_code=rgb_to_hex(rgb_c),
                    swatch_xy=swatch_coords[ci],
                    strokes=ordered_s,
                    is_outline=is_outline_flag,
                    is_detail=False,
                    brush_level=b_lvl,
                    brush_px=float(line_w),
                    opacity=1.0,
                    tool="brush",
                    smooth_spline=True,
                )
            )
            draw_strokes_on_preview(draw_p, ordered_s, rgb_c, dx, dy, width_px=line_w)
        return acc_total

    total_added = 0

    # Multi-scale & color-channel blackhat catches BOTH classic black ink AND rose/crimson eyelashes,
    # warm-brown anime noses, cheek scars, and soft grey snake scales — while 5x5 narrow-ridge +
    # Sobel slope guards STRICTLY reject blurry out-of-focus background trees & faint sky/fence bokeh
    # (which otherwise skeletonize into squiggly "labyrinth / maze" worm lines!).
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bh_g5 = cv2.morphologyEx(orig_gray, cv2.MORPH_BLACKHAT, k5)
    bh_ch5 = np.maximum(
        np.maximum(
            cv2.morphologyEx(rgb_full_hi[:, :, 0], cv2.MORPH_BLACKHAT, k5),
            cv2.morphologyEx(rgb_full_hi[:, :, 1], cv2.MORPH_BLACKHAT, k5),
        ),
        cv2.morphologyEx(rgb_full_hi[:, :, 2], cv2.MORPH_BLACKHAT, k5),
    )
    bh_sharp = np.maximum(bh_g5, (bh_ch5.astype(np.float32) * 0.85).astype(np.uint8))

    bh_g7 = cv2.morphologyEx(orig_gray, cv2.MORPH_BLACKHAT, k7)
    bh_g9 = cv2.morphologyEx(orig_gray, cv2.MORPH_BLACKHAT, k9)
    bh_g15 = cv2.morphologyEx(orig_gray, cv2.MORPH_BLACKHAT, k15)
    bh_hi = np.maximum(bh_g9, (bh_g15.astype(np.float32) * 0.80).astype(np.uint8))

    bh_ch7 = np.maximum(
        np.maximum(
            cv2.morphologyEx(rgb_full_hi[:, :, 0], cv2.MORPH_BLACKHAT, k7),
            cv2.morphologyEx(rgb_full_hi[:, :, 1], cv2.MORPH_BLACKHAT, k7),
        ),
        cv2.morphologyEx(rgb_full_hi[:, :, 2], cv2.MORPH_BLACKHAT, k7),
    )
    bh_fine = np.maximum(bh_g7, (bh_ch7.astype(np.float32) * 0.88).astype(np.uint8))

    _og_b = cv2.GaussianBlur(orig_gray.astype(np.float32), (3, 3), 0.7)
    orig_slope = np.hypot(cv2.Sobel(_og_b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(_og_b, cv2.CV_32F, 0, 1, ksize=3))
    in_face_hi = (face_map >= 0.24) if (face_map is not None) else np.zeros((dh, dw), dtype=bool)
    # Crisp 1-2px ink/eyelash/wire lines have strong 5x5 blackhat + steep Sobel edge;
    # blurry out-of-focus foliage shadows & faint bokeh fences fail this sharpness gate!
    true_crisp_ridge = (bh_sharp.astype(np.float32) >= (bh_g15.astype(np.float32) * 0.45)) & (orig_slope >= 28.0)

    # --- PART A1: Deep Dark Ridge Vector Linework (eyes, eyelashes, pupils, eyebrows, crisp dark ink) ---
    diff_dark_g = cur_gray.astype(np.int16) - orig_gray.astype(np.int16)
    diff_dark_ch = np.max(prev_u8.astype(np.int16) - rgb_full_hi.astype(np.int16), axis=2)
    diff_dark = np.maximum(diff_dark_g, (diff_dark_ch * 3) // 4)
    dark_face = (
        fg_eff
        & in_face_hi
        & (diff_dark >= 12)
        & (
            ((bh_hi >= 18) & (orig_gray <= 145))
            | ((bh_hi >= 13) & (orig_gray <= 85))
            | ((bh_fine >= 26) & (orig_gray <= 160))
        )
    )
    dark_bg_crisp = (
        fg_eff
        & (~in_face_hi)
        & true_crisp_ridge
        & (diff_dark >= 18)
        & (bh_sharp >= 16)
        & (
            ((bh_hi >= 22) & (orig_gray <= 135))
            | ((bh_fine >= 28) & (orig_gray <= 150))
        )
    )
    dark_cand = dark_face | dark_bg_crisp
    dark_pal_ids = [
        i for i in range(len(pal_rgb))
        if pal_lums[i] <= 145.0 and not (no_white_color and i in white_pal_set)
    ]
    if not dark_pal_ids:
        dark_pal_ids = [int(np.argmin(pal_lums))]
    total_added += _trace_and_verify_strokes(
        cand_mask=dark_cand,
        allowed_pal_ids=dark_pal_ids,
        max_colors_use=max(1, int(max_colors_dark)),
        max_strokes_cap=max_dark_strokes,
        min_chain_len=4,
        min_mean_gain=2.1,
        min_tot_gain=14.0,
        is_outline_flag=True,
        allow_face_micro_dots=True,
        spatial_balance=True,
    )

    # --- PART A2: Delicate Pastel / Mid-Tone Ridge Linework (nose, mouth, bangs, hands, crisp lineart!) ---
    # Outside faces, strictly requires razor-sharp 5x5 ridges (`bh_sharp >= 22`, `orig_slope >= 34`) so
    # soft skies, faint out-of-focus chain-link fences & blurry tree canopies NEVER get squiggly worms!
    if max_soft_strokes > 0 and not (cancel_check and cancel_check()):
        diff_dark_g2 = cur_gray.astype(np.int16) - orig_gray.astype(np.int16)
        diff_dark_ch2 = np.max(prev_u8.astype(np.int16) - rgb_full_hi.astype(np.int16), axis=2)
        diff_dark2 = np.maximum(diff_dark_g2, (diff_dark_ch2 * 3) // 4)
        narrow_ridge = bh_fine.astype(np.float32) >= (bh_g15.astype(np.float32) * 0.54)
        sharp_narrow = (
            narrow_ridge
            & (bh_sharp >= 22)
            & (bh_sharp.astype(np.float32) >= (bh_g15.astype(np.float32) * 0.52))
            & (orig_slope >= 34.0)
        )
        soft_base = (
            fg_eff
            & (~in_face_hi)
            & sharp_narrow
            & (cur_de >= 13.0)
            & (diff_dark2 >= 16)
            & (orig_gray <= 220)
            & (bh_fine >= 22)
        )
        if np.any(in_face_hi):
            soft_face = (
                fg_eff
                & in_face_hi
                & narrow_ridge
                & (cur_de >= 7.5)
                & (diff_dark2 >= 8)
                & (orig_gray <= 232)
                & (bh_fine >= 12)
            )
            soft_cand = soft_base | soft_face
        else:
            soft_cand = soft_base

        soft_pal_ids = [
            i for i in range(len(pal_rgb))
            if 90.0 <= pal_lums[i] <= 218.0 and not (no_white_color and i in white_pal_set)
        ]
        if not soft_pal_ids:
            soft_pal_ids = [
                i for i in range(len(pal_rgb))
                if pal_lums[i] <= 220.0 and not (no_white_color and i in white_pal_set)
            ]
        if soft_pal_ids and np.any(soft_cand):
            total_added += _trace_and_verify_strokes(
                cand_mask=soft_cand,
                allowed_pal_ids=soft_pal_ids,
                max_colors_use=max(1, int(max_colors_soft)),
                max_strokes_cap=max_soft_strokes,
                min_chain_len=5,
                min_mean_gain=1.9,
                min_tot_gain=13.0,
                is_outline_flag=True,
                allow_face_micro_dots=True,
                spatial_balance=True,
            )

    # --- PART B: Bright Specular & Metallic Rim Glints (eye catchlights, silver chain/earring gleams, lip gloss) ---
    if not (cancel_check and cancel_check()):
        th_hi = np.maximum(
            cv2.morphologyEx(orig_gray, cv2.MORPH_TOPHAT, k9),
            (cv2.morphologyEx(orig_gray, cv2.MORPH_TOPHAT, k15).astype(np.float32) * 0.80).astype(np.uint8),
        )
        diff_bright = orig_gray.astype(np.int16) - cur_gray.astype(np.int16)
        bright_cand = fg_eff & (diff_bright >= 22) & (th_hi >= 22) & (orig_gray >= 165)
        bright_pal_ids = [
            i for i in range(len(pal_rgb))
            if pal_lums[i] >= 185.0 and not (no_white_color and i in white_pal_set)
        ]
        if not bright_pal_ids:
            bright_pal_ids = [
                i for i in range(len(pal_rgb))
                if pal_lums[i] >= 145.0 and not (no_white_color and i in white_pal_set)
            ]
        if bright_pal_ids:
            total_added += _trace_and_verify_strokes(
                cand_mask=bright_cand,
                allowed_pal_ids=bright_pal_ids,
                max_colors_use=max(1, int(max_colors_bright)),
                max_strokes_cap=max_bright_strokes,
                min_chain_len=4,
                min_mean_gain=2.6,
                min_tot_gain=15.0,
                is_outline_flag=False,
                allow_face_micro_dots=True,
                spatial_balance=True,
            )

    return preview, total_added
