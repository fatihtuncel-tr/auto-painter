"""
Full-screen calibration overlays using frozen desktop screenshots.
Supports:
  - RegionSelector: click-and-drag rectangle to pick Canvas or Palette Grid area.
  - PointPicker: single click to capture a coordinate (HEX box, open/confirm buttons).
  - PaletteClickPicker: click each swatch on screen to build custom palette; right-click or Enter to finish.
  - sample_palette_grid(): sample an R x C grid of swatches from a screenshot rectangle.
"""

from __future__ import annotations

import ctypes
import tkinter as tk
from typing import Callable, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageGrab, ImageTk

from image_processor import PaletteSwatch, rgb_to_hex
from win_input import get_virtual_screen_rect


def capture_virtual_screen() -> Tuple[Image.Image, int, int, int, int]:
    """Capture the full Windows virtual screen and return (RGB Image, vx, vy, vw, vh)."""
    vx, vy, vw, vh = get_virtual_screen_rect()
    shot = ImageGrab.grab(all_screens=True).convert("RGB")
    return shot, vx, vy, vw, vh


def sample_rgb_average(img: Image.Image, local_x: int, local_y: int, radius: int = 2) -> Tuple[int, int, int]:
    """Sample median RGB in a small square around (local_x, local_y) to avoid border/icon noise."""
    w, h = img.size
    x0 = max(0, local_x - radius)
    y0 = max(0, local_y - radius)
    x1 = min(w, local_x + radius + 1)
    y1 = min(h, local_y + radius + 1)
    patch = np.array(img.crop((x0, y0, x1, y1)), dtype=np.uint8).reshape(-1, 3)
    if len(patch) == 0:
        return (0, 0, 0)
    med = np.median(patch, axis=0)
    return (int(round(med[0])), int(round(med[1])), int(round(med[2])))


def sample_palette_grid(
    shot: Image.Image,
    vx: int,
    vy: int,
    rect: Tuple[int, int, int, int],
    rows: int,
    cols: int,
) -> List[PaletteSwatch]:
    """Given screen rect (x, y, w, h) covering a palette grid, sample each swatch center."""
    rx, ry, rw, rh = rect
    rows = max(1, int(rows))
    cols = max(1, int(cols))
    cell_w = rw / cols
    cell_h = rh / rows
    swatches: List[PaletteSwatch] = []
    for r in range(rows):
        for c in range(cols):
            sx = int(round(rx + (c + 0.5) * cell_w))
            sy = int(round(ry + (r + 0.5) * cell_h))
            rgb = sample_rgb_average(shot, sx - vx, sy - vy, radius=2)
            swatches.append(PaletteSwatch(x=sx, y=sy, rgb=rgb))
    return swatches


def sample_color_wheel(
    shot: Image.Image,
    vx: int,
    vy: int,
    rect: Tuple[int, int, int, int],
    grid_n: int = 34,
) -> List[PaletteSwatch]:
    """
    Sample a dense grid of (x, y, RGB) points inside the inscribed circle of `rect`.
    Automatically filters out dark selector-ring pixels (like Roblox's center 'o' indicator)
    so every hue/saturation maps cleanly to the wheel's true pixels regardless of wheel rotation.
    """
    rx, ry, rw, rh = rect
    cx = rx + rw / 2.0
    cy = ry + rh / 2.0
    rad = min(rw, rh) * 0.46  # stay safely inside the circular edge

    all_pts: List[PaletteSwatch] = []
    bright_pts: List[PaletteSwatch] = []
    for gy in range(grid_n):
        for gx in range(grid_n):
            fx = (gx + 0.5) / grid_n * 2.0 - 1.0  # -1..1
            fy = (gy + 0.5) / grid_n * 2.0 - 1.0
            if fx * fx + fy * fy > 1.0:
                continue
            sx = int(round(cx + fx * rad))
            sy = int(round(cy + fy * rad))
            rgb = sample_rgb_average(shot, sx - vx, sy - vy, radius=1)
            sw = PaletteSwatch(x=sx, y=sy, rgb=rgb)
            all_pts.append(sw)
            # Full-value HSV wheels always have max(R,G,B) near 255; dark pixels belong to the cursor ring 'o'
            if max(rgb) >= 195:
                bright_pts.append(sw)

    result = bright_pts if len(bright_pts) >= 40 else all_pts
    # Always include the exact geometric center as pure white so grays/blacks never snap to tinted pixels around the 'o' ring
    result.append(PaletteSwatch(x=int(round(cx)), y=int(round(cy)), rgb=(255, 255, 255)))
    return result


def detect_value_bar_top_bright(
    shot: Image.Image,
    vx: int,
    vy: int,
    rect: Tuple[int, int, int, int],
) -> bool:
    """
    Auto-detect whether the top of a vertical brightness bar is lighter than the bottom.
    Immune to white slider handles sitting near the bottom (e.g. Roblox value bar).
    """
    rx, ry, rw, rh = rect
    mid_x = int(round(rx + rw / 2.0)) - vx

    def _lum_at(frac: float) -> float:
        py = int(round(ry + rh * frac)) - vy
        rgb = sample_rgb_average(shot, mid_x, py, radius=2)
        return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]

    # Sample very bottom tip & very top tip plus interior points to avoid the white handle pill
    bot_tip = _lum_at(0.95)
    top_tip = _lum_at(0.05)
    if bot_tip < 45 and top_tip > bot_tip + 20:
        return True
    if top_tip < 45 and bot_tip > top_tip + 20:
        return False

    top_med = float(np.median([_lum_at(0.12), _lum_at(0.22), _lum_at(0.32)]))
    bot_med = float(np.median([_lum_at(0.68), _lum_at(0.78), _lum_at(0.92)]))
    return top_med >= bot_med


class _BaseScreenOverlay:
    def __init__(self, parent: tk.Misc, instruction: str):
        self.parent = parent
        self.shot, self.vx, self.vy, self.vw, self.vh = capture_virtual_screen()
        self.dimmed = ImageEnhance.Brightness(self.shot).enhance(0.62)

        self.win = tk.Toplevel(parent)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.geometry(f"{self.vw}x{self.vh}+{self.vx}+{self.vy}")
        self.win.configure(cursor="crosshair", bg="black")

        self.canvas = tk.Canvas(
            self.win,
            width=self.vw,
            height=self.vh,
            highlightthickness=0,
            bd=0,
            cursor="crosshair",
        )
        self.canvas.pack(fill="both", expand=True)

        self._bg_tk = ImageTk.PhotoImage(self.dimmed)
        self.canvas.create_image(0, 0, anchor="nw", image=self._bg_tk)

        # Instruction banner at top center of primary area
        banner_x = max(20, -self.vx + 40)
        banner_y = max(20, -self.vy + 24)
        self._banner_bg = self.canvas.create_rectangle(
            banner_x - 14,
            banner_y - 10,
            banner_x + 760,
            banner_y + 34,
            fill="#111827",
            outline="#38bdf8",
            width=2,
        )
        self._banner_text = self.canvas.create_text(
            banner_x,
            banner_y + 12,
            anchor="w",
            text=instruction,
            fill="#f8fafc",
            font=("Segoe UI", 12, "bold"),
        )

        self.win.bind("<Escape>", self._cancel)
        self.win.focus_force()
        self.win.grab_set()

    def _cancel(self, _event=None) -> None:
        self.close()

    def close(self) -> None:
        try:
            self.win.grab_release()
        except Exception:
            pass
        try:
            self.win.destroy()
        except Exception:
            pass


class RegionSelector(_BaseScreenOverlay):
    """Drag a rectangle on screen and return (x, y, w, h) in physical screen coordinates."""

    def __init__(
        self,
        parent: tk.Misc,
        on_done: Callable[[Optional[Tuple[int, int, int, int]], Image.Image, int, int], None],
        instruction: str = "Sol tıkla sürükleyerek alanı seçin • İptal: ESC",
        grid_preview: Optional[Tuple[int, int]] = None,
        circle_preview: bool = False,
    ):
        super().__init__(parent, instruction)
        self.on_done = on_done
        self.grid_preview = grid_preview
        self.circle_preview = circle_preview
        self.start_xy: Optional[Tuple[int, int]] = None
        self.rect_id: Optional[int] = None
        self.circle_id: Optional[int] = None
        self.dim_label_id: Optional[int] = None
        self.grid_ids: List[int] = []

        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

    def _clear_grid(self) -> None:
        for gid in self.grid_ids:
            self.canvas.delete(gid)
        self.grid_ids.clear()

    def _on_press(self, event) -> None:
        self.start_xy = (event.x, event.y)
        if self.rect_id:
            self.canvas.delete(self.rect_id)
        if self.circle_id:
            self.canvas.delete(self.circle_id)
            self.circle_id = None
        if self.dim_label_id:
            self.canvas.delete(self.dim_label_id)
        self._clear_grid()
        self.rect_id = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline="#22d3ee", width=2
        )
        if self.circle_preview:
            self.circle_id = self.canvas.create_oval(
                event.x, event.y, event.x, event.y, outline="#facc15", width=2
            )
        self.dim_label_id = self.canvas.create_text(
            event.x + 8, event.y - 12, anchor="w", text="", fill="#22d3ee", font=("Segoe UI", 10, "bold")
        )

    def _on_drag(self, event) -> None:
        if not self.start_xy or not self.rect_id:
            return
        x0, y0 = self.start_xy
        x1, y1 = event.x, event.y
        self.canvas.coords(self.rect_id, x0, y0, x1, y1)
        w, h = abs(x1 - x0), abs(y1 - y0)
        lx, ly = min(x0, x1), min(y0, y1)
        if self.circle_id and w > 6 and h > 6:
            cx, cy = lx + w / 2.0, ly + h / 2.0
            rad = min(w, h) * 0.46
            self.canvas.coords(self.circle_id, cx - rad, cy - rad, cx + rad, cy + rad)
        if self.dim_label_id:
            self.canvas.coords(self.dim_label_id, lx + 4, max(16, ly - 12))
            self.canvas.itemconfigure(self.dim_label_id, text=f"{w} × {h} px")

        self._clear_grid()
        if self.grid_preview and w > 12 and h > 12:
            rows, cols = self.grid_preview
            cw = w / max(1, cols)
            ch = h / max(1, rows)
            for r in range(rows):
                for c in range(cols):
                    cx = lx + (c + 0.5) * cw
                    cy = ly + (r + 0.5) * ch
                    gid = self.canvas.create_oval(
                        cx - 3, cy - 3, cx + 3, cy + 3, fill="#facc15", outline="#111827"
                    )
                    self.grid_ids.append(gid)

    def _on_release(self, event) -> None:
        if not self.start_xy:
            return
        x0, y0 = self.start_xy
        x1, y1 = event.x, event.y
        lx, ly = min(x0, x1), min(y0, y1)
        w, h = abs(x1 - x0), abs(y1 - y0)
        self.close()
        # Allow thin horizontal/vertical slider bars (e.g. 180x6 Opaklık/Kalınlık bar)
        # while still ignoring accidental micro-clicks (<10px on both axes or <2px thin).
        if (w < 10 and h < 10) or w < 2 or h < 2:
            self.on_done(None, self.shot, self.vx, self.vy)
            return
        self.on_done((lx + self.vx, ly + self.vy, w, h), self.shot, self.vx, self.vy)

    def _cancel(self, _event=None) -> None:
        self.close()
        self.on_done(None, self.shot, self.vx, self.vy)


class PointPicker(_BaseScreenOverlay):
    """Click once on screen to pick (x, y) and sampled RGB."""

    def __init__(
        self,
        parent: tk.Misc,
        on_done: Callable[[Optional[Tuple[int, int]], Optional[Tuple[int, int, int]]], None],
        instruction: str = "Hedef noktaya sol tıklayın • İptal: ESC",
    ):
        super().__init__(parent, instruction)
        self.on_done = on_done
        self._info_box = self.canvas.create_rectangle(0, 0, 0, 0, fill="#0f172a", outline="#38bdf8", width=1)
        self._swatch = self.canvas.create_rectangle(0, 0, 0, 0, fill="#000000", outline="#ffffff")
        self._info_txt = self.canvas.create_text(0, 0, anchor="w", text="", fill="#f8fafc", font=("Consolas", 10, "bold"))

        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<ButtonPress-1>", self._on_click)

    def _on_motion(self, event) -> None:
        rgb = sample_rgb_average(self.shot, event.x, event.y, radius=1)
        hx = rgb_to_hex(rgb)
        sx, sy = event.x + self.vx, event.y + self.vy
        ox = event.x + 18 if event.x + 220 < self.vw else event.x - 210
        oy = event.y + 18 if event.y + 50 < self.vh else event.y - 46
        self.canvas.coords(self._info_box, ox, oy, ox + 195, oy + 32)
        self.canvas.coords(self._swatch, ox + 6, oy + 6, ox + 26, oy + 26)
        self.canvas.itemconfigure(self._swatch, fill=hx)
        self.canvas.coords(self._info_txt, ox + 34, oy + 16)
        self.canvas.itemconfigure(self._info_txt, text=f"{hx} ({sx},{sy})")

    def _on_click(self, event) -> None:
        rgb = sample_rgb_average(self.shot, event.x, event.y, radius=2)
        pt = (event.x + self.vx, event.y + self.vy)
        self.close()
        self.on_done(pt, rgb)

    def _cancel(self, _event=None) -> None:
        self.close()
        self.on_done(None, None)


class PaletteClickPicker(_BaseScreenOverlay):
    """Click multiple swatches on screen. Right-click or Enter finishes; Backspace undoes last."""

    def __init__(
        self,
        parent: tk.Misc,
        on_done: Callable[[Optional[List[PaletteSwatch]]], None],
        existing: Optional[List[PaletteSwatch]] = None,
    ):
        super().__init__(
            parent,
            "Her renk kutusuna tek tek sol tıklayın • Geri al: Backspace • Bitir: Sağ Tık / Enter • İptal: ESC",
        )
        self.on_done = on_done
        self.swatches: List[PaletteSwatch] = list(existing) if existing else []
        self._markers: List[Tuple[int, int]] = []

        self._info_box = self.canvas.create_rectangle(0, 0, 0, 0, fill="#0f172a", outline="#38bdf8", width=1)
        self._swatch_preview = self.canvas.create_rectangle(0, 0, 0, 0, fill="#000000", outline="#ffffff")
        self._info_txt = self.canvas.create_text(0, 0, anchor="w", text="", fill="#f8fafc", font=("Consolas", 10, "bold"))

        for sw in self.swatches:
            self._draw_marker(sw.x - self.vx, sw.y - self.vy, sw.rgb, len(self._markers) + 1)

        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<ButtonPress-1>", self._on_left_click)
        self.canvas.bind("<ButtonPress-3>", self._finish)
        self.win.bind("<Return>", self._finish)
        self.win.bind("<BackSpace>", self._undo)

    def _draw_marker(self, lx: int, ly: int, rgb: Tuple[int, int, int], idx: int) -> None:
        hx = rgb_to_hex(rgb)
        oid = self.canvas.create_oval(lx - 8, ly - 8, lx + 8, ly + 8, fill=hx, outline="#facc15", width=2)
        tid = self.canvas.create_text(
            lx,
            ly - 15,
            text=str(idx),
            fill="#facc15",
            font=("Segoe UI", 9, "bold"),
        )
        self._markers.append((oid, tid))

    def _on_motion(self, event) -> None:
        rgb = sample_rgb_average(self.shot, event.x, event.y, radius=2)
        hx = rgb_to_hex(rgb)
        ox = event.x + 18 if event.x + 240 < self.vw else event.x - 230
        oy = event.y + 18 if event.y + 50 < self.vh else event.y - 46
        self.canvas.coords(self._info_box, ox, oy, ox + 215, oy + 32)
        self.canvas.coords(self._swatch_preview, ox + 6, oy + 6, ox + 26, oy + 26)
        self.canvas.itemconfigure(self._swatch_preview, fill=hx)
        self.canvas.coords(self._info_txt, ox + 34, oy + 16)
        self.canvas.itemconfigure(self._info_txt, text=f"{hx} | Seçilen: {len(self.swatches)}")

    def _on_left_click(self, event) -> None:
        rgb = sample_rgb_average(self.shot, event.x, event.y, radius=2)
        sw = PaletteSwatch(x=event.x + self.vx, y=event.y + self.vy, rgb=rgb)
        self.swatches.append(sw)
        self._draw_marker(event.x, event.y, rgb, len(self.swatches))

    def _undo(self, _event=None) -> None:
        if self.swatches and self._markers:
            self.swatches.pop()
            oid, tid = self._markers.pop()
            self.canvas.delete(oid)
            self.canvas.delete(tid)

    def _finish(self, _event=None) -> None:
        result = list(self.swatches)
        self.close()
        self.on_done(result)

    def _cancel(self, _event=None) -> None:
        self.close()
        self.on_done(None)


class GhostPreviewOverlay:
    """
    Click-through, capture-excluded semi-transparent preview projected directly onto
    the selected on-screen canvas bounds `(dx, dy, dw, dh)`:
      - `WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_NOACTIVATE`: 100% click-through & never steals focus.
      - `WDA_EXCLUDEFROMCAPTURE` (Win10 2004+ / Win11): visible to human eyes, 100% INVISIBLE to
        `ImageGrab` / `capture_virtual_screen()` so brush calibration & live visual self-correction
        read pure unobstructed Roblox / MS Paint canvas pixels!
    """

    def __init__(
        self,
        parent: tk.Misc,
        preview_img: Image.Image,
        draw_bounds: Tuple[int, int, int, int],
        opacity: float = 0.28,
        transparent_white: bool = False,
    ):
        self.dx, self.dy, self.dw, self.dh = [int(v) for v in draw_bounds]
        self.opacity = max(0.08, min(0.80, float(opacity)))
        self.visible = True
        self.capture_excluded = False
        self._hwnd = 0

        self.win = tk.Toplevel(parent)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.geometry(f"{max(1, self.dw)}x{max(1, self.dh)}+{self.dx}+{self.dy}")

        img_show = preview_img.convert("RGB")
        if img_show.size != (max(1, self.dw), max(1, self.dh)):
            img_show = img_show.resize((max(1, self.dw), max(1, self.dh)), Image.Resampling.BILINEAR)

        chroma_hex = "#01fe01"
        if transparent_white:
            arr = np.array(img_show, dtype=np.uint8)
            w_mask = (arr[:, :, 0] >= 250) & (arr[:, :, 1] >= 250) & (arr[:, :, 2] >= 250)
            arr[w_mask] = (1, 254, 1)
            img_show = Image.fromarray(arr)
            self.win.configure(bg=chroma_hex)
        else:
            self.win.configure(bg="black")

        self._photo = ImageTk.PhotoImage(img_show)
        self.lbl = tk.Label(
            self.win,
            image=self._photo,
            bg=chroma_hex if transparent_white else "black",
            bd=0,
            highlightthickness=0,
        )
        self.lbl.pack(fill="both", expand=True)

        self.win.attributes("-alpha", self.opacity)
        if transparent_white:
            try:
                self.win.attributes("-transparentcolor", chroma_hex)
            except Exception:
                pass

        self.win.update_idletasks()
        self._apply_win32_flags()

    def _apply_win32_flags(self) -> None:
        try:
            user32 = ctypes.windll.user32
            GA_ROOT = 2
            GWL_EXSTYLE = -20
            WS_EX_LAYERED = 0x00080000
            WS_EX_TRANSPARENT = 0x00000020
            WS_EX_NOACTIVATE = 0x08000000
            WDA_EXCLUDEFROMCAPTURE = 0x00000011

            raw_id = int(self.win.winfo_id())
            hwnd = int(user32.GetAncestor(raw_id, GA_ROOT)) or raw_id
            self._hwnd = hwnd
            cur_style = int(user32.GetWindowLongW(hwnd, GWL_EXSTYLE))
            new_style = cur_style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, new_style)
            res = int(user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE))
            self.capture_excluded = res != 0
        except Exception:
            self.capture_excluded = False

    def set_visible(self, show: bool) -> None:
        self.visible = bool(show)
        try:
            if self.visible:
                self.win.attributes("-alpha", self.opacity)
                self.win.deiconify()
                self._apply_win32_flags()
            else:
                self.win.withdraw()
        except Exception:
            pass

    def toggle(self) -> bool:
        self.set_visible(not self.visible)
        return self.visible

    def set_opacity(self, opacity: float) -> None:
        self.opacity = max(0.08, min(0.80, float(opacity)))
        if self.visible:
            try:
                self.win.attributes("-alpha", self.opacity)
            except Exception:
                pass

    def close(self) -> None:
        try:
            self.win.destroy()
        except Exception:
            pass
