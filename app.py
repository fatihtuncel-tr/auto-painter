"""
AutoPainter Studio - Türkçe Masaüstü Otomatik Çizim Aracı
MS Paint, tarayıcı çizim oyunları (Skribbl/Gartic) ve Roblox çizim oyunları için.
"""

from __future__ import annotations

import io
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageGrab, ImageOps, ImageTk

import i18n
from ai_painter import (
    AI_QUALITY_PRESETS,
    build_ai_artist_plan,
    get_ai_status_text,
    is_torch_available,
)
from master_artist import (
    MASTER_EXPERT_OPTIONS,
    MASTER_STYLE_OPTIONS,
    build_master_artist_plan,
    get_master_status_text,
)
from gallery_painter import (
    GALLERY_STYLE_OPTIONS,
    build_gallery_pro_plan,
)
from artist_engine import (
    _fill_mask_concentric_spirals,
    build_artist_color_plan,
    build_artist_outline_plan,
    build_fast_smart_color_plan,
    build_fast_smart_outline_plan,
)
from image_processor import (
    FIT_MODE_OPTIONS,
    DrawPlan,
    PaletteSwatch,
    _border_background_mask,
    _quantize_to_palette,
    _rgb_array_to_lab,
    _sort_strokes_nearest,
    auto_optimize_settings,
    build_hex_or_layer_plan,
    build_outline_plan,
    build_palette_plan,
    compute_similarity_score,
    detect_white_background,
    fit_image_to_canvas,
    flatten_image_to_rgb,
    map_rgb_to_wheel_and_bar,
    prepare_image_for_canvas,
    recommend_ai_settings,
    rgb_to_hex,
)
from overlays import (
    GhostPreviewOverlay,
    PaletteClickPicker,
    PointPicker,
    RegionSelector,
    capture_virtual_screen,
    detect_value_bar_top_bright,
    sample_color_wheel,
    sample_palette_grid,
)
from profiles import CalibrationProfile, list_profiles, load_profile, save_profile
from win_input import (
    VK_ADD,
    VK_ESCAPE,
    VK_F8,
    VK_F9,
    VK_SUBTRACT,
    VK_Z,
    click_at,
    draw_human_stroke,
    draw_lasso_polygon,
    draw_polyline,
    enable_dpi_awareness,
    get_foreground_window_title,
    get_virtual_screen_rect,
    hover_settle_on_canvas,
    is_key_newly_pressed,
    is_key_pressed,
    map_brush_px_to_level,
    mouse_down,
    mouse_up,
    move_mouse,
    move_mouse_relative,
    press_ctrl_combo,
    press_key,
    read_clipboard_png_bytes,
    select_brush_size,
    select_hex_color,
    select_opacity_level,
    select_wheel_color,
)


SPEED_PRESETS = {
    "turbo": {"label": "Turbo (MS Paint — En Hızlı)", "point_delay": 0.0010, "stroke_delay": 0.0025, "roblox": False},
    "hizli": {"label": "Hızlı (MS Paint / Tarayıcı)", "point_delay": 0.0016, "stroke_delay": 0.0045, "roblox": False},
    "normal": {"label": "Normal (Dengeli)", "point_delay": 0.0025, "stroke_delay": 0.0070, "roblox": False},
    "roblox240": {"label": "Roblox 240 FPS (Çok Hızlı)", "point_delay": 0.0020, "stroke_delay": 0.0110, "roblox": True},
    "roblox144": {"label": "Roblox 144 FPS (Hızlı)", "point_delay": 0.0035, "stroke_delay": 0.0180, "roblox": True},
    "roblox": {"label": "Roblox 60 FPS (Güvenli)", "point_delay": 0.0060, "stroke_delay": 0.0440, "roblox": True},
}

BG_DARK = "#0f172a"
BG_CARD = "#1e293b"
BG_INPUT = "#0b1220"
BORDER = "#334155"
FG_MAIN = "#f8fafc"
FG_MUTED = "#94a3b8"
ACCENT = "#0ea5e9"
ACCENT_GREEN = "#10b981"
ACCENT_RED = "#ef4444"
ACCENT_AMBER = "#f59e0b"
DEFAULT_PREVIEW_RECT: Tuple[int, int, int, int] = (0, 0, 800, 700)


def format_duration(seconds: float) -> str:
    sec = max(1, int(round(seconds)))
    if sec < 60:
        return f"~{sec} sn"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"~{mins} dk {rem} sn"
    hrs, mins = divmod(mins, 60)
    return f"~{hrs} sa {mins} dk"


class DrawingHUD:
    """Compact always-on-top corner status bar displayed while drawing."""

    def __init__(
        self,
        parent: tk.Tk,
        canvas_rect: Tuple[int, int, int, int],
        on_stop,
        on_pause,
        on_continue_layer,
        on_toggle_ghost=None,
        ghost_active: bool = False,
    ):
        self.win = tk.Toplevel(parent)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.configure(bg="#0b1220", highlightbackground="#38bdf8", highlightthickness=2)
        self.win.bind("<Escape>", lambda _e: on_stop())

        hud_w, hud_h = 520, 124
        vx, vy, vw, vh = get_virtual_screen_rect()
        cx, cy, cw, ch = canvas_rect

        # Place HUD where it won't cover the canvas
        candidates = [
            (18, 18),
            (max(18, vx + vw - hud_w - 18), 18),
            (18, max(18, vy + vh - hud_h - 56)),
            (max(18, vx + vw - hud_w - 18), max(18, vy + vh - hud_h - 56)),
        ]
        chosen = candidates[0]
        for hx, hy in candidates:
            overlaps = not (hx + hud_w < cx or hx > cx + cw or hy + hud_h < cy or hy > cy + ch)
            if not overlaps:
                chosen = (hx, hy)
                break
        self.win.geometry(f"{hud_w}x{hud_h}+{chosen[0]}+{chosen[1]}")

        top = tk.Frame(self.win, bg="#0b1220")
        top.pack(fill="x", padx=10, pady=(7, 3))

        self.swatch = tk.Label(top, width=3, bg="#38bdf8", relief="solid", bd=1)
        self.swatch.pack(side="left", padx=(0, 8))

        self.status_lbl = tk.Label(
            top,
            text="Hazırlanıyor...",
            bg="#0b1220",
            fg="#f8fafc",
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        )
        self.status_lbl.pack(side="left", fill="x", expand=True)

        self.progress = ttk.Progressbar(self.win, orient="horizontal", mode="determinate", maximum=100)
        self.progress.pack(fill="x", padx=10, pady=3)

        self.sub_lbl = tk.Label(
            self.win,
            text="F8: Duraklat  |  ESC: Durdur",
            bg="#0b1220",
            fg="#94a3b8",
            font=("Segoe UI", 8),
            anchor="w",
            justify="left",
            wraplength=496,
        )
        self.sub_lbl.pack(fill="x", padx=10, pady=(1, 2))

        bottom = tk.Frame(self.win, bg="#0b1220")
        bottom.pack(fill="x", padx=10, pady=(2, 7))

        btn_stop = tk.Button(
            bottom,
            text="Durdur (ESC)",
            command=on_stop,
            bg=ACCENT_RED,
            fg="white",
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=2,
            cursor="hand2",
        )
        btn_stop.pack(side="right", padx=(4, 0))

        self.btn_pause = tk.Button(
            bottom,
            text="Duraklat (F8)",
            command=on_pause,
            bg="#334155",
            fg="white",
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=2,
            cursor="hand2",
        )
        self.btn_pause.pack(side="right", padx=(4, 0))

        self.btn_ghost = None
        if on_toggle_ghost is not None:
            self.btn_ghost = tk.Button(
                bottom,
                text="👻 Açık" if ghost_active else "👻 Kapalı",
                command=on_toggle_ghost,
                bg="#0e7490" if ghost_active else "#334155",
                fg="white",
                relief="flat",
                font=("Segoe UI", 8, "bold"),
                padx=6,
                pady=2,
                cursor="hand2",
            )
            self.btn_ghost.pack(side="right", padx=(4, 0))

        self.btn_next = tk.Button(
            bottom,
            text="Devam (F9)",
            command=on_continue_layer,
            bg=ACCENT_GREEN,
            fg="white",
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=2,
            cursor="hand2",
        )
        # Shown only when waiting for manual color swap

    def set_visible(self, visible: bool) -> None:
        try:
            if visible:
                self.win.deiconify()
                self.win.lift()
            else:
                self.win.withdraw()
        except Exception:
            pass

    def update_state(
        self,
        title: str,
        subtitle: str,
        pct: float,
        hex_color: Optional[str] = None,
        waiting_layer: bool = False,
        paused: bool = False,
    ) -> None:
        self.status_lbl.configure(text=title)
        self.sub_lbl.configure(text=subtitle)
        self.progress["value"] = max(0.0, min(100.0, pct))
        if hex_color:
            self.swatch.configure(bg=hex_color)
        self.btn_pause.configure(text="Devam (F8)" if paused else "Duraklat (F8)")
        if waiting_layer:
            if not self.btn_next.winfo_ismapped():
                self.btn_next.pack(side="left", padx=(0, 4))
        else:
            if self.btn_next.winfo_ismapped():
                self.btn_next.pack_forget()

    def close(self) -> None:
        try:
            self.win.destroy()
        except Exception:
            pass


class AutoPainterApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        i18n.install()
        self.root.title("AutoPainter Studio — Otomatik Çizim Aracı (Paint & Roblox)")
        self.root.geometry("1220x800")
        self.root.minsize(1040, 700)
        self.root.configure(bg=BG_DARK)

        # Core state
        self.source_image: Optional[Image.Image] = None
        self.source_name: str = ""
        self.canvas_rect: Optional[Tuple[int, int, int, int]] = None
        self.palette: List[PaletteSwatch] = []
        self.hex_open_xy: Optional[Tuple[int, int]] = None
        self.hex_box_xy: Optional[Tuple[int, int]] = None
        self.hex_confirm_xy: Optional[Tuple[int, int]] = None
        self.wheel_rect: Optional[Tuple[int, int, int, int]] = None
        self.wheel_samples: List[PaletteSwatch] = []
        self.val_bar_rect: Optional[Tuple[int, int, int, int]] = None
        self.val_top_bright: bool = True
        self.brush_bar_rect: Optional[Tuple[int, int, int, int]] = None
        self.brush_high_end: bool = True
        self.brush_lut: List[Tuple[float, float]] = []
        self.opacity_bar_rect: Optional[Tuple[int, int, int, int]] = None
        self.opacity_high_end: bool = True
        self.smudge_xy: Optional[Tuple[int, int]] = None
        self.brush_tool_xy: Optional[Tuple[int, int]] = None
        self.lasso_tool_xy: Optional[Tuple[int, int]] = None
        self.current_plan: Optional[DrawPlan] = None
        self._cpu_plan_key: Optional[tuple] = None
        self._cpu_token: int = 0
        self._cpu_running: bool = False
        self._cpu_lock = threading.Lock()
        self._ai_token: int = 0
        self._ai_plan_key: Optional[tuple] = None
        self._ai_running: bool = False
        self._gpu_lock = threading.Lock()
        self._suppress_preview_events: bool = False
        self._dragging_slider: bool = False

        # Preview PhotoImage refs & caches (prevents 4K re-decoding on every tick/resize!)
        self._orig_tk: Optional[ImageTk.PhotoImage] = None
        self._prev_tk: Optional[ImageTk.PhotoImage] = None
        self._orig_rgb_disp: Optional[Image.Image] = None
        self._orig_tk_key: Optional[tuple] = None
        self._prev_tk_key: Optional[tuple] = None
        self._eff_img_cache_key: Optional[tuple] = None
        self._eff_img_cache: Optional[Image.Image] = None
        self._preview_job: Optional[str] = None
        self._resize_job: Optional[str] = None

        # Drawing worker state
        self.is_drawing = False
        self.worker_thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.layer_continue_event = threading.Event()
        self.ui_queue: queue.Queue = queue.Queue()
        self.hud: Optional[DrawingHUD] = None
        self.ghost_overlay: Optional[GhostPreviewOverlay] = None
        self._opt_token: int = 0
        self.auto_opt_on_load_var = tk.BooleanVar(value=True)

        # Tkinter variables
        self.mode_var = tk.StringVar(value="outline")  # outline | palette | wheel | hex | layers
        self.outline_style_var = tk.StringVar(value="manga")  # manga | ultra_sketch | sketch | canny | lineart
        self.detail_var = tk.IntVar(value=70)
        self.simplify_var = tk.DoubleVar(value=1.0)

        self.grid_pal_rows_var = tk.IntVar(value=2)
        self.grid_pal_cols_var = tk.IntVar(value=10)

        self.num_colors_var = tk.IntVar(value=24)
        self.hex_hash_var = tk.BooleanVar(value=False)

        self.brush_step_var = tk.IntVar(value=3)
        self.speed_preset_var = tk.StringVar(value="hizli")
        self.roblox_mode_var = tk.BooleanVar(value=False)
        self.skip_white_var = tk.BooleanVar(value=True)
        self.no_white_var = tk.BooleanVar(value=False)
        self.smooth_edges_var = tk.BooleanVar(value=True)
        self.artist_mode_var = tk.BooleanVar(value=True)
        self.fast_smart_var = tk.BooleanVar(value=False)
        self.hd_detail_var = tk.BooleanVar(value=True)
        self.ai_mode_var = tk.BooleanVar(value=False)
        self.ai_quality_var = tk.StringVar(value="dengeli")
        self.ai_multi_brush_var = tk.BooleanVar(value=True)
        self.master_mode_var = tk.BooleanVar(value=False)
        self.master_expert_var = tk.StringVar(value="auto")
        self.master_style_var = tk.StringVar(value="classic")
        self.master_sketch_var = tk.BooleanVar(value=True)
        self.gallery_mode_var = tk.BooleanVar(value=False)
        self.gallery_style_var = tk.StringVar(value="super_hybrid")
        self.gallery_opacity_var = tk.BooleanVar(value=True)
        self.gallery_smudge_var = tk.BooleanVar(value=False)
        self.gallery_lasso_var = tk.BooleanVar(value=False)
        self.brush_max_px_var = tk.IntVar(value=248)
        self.auto_verify_brush_var = tk.BooleanVar(value=True)
        self.ghost_overlay_var = tk.BooleanVar(value=True)
        self.ghost_opacity_var = tk.IntVar(value=28)
        self.live_visual_fix_var = tk.BooleanVar(value=True)
        self.no_1px_roblox_var = tk.BooleanVar(value=True)
        self.add_outline_var = tk.BooleanVar(value=False)
        self.dither_var = tk.BooleanVar(value=False)
        self.keep_aspect_var = tk.BooleanVar(value=True)
        self.fit_mode_var = tk.StringVar(value="fit")
        self.pixel_grid_var = tk.BooleanVar(value=False)
        self.grid_cols_var = tk.IntVar(value=32)
        self.grid_rows_var = tk.IntVar(value=32)
        self.profile_var = tk.StringVar(value="")

        self._configure_styles()
        self._build_ui()
        self._refresh_profile_list()
        self._on_mode_changed()

        # Global shortcuts inside app
        self.root.bind("<Control-v>", lambda _e: self.paste_from_clipboard())
        self.root.bind("<Control-V>", lambda _e: self.paste_from_clipboard())
        self.root.bind("<Escape>", lambda _e: self.request_stop())
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(40, self._poll_worker_events)

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TFrame", background=BG_DARK)
        style.configure("Card.TFrame", background=BG_CARD)
        style.configure("TLabel", background=BG_DARK, foreground=FG_MAIN, font=("Segoe UI", 9))
        style.configure("Card.TLabel", background=BG_CARD, foreground=FG_MAIN, font=("Segoe UI", 9))
        style.configure("Muted.TLabel", background=BG_CARD, foreground=FG_MUTED, font=("Segoe UI", 8))
        style.configure("Title.TLabel", background=BG_CARD, foreground="#38bdf8", font=("Segoe UI", 10, "bold"))
        style.configure(
            "TRadiobutton",
            background=BG_CARD,
            foreground=FG_MAIN,
            font=("Segoe UI", 9),
        )
        style.map("TRadiobutton", background=[("active", BG_CARD)])
        style.configure(
            "TCheckbutton",
            background=BG_CARD,
            foreground=FG_MAIN,
            font=("Segoe UI", 9),
        )
        style.map("TCheckbutton", background=[("active", BG_CARD)])
        style.configure(
            "Artist.TCheckbutton",
            background="#132a42",
            foreground="#f8fafc",
            font=("Segoe UI", 9, "bold"),
        )
        style.map("Artist.TCheckbutton", background=[("active", "#132a42")])
        style.configure(
            "ArtistSub.TCheckbutton",
            background="#132a42",
            foreground="#bae6fd",
            font=("Segoe UI", 8),
        )
        style.map("ArtistSub.TCheckbutton", background=[("active", "#132a42")])
        style.configure(
            "Fast.TCheckbutton",
            background="#06372c",
            foreground="#ecfdf5",
            font=("Segoe UI", 9, "bold"),
        )
        style.map("Fast.TCheckbutton", background=[("active", "#06372c")])
        style.configure(
            "AI.TCheckbutton",
            background="#1e1b4b",
            foreground="#f8fafc",
            font=("Segoe UI", 9, "bold"),
        )
        style.map("AI.TCheckbutton", background=[("active", "#1e1b4b")])
        style.configure(
            "AISub.TCheckbutton",
            background="#1e1b4b",
            foreground="#e2e8f0",
            font=("Segoe UI", 8),
        )
        style.map("AISub.TCheckbutton", background=[("active", "#1e1b4b")])
        style.configure(
            "Master.TCheckbutton",
            background="#2a1d0f",
            foreground="#fef3c7",
            font=("Segoe UI", 9, "bold"),
        )
        style.map("Master.TCheckbutton", background=[("active", "#2a1d0f")])
        style.configure(
            "MasterSub.TCheckbutton",
            background="#2a1d0f",
            foreground="#fde68a",
            font=("Segoe UI", 8),
        )
        style.map("MasterSub.TCheckbutton", background=[("active", "#2a1d0f")])
        style.configure(
            "Gallery.TCheckbutton",
            background="#0e2a2f",
            foreground="#ccfbf1",
            font=("Segoe UI", 9, "bold"),
        )
        style.map("Gallery.TCheckbutton", background=[("active", "#0e2a2f")])
        style.configure(
            "GallerySub.TCheckbutton",
            background="#0e2a2f",
            foreground="#99f6e4",
            font=("Segoe UI", 8),
        )
        style.map("GallerySub.TCheckbutton", background=[("active", "#0e2a2f")])
        style.configure(
            "Horizontal.TProgressbar",
            troughcolor=BG_INPUT,
            background=ACCENT,
            bordercolor=BORDER,
            lightcolor=ACCENT,
            darkcolor=ACCENT,
        )
        style.configure("TCombobox", fieldbackground=BG_INPUT, background=BG_CARD, foreground=FG_MAIN)

    def _mk_btn(
        self,
        parent: tk.Misc,
        text: str,
        cmd,
        bg: str = "#334155",
        fg: str = "white",
        font=("Segoe UI", 9, "bold"),
        pady: int = 5,
    ) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=cmd,
            bg=bg,
            fg=fg,
            activebackground=bg,
            activeforeground="white",
            relief="flat",
            bd=0,
            padx=10,
            pady=pady,
            font=font,
            cursor="hand2",
        )

    def _mk_card(self, parent: tk.Misc, title: str) -> tk.Frame:
        outer = tk.Frame(parent, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        outer.pack(fill="x", padx=8, pady=5)
        lbl = tk.Label(outer, text=title, bg=BG_CARD, fg="#38bdf8", font=("Segoe UI", 10, "bold"), anchor="w")
        lbl.pack(fill="x", padx=10, pady=(8, 4))
        body = tk.Frame(outer, bg=BG_CARD)
        body.pack(fill="x", padx=10, pady=(0, 9))
        return body

    def _build_ui(self) -> None:
        # Top Header
        header = tk.Frame(self.root, bg="#0b1220", height=52)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(
            header,
            text="🎨 AutoPainter Studio",
            bg="#0b1220",
            fg="#f8fafc",
            font=("Segoe UI", 14, "bold"),
        ).pack(side="left", padx=16)
        tk.Label(
            header,
            text="MS Paint • Tarayıcı Oyunları • Roblox (Free Draw / Speed Draw / Starving Artists)",
            bg="#0b1220",
            fg=FG_MUTED,
            font=("Segoe UI", 9),
        ).pack(side="left", padx=8)
        tk.Label(
            header,
            text="Acil Durdur: ESC  |  Duraklat: F8",
            bg="#1e293b",
            fg="#fbbf24",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=4,
        ).pack(side="right", padx=16, pady=10)
        i18n.build_language_selector(header).pack(side="right")

        # Main 2-column body
        main = tk.Frame(self.root, bg=BG_DARK)
        main.pack(fill="both", expand=True)

        # Left Scrollable Controls Panel
        left_wrap = tk.Frame(main, bg=BG_DARK, width=435)
        left_wrap.pack(side="left", fill="y")
        left_wrap.pack_propagate(False)

        left_canvas = tk.Canvas(left_wrap, bg=BG_DARK, highlightthickness=0)
        left_scroll = ttk.Scrollbar(left_wrap, orient="vertical", command=left_canvas.yview)
        self.left_inner = tk.Frame(left_canvas, bg=BG_DARK)

        self.left_inner.bind(
            "<Configure>",
            lambda _e: left_canvas.configure(scrollregion=left_canvas.bbox("all")),
        )
        left_canvas_window = left_canvas.create_window((0, 0), window=self.left_inner, anchor="nw")
        left_canvas.bind(
            "<Configure>",
            lambda e: left_canvas.itemconfigure(left_canvas_window, width=e.width),
        )
        left_canvas.configure(yscrollcommand=left_scroll.set)
        left_canvas.pack(side="left", fill="both", expand=True)
        left_scroll.pack(side="right", fill="y")

        # Prevent accidental value changes when scrolling the left panel over Combobox/Spinbox/Scale!
        for _cls in ("TCombobox", "Spinbox", "Scale"):
            try:
                self.root.unbind_class(_cls, "<MouseWheel>")
            except Exception:
                pass

        # Mousewheel scroll strictly scoped to the left control panel
        def _on_mousewheel(event):
            try:
                lx = left_wrap.winfo_rootx()
                lw = left_wrap.winfo_width()
                if lx <= event.x_root <= lx + lw:
                    left_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
            except Exception:
                pass

        left_canvas.bind_all("<MouseWheel>", _on_mousewheel)

        # --- Card 1: Görsel ---
        c_img = self._mk_card(self.left_inner, "1. Görsel Yükle")
        row_img = tk.Frame(c_img, bg=BG_CARD)
        row_img.pack(fill="x")
        self._mk_btn(row_img, "📂 Dosyadan Seç", self.load_image_file, bg=ACCENT).pack(
            side="left", fill="x", expand=True, padx=(0, 4)
        )
        self._mk_btn(row_img, "📋 Panodan Yapıştır (Ctrl+V)", self.paste_from_clipboard, bg="#334155").pack(
            side="left", fill="x", expand=True, padx=(4, 0)
        )
        row_rot = tk.Frame(c_img, bg=BG_CARD)
        row_rot.pack(fill="x", pady=(5, 0))
        self._mk_btn(
            row_rot, "↺ Sola 90°", lambda: self.transform_source_image("rot_left"),
            bg="#1e293b", font=("Segoe UI", 8, "bold"), pady=3
        ).pack(side="left", fill="x", expand=True, padx=(0, 3))
        self._mk_btn(
            row_rot, "↻ Sağa 90°", lambda: self.transform_source_image("rot_right"),
            bg="#1e293b", font=("Segoe UI", 8, "bold"), pady=3
        ).pack(side="left", fill="x", expand=True, padx=(0, 3))
        self._mk_btn(
            row_rot, "🔄 180°", lambda: self.transform_source_image("rot_180"),
            bg="#1e293b", font=("Segoe UI", 8, "bold"), pady=3
        ).pack(side="left", fill="x", expand=True, padx=(0, 3))
        self._mk_btn(
            row_rot, "⇄ Aynala", lambda: self.transform_source_image("flip_h"),
            bg="#1e293b", font=("Segoe UI", 8, "bold"), pady=3
        ).pack(side="left", fill="x", expand=True)

        self.lbl_img_info = tk.Label(
            c_img, text="Henüz görsel seçilmedi.", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8), anchor="w"
        )
        self.lbl_img_info.pack(fill="x", pady=(6, 4))
        self.btn_optimize = self._mk_btn(
            c_img,
            "✨ En İyi Ayarı Otomatik Bul (En Yüksek Benzerlik)",
            lambda: self.run_auto_optimize(silent=False),
            bg="#7c3aed",
            font=("Segoe UI", 9, "bold"),
            pady=5,
        )
        self.btn_optimize.pack(fill="x", pady=(2, 3))
        ttk.Checkbutton(
            c_img,
            text="Görsel yüklenince en benzer ayarı otomatik bul",
            variable=self.auto_opt_on_load_var,
        ).pack(anchor="w")

        # --- Card 2: Tuval ---
        c_canvas = self._mk_card(self.left_inner, "2. Tuval Alanı (Çizilecek Bölge)")
        row_cv = tk.Frame(c_canvas, bg=BG_CARD)
        row_cv.pack(fill="x")
        self._mk_btn(row_cv, "🎯 Ekrandan Tuval Alanı Seç", self.pick_canvas_rect, bg="#0284c7").pack(
            side="left", fill="x", expand=True
        )
        self.lbl_canvas_info = tk.Label(
            c_canvas,
            text="Seçilmedi — Önizleme için 800×700 varsayılan kullanılır.",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 8),
            anchor="w",
        )
        self.lbl_canvas_info.pack(fill="x", pady=(6, 0))

        # --- Card 3: Çizim Modu ---
        c_mode = self._mk_card(self.left_inner, "3. Çizim Modu")
        modes = [
            ("outline", "✏️ Hızlı Çizgi / Eskiz (Siyah-Beyaz, En Hızlı)"),
            ("palette", "🎨 Renkli — Otomatik Palet Tıklama (Paint / Skribbl / Roblox)"),
            ("wheel", "🎡 Renkli — Renk Tekerleği (Roblox Wheel + Parlaklık)"),
            ("hex", "🔢 Renkli — Otomatik #HEX Kodu Yazma (Sınırsız Renk)"),
            ("layers", "🧩 Renkli Katmanlar (Rengi Elle Seç, Katmanı Hızlı Çiz)"),
        ]
        for val, label in modes:
            ttk.Radiobutton(
                c_mode, text=label, value=val, variable=self.mode_var, command=self._on_mode_changed
            ).pack(anchor="w", pady=2)

        # Dynamic Mode Settings Container
        self.mode_settings_frame = tk.Frame(c_mode, bg="#162032", highlightbackground=BORDER, highlightthickness=1)
        self.mode_settings_frame.pack(fill="x", pady=(8, 0))

        # Sub-frame: Outline
        self.frame_outline = tk.Frame(self.mode_settings_frame, bg="#162032")
        r_style1 = tk.Frame(self.frame_outline, bg="#162032")
        r_style1.pack(fill="x", padx=8, pady=(6, 1))
        ttk.Radiobutton(
            r_style1, text="Çizgisiz (Manga)", value="manga", variable=self.outline_style_var, command=self.schedule_preview
        ).pack(side="left", padx=(0, 8))
        ttk.Radiobutton(
            r_style1, text="Ultra Portre (Taramalı)", value="ultra_sketch", variable=self.outline_style_var, command=self.schedule_preview
        ).pack(side="left", padx=4)
        r_style2 = tk.Frame(self.frame_outline, bg="#162032")
        r_style2.pack(fill="x", padx=8, pady=(1, 2))
        ttk.Radiobutton(
            r_style2, text="Karakalem", value="sketch", variable=self.outline_style_var, command=self.schedule_preview
        ).pack(side="left", padx=(0, 8))
        ttk.Radiobutton(
            r_style2, text="Kenar", value="canny", variable=self.outline_style_var, command=self.schedule_preview
        ).pack(side="left", padx=4)
        ttk.Radiobutton(
            r_style2, text="Anime", value="lineart", variable=self.outline_style_var, command=self.schedule_preview
        ).pack(side="left", padx=4)

        self._add_slider(self.frame_outline, "Detay Seviyesi", self.detail_var, 15, 95, bg="#162032")
        self._add_slider(self.frame_outline, "Sadeleştirme (Hız)", self.simplify_var, 0.8, 4.0, res=0.2, bg="#162032")

        # Sub-frame: Palette
        self.frame_palette = tk.Frame(self.mode_settings_frame, bg="#162032")
        r_pgrid = tk.Frame(self.frame_palette, bg="#162032")
        r_pgrid.pack(fill="x", padx=8, pady=(8, 4))
        tk.Label(r_pgrid, text="Palet Izgarası  Satır:", bg="#162032", fg=FG_MAIN, font=("Segoe UI", 8)).pack(side="left")
        tk.Spinbox(
            r_pgrid, from_=1, to=20, width=3, textvariable=self.grid_pal_rows_var, bg=BG_INPUT, fg=FG_MAIN, insertbackground=FG_MAIN
        ).pack(side="left", padx=3)
        tk.Label(r_pgrid, text="Sütun:", bg="#162032", fg=FG_MAIN, font=("Segoe UI", 8)).pack(side="left", padx=(4, 0))
        tk.Spinbox(
            r_pgrid, from_=1, to=30, width=3, textvariable=self.grid_pal_cols_var, bg=BG_INPUT, fg=FG_MAIN, insertbackground=FG_MAIN
        ).pack(side="left", padx=3)
        self._mk_btn(r_pgrid, "Izgara Tara", self.pick_palette_grid, bg=ACCENT, font=("Segoe UI", 8, "bold"), pady=3).pack(
            side="right"
        )

        r_pbtns = tk.Frame(self.frame_palette, bg="#162032")
        r_pbtns.pack(fill="x", padx=8, pady=4)
        self._mk_btn(
            r_pbtns, "🖱️ Tek Tek Renk Tıkla", self.pick_palette_clicks, bg="#0d9488", font=("Segoe UI", 8, "bold"), pady=4
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))
        self._mk_btn(
            r_pbtns, "Temizle", self.clear_palette, bg="#475569", font=("Segoe UI", 8, "bold"), pady=4
        ).pack(side="right")

        self.lbl_pal_count = tk.Label(
            self.frame_palette,
            text="Kayıtlı palet rengi: 0 (Önce paleti seçin)",
            bg="#162032",
            fg=FG_MUTED,
            font=("Segoe UI", 8),
            anchor="w",
        )
        self.lbl_pal_count.pack(fill="x", padx=8, pady=(2, 2))
        self.pal_swatch_bar = tk.Canvas(self.frame_palette, height=28, bg=BG_INPUT, highlightthickness=0)
        self.pal_swatch_bar.pack(fill="x", padx=8, pady=(0, 8))

        # Sub-frame: HEX
        self.frame_hex = tk.Frame(self.mode_settings_frame, bg="#162032")
        self._add_slider(self.frame_hex, "Renk Sayısı (K-Means — 48-64 dengeli, 96-128 ultra)", self.num_colors_var, 2, 128, bg="#162032")
        r_hex1 = tk.Frame(self.frame_hex, bg="#162032")
        r_hex1.pack(fill="x", padx=8, pady=3)
        self._mk_btn(
            r_hex1, "1. Pencere Aç (Paint/Roblox)", self.pick_hex_open, bg="#334155", font=("Segoe UI", 8, "bold"), pady=3
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))
        self._mk_btn(
            r_hex1, "2. HEX Kutusu*", self.pick_hex_box, bg=ACCENT, font=("Segoe UI", 8, "bold"), pady=3
        ).pack(side="left", fill="x", expand=True)
        r_hex2 = tk.Frame(self.frame_hex, bg="#162032")
        r_hex2.pack(fill="x", padx=8, pady=3)
        self._mk_btn(
            r_hex2, "3. Onay / Kapat (X/Tamam)", self.pick_hex_confirm, bg="#0d9488", font=("Segoe UI", 8, "bold"), pady=3
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))
        self._mk_btn(
            r_hex2, "🧪 Test (Kırmızı)", self.test_hex_selection, bg="#b45309", font=("Segoe UI", 8, "bold"), pady=3
        ).pack(side="left", padx=(0, 4))
        self._mk_btn(
            r_hex2, "Sıfırla", self.clear_hex_points, bg="#475569", font=("Segoe UI", 8, "bold"), pady=3
        ).pack(side="left")
        ttk.Checkbutton(
            self.frame_hex, text="Kodun başına '#' koy (Paint'te kapalı, gerekirse açın)", variable=self.hex_hash_var
        ).pack(anchor="w", padx=8, pady=2)
        tk.Label(
            self.frame_hex,
            text="Paint / Roblox: 1. Renk penceresi aç (yuvarlak) → 2. #HEX kutusu → 3. Kapat/Tamam (X) seçip Test'e basın.",
            bg="#162032",
            fg="#fbbf24",
            font=("Segoe UI", 8),
            anchor="w",
            justify="left",
            wraplength=330,
        ).pack(fill="x", padx=8, pady=(0, 2))
        self.lbl_hex_info = tk.Label(
            self.frame_hex, text="HEX kutusu seçilmedi.", bg="#162032", fg=FG_MUTED, font=("Segoe UI", 8), anchor="w"
        )
        self.lbl_hex_info.pack(fill="x", padx=8, pady=(0, 8))

        # Sub-frame: Color Wheel (Roblox Wheel + Brightness Slider)
        self.frame_wheel = tk.Frame(self.mode_settings_frame, bg="#162032")
        self._add_slider(self.frame_wheel, "Renk Sayısı (K-Means — 48-64 dengeli, 96-128 ultra)", self.num_colors_var, 2, 128, bg="#162032")
        r_wh1 = tk.Frame(self.frame_wheel, bg="#162032")
        r_wh1.pack(fill="x", padx=8, pady=3)
        self._mk_btn(
            r_wh1, "1. Renk Çemberini Seç*", self.pick_wheel_rect, bg=ACCENT, font=("Segoe UI", 8, "bold"), pady=4
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))
        self._mk_btn(
            r_wh1, "2. Parlaklık Çubuğunu Seç*", self.pick_val_bar_rect, bg="#0d9488", font=("Segoe UI", 8, "bold"), pady=4
        ).pack(side="left", fill="x", expand=True)
        r_wh2 = tk.Frame(self.frame_wheel, bg="#162032")
        r_wh2.pack(fill="x", padx=8, pady=3)
        self._mk_btn(
            r_wh2, "🧪 Test Et (Sarı → Mavi)", self.test_wheel_selection, bg="#b45309", font=("Segoe UI", 8, "bold"), pady=3
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))
        self._mk_btn(
            r_wh2, "↕ Yön", self.flip_val_bar_direction, bg="#334155", font=("Segoe UI", 8, "bold"), pady=3
        ).pack(side="left", padx=(0, 4))
        self._mk_btn(
            r_wh2, "Sıfırla", self.clear_wheel_calibration, bg="#475569", font=("Segoe UI", 8, "bold"), pady=3
        ).pack(side="left")
        tk.Label(
            self.frame_wheel,
            text="İpucu: Önce çemberi, sonra sağdaki siyah-beyaz parlaklık çubuğunu sürükleyip seçin.",
            bg="#162032",
            fg="#fbbf24",
            font=("Segoe UI", 8),
            anchor="w",
        ).pack(fill="x", padx=8, pady=(2, 2))
        self.lbl_wheel_info = tk.Label(
            self.frame_wheel,
            text="Çember: Seçilmedi | Parlaklık Çubuğu: Seçilmedi",
            bg="#162032",
            fg=FG_MUTED,
            font=("Segoe UI", 8),
            anchor="w",
        )
        self.lbl_wheel_info.pack(fill="x", padx=8, pady=(0, 8))

        # Sub-frame: Layers (semi-auto)
        self.frame_layers = tk.Frame(self.mode_settings_frame, bg="#162032")
        self._add_slider(self.frame_layers, "Renk Katmanı Sayısı", self.num_colors_var, 2, 128, bg="#162032")
        tk.Label(
            self.frame_layers,
            text="Her renkten önce duraklar, rengi gösterir ve #HEX kodunu panoya kopyalar.\nRengi seçip F9'a basınca o katmanı çok hızlı çizer.",
            bg="#162032",
            fg=FG_MUTED,
            font=("Segoe UI", 8),
            justify="left",
            anchor="w",
        ).pack(fill="x", padx=8, pady=(2, 8))

        # --- Card 4: Hız, Kalite ve Roblox Ayarları ---
        c_perf = self._mk_card(self.left_inner, "4. Hız, Kalite & Roblox Ayarları")
        r_spd = tk.Frame(c_perf, bg=BG_CARD)
        r_spd.pack(fill="x", pady=(0, 6))
        tk.Label(r_spd, text="Hız Profili:", bg=BG_CARD, fg=FG_MAIN, font=("Segoe UI", 9)).pack(side="left")
        self.speed_combo = ttk.Combobox(
            r_spd,
            state="readonly",
            values=[v["label"] for v in SPEED_PRESETS.values()],
            width=24,
        )
        self.speed_combo.current(1)  # Hızlı
        self.speed_combo.bind("<<ComboboxSelected>>", self._on_speed_selected)
        self.speed_combo.pack(side="right")

        self._add_slider(c_perf, "Dikey Fırça Aralığı (px — 3-4 = hızlı & dolgun)", self.brush_step_var, 1, 12, bg=BG_CARD)

        artist_box = tk.Frame(c_perf, bg="#132a42", highlightbackground="#38bdf8", highlightthickness=1)
        artist_box.pack(fill="x", pady=(4, 6))
        ttk.Checkbutton(
            artist_box,
            text="🎨 Ressam Modu (İnsan Eli • Kavisli Doğal Darbeler)",
            variable=self.artist_mode_var,
            command=self.schedule_preview,
            style="Artist.TCheckbutton",
        ).pack(anchor="w", padx=6, pady=(5, 1))
        ttk.Checkbutton(
            artist_box,
            text="✨ Yüz / Göz / Ağız 1px HD Detay Tamamlama (Fırça Çubuğu ile)",
            variable=self.hd_detail_var,
            command=self.schedule_preview,
            style="ArtistSub.TCheckbutton",
        ).pack(anchor="w", padx=12, pady=(0, 2))
        tk.Label(
            artist_box,
            text="Gövdeyi kalın fırçayla hızlı boyar, göz/bebek/diş/dudak ve yazıları 1px ile netleştirir.",
            bg="#132a42",
            fg="#7dd3fc",
            font=("Segoe UI", 8),
            anchor="w",
        ).pack(fill="x", padx=8, pady=(0, 5))

        # Fast & Smart Mode (<=5 min, low-stroke, high-similarity) Card
        fast_box = tk.Frame(c_perf, bg="#06372c", highlightbackground="#10b981", highlightthickness=1)
        fast_box.pack(fill="x", pady=(0, 6))
        ttk.Checkbutton(
            fast_box,
            text="⚡ Hızlı & Akıllı Mod (≤3-5 dk • Büyük Fırça • Doğal Çizim)",
            variable=self.fast_smart_var,
            command=self._on_fast_smart_toggled,
            style="Fast.TCheckbutton",
        ).pack(anchor="w", padx=6, pady=(5, 1))
        tk.Label(
            fast_box,
            text="Zemin astarı + kalın→orta→net detay fırçayla boşluksuz akıcı darbeler (~400–960 darbe, 1px yok).",
            bg="#06372c",
            fg="#6ee7b7",
            font=("Segoe UI", 8),
            anchor="w",
            wraplength=390,
            justify="left",
        ).pack(fill="x", padx=8, pady=(0, 5))

        # AI Artist (GPU - RTX 3070 / Paint Transformer++) Card
        ai_box = tk.Frame(c_perf, bg="#1e1b4b", highlightbackground="#a855f7", highlightthickness=1)
        ai_box.pack(fill="x", pady=(0, 6))
        ttk.Checkbutton(
            ai_box,
            text="🧠 AI Ressam (GPU • Kalın→İnce Bézier / Mona Lisa)",
            variable=self.ai_mode_var,
            command=self._on_ai_mode_toggled,
            style="AI.TCheckbutton",
        ).pack(anchor="w", padx=6, pady=(5, 1))

        ai_stat_txt, ai_stat_fg = get_ai_status_text()
        self.lbl_ai_status = tk.Label(
            ai_box,
            text=ai_stat_txt,
            bg="#1e1b4b",
            fg=ai_stat_fg,
            font=("Segoe UI", 8),
            anchor="w",
        )
        self.lbl_ai_status.pack(fill="x", padx=8, pady=(0, 3))

        r_ai_q = tk.Frame(ai_box, bg="#1e1b4b")
        r_ai_q.pack(fill="x", padx=8, pady=(0, 3))
        self.ai_quality_combo = ttk.Combobox(
            r_ai_q,
            state="readonly",
            values=[v["label"] for v in AI_QUALITY_PRESETS.values()],
            width=22,
        )
        self.ai_quality_combo.current(1)  # Dengeli
        self.ai_quality_combo.bind("<<ComboboxSelected>>", self._on_ai_quality_selected)
        self.ai_quality_combo.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.btn_ai_run = self._mk_btn(
            r_ai_q,
            "🧠 GPU Hesapla",
            self._start_ai_plan_async,
            bg="#7c3aed",
            font=("Segoe UI", 8, "bold"),
            pady=3,
        )
        self.btn_ai_run.pack(side="right")

        ttk.Checkbutton(
            ai_box,
            text="Çoklu fırça boyutu (Kalın→İnce geçiş, Fırça Çubuğu ile)",
            variable=self.ai_multi_brush_var,
            command=self.schedule_preview,
            style="AISub.TCheckbutton",
        ).pack(anchor="w", padx=6, pady=(0, 3))

        r_br = tk.Frame(ai_box, bg="#1e1b4b")
        r_br.pack(fill="x", padx=8, pady=(0, 2))
        self._mk_btn(
            r_br, "🖌️ Çubuk Seç", self.pick_brush_bar_rect, bg="#0d9488", font=("Segoe UI", 8, "bold"), pady=3
        ).pack(side="left", fill="x", expand=True, padx=(0, 3))
        self._mk_btn(
            r_br, "🎯 Otomatik Ölç", self.auto_measure_brush_bar, bg="#2563eb", font=("Segoe UI", 8, "bold"), pady=3
        ).pack(side="left", fill="x", expand=True, padx=(0, 3))
        self._mk_btn(
            r_br, "🧪 Test", self.test_brush_bar, bg="#b45309", font=("Segoe UI", 8, "bold"), pady=3
        ).pack(side="left", padx=(0, 3))
        self._mk_btn(
            r_br, "↔", self.flip_brush_bar_direction, bg="#334155", font=("Segoe UI", 8, "bold"), pady=3
        ).pack(side="left", padx=(0, 3))
        self._mk_btn(
            r_br, "✕", self.clear_brush_bar, bg="#475569", font=("Segoe UI", 8, "bold"), pady=3
        ).pack(side="left")

        r_bmax = tk.Frame(ai_box, bg="#1e1b4b")
        r_bmax.pack(fill="x", padx=8, pady=(2, 2))
        tk.Label(
            r_bmax,
            text="Çubuk Maks (px):",
            bg="#1e1b4b",
            fg="#e2e8f0",
            font=("Segoe UI", 8, "bold"),
        ).pack(side="left")
        tk.Spinbox(
            r_bmax,
            from_=10,
            to=600,
            increment=10,
            width=5,
            textvariable=self.brush_max_px_var,
            bg=BG_INPUT,
            fg=FG_MAIN,
            insertbackground=FG_MAIN,
        ).pack(side="left", padx=(4, 6))
        tk.Label(
            r_bmax,
            text="(Win11 Paint: 248 log | Roblox: 60–100)",
            bg="#1e1b4b",
            fg="#94a3b8",
            font=("Segoe UI", 7),
        ).pack(side="left")

        ttk.Checkbutton(
            ai_box,
            text="🔍 Çizim öncesi fırçayı ekrandan canlı doğrula (Tüm modlar)",
            variable=self.auto_verify_brush_var,
            style="AISub.TCheckbutton",
        ).pack(anchor="w", padx=6, pady=(1, 1))

        self.lbl_brush_info = tk.Label(
            ai_box,
            text="Fırça Çubuğu (Tüm Modlar): Seçilmedi (Otomatik 1px/4px/AI için seçin)",
            bg="#1e1b4b",
            fg="#c4b5fd",
            font=("Segoe UI", 8),
            anchor="w",
        )
        self.lbl_brush_info.pack(fill="x", padx=8, pady=(1, 5))

        # Master Artist ("👑 Usta Ressam — İnsan Gibi • Semantik Uzmanlar") Card
        master_box = tk.Frame(c_perf, bg="#2a1d0f", highlightbackground="#f59e0b", highlightthickness=1)
        master_box.pack(fill="x", pady=(0, 6))
        ttk.Checkbutton(
            master_box,
            text="👑 Usta Ressam (İnsan Gibi • Eskiz→Fon→Gövde→Yüz)",
            variable=self.master_mode_var,
            command=self._on_master_mode_toggled,
            style="Master.TCheckbutton",
        ).pack(anchor="w", padx=6, pady=(5, 1))

        m_stat_txt, m_stat_fg = get_master_status_text()
        self.lbl_master_status = tk.Label(
            master_box,
            text=m_stat_txt,
            bg="#2a1d0f",
            fg=m_stat_fg,
            font=("Segoe UI", 8),
            anchor="w",
        )
        self.lbl_master_status.pack(fill="x", padx=8, pady=(0, 3))

        r_m1 = tk.Frame(master_box, bg="#2a1d0f")
        r_m1.pack(fill="x", padx=8, pady=(0, 3))
        self.master_expert_combo = ttk.Combobox(
            r_m1,
            state="readonly",
            values=[lbl for _k, lbl in MASTER_EXPERT_OPTIONS],
            width=21,
        )
        self.master_expert_combo.current(0)
        self.master_expert_combo.bind("<<ComboboxSelected>>", self._on_master_expert_selected)
        self.master_expert_combo.pack(side="left", fill="x", expand=True, padx=(0, 4))

        self.master_style_combo = ttk.Combobox(
            r_m1,
            state="readonly",
            values=[lbl for _k, lbl in MASTER_STYLE_OPTIONS],
            width=20,
        )
        self.master_style_combo.current(0)
        self.master_style_combo.bind("<<ComboboxSelected>>", self._on_master_style_selected)
        self.master_style_combo.pack(side="left", fill="x", expand=True)

        r_m2 = tk.Frame(master_box, bg="#2a1d0f")
        r_m2.pack(fill="x", padx=8, pady=(0, 5))
        ttk.Checkbutton(
            r_m2,
            text="✏️ Eskiz ile başla (Kaba taslak çizgileri)",
            variable=self.master_sketch_var,
            command=self._on_master_option_changed,
            style="MasterSub.TCheckbutton",
        ).pack(side="left")
        self.btn_master_run = self._mk_btn(
            r_m2,
            "👑 Usta Hesapla",
            self._start_master_plan_btn,
            bg="#d97706",
            font=("Segoe UI", 8, "bold"),
            pady=3,
        )
        self.btn_master_run.pack(side="right")

        # Gallery Pro ("✨ Galeri Pro — Opaklık Glazing + Zelda Tarzı + Sıfır Tırtık") Card
        gal_box = tk.Frame(c_perf, bg="#0e2a2f", highlightbackground="#14b8a6", highlightthickness=1)
        gal_box.pack(fill="x", pady=(0, 6))
        ttk.Checkbutton(
            gal_box,
            text="✨ Galeri Pro (Opaklık Glazing • Sıfır Tırtık Spline)",
            variable=self.gallery_mode_var,
            command=self._on_gallery_mode_toggled,
            style="Gallery.TCheckbutton",
        ).pack(anchor="w", padx=6, pady=(5, 2))

        r_g1 = tk.Frame(gal_box, bg="#0e2a2f")
        r_g1.pack(fill="x", padx=8, pady=(0, 3))
        self.gallery_style_combo = ttk.Combobox(
            r_g1,
            state="readonly",
            values=[lbl for _k, lbl in GALLERY_STYLE_OPTIONS],
            width=26,
        )
        self.gallery_style_combo.current(0)
        self.gallery_style_combo.bind("<<ComboboxSelected>>", self._on_gallery_style_selected)
        self.gallery_style_combo.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.btn_gallery_run = self._mk_btn(
            r_g1,
            "✨ Galeri Hesapla",
            self._start_gallery_plan_btn,
            bg="#0d9488",
            font=("Segoe UI", 8, "bold"),
            pady=3,
        )
        self.btn_gallery_run.pack(side="right")

        r_g2 = tk.Frame(gal_box, bg="#0e2a2f")
        r_g2.pack(fill="x", padx=8, pady=(0, 2))
        self._mk_btn(
            r_g2,
            "💧 Opaklık Çubuğu",
            self.select_opacity_bar,
            bg="#0f766e",
            font=("Segoe UI", 7, "bold"),
            pady=2,
        ).pack(side="left", fill="x", expand=True, padx=(0, 3))
        self._mk_btn(
            r_g2,
            "↔",
            self.flip_opacity_bar_direction,
            bg="#334155",
            font=("Segoe UI", 7, "bold"),
            pady=2,
        ).pack(side="left", padx=(0, 3))
        self._mk_btn(
            r_g2,
            "👆 Leke",
            self.pick_smudge_tool,
            bg="#475569",
            font=("Segoe UI", 7, "bold"),
            pady=2,
        ).pack(side="left", fill="x", expand=True, padx=(0, 3))
        self._mk_btn(
            r_g2,
            "🪄 Lasso",
            self.pick_lasso_tool,
            bg="#0f766e",
            font=("Segoe UI", 7, "bold"),
            pady=2,
        ).pack(side="left", fill="x", expand=True, padx=(0, 3))
        self._mk_btn(
            r_g2,
            "🖌️ Fırça",
            self.pick_brush_tool,
            bg="#475569",
            font=("Segoe UI", 7, "bold"),
            pady=2,
        ).pack(side="left", fill="x", expand=True)

        r_g3 = tk.Frame(gal_box, bg="#0e2a2f")
        r_g3.pack(fill="x", padx=6, pady=(0, 1))
        ttk.Checkbutton(
            r_g3,
            text="💧 Yarı saydam geçiş (Opaklık %28–%76 Glazing)",
            variable=self.gallery_opacity_var,
            command=self._on_gallery_option_changed,
            style="GallerySub.TCheckbutton",
        ).pack(anchor="w")
        ttk.Checkbutton(
            r_g3,
            text="🪄 Lasso ile temiz blok & izsiz gölge dolgu (Opsiyonel)",
            variable=self.gallery_lasso_var,
            command=self._on_gallery_option_changed,
            style="GallerySub.TCheckbutton",
        ).pack(anchor="w")
        ttk.Checkbutton(
            r_g3,
            text="👆 Leke (Smudge) ile ipek airbrush harmanlama (Cilt/Saç/Fon)",
            variable=self.gallery_smudge_var,
            command=self._on_gallery_option_changed,
            style="GallerySub.TCheckbutton",
        ).pack(anchor="w")

        self.lbl_gallery_cal = tk.Label(
            gal_box,
            text="Opaklık: Seçilmedi  •  Lasso: Kapalı  •  Leke: Kapalı",
            bg="#0e2a2f",
            fg="#5eead4",
            font=("Segoe UI", 7),
            anchor="w",
        )
        self.lbl_gallery_cal.pack(fill="x", padx=8, pady=(0, 5))

        # Live Ghost Projection + Visual Self-Correction Card
        live_box = tk.Frame(c_perf, bg="#0d2633", highlightbackground="#06b6d4", highlightthickness=1)
        live_box.pack(fill="x", pady=(0, 6))
        r_gh1 = tk.Frame(live_box, bg="#0d2633")
        r_gh1.pack(fill="x", padx=6, pady=(4, 2))
        ttk.Checkbutton(
            r_gh1,
            text="👻 Tuvale şeffaf önizleme yansıt (Tıklama geçirgen)",
            variable=self.ghost_overlay_var,
            style="ArtistSub.TCheckbutton",
        ).pack(side="left")
        self._mk_btn(
            r_gh1,
            "👁️ Göster/Gizle",
            self._toggle_ghost_preview_btn,
            bg="#0e7490",
            font=("Segoe UI", 7, "bold"),
            pady=2,
        ).pack(side="right")

        r_gh2 = tk.Frame(live_box, bg="#0d2633")
        r_gh2.pack(fill="x", padx=8, pady=(0, 2))
        tk.Label(
            r_gh2,
            text="Şeffaflık (%):",
            bg="#0d2633",
            fg="#bae6fd",
            font=("Segoe UI", 8),
        ).pack(side="left")
        tk.Scale(
            r_gh2,
            from_=12,
            to=65,
            orient="horizontal",
            variable=self.ghost_opacity_var,
            command=self._on_ghost_opacity_changed,
            bg="#0d2633",
            fg="#e0f2fe",
            troughcolor="#164e63",
            highlightthickness=0,
            sliderlength=14,
            length=140,
            showvalue=True,
            font=("Segoe UI", 7),
        ).pack(side="left", padx=(6, 0))

        ttk.Checkbutton(
            live_box,
            text="🩺 Canlı görsel kontrol & anında hata düzeltme (Önizlemeyle karşılaştırıp onar)",
            variable=self.live_visual_fix_var,
            style="ArtistSub.TCheckbutton",
        ).pack(anchor="w", padx=6, pady=(1, 1))
        ttk.Checkbutton(
            live_box,
            text="🚫 Roblox'ta 1px fırça kullanma (Min 2–3px pürüzsüz, oval boşluksuz)",
            variable=self.no_1px_roblox_var,
            command=self.schedule_preview,
            style="ArtistSub.TCheckbutton",
        ).pack(anchor="w", padx=6, pady=(0, 5))

        chk_grid = tk.Frame(c_perf, bg=BG_CARD)
        chk_grid.pack(fill="x", pady=2)
        ttk.Checkbutton(
            chk_grid,
            text="Pürüzsüz kenar & gürültü temizleme (Önerilen)",
            variable=self.smooth_edges_var,
            command=self.schedule_preview,
        ).pack(anchor="w")
        ttk.Checkbutton(
            chk_grid,
            text="Roblox Uyumlu Sürükleme (Çizgi atlamayı önler)",
            variable=self.roblox_mode_var,
            command=self.schedule_preview,
        ).pack(anchor="w")
        ttk.Checkbutton(
            chk_grid,
            text="Beyaz arka planı atla (Süreyi yarıya indirir)",
            variable=self.skip_white_var,
            command=self.schedule_preview,
        ).pack(anchor="w")
        ttk.Checkbutton(
            chk_grid,
            text="⬜ Beyaz rengi hiç kullanma (İç beyazları da çizme — tuval beyaz kalsın)",
            variable=self.no_white_var,
            command=self.schedule_preview,
        ).pack(anchor="w")
        ttk.Checkbutton(
            chk_grid,
            text="Renkli üstüne ince siyah kontur çiz (Detaylar netleşir)",
            variable=self.add_outline_var,
            command=self.schedule_preview,
        ).pack(anchor="w")
        ttk.Checkbutton(
            chk_grid,
            text="Renk geçişi / Dithering (Fotoğraflar için)",
            variable=self.dither_var,
            command=self.schedule_preview,
        ).pack(anchor="w")
        r_fit = tk.Frame(chk_grid, bg=BG_CARD)
        r_fit.pack(fill="x", pady=(4, 2))
        tk.Label(
            r_fit,
            text="Tuvale Uydur:",
            bg=BG_CARD,
            fg="#38bdf8",
            font=("Segoe UI", 8, "bold"),
        ).pack(side="left", padx=(0, 6))
        self.fit_mode_combo = ttk.Combobox(
            r_fit,
            state="readonly",
            values=[lbl for _k, lbl in FIT_MODE_OPTIONS],
            width=30,
        )
        self.fit_mode_combo.current(0)
        self.fit_mode_combo.bind("<<ComboboxSelected>>", self._on_fit_mode_selected)
        self.fit_mode_combo.pack(side="left", fill="x", expand=True)

        # Pixel Grid (Starving Artists)
        r_grid_mode = tk.Frame(c_perf, bg=BG_CARD)
        r_grid_mode.pack(fill="x", pady=(4, 0))
        ttk.Checkbutton(
            r_grid_mode,
            text="Piksel Izgara (Starving Artists):",
            variable=self.pixel_grid_var,
            command=self.schedule_preview,
        ).pack(side="left")
        tk.Spinbox(
            r_grid_mode,
            from_=8,
            to=128,
            width=4,
            textvariable=self.grid_cols_var,
            command=self.schedule_preview,
            bg=BG_INPUT,
            fg=FG_MAIN,
        ).pack(side="left", padx=3)
        tk.Label(r_grid_mode, text="×", bg=BG_CARD, fg=FG_MAIN).pack(side="left")
        tk.Spinbox(
            r_grid_mode,
            from_=8,
            to=128,
            width=4,
            textvariable=self.grid_rows_var,
            command=self.schedule_preview,
            bg=BG_INPUT,
            fg=FG_MAIN,
        ).pack(side="left", padx=3)

        # --- Card 5: Profiller ---
        c_prof = self._mk_card(self.left_inner, "5. Kalibrasyon Profilleri (Kaydet / Yükle)")
        r_pr = tk.Frame(c_prof, bg=BG_CARD)
        r_pr.pack(fill="x")
        self.profile_combo = ttk.Combobox(r_pr, textvariable=self.profile_var, state="readonly", width=18)
        self.profile_combo.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self._mk_btn(r_pr, "Yükle", self.on_load_profile, bg="#334155", font=("Segoe UI", 8, "bold"), pady=4).pack(
            side="left", padx=2
        )
        self._mk_btn(r_pr, "Kaydet", self.on_save_profile, bg="#0d9488", font=("Segoe UI", 8, "bold"), pady=4).pack(
            side="left", padx=(2, 0)
        )

        # === Right Panel: Previews + Stats + Launch ===
        right = tk.Frame(main, bg=BG_DARK)
        right.pack(side="right", fill="both", expand=True, padx=10, pady=8)

        # Previews Row
        prev_row = tk.Frame(right, bg=BG_DARK)
        prev_row.pack(fill="both", expand=True)
        prev_row.columnconfigure(0, weight=1)
        prev_row.columnconfigure(1, weight=1)
        prev_row.rowconfigure(0, weight=1)

        orig_card = tk.Frame(prev_row, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        orig_card.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        tk.Label(orig_card, text="Orijinal Görsel", bg=BG_CARD, fg="#94a3b8", font=("Segoe UI", 9, "bold")).pack(
            pady=(6, 2)
        )
        self.orig_canvas = tk.Canvas(orig_card, bg=BG_INPUT, highlightthickness=0)
        self.orig_canvas.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        out_card = tk.Frame(prev_row, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        out_card.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        tk.Label(out_card, text="Çizim Önizlemesi (Gerçek Çıktı)", bg=BG_CARD, fg="#38bdf8", font=("Segoe UI", 9, "bold")).pack(
            pady=(6, 2)
        )
        self.prev_canvas = tk.Canvas(out_card, bg=BG_INPUT, highlightthickness=0)
        self.prev_canvas.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        self.orig_canvas.bind("<Configure>", lambda _e: self._schedule_canvas_redraw())
        self.prev_canvas.bind("<Configure>", lambda _e: self._schedule_canvas_redraw())

        # Stats Bar
        stats_card = tk.Frame(right, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        stats_card.pack(fill="x", pady=(8, 6))
        self.lbl_stats = tk.Label(
            stats_card,
            text="Görsel yükleyip ayarları seçin; burada tahmini çizim süresi ve darbe sayısı görünür.",
            bg=BG_CARD,
            fg=FG_MAIN,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
            padx=12,
            pady=9,
        )
        self.lbl_stats.pack(fill="x")

        # Bottom Action Bar
        act_bar = tk.Frame(right, bg=BG_DARK)
        act_bar.pack(fill="x", pady=(2, 0))

        self.btn_start = self._mk_btn(
            act_bar,
            "▶  ÇİZİMİ BAŞLAT  (3 sn Geri Sayım)",
            self.start_drawing,
            bg=ACCENT_GREEN,
            font=("Segoe UI", 11, "bold"),
            pady=10,
        )
        self.btn_start.pack(side="left", fill="x", expand=True, padx=(0, 6))

        self.btn_repair = self._mk_btn(
            act_bar,
            "🩺 Mevcut Tuvali Onar",
            self.repair_existing_canvas,
            bg="#0284c7",
            font=("Segoe UI", 10, "bold"),
            pady=10,
        )
        self.btn_repair.pack(side="left", padx=(0, 6))

        self.btn_stop = self._mk_btn(
            act_bar,
            "■  DURDUR (ESC)",
            self.request_stop,
            bg=ACCENT_RED,
            font=("Segoe UI", 10, "bold"),
            pady=10,
        )
        self.btn_stop.pack(side="right")

        self.lbl_status = tk.Label(
            right,
            text="Hazır • İpucu: Herhangi bir görseli kopyalayıp Ctrl+V ile direkt yapıştırabilirsiniz.",
            bg=BG_DARK,
            fg=FG_MUTED,
            font=("Segoe UI", 9),
            anchor="w",
        )
        self.lbl_status.pack(fill="x", pady=(6, 0))

    def _add_slider(self, parent, label: str, var, frm, to, res=1, bg=BG_CARD) -> None:
        frame = tk.Frame(parent, bg=bg)
        frame.pack(fill="x", padx=8, pady=2)
        top = tk.Frame(frame, bg=bg)
        top.pack(fill="x")
        tk.Label(top, text=label, bg=bg, fg=FG_MAIN, font=("Segoe UI", 8)).pack(side="left")
        val_lbl = tk.Label(top, text=str(var.get()), bg=bg, fg="#38bdf8", font=("Consolas", 8, "bold"))
        val_lbl.pack(side="right")

        def _sync_lbl(*_args):
            try:
                val = var.get()
                val_lbl.configure(text=f"{val:.1f}" if isinstance(var, tk.DoubleVar) else str(val))
            except Exception:
                pass

        var.trace_add("write", _sync_lbl)

        def _on_move(_v):
            _sync_lbl()
            if not self._suppress_preview_events and not self._dragging_slider:
                self.schedule_preview()

        def _on_press(_e):
            self._dragging_slider = True

        def _on_release(_e):
            self._dragging_slider = False
            _sync_lbl()
            if not self._suppress_preview_events:
                self.schedule_preview()

        sc = tk.Scale(
            frame,
            from_=frm,
            to=to,
            resolution=res,
            orient="horizontal",
            variable=var,
            showvalue=False,
            repeatdelay=500,
            repeatinterval=150,
            bg=bg,
            fg=FG_MAIN,
            troughcolor=BG_INPUT,
            highlightthickness=0,
            activebackground=ACCENT,
            command=_on_move,
        )
        sc.bind("<ButtonPress-1>", _on_press, add="+")
        sc.bind("<ButtonRelease-1>", _on_release, add="+")
        sc.pack(fill="x")

    # --- UI Events ---
    def _cancel_background_jobs(
        self,
        cancel_opt: bool = True,
        cancel_ai: bool = True,
        cancel_cpu: bool = True,
    ) -> None:
        """Invalidate any in-flight optimization, CPU preview, or AI GPU worker so stale results never overwrite current state."""
        if cancel_opt:
            self._opt_token += 1
            if hasattr(self, "btn_optimize"):
                self.btn_optimize.configure(
                    text="✨ En İyi Ayarı Otomatik Bul (En Yüksek Benzerlik)", state="normal"
                )
        if cancel_cpu:
            self._cpu_token += 1
            self._cpu_running = False
        if cancel_ai:
            self._ai_token += 1
            self._ai_running = False
            self._ai_plan_key = None
            if hasattr(self, "btn_ai_run"):
                self.btn_ai_run.configure(text="🧠 GPU Hesapla", state="normal")
            if hasattr(self, "btn_master_run"):
                self.btn_master_run.configure(text="👑 Usta Hesapla", state="normal")
            if hasattr(self, "btn_gallery_run"):
                self.btn_gallery_run.configure(text="✨ Galeri Hesapla", state="normal")

    def _apply_optimized_settings(self, cfg: dict) -> None:
        """
        Programmatically apply optimizer-selected settings to Tk variables while suppressing
        deferred Tk Scale/Checkbutton callbacks so no phantom preview rebuild fires afterward.
        """
        self._suppress_preview_events = True
        try:
            if "outline_style" in cfg:
                self.outline_style_var.set(cfg["outline_style"])
            if "detail_level" in cfg:
                self.detail_var.set(int(cfg["detail_level"]))
            if "simplify_eps" in cfg:
                self.simplify_var.set(float(cfg["simplify_eps"]))
            if "num_colors" in cfg:
                self.num_colors_var.set(int(cfg["num_colors"]))
            if "brush_step" in cfg:
                self.brush_step_var.set(int(cfg["brush_step"]))
            if "smooth_edges" in cfg:
                self.smooth_edges_var.set(bool(cfg["smooth_edges"]))
            if "dither" in cfg:
                self.dither_var.set(bool(cfg["dither"]))
            if "skip_white" in cfg:
                self.skip_white_var.set(bool(cfg["skip_white"]))
            if "add_outline" in cfg:
                self.add_outline_var.set(bool(cfg["add_outline"]))
            if "hd_detail_pass" in cfg:
                self.hd_detail_var.set(bool(cfg["hd_detail_pass"]))
            if "ai_quality" in cfg:
                q_val = str(cfg["ai_quality"])
                self.ai_quality_var.set(q_val)
                ai_keys = list(AI_QUALITY_PRESETS.keys())
                if q_val in ai_keys and hasattr(self, "ai_quality_combo"):
                    self.ai_quality_combo.current(ai_keys.index(q_val))
            # Flush any queued Tk Scale command callbacks while still suppressed!
            self.root.update_idletasks()
        finally:
            self._suppress_preview_events = False
        if self._preview_job:
            try:
                self.root.after_cancel(self._preview_job)
            except Exception:
                pass
            self._preview_job = None

    def _on_mode_changed(self) -> None:
        # Cancel any in-flight optimization or AI GPU job for the previous mode
        self._cancel_background_jobs(cancel_opt=True, cancel_ai=True)
        self._cpu_plan_key = None
        for fr in (self.frame_outline, self.frame_palette, self.frame_wheel, self.frame_hex, self.frame_layers):
            fr.pack_forget()
        m = self.mode_var.get()
        if m == "outline":
            self.frame_outline.pack(fill="x")
        elif m == "palette":
            self.frame_palette.pack(fill="x")
        elif m == "wheel":
            self.frame_wheel.pack(fill="x")
            # Auto-enable fast Roblox 240 FPS mode when switching to Roblox Wheel
            if not self.roblox_mode_var.get():
                self.speed_preset_var.set("roblox240")
                self.roblox_mode_var.set(True)
                if hasattr(self, "speed_combo"):
                    self.speed_combo.current(3)
        elif m == "hex":
            self.frame_hex.pack(fill="x")
        elif m == "layers":
            self.frame_layers.pack(fill="x")
        self.schedule_preview()

    def _on_speed_selected(self, _event=None) -> None:
        idx = self.speed_combo.current()
        keys = list(SPEED_PRESETS.keys())
        if 0 <= idx < len(keys):
            key = keys[idx]
            is_rblx = bool(SPEED_PRESETS[key]["roblox"])
            self.speed_preset_var.set(key)
            self.roblox_mode_var.set(is_rblx)
            # Auto-switch default brush max between Win11 Paint (248px) and Roblox (~50px)
            if not self.brush_lut:
                cur_max = int(self.brush_max_px_var.get())
                if is_rblx and cur_max == 248:
                    self.brush_max_px_var.set(50)
                elif not is_rblx and cur_max == 50:
                    self.brush_max_px_var.set(248)
            self.schedule_preview()

    def _is_gpu_mode_active(self) -> bool:
        return (
            bool(self.ai_mode_var.get())
            or bool(self.master_mode_var.get())
            or bool(self.gallery_mode_var.get())
        ) and not bool(self.pixel_grid_var.get())

    def _on_fast_smart_toggled(self) -> None:
        self._cancel_background_jobs(cancel_opt=True, cancel_ai=True)
        self._cpu_plan_key = None
        if self.fast_smart_var.get():
            self.ai_mode_var.set(False)
            self.master_mode_var.set(False)
            self.gallery_mode_var.set(False)
            self.artist_mode_var.set(True)
        self.schedule_preview(immediate=True)

    def _on_ai_mode_toggled(self) -> None:
        if self.ai_mode_var.get() and not is_torch_available():
            self.ai_mode_var.set(False)
            messagebox.showwarning("PyTorch Gerekli", "AI Ressam (GPU) modu için PyTorch CUDA kurulu olmalıdır.")
            return
        self._cancel_background_jobs(cancel_opt=True, cancel_ai=True)
        self._cpu_plan_key = None
        if self.ai_mode_var.get():
            self.fast_smart_var.set(False)
            self.master_mode_var.set(False)
            self.gallery_mode_var.set(False)
            self.artist_mode_var.set(True)
            if self.source_image is not None:
                self._start_ai_plan_async()
        else:
            self.schedule_preview(immediate=True)

    def _on_master_mode_toggled(self) -> None:
        if self.master_mode_var.get() and not is_torch_available():
            self.master_mode_var.set(False)
            messagebox.showwarning("PyTorch Gerekli", "Usta Ressam modu için PyTorch kurulu olmalıdır.")
            return
        self._cancel_background_jobs(cancel_opt=True, cancel_ai=True)
        self._cpu_plan_key = None
        if self.master_mode_var.get():
            self.fast_smart_var.set(False)
            self.ai_mode_var.set(False)
            self.gallery_mode_var.set(False)
            self.artist_mode_var.set(True)
            if self.source_image is not None:
                self._start_ai_plan_async()
        else:
            self.schedule_preview(immediate=True)

    def _on_gallery_mode_toggled(self) -> None:
        self._cancel_background_jobs(cancel_opt=True, cancel_ai=True)
        self._cpu_plan_key = None
        if self.gallery_mode_var.get():
            self.fast_smart_var.set(False)
            self.ai_mode_var.set(False)
            self.master_mode_var.set(False)
            self.artist_mode_var.set(True)
            if self.source_image is not None:
                self._start_ai_plan_async()
        else:
            self.schedule_preview(immediate=True)

    def _on_gallery_style_selected(self, _event=None) -> None:
        idx = self.gallery_style_combo.current()
        if 0 <= idx < len(GALLERY_STYLE_OPTIONS):
            self.gallery_style_var.set(GALLERY_STYLE_OPTIONS[idx][0])
            self._on_gallery_option_changed()

    def _on_gallery_option_changed(self) -> None:
        self._refresh_gallery_cal_label()
        if self.gallery_mode_var.get() and self.source_image is not None:
            self._cancel_background_jobs(cancel_opt=True, cancel_ai=True)
            self._start_ai_plan_async()

    def _start_gallery_plan_btn(self) -> None:
        if not self.gallery_mode_var.get():
            self.gallery_mode_var.set(True)
            self._on_gallery_mode_toggled()
        else:
            self._start_ai_plan_async()

    def _on_master_expert_selected(self, _event=None) -> None:
        idx = self.master_expert_combo.current()
        if 0 <= idx < len(MASTER_EXPERT_OPTIONS):
            self.master_expert_var.set(MASTER_EXPERT_OPTIONS[idx][0])
            self._on_master_option_changed()

    def _on_master_style_selected(self, _event=None) -> None:
        idx = self.master_style_combo.current()
        if 0 <= idx < len(MASTER_STYLE_OPTIONS):
            self.master_style_var.set(MASTER_STYLE_OPTIONS[idx][0])
            self._on_master_option_changed()

    def _on_master_option_changed(self) -> None:
        if self.master_mode_var.get() and self.source_image is not None:
            self._cancel_background_jobs(cancel_opt=True, cancel_ai=True)
            self._start_ai_plan_async()

    def _start_master_plan_btn(self) -> None:
        if not self.master_mode_var.get():
            self.master_mode_var.set(True)
            self._on_master_mode_toggled()
        else:
            self._start_ai_plan_async()

    def _on_ai_quality_selected(self, _event=None) -> None:
        idx = self.ai_quality_combo.current()
        keys = list(AI_QUALITY_PRESETS.keys())
        if 0 <= idx < len(keys):
            self._cancel_background_jobs(cancel_opt=True, cancel_ai=True)
            self.ai_quality_var.set(keys[idx])
            if self.ai_mode_var.get() and self.source_image is not None:
                self._start_ai_plan_async()

    def _on_fit_mode_selected(self, _event=None) -> None:
        idx = self.fit_mode_combo.current()
        if 0 <= idx < len(FIT_MODE_OPTIONS):
            mode_key = FIT_MODE_OPTIONS[idx][0]
            self.fit_mode_var.set(mode_key)
            self.keep_aspect_var.set(mode_key != "stretch")
            self._eff_img_cache_key = None
            self._eff_img_cache = None
            self._cpu_plan_key = None
            self._ai_plan_key = None
            self._refresh_orig_disp()
            self.schedule_preview(immediate=True)

    def _effective_source_image(self, rect: Tuple[int, int, int, int]) -> Image.Image:
        """Return source_image adapted to `rect` using active `Tuvale Uydur` mode (cached)."""
        assert self.source_image is not None
        fit_mode = self.fit_mode_var.get()
        key = (id(self.source_image), rect, fit_mode)
        if self._eff_img_cache_key == key and self._eff_img_cache is not None:
            return self._eff_img_cache.copy()
        base_img = self.source_image
        if fit_mode not in ("cover", "ambient"):
            prepared = base_img.copy()
        else:
            prepared = prepare_image_for_canvas(base_img, rect, fit_mode=fit_mode)
        self._eff_img_cache_key = key
        self._eff_img_cache = prepared
        return prepared.copy()

    def _refresh_orig_disp(self) -> None:
        """Update left 'Orijinal Görsel' canvas to reflect current source image + active `Tuvale Uydur`."""
        if self.source_image is None:
            self._orig_rgb_disp = None
            self._orig_tk_key = None
            self._redraw_preview_canvases()
            return
        rect = self.canvas_rect or DEFAULT_PREVIEW_RECT
        fit_mode = self.fit_mode_var.get()
        if fit_mode in ("cover", "ambient"):
            disp = self._effective_source_image(rect)
        elif fit_mode == "stretch":
            avail_w = max(8, rect[2] - 8)
            avail_h = max(8, rect[3] - 8)
            disp = flatten_image_to_rgb(self.source_image).resize((avail_w, avail_h), Image.Resampling.LANCZOS)
        else:
            disp = flatten_image_to_rgb(self.source_image)
        if max(disp.size) > 1400:
            disp = disp.copy()
            disp.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
        self._orig_rgb_disp = disp
        self._orig_tk_key = None
        self._redraw_preview_canvases()

    def _current_timings(self) -> Tuple[float, float, bool]:
        preset = SPEED_PRESETS.get(self.speed_preset_var.get(), SPEED_PRESETS["normal"])
        return (
            preset["point_delay"],
            preset["stroke_delay"],
            bool(self.roblox_mode_var.get()) or bool(preset.get("roblox", False)),
        )

    # --- Image Loading ---
    def _on_image_loaded(self, img: Image.Image, name: str, info_text: str) -> None:
        """Unified image load entry point: displays original immediately and avoids preview vs auto-opt race."""
        self._cancel_background_jobs(cancel_opt=True, cancel_ai=True)
        if self._preview_job:
            try:
                self.root.after_cancel(self._preview_job)
            except Exception:
                pass
            self._preview_job = None
        self.source_image = img
        self.source_name = name
        self.current_plan = None
        self._cpu_plan_key = None
        self._ai_plan_key = None
        self._eff_img_cache_key = None
        self._eff_img_cache = None
        self._prev_tk_key = None
        self.lbl_img_info.configure(text=info_text, fg="#34d399")
        self._refresh_orig_disp()

        can_auto_opt = bool(self.auto_opt_on_load_var.get()) and not (
            self.mode_var.get() == "palette" and not self.palette
        )
        if can_auto_opt:
            self.run_auto_optimize(silent=True)
        else:
            self.schedule_preview(immediate=True)

    def transform_source_image(self, op: str) -> None:
        """Losslessly rotate or mirror the currently loaded image and refresh previews immediately."""
        if self.is_drawing:
            return
        if self.source_image is None:
            messagebox.showwarning("Görsel Yok", "Önce bir görsel yükleyin veya Ctrl+V ile yapıştırın.")
            return
        op_map = {
            "rot_left": (Image.Transpose.ROTATE_90, "Sola 90° döndürüldü"),
            "rot_right": (Image.Transpose.ROTATE_270, "Sağa 90° döndürüldü"),
            "rot_180": (Image.Transpose.ROTATE_180, "180° çevrildi"),
            "flip_h": (Image.Transpose.FLIP_LEFT_RIGHT, "Yatay aynalandı"),
        }
        entry = op_map.get(op)
        if entry is None:
            return
        transpose_op, desc = entry
        self._cancel_background_jobs(cancel_opt=True, cancel_ai=True)
        if self._preview_job:
            try:
                self.root.after_cancel(self._preview_job)
            except Exception:
                pass
            self._preview_job = None
        img = self.source_image.transpose(transpose_op)
        self.source_image = img
        self.current_plan = None
        self._cpu_plan_key = None
        self._ai_plan_key = None
        self._eff_img_cache_key = None
        self._eff_img_cache = None
        self._prev_tk_key = None
        src_name = getattr(self, "source_name", "Görsel") or "Görsel"
        self.lbl_img_info.configure(text=f"{src_name} — {desc} ({img.width}×{img.height} px)", fg="#34d399")
        self._refresh_orig_disp()
        self.schedule_preview(immediate=True)

    def load_image_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Çizilecek Görseli Seçin",
            filetypes=[("Görsel Dosyaları", "*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.gif"), ("Tüm Dosyalar", "*.*")],
        )
        if not path:
            return
        try:
            img = Image.open(path)
            img.load()
            try:
                img = ImageOps.exif_transpose(img)
            except Exception:
                pass
            name = path.split("/")[-1].split("\\")[-1]
            self._on_image_loaded(img, name, f"Yüklendi: {name} ({img.width}×{img.height} px)")
        except Exception as exc:
            messagebox.showerror("Görsel Hatası", f"Görsel açılamadı:\n{exc}")

    def paste_from_clipboard(self) -> None:
        # Check native Windows 'PNG' clipboard format first so transparent PNGs copied from browsers
        # or background-remover sites keep their TRUE alpha channel instead of exposing green/black RGB!
        png_bytes = read_clipboard_png_bytes()
        if png_bytes:
            try:
                img = Image.open(io.BytesIO(png_bytes))
                img.load()
                self._on_image_loaded(img, "Panodan PNG", f"Panodan yapıştırıldı ({img.width}×{img.height} px)")
                return
            except Exception:
                pass

        try:
            data = ImageGrab.grabclipboard()
        except Exception as exc:
            messagebox.showerror("Pano Hatası", f"Panodan görsel okunamadı:\n{exc}")
            return

        if isinstance(data, Image.Image):
            self._on_image_loaded(data, "Panodan Görsel", f"Panodan yapıştırıldı ({data.width}×{data.height} px)")
        elif isinstance(data, list) and data:
            try:
                img = Image.open(data[0])
                img.load()
                try:
                    img = ImageOps.exif_transpose(img)
                except Exception:
                    pass
                name = str(data[0]).split("\\")[-1]
                self._on_image_loaded(img, name, f"Yüklendi: {name} ({img.width}×{img.height} px)")
            except Exception:
                messagebox.showinfo("Pano", "Panodaki dosya geçerli bir görsel değil.")
        else:
            messagebox.showinfo("Pano Boş", "Panoda görsel bulunamadı. Önce bir resmi kopyalayın (Sağ Tık → Resmi Kopyala veya Win+Shift+S).")

    def run_auto_optimize(self, silent: bool = False) -> None:
        """Run perceptual similarity optimization in a background thread for the loaded image."""
        if self.is_drawing:
            return
        if self.source_image is None:
            if not silent:
                messagebox.showwarning("Görsel Yok", "Önce bir görsel yükleyin veya Ctrl+V ile yapıştırın.")
            return

        mode = self.mode_var.get()
        if mode == "palette" and not self.palette:
            if not silent:
                messagebox.showwarning("Palet Yok", "Palet modunda otomatik optimizasyon için önce paleti tanıtın.")
            return

        # Cancel any prior auto-opt, pending preview, or stale AI GPU job cleanly
        self._cancel_background_jobs(cancel_opt=True, cancel_ai=True)
        if self._preview_job:
            try:
                self.root.after_cancel(self._preview_job)
            except Exception:
                pass
            self._preview_job = None

        token = self._opt_token
        rect = self.canvas_rect or DEFAULT_PREVIEW_RECT
        img_copy = self._effective_source_image(rect)
        palette_copy = list(self.palette)
        keep_aspect = bool(self.keep_aspect_var.get())
        pixel_grid = bool(self.pixel_grid_var.get())

        # AI Ressam (GPU) mode: run fast (<180ms) real-palette complexity recommendation off the UI thread,
        # then automatically kick off the GPU build with the winning settings!
        if self._is_gpu_mode_active():
            cur_ai_q = self.ai_quality_var.get()
            self.btn_optimize.configure(text="⏳ AI en iyi ayar hesaplanıyor...", state="disabled")
            self.lbl_status.configure(
                text="🔍 Görsel renk karmaşıklığı ve optimal AI paleti analiz ediliyor...", fg="#c084fc"
            )
            self.lbl_stats.configure(text="🔍 AI Oto-Ayar: En iyi renk sayısı analiz ediliyor...", fg="#c084fc")

            def _ai_opt_worker():
                try:
                    ai_res = recommend_ai_settings(
                        img=img_copy,
                        mode=mode,
                        palette_swatches=palette_copy,
                        keep_aspect=keep_aspect,
                        cancel_check=lambda: token != self._opt_token,
                        current_ai_quality=cur_ai_q,
                    )
                    if not ai_res.get("cancelled") and token == self._opt_token:
                        self.ui_queue.put(("ai_opt_ready", token, ai_res, rect))
                except Exception as exc:
                    self.ui_queue.put(("opt_err", token, str(exc)))

            threading.Thread(target=_ai_opt_worker, daemon=True).start()
            return

        grid_cols = int(self.grid_cols_var.get())
        grid_rows = int(self.grid_rows_var.get())
        artist_mode = bool(self.artist_mode_var.get())
        fast_smart_mode = bool(self.fast_smart_var.get())
        hd_detail = bool(self.hd_detail_var.get())
        no_white_color = bool(self.no_white_var.get())
        pt_delay, st_delay, rblx = self._current_timings()

        self.btn_optimize.configure(text="⏳ En iyi ayarlar aranıyor...", state="disabled")
        self.lbl_status.configure(text="🔍 Orijinal görsele en benzer ayarlar otomatik hesaplanıyor...", fg="#c084fc")
        self.lbl_stats.configure(text="🔍 Oto-Ayar: En yüksek benzerlik ayarları taranıyor...", fg="#c084fc")

        def _worker():
            try:
                def _opt_prog(pct: float, msg: str):
                    if token == self._opt_token:
                        self.ui_queue.put(("opt_prog", token, pct, msg))

                res = auto_optimize_settings(
                    img=img_copy,
                    canvas_rect=rect,
                    mode=mode,
                    palette_swatches=palette_copy,
                    keep_aspect=keep_aspect,
                    pixel_grid_mode=pixel_grid,
                    grid_cols=grid_cols,
                    grid_rows=grid_rows,
                    point_delay=pt_delay,
                    stroke_delay=st_delay,
                    roblox_mode=rblx,
                    artist_mode=artist_mode,
                    fast_smart_mode=fast_smart_mode,
                    hd_detail_pass=hd_detail,
                    no_white_color=no_white_color,
                    cancel_check=lambda: token != self._opt_token,
                    progress_cb=_opt_prog,
                )
                if not res.get("cancelled") and token == self._opt_token:
                    self.ui_queue.put(("opt_done", token, res, rect))
            except Exception as exc:
                self.ui_queue.put(("opt_err", token, str(exc)))

        threading.Thread(target=_worker, daemon=True).start()

    # --- Screen Calibration Overlays ---
    def _with_hidden_root(self, fn) -> None:
        """Hide main window cleanly so underlying Paint/Roblox window is captured unobstructed."""
        self.root.withdraw()
        self.root.update()
        self.root.after(260, fn)

    def _restore_root(self) -> None:
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()

    def pick_canvas_rect(self) -> None:
        def _launch():
            def _done(rect, _shot, _vx, _vy):
                self._restore_root()
                if rect:
                    self._cancel_background_jobs(cancel_opt=True, cancel_ai=True)
                    self.canvas_rect = rect
                    self._cpu_plan_key = None
                    self._eff_img_cache_key = None
                    self._eff_img_cache = None
                    self.lbl_canvas_info.configure(
                        text=f"Tuval: ({rect[0]}, {rect[1]})  •  {rect[2]} × {rect[3]} px",
                        fg="#34d399",
                    )
                    self._refresh_orig_disp()
                    self.schedule_preview(immediate=True)

            RegionSelector(
                self.root,
                on_done=_done,
                instruction="Çizim yapılacak TUVAL alanını sol tıkla sürükleyip seçin • İptal: ESC",
            )

        self._with_hidden_root(_launch)

    def pick_palette_grid(self) -> None:
        rows = max(1, int(self.grid_pal_rows_var.get()))
        cols = max(1, int(self.grid_pal_cols_var.get()))

        def _launch():
            def _done(rect, shot, vx, vy):
                self._restore_root()
                if rect:
                    self._cancel_background_jobs(cancel_opt=True, cancel_ai=True)
                    self.palette = sample_palette_grid(shot, vx, vy, rect, rows=rows, cols=cols)
                    self._cpu_plan_key = None
                    self._refresh_palette_bar()
                    self.schedule_preview(immediate=True)

            RegionSelector(
                self.root,
                on_done=_done,
                instruction=f"Renk PALETİ kutularını ({rows} satır × {cols} sütun) içine alacak şekilde sürükleyin • İptal: ESC",
                grid_preview=(rows, cols),
            )

        self._with_hidden_root(_launch)

    def pick_palette_clicks(self) -> None:
        def _launch():
            def _done(swatches):
                self._restore_root()
                if swatches is not None:
                    self._cancel_background_jobs(cancel_opt=True, cancel_ai=True)
                    self.palette = swatches
                    self._cpu_plan_key = None
                    self._refresh_palette_bar()
                    self.schedule_preview(immediate=True)

            PaletteClickPicker(self.root, on_done=_done, existing=self.palette)

        self._with_hidden_root(_launch)

    def clear_palette(self) -> None:
        self._cancel_background_jobs(cancel_opt=True, cancel_ai=True)
        self.palette = []
        self._cpu_plan_key = None
        self._refresh_palette_bar()
        self.schedule_preview(immediate=True)

    def _refresh_palette_bar(self) -> None:
        n = len(self.palette)
        if n == 0:
            self.lbl_pal_count.configure(text="Kayıtlı palet rengi: 0 (Önce paleti seçin)", fg=FG_MUTED)
        else:
            self.lbl_pal_count.configure(text=f"Kayıtlı palet rengi: {n} renk hazır ✓", fg="#34d399")
        self.pal_swatch_bar.delete("all")
        if n == 0:
            return
        w = max(340, self.pal_swatch_bar.winfo_width())
        sw_w = w / n
        for i, sw in enumerate(self.palette):
            self.pal_swatch_bar.create_rectangle(
                i * sw_w, 2, (i + 1) * sw_w, 26, fill=rgb_to_hex(sw.rgb), outline="#0f172a"
            )

    def pick_hex_box(self) -> None:
        def _launch():
            def _done(pt, _rgb):
                self._restore_root()
                if pt:
                    self.hex_box_xy = pt
                    self._refresh_hex_label()

            PointPicker(self.root, on_done=_done, instruction="Oyundaki #HEX kod yazma kutusunun tam ortasına tıklayın • İptal: ESC")

        self._with_hidden_root(_launch)

    def pick_hex_open(self) -> None:
        def _launch():
            def _done(pt, _rgb):
                self._restore_root()
                if pt:
                    self.hex_open_xy = pt
                    self._refresh_hex_label()

            PointPicker(
                self.root,
                on_done=_done,
                instruction="(Opsiyonel) Renk penceresini açan butona (Paint / Roblox yuvarlak) tıklayın • İptal: ESC",
            )

        self._with_hidden_root(_launch)

    def pick_hex_confirm(self) -> None:
        def _launch():
            def _done(pt, _rgb):
                self._restore_root()
                if pt:
                    self.hex_confirm_xy = pt
                    self._refresh_hex_label()

            PointPicker(
                self.root,
                on_done=_done,
                instruction="(Opsiyonel) Pencereyi onaylayan/kapatan butona (Tamam / X) tıklayın • İptal: ESC",
            )

        self._with_hidden_root(_launch)

    def clear_hex_points(self) -> None:
        self.hex_open_xy = None
        self.hex_box_xy = None
        self.hex_confirm_xy = None
        self._refresh_hex_label()

    def test_hex_selection(self) -> None:
        """Test HEX color entry by switching target app's active color to bright red (#E63946)."""
        if self.hex_box_xy is None:
            messagebox.showwarning("HEX Test", "Önce '2. HEX Kutusu' noktasını seçin.")
            return
        if self.hex_open_xy is not None and self.hex_confirm_xy is None:
            ok = messagebox.askyesno(
                "Kapat/Onay Butonu Seçilmedi",
                "MS Paint veya Roblox açılır renk penceresinde '1. Pencere Aç' kullandıysanız '3. Onay / Kapat (X/Tamam)' butonunu da seçmeniz gerekir.\n\nYine de test edilsin mi?",
            )
            if not ok:
                return

        # Snapshot Tk variables on the main thread before launching worker thread
        box_xy = self.hex_box_xy
        open_xy = self.hex_open_xy
        cfm_xy = self.hex_confirm_xy
        inc_hash = bool(self.hex_hash_var.get())
        rblx = bool(self.roblox_mode_var.get())

        def _run_test():
            def _worker():
                aborted = False
                try:
                    time.sleep(0.4)
                    ok_run = select_hex_color(
                        "#E63946",
                        hex_box_xy=box_xy,
                        open_picker_xy=open_xy,
                        confirm_xy=cfm_xy,
                        include_hash=inc_hash,
                        step_delay=0.10 if rblx else 0.08,
                        roblox_mode=rblx,
                        check_abort=lambda: is_key_pressed(VK_ESCAPE),
                    )
                    aborted = not ok_run
                finally:
                    msg = (
                        "HEX testi ESC ile iptal edildi."
                        if aborted
                        else "HEX testi bitti (#E63946 kırmızı seçilmiş olmalı)."
                    )
                    self.ui_queue.put(("test_done", msg))

            threading.Thread(target=_worker, daemon=True).start()

        self._with_hidden_root(_run_test)

    def _refresh_hex_label(self) -> None:
        parts = []
        if self.hex_box_xy:
            parts.append(f"HEX Kutusu: {self.hex_box_xy}")
        else:
            parts.append("HEX Kutusu: Seçilmedi")
        if self.hex_open_xy:
            parts.append(f"Aç: {self.hex_open_xy}")
        if self.hex_confirm_xy:
            parts.append(f"Onay: {self.hex_confirm_xy}")
        self.lbl_hex_info.configure(
            text=" | ".join(parts),
            fg="#34d399" if self.hex_box_xy else FG_MUTED,
        )

    # --- Color Wheel Calibration (Roblox Wheel + Brightness Bar) ---
    def pick_wheel_rect(self) -> None:
        def _launch():
            def _done(rect, shot, vx, vy):
                self._restore_root()
                if rect:
                    self.wheel_rect = rect
                    self.wheel_samples = sample_color_wheel(shot, vx, vy, rect, grid_n=34)
                    self._refresh_wheel_label()

            RegionSelector(
                self.root,
                on_done=_done,
                instruction="Sarı daireyi Roblox RENK ÇEMBERİNİN tam içine oturtacak şekilde sürükleyin • İptal: ESC",
                circle_preview=True,
            )

        self._with_hidden_root(_launch)

    def pick_val_bar_rect(self) -> None:
        def _launch():
            def _done(rect, shot, vx, vy):
                self._restore_root()
                if rect:
                    self.val_bar_rect = rect
                    self.val_top_bright = detect_value_bar_top_bright(shot, vx, vy, rect)
                    self._refresh_wheel_label()

            RegionSelector(
                self.root,
                on_done=_done,
                instruction="Sağdaki dikey PARLAKLIK (siyah-beyaz) çubuğunun tamamını yukarıdan aşağı seçin • İptal: ESC",
            )

        self._with_hidden_root(_launch)

    def clear_wheel_calibration(self) -> None:
        self.wheel_rect = None
        self.wheel_samples = []
        self.val_bar_rect = None
        self.val_top_bright = True
        self._refresh_wheel_label()

    def flip_val_bar_direction(self) -> None:
        self.val_top_bright = not self.val_top_bright
        self._refresh_wheel_label()

    def _refresh_wheel_label(self) -> None:
        w_txt = f"Çember: {len(self.wheel_samples)} nokta ✓" if self.wheel_samples else "Çember: Seçilmedi"
        if self.val_bar_rect:
            dir_txt = "Üst=Açık" if self.val_top_bright else "Alt=Açık"
            v_txt = f"Parlaklık: Hazır ({dir_txt}) ✓"
        else:
            v_txt = "Parlaklık Çubuğu: Seçilmedi"
        ready = bool(self.wheel_samples and self.val_bar_rect)
        self.lbl_wheel_info.configure(
            text=f"{w_txt}  |  {v_txt}",
            fg="#34d399" if ready else ("#fbbf24" if self.wheel_samples else FG_MUTED),
        )

    def test_wheel_selection(self) -> None:
        """Test color wheel + brightness bar by picking Bright Red then Dark Navy."""
        if not self.wheel_samples:
            messagebox.showwarning("Renk Tekerleği Test", "Önce '1. Renk Çemberini Seç' ile renk çemberini seçin.")
            return

        samples_copy = list(self.wheel_samples)
        wheel_rect_copy = self.wheel_rect
        val_rect_copy = self.val_bar_rect
        top_bright = self.val_top_bright

        def _run_test():
            def _worker():
                w1 = w2 = None
                try:
                    time.sleep(0.45)
                    # Test 1: Bright Yellow (#FFD84D)
                    w1, v1 = map_rgb_to_wheel_and_bar(
                        (255, 216, 77), samples_copy, val_rect_copy, top_bright, wheel_rect=wheel_rect_copy
                    )
                    select_wheel_color(w1, v1, step_delay=0.08)
                    time.sleep(0.85)
                    # Test 2: Bright Blue (#1E88E5)
                    w2, v2 = map_rgb_to_wheel_and_bar(
                        (30, 136, 229), samples_copy, val_rect_copy, top_bright, wheel_rect=wheel_rect_copy
                    )
                    select_wheel_color(w2, v2, step_delay=0.08)
                    time.sleep(0.45)
                finally:
                    self.ui_queue.put(
                        (
                            "test_done",
                            f"Tekerlek testi bitti: Sarı→{w1}, Mavi→{w2}. Oyunda renk önce SARI sonra MAVİ olduysa kalibrasyon tamamdır!",
                        )
                    )

            threading.Thread(target=_worker, daemon=True).start()

        self._with_hidden_root(_run_test)

    # --- Brush Size Slider Calibration (for Thick -> Thin AI Painting) ---
    def pick_brush_bar_rect(self) -> None:
        def _launch():
            def _done(rect, _shot, _vx, _vy):
                self._restore_root()
                if rect:
                    self.brush_bar_rect = rect
                    self.brush_lut = []
                    self._refresh_brush_label()

            RegionSelector(
                self.root,
                on_done=_done,
                instruction="Roblox/Paint FIRÇA BOYUTU (Brush / Boyut) kaydırıcı çubuğunu baştan sona seçin • İptal: ESC",
            )

        self._with_hidden_root(_launch)

    def clear_brush_bar(self) -> None:
        self.brush_bar_rect = None
        self.brush_high_end = True
        self.brush_lut = []
        self._refresh_brush_label()

    def flip_brush_bar_direction(self) -> None:
        self.brush_high_end = not self.brush_high_end
        self.brush_lut = []
        self._refresh_brush_label()

    def select_opacity_bar(self) -> None:
        def _done(rect: Optional[Tuple[int, int, int, int]], _shot=None, _vx: int = 0, _vy: int = 0) -> None:
            self._restore_root()
            if rect:
                self.opacity_bar_rect = rect
                self.opacity_high_end = True
                self._refresh_gallery_cal_label()
                self.lbl_status.configure(
                    text=f"💧 Opaklık çubuğu seçildi ({rect[2]}×{rect[3]} px) — Galeri Pro yarı saydam geçişe hazır!",
                    fg="#2dd4bf",
                )

        def _launch() -> None:
            RegionSelector(
                self.root,
                on_done=_done,
                instruction="Roblox OPAKLIK ('Opaklık %0–%100') kaydırıcı çubuğunu baştan sona seçin • İptal: ESC",
            )

        self._with_hidden_root(_launch)

    def flip_opacity_bar_direction(self) -> None:
        self.opacity_high_end = not self.opacity_high_end
        self._refresh_gallery_cal_label()

    def pick_smudge_tool(self) -> None:
        def _done(pt: Optional[Tuple[int, int]], _rgb=None) -> None:
            self._restore_root()
            if pt:
                self.smudge_xy = pt
                self._refresh_gallery_cal_label()
                self.lbl_status.configure(text=f"👆 Leke (Smudge) butonu seçildi: {pt}", fg="#2dd4bf")

        def _launch() -> None:
            PointPicker(
                self.root,
                on_done=_done,
                instruction="Roblox LEKE (L — Smudge/Yayma) butonuna tıklayın • İptal: ESC",
            )

        self._with_hidden_root(_launch)

    def pick_lasso_tool(self) -> None:
        def _done(pt: Optional[Tuple[int, int]], _rgb=None) -> None:
            self._restore_root()
            if pt:
                self.lasso_tool_xy = pt
                self._refresh_gallery_cal_label()
                self.lbl_status.configure(text=f"🪄 Lasso aracı butonu seçildi: {pt}", fg="#2dd4bf")

        def _launch() -> None:
            PointPicker(
                self.root,
                on_done=_done,
                instruction="Roblox LASSO (Serbest Alan Dolgu) aracına tıklayın • İptal: ESC",
            )

        self._with_hidden_root(_launch)

    def pick_brush_tool(self) -> None:
        def _done(pt: Optional[Tuple[int, int]], _rgb=None) -> None:
            self._restore_root()
            if pt:
                self.brush_tool_xy = pt
                self._refresh_gallery_cal_label()
                self.lbl_status.configure(text=f"🖌️ Fırça aracı butonu seçildi: {pt}", fg="#2dd4bf")

        def _launch() -> None:
            PointPicker(
                self.root,
                on_done=_done,
                instruction="Roblox FIRÇA (B) aracına tıklayın (Lasso/Smudge sonrası geri dönmek için) • İptal: ESC",
            )

        self._with_hidden_root(_launch)

    def _refresh_gallery_cal_label(self) -> None:
        if not hasattr(self, "lbl_gallery_cal"):
            return
        if self.opacity_bar_rect:
            _, _, ow, oh = self.opacity_bar_rect
            d_txt = ("Sağ=%100" if self.opacity_high_end else "Sol=%100") if ow >= oh else ("Üst=%100" if self.opacity_high_end else "Alt=%100")
            op_txt = f"Opaklık: Hazır ({d_txt}) ✓"
        else:
            op_txt = "Opaklık: Yok"
        if self.lasso_tool_xy and self.brush_tool_xy:
            ls_txt = "Lasso: Hazır ✓" if self.gallery_lasso_var.get() else "Lasso: Kalibre (Kapalı)"
        elif self.gallery_lasso_var.get():
            ls_txt = "Lasso: Lasso+Fırça seçin!"
        else:
            ls_txt = "Lasso: Kapalı"
        if self.smudge_xy and self.brush_tool_xy:
            sm_txt = "Leke: Hazır ✓" if self.gallery_smudge_var.get() else "Leke: Kalibre"
        elif self.gallery_smudge_var.get():
            sm_txt = "Leke: Leke+Fırça seçin!"
        else:
            sm_txt = "Leke: Kapalı"
        need_warn = (self.gallery_lasso_var.get() and not (self.lasso_tool_xy and self.brush_tool_xy)) or (
            self.gallery_smudge_var.get() and not (self.smudge_xy and self.brush_tool_xy)
        )
        self.lbl_gallery_cal.configure(
            text=f"{op_txt}  •  {ls_txt}  •  {sm_txt}",
            fg="#fbbf24" if need_warn else ("#34d399" if (self.opacity_bar_rect or self.lasso_tool_xy) else "#5eead4"),
        )

    def _refresh_brush_label(self) -> None:
        if self.brush_bar_rect:
            _, _, bw, bh = self.brush_bar_rect
            if bw >= bh:
                d_txt = "Sağ=Kalın" if self.brush_high_end else "Sol=Kalın"
            else:
                d_txt = "Üst=Kalın" if self.brush_high_end else "Alt=Kalın"
            if self.brush_lut:
                p_min = min(p for _, p in self.brush_lut)
                p_max = max(p for _, p in self.brush_lut)
                lut_txt = f" • 🎯 Ölçüldü ({p_min:.0f}–{p_max:.0f}px)"
            else:
                lut_txt = ""
            self.lbl_brush_info.configure(
                text=f"Fırça Çubuğu: Hazır ({bw}×{bh}px • {d_txt}{lut_txt}) ✓",
                fg="#34d399",
            )
        else:
            self.lbl_brush_info.configure(
                text="Fırça Çubuğu (Tüm Modlar): Seçilmedi (Otomatik 1px/4px/AI için seçin)",
                fg="#c4b5fd",
            )

    @staticmethod
    def _park_cursor_off_canvas(
        rblx: bool,
        settle_rblx: float = 0.065,
        settle_paint: float = 0.055,
    ) -> None:
        """Move cursor to top-left corner of desktop so canvas hover rings & tooltips never pollute screen captures."""
        vx_p, vy_p, _, _ = get_virtual_screen_rect()
        move_mouse(vx_p + 2, vy_p + 2)
        if rblx:
            time.sleep(0.015)
            move_mouse_relative(1, 0)
            time.sleep(0.008)
            move_mouse_relative(-1, 0)
            if settle_rblx > 0.0:
                time.sleep(settle_rblx)
        elif settle_paint > 0.0:
            time.sleep(settle_paint)

    @staticmethod
    def _probe_brush_dot_and_undo(
        bar_rect: Tuple[int, int, int, int],
        canvas_rect: Tuple[int, int, int, int],
        lvl: float,
        high_end: bool,
        rblx: bool,
        before_np: np.ndarray,
        undo_hint: str = "ctrl_z",
        check_abort=None,
        skip_slider: bool = False,
    ) -> Tuple[float, bool, str]:
        """
        Optionally move brush slider to `lvl`, paint one crisp 6-px horizontal micro-dash at
        canvas center, measure its EXACT vertical painted thickness (true brush diameter in screen px!)
        inside a tight centered ROI, then cleanly undo (auto-detects Ctrl+Z vs bare Z for Roblox!).
        Returns (measured_px, undo_succeeded, working_undo_mode).
        """
        cx, cy, cw, ch = canvas_rect
        mid_x = cx + cw // 2
        mid_y = cy + ch // 2

        if not skip_slider:
            if not select_brush_size(
                bar_rect,
                level=lvl,
                high_at_end=high_end,
                step_delay=0.08 if rblx else 0.06,
                roblox_mode=rblx,
                check_abort=check_abort,
            ):
                return 0.0, False, undo_hint

        # Draw a crisp 8-px horizontal micro-dash so EVERY app (Paint, browsers, Roblox even at 1-2px)
        # registers a real stroke; its vertical height `sh` equals the EXACT true brush diameter in screen px!
        x_start = max(cx + 2, mid_x - 4)
        x_end = min(cx + cw - 3, mid_x + 4)
        if rblx:
            if not hover_settle_on_canvas((x_start, mid_y), check_abort=check_abort):
                return 0.0, False, undo_hint
        else:
            move_mouse(x_start, mid_y)
            time.sleep(0.025)

        mouse_down()
        try:
            time.sleep(0.030 if rblx else 0.020)
            move_mouse(mid_x, mid_y)
            time.sleep(0.020 if rblx else 0.016)
            move_mouse(x_end, mid_y)
            if rblx:
                time.sleep(0.012)
                move_mouse_relative(1, 0)
                time.sleep(0.008)
                move_mouse_relative(-1, 0)
            time.sleep(0.028 if rblx else 0.018)
        finally:
            mouse_up()
        if rblx:
            time.sleep(0.025)
            move_mouse_relative(1, 0)
            time.sleep(0.008)
            move_mouse_relative(-1, 0)
            time.sleep(0.035)
        else:
            time.sleep(0.045)

        # Park cursor at top-left of desktop (NEVER over Paint's slider tooltip or canvas hover ring!)
        AutoPainterApp._park_cursor_off_canvas(rblx, settle_rblx=0.065, settle_paint=0.075)

        shot1, vx1, vy1, _, _ = capture_virtual_screen()
        ax0, ay0 = max(0, cx - vx1), max(0, cy - vy1)
        after_np = np.array(shot1.crop((ax0, ay0, ax0 + cw, ay0 + ch)), dtype=np.int16)

        # Compare strictly inside a tight centered ROI so tooltips / HUD edges never pollute diffs!
        roi_r = max(24, min(160, cw // 2, ch // 2))
        lcx, lcy = cw // 2, ch // 2
        ry0, ry1 = max(0, lcy - roi_r), min(ch, lcy + roi_r)
        rx0, rx1 = max(0, lcx - roi_r), min(cw, lcx + roi_r)

        best_d = 0.0
        dot_area = 0
        dot_area_raw = 0
        peak_diff = 0.0
        base_thr = 16 if rblx else 22
        if after_np.shape == before_np.shape and ry1 > ry0 and rx1 > rx0:
            b_roi = before_np[ry0:ry1, rx0:rx1]
            a_roi = after_np[ry0:ry1, rx0:rx1]
            abs_diff = np.max(np.abs(a_roi - b_roi), axis=2)
            dot_area_raw = int(np.sum(abs_diff > base_thr))
            peak_diff = float(np.max(abs_diff)) if abs_diff.size else 0.0
            # Measure true opaque core diameter (FWHM ~45% of peak contrast) so anti-aliased 6% fringes
            # on Roblox/Canvas soft brushes NEVER inflate a 13px brush into a false 17-18px reading!
            core_thr = max(base_thr, int(round(peak_diff * 0.45))) if peak_diff >= 45.0 else base_thr
            diff = (abs_diff > core_thr).astype(np.uint8)
            dot_area = int(np.sum(diff))
            if dot_area == 0 and core_thr > base_thr:
                diff = (abs_diff > base_thr).astype(np.uint8)
                dot_area = int(np.sum(diff))
            n_l, _lbls, stats, _ = cv2.connectedComponentsWithStats(diff, connectivity=8)
            rlcx, rlcy = lcx - rx0, lcy - ry0
            if n_l > 1:
                best_dist = float("inf")
                for cid in range(1, n_l):
                    area = int(stats[cid, cv2.CC_STAT_AREA])
                    if area < 1:
                        continue
                    sx = int(stats[cid, cv2.CC_STAT_LEFT])
                    sy = int(stats[cid, cv2.CC_STAT_TOP])
                    sw = int(stats[cid, cv2.CC_STAT_WIDTH])
                    sh = int(stats[cid, cv2.CC_STAT_HEIGHT])
                    ccx = sx + sw * 0.5
                    ccy = sy + sh * 0.5
                    d2 = (ccx - rlcx) ** 2 + (ccy - rlcy) ** 2
                    if d2 < best_dist and d2 < (roi_r * 0.85) ** 2:
                        best_dist = d2
                        best_d = float(sh)

        # Smart cross-app Undo:
        #   - Desktop / MS Paint / browsers (rblx=False): ONLY Ctrl+Z (NEVER bare 'Z' — bare 'Z' selects
        #     the Magnifier/Zoom tool in Windows 11 Paint & Photoshop!).
        #   - Roblox (rblx=True): try preferred key first, fallback between Ctrl+Z (Free Draw) and bare Z (Speed Draw).
        undo_ok = True
        working_mode = undo_hint
        if (max(dot_area, dot_area_raw) > 0 or peak_diff >= 8.0) and after_np.shape == before_np.shape and ry1 > ry0 and rx1 > rx0:
            if rblx:
                order: Tuple[str, ...] = ("z", "ctrl_z") if undo_hint == "z" else ("ctrl_z", "z")
            else:
                order = ("ctrl_z",)
            undo_ok = False
            b_roi = before_np[ry0:ry1, rx0:rx1]
            for u_mode in order:
                if u_mode == "ctrl_z":
                    press_ctrl_combo(VK_Z, hold_s=0.045 if rblx else 0.020)
                else:
                    press_key(VK_Z, hold_s=0.045)
                for wait_s in (0.22, 0.20):
                    time.sleep(wait_s)
                    shot_u, vxu, vyu, _, _ = capture_virtual_screen()
                    ux0, uy0 = max(0, cx - vxu), max(0, cy - vyu)
                    undo_np = np.array(shot_u.crop((ux0, uy0, ux0 + cw, uy0 + ch)), dtype=np.int16)
                    if undo_np.shape == before_np.shape:
                        u_roi = undo_np[ry0:ry1, rx0:rx1]
                        rem_area = int(np.sum(np.max(np.abs(u_roi - b_roi), axis=2) > 22))
                        if rem_area <= max(3, int(max(dot_area, dot_area_raw) * 0.25)):
                            undo_ok = True
                            working_mode = u_mode
                            break
                if undo_ok:
                    break

        return round(best_d, 1), undo_ok, working_mode

    def auto_measure_brush_bar(self) -> None:
        """
        Empirically measure the REAL pixel diameter of Paint/Roblox's brush slider at 7 positions
        by drawing a tiny temporary micro-dash at canvas center, measuring its pixel thickness, and undoing cleanly!
        """
        if not self.brush_bar_rect:
            messagebox.showwarning("Fırça Çubuğu Yok", "Önce '🖌️ Çubuk Seç' ile fırça boyutu kaydırıcısını seçin.")
            return
        if not self.canvas_rect:
            messagebox.showwarning("Tuval Seçilmedi", "Önce 'Ekrandan Tuval Alanı Seç' ile çizim tuvalini seçin.")
            return
        ok = messagebox.askokcancel(
            "Otomatik Fırça Ölçümü (4 sn)",
            "1) Paint veya Roblox'ta tuvalin ortası BOŞ (beyaz) ve seçili renk KOYU (ör. Siyah) olsun.\n"
            "2) Program 7 farklı seviyede 1'er mini çizgi atıp gerçek piksel kalınlığını ölçecek ve Ctrl+Z / Z ile geri silecek.\n\n"
            "Başlatılsın mı?",
        )
        if not ok:
            return

        bar_rect = self.brush_bar_rect
        canvas_rect = self.canvas_rect
        high_end = self.brush_high_end
        preset = SPEED_PRESETS.get(self.speed_preset_var.get(), SPEED_PRESETS["normal"])
        rblx = bool(self.roblox_mode_var.get()) or bool(preset.get("roblox", False))

        def _run_measure():
            def _worker():
                measured: List[Tuple[float, float]] = []
                cx, cy, cw, ch = canvas_rect
                test_levels = [0.0, 0.08, 0.18, 0.32, 0.48, 0.68, 0.88]
                undo_mode = "ctrl_z"
                try:
                    time.sleep(0.45)
                    rblx_eff = rblx or ("roblox" in get_foreground_window_title().lower())
                    self._park_cursor_off_canvas(rblx_eff, settle_rblx=0.070, settle_paint=0.070)
                    shot0, vx, vy, _, _ = capture_virtual_screen()
                    bx0, by0 = max(0, cx - vx), max(0, cy - vy)
                    before_np = np.array(shot0.crop((bx0, by0, bx0 + cw, by0 + ch)), dtype=np.int16)

                    for lvl in test_levels:
                        if is_key_pressed(VK_ESCAPE):
                            break
                        px_d, undo_ok, undo_mode = self._probe_brush_dot_and_undo(
                            bar_rect,
                            canvas_rect,
                            lvl=lvl,
                            high_end=high_end,
                            rblx=rblx_eff,
                            before_np=before_np,
                            undo_hint=undo_mode,
                            check_abort=lambda: is_key_pressed(VK_ESCAPE),
                        )
                        if px_d >= 1.0:
                            measured.append((lvl, px_d))
                        if not undo_ok:
                            # Stop safely if this game doesn't support keyboard Undo (Ctrl+Z or Z)
                            break
                finally:
                    self.ui_queue.put(("brush_lut_done", measured))

            threading.Thread(target=_worker, daemon=True).start()

        self._with_hidden_root(_run_measure)

    def test_brush_bar(self) -> None:
        if not self.brush_bar_rect:
            messagebox.showwarning("Fırça Çubuğu Test", "Önce '🖌️ Çubuk Seç' ile fırça boyutu kaydırıcısını seçin.")
            return
        bar_rect = self.brush_bar_rect
        high_end = self.brush_high_end
        preset = SPEED_PRESETS.get(self.speed_preset_var.get(), SPEED_PRESETS["normal"])
        rblx = bool(self.roblox_mode_var.get()) or bool(preset.get("roblox", False))
        max_px = max(10, int(self.brush_max_px_var.get()))
        lut_copy = list(self.brush_lut)
        lvl_30 = map_brush_px_to_level(30.0, brush_max_px=max_px, brush_lut=lut_copy, nonlinear_paint=not rblx)
        lvl_4 = map_brush_px_to_level(4.0, brush_max_px=max_px, brush_lut=lut_copy, nonlinear_paint=not rblx)

        def _run_test():
            def _worker():
                try:
                    time.sleep(0.40)
                    select_brush_size(bar_rect, level=lvl_30, high_at_end=high_end, step_delay=0.10, roblox_mode=rblx)
                    time.sleep(0.85)
                    select_brush_size(bar_rect, level=lvl_4, high_at_end=high_end, step_delay=0.10, roblox_mode=rblx)
                    time.sleep(0.40)
                finally:
                    mode_tag = "Otomatik Ölçüm LUT" if lut_copy else f"Maks={max_px}px"
                    self.ui_queue.put(
                        (
                            "test_done",
                            f"Fırça testi ({mode_tag}): Önce ~30 px (%{lvl_30*100:.0f}), sonra ~4 px (%{lvl_4*100:.0f}) seçilmiş olmalı!",
                        )
                    )

            threading.Thread(target=_worker, daemon=True).start()

        self._with_hidden_root(_run_test)

    # --- Profiles ---
    def _refresh_profile_list(self) -> None:
        names = list_profiles()
        self.profile_combo["values"] = names
        if names and not self.profile_var.get():
            self.profile_var.set(names[0])

    def on_save_profile(self) -> None:
        name = simpledialog.askstring(
            "Profili Kaydet",
            "Profil adı girin (ör. MS Paint, Roblox Free Draw, Starving Artists):",
            initialvalue=self.profile_var.get() or "MS Paint",
            parent=self.root,
        )
        if not name or not name.strip():
            return
        prof = CalibrationProfile(
            name=name.strip(),
            canvas_rect=self.canvas_rect,
            palette=self.palette,
            hex_open_xy=self.hex_open_xy,
            hex_box_xy=self.hex_box_xy,
            hex_confirm_xy=self.hex_confirm_xy,
            hex_include_hash=bool(self.hex_hash_var.get()),
            wheel_rect=self.wheel_rect,
            wheel_samples=self.wheel_samples,
            val_bar_rect=self.val_bar_rect,
            val_top_bright=self.val_top_bright,
            brush_bar_rect=self.brush_bar_rect,
            brush_high_end=self.brush_high_end,
            brush_max_px=int(self.brush_max_px_var.get()),
            brush_lut=list(self.brush_lut),
            auto_verify_brush=bool(self.auto_verify_brush_var.get()),
            opacity_bar_rect=self.opacity_bar_rect,
            opacity_high_end=self.opacity_high_end,
            smudge_xy=self.smudge_xy,
            brush_tool_xy=self.brush_tool_xy,
            lasso_tool_xy=self.lasso_tool_xy,
            roblox_mode=bool(self.roblox_mode_var.get()),
            speed_preset=self.speed_preset_var.get(),
            brush_step=int(self.brush_step_var.get()),
            num_colors=int(self.num_colors_var.get()),
            no_white_color=bool(self.no_white_var.get()),
            add_outline=bool(self.add_outline_var.get()),
            smooth_edges=bool(self.smooth_edges_var.get()),
            artist_mode=bool(self.artist_mode_var.get()),
            fast_smart_mode=bool(self.fast_smart_var.get()),
            hd_detail_pass=bool(self.hd_detail_var.get()),
            ai_mode=bool(self.ai_mode_var.get()),
            ai_quality=self.ai_quality_var.get(),
            master_mode=bool(self.master_mode_var.get()),
            master_expert=self.master_expert_var.get(),
            master_style=self.master_style_var.get(),
            master_sketch=bool(self.master_sketch_var.get()),
            gallery_mode=bool(self.gallery_mode_var.get()),
            gallery_style=self.gallery_style_var.get(),
            use_opacity_glaze=bool(self.gallery_opacity_var.get()),
            use_smudge_blend=bool(self.gallery_smudge_var.get()),
            use_lasso_fill=bool(self.gallery_lasso_var.get()),
            fit_mode=self.fit_mode_var.get(),
            pixel_grid_mode=bool(self.pixel_grid_var.get()),
            grid_cols=int(self.grid_cols_var.get()),
            grid_rows=int(self.grid_rows_var.get()),
        )
        save_profile(prof)
        self.profile_var.set(prof.name)
        self._refresh_profile_list()
        self.lbl_status.configure(text=f"Profil kaydedildi: {prof.name}")

    def on_load_profile(self) -> None:
        name = self.profile_var.get()
        if not name:
            messagebox.showinfo("Profil", "Yüklenecek kayıtlı profil bulunamadı.")
            return
        prof = load_profile(name)
        if not prof:
            messagebox.showerror("Profil", f"'{name}' profili okunamadı.")
            return
        self._cancel_background_jobs(cancel_opt=True, cancel_ai=True)
        self._suppress_preview_events = True
        try:
            self.canvas_rect = prof.canvas_rect
            self.palette = prof.palette
            self.hex_open_xy = prof.hex_open_xy
            self.hex_box_xy = prof.hex_box_xy
            self.hex_confirm_xy = prof.hex_confirm_xy
            self.hex_hash_var.set(prof.hex_include_hash)
            self.wheel_rect = prof.wheel_rect
            self.wheel_samples = prof.wheel_samples
            self.val_bar_rect = prof.val_bar_rect
            self.val_top_bright = prof.val_top_bright
            self.brush_bar_rect = prof.brush_bar_rect
            self.brush_high_end = prof.brush_high_end
            self.brush_max_px_var.set(prof.brush_max_px)
            self.brush_lut = list(prof.brush_lut)
            self.auto_verify_brush_var.set(prof.auto_verify_brush)
            self.opacity_bar_rect = prof.opacity_bar_rect
            self.opacity_high_end = prof.opacity_high_end
            self.smudge_xy = prof.smudge_xy
            self.brush_tool_xy = prof.brush_tool_xy
            self.lasso_tool_xy = prof.lasso_tool_xy
            self.roblox_mode_var.set(prof.roblox_mode)
            self.speed_preset_var.set(prof.speed_preset)
            keys = list(SPEED_PRESETS.keys())
            if prof.speed_preset in keys:
                self.speed_combo.current(keys.index(prof.speed_preset))
            self.brush_step_var.set(prof.brush_step)
            self.num_colors_var.set(prof.num_colors)
            self.no_white_var.set(prof.no_white_color)
            self.add_outline_var.set(prof.add_outline)
            self.smooth_edges_var.set(prof.smooth_edges)
            self.artist_mode_var.set(prof.artist_mode)
            self.fast_smart_var.set(prof.fast_smart_mode)
            self.hd_detail_var.set(prof.hd_detail_pass)
            self.ai_mode_var.set(prof.ai_mode and is_torch_available())
            self.ai_quality_var.set(prof.ai_quality)
            ai_keys = list(AI_QUALITY_PRESETS.keys())
            if prof.ai_quality in ai_keys:
                self.ai_quality_combo.current(ai_keys.index(prof.ai_quality))
            self.master_mode_var.set(prof.master_mode and is_torch_available() and not self.ai_mode_var.get())
            m_exp_keys = [k for k, _lbl in MASTER_EXPERT_OPTIONS]
            m_exp = prof.master_expert if prof.master_expert in m_exp_keys else "auto"
            self.master_expert_var.set(m_exp)
            self.master_expert_combo.current(m_exp_keys.index(m_exp))
            m_st_keys = [k for k, _lbl in MASTER_STYLE_OPTIONS]
            m_st = prof.master_style if prof.master_style in m_st_keys else "classic"
            self.master_style_var.set(m_st)
            self.master_style_combo.current(m_st_keys.index(m_st))
            self.master_sketch_var.set(bool(prof.master_sketch))
            self.gallery_mode_var.set(
                bool(prof.gallery_mode) and not self.ai_mode_var.get() and not self.master_mode_var.get()
            )
            g_st_keys = [k for k, _lbl in GALLERY_STYLE_OPTIONS]
            g_st = prof.gallery_style if prof.gallery_style in g_st_keys else "auto"
            self.gallery_style_var.set(g_st)
            if hasattr(self, "gallery_style_combo"):
                self.gallery_style_combo.current(g_st_keys.index(g_st))
            self.gallery_opacity_var.set(bool(prof.use_opacity_glaze))
            self.gallery_smudge_var.set(bool(prof.use_smudge_blend))
            self.gallery_lasso_var.set(bool(prof.use_lasso_fill))
            fit_keys = [k for k, _lbl in FIT_MODE_OPTIONS]
            fit_m = prof.fit_mode if prof.fit_mode in fit_keys else "fit"
            self.fit_mode_var.set(fit_m)
            self.keep_aspect_var.set(fit_m != "stretch")
            self.fit_mode_combo.current(fit_keys.index(fit_m))
            self.pixel_grid_var.set(prof.pixel_grid_mode)
            self.grid_cols_var.set(prof.grid_cols)
            self.grid_rows_var.set(prof.grid_rows)
            self.root.update_idletasks()
        finally:
            self._suppress_preview_events = False

        if self.canvas_rect:
            r = self.canvas_rect
            self.lbl_canvas_info.configure(text=f"Tuval: ({r[0]}, {r[1]})  •  {r[2]} × {r[3]} px", fg="#34d399")
        else:
            self.lbl_canvas_info.configure(text="Seçilmedi — Önizleme için 800×700 varsayılan kullanılır.", fg=FG_MUTED)
        self._refresh_palette_bar()
        self._refresh_hex_label()
        self._refresh_wheel_label()
        self._refresh_brush_label()
        self._refresh_gallery_cal_label()
        self._cpu_plan_key = None
        self._ai_plan_key = None
        self._eff_img_cache_key = None
        self._eff_img_cache = None
        self._refresh_orig_disp()
        self.schedule_preview(immediate=True)
        self.lbl_status.configure(text=f"Profil yüklendi: {prof.name}")

    # --- Preview Engine ---
    def schedule_preview(self, immediate: bool = False) -> None:
        if self._suppress_preview_events:
            return
        # Any manual UI edit cancels stale in-flight auto-optimize so user intent always wins!
        self._cancel_background_jobs(cancel_opt=True, cancel_ai=False)
        self._cpu_plan_key = None
        if self._preview_job:
            try:
                self.root.after_cancel(self._preview_job)
            except Exception:
                pass
            self._preview_job = None
        if immediate:
            self._build_preview()
        else:
            delay_ms = 520 if self._is_gpu_mode_active() else 140
            self._preview_job = self.root.after(delay_ms, self._build_preview)

    def _palette_signature(self) -> tuple:
        return tuple((s.x, s.y, s.rgb) for s in self.palette)

    def _current_cpu_key(self, rect: Tuple[int, int, int, int]) -> tuple:
        return (
            id(self.source_image),
            rect,
            self.mode_var.get(),
            self.outline_style_var.get(),
            int(self.detail_var.get()),
            round(float(self.simplify_var.get()), 2),
            int(self.num_colors_var.get()),
            int(self.brush_step_var.get()),
            bool(self.smooth_edges_var.get()),
            bool(self.dither_var.get()),
            bool(self.skip_white_var.get()),
            bool(self.no_white_var.get()),
            bool(self.add_outline_var.get()),
            bool(self.keep_aspect_var.get()),
            self.fit_mode_var.get(),
            bool(self.artist_mode_var.get()),
            bool(self.fast_smart_var.get()),
            bool(self.hd_detail_var.get()),
            bool(self.pixel_grid_var.get()),
            int(self.grid_cols_var.get()),
            int(self.grid_rows_var.get()),
            self.speed_preset_var.get(),
            bool(self.roblox_mode_var.get()),
            bool(self.no_1px_roblox_var.get()),
            self._palette_signature(),
        )

    def _current_ai_key(self, rect: Tuple[int, int, int, int]) -> tuple:
        return (
            id(self.source_image),
            rect,
            self.mode_var.get(),
            int(self.num_colors_var.get()),
            int(self.brush_step_var.get()),
            bool(self.skip_white_var.get()),
            bool(self.no_white_var.get()),
            bool(self.add_outline_var.get()),
            bool(self.keep_aspect_var.get()),
            self.fit_mode_var.get(),
            self.ai_quality_var.get(),
            bool(self.ai_multi_brush_var.get()),
            bool(self.master_mode_var.get()),
            self.master_expert_var.get(),
            self.master_style_var.get(),
            bool(self.master_sketch_var.get()),
            bool(self.gallery_mode_var.get()),
            self.gallery_style_var.get(),
            bool(self.gallery_opacity_var.get()),
            bool(self.gallery_smudge_var.get()),
            bool(self.gallery_lasso_var.get()),
            bool(self.roblox_mode_var.get()),
            bool(self.no_1px_roblox_var.get()),
            self._palette_signature(),
        )

    def _start_ai_plan_async(self, status_override: Optional[str] = None) -> None:
        if self.is_drawing or self.source_image is None:
            return
        is_gallery_req = bool(self.gallery_mode_var.get())
        if (not is_gallery_req) and not is_torch_available():
            messagebox.showwarning("PyTorch Gerekli", "AI Ressam (GPU) modu için PyTorch CUDA kurulu olmalıdır.")
            return
        mode = self.mode_var.get()
        if mode == "palette" and not self.palette:
            self.current_plan = None
            self._redraw_preview_canvases()
            self.lbl_stats.configure(
                text="Palet modunda AI önizleme için önce oyundaki renk paletini tanıtın.",
                fg="#fbbf24",
            )
            return

        self._ai_token += 1
        token = self._ai_token
        self._ai_running = True

        rect = self.canvas_rect or DEFAULT_PREVIEW_RECT
        img_copy = self._effective_source_image(rect)
        plan_key = self._current_ai_key(rect)
        palette_copy = list(self.palette)
        num_colors = int(self.num_colors_var.get())
        brush_step = int(self.brush_step_var.get())
        skip_white = bool(self.skip_white_var.get())
        no_white_color = bool(self.no_white_var.get())
        add_outline = bool(self.add_outline_var.get())
        keep_aspect = bool(self.keep_aspect_var.get())
        quality = self.ai_quality_var.get()
        multi_brush = bool(self.ai_multi_brush_var.get())
        is_master = bool(self.master_mode_var.get())
        master_expert = self.master_expert_var.get()
        master_style = self.master_style_var.get()
        master_sketch = bool(self.master_sketch_var.get())
        is_gallery = bool(self.gallery_mode_var.get())
        gallery_style = self.gallery_style_var.get()
        gallery_opacity = bool(self.gallery_opacity_var.get())
        gallery_smudge = bool(self.gallery_smudge_var.get())
        gallery_lasso = bool(self.gallery_lasso_var.get())
        pt_delay, st_delay, rblx = self._current_timings()
        is_ultra_gallery = is_gallery and (gallery_style in ("ultra_detail", "super_hybrid", "micro_detail"))
        allow_1px = True if is_ultra_gallery else (not (rblx and bool(self.no_1px_roblox_var.get())))

        # Refresh model statuses in case user dropped `.pt` models into models/
        st_txt, st_fg = get_ai_status_text()
        self.lbl_ai_status.configure(text=st_txt, fg=st_fg)
        m_txt, m_fg = get_master_status_text()
        self.lbl_master_status.configure(text=m_txt, fg=m_fg)
        self.btn_ai_run.configure(text="⏳ GPU...", state="disabled")
        self.btn_master_run.configure(text="⏳ Hesaplanıyor...", state="disabled")
        if hasattr(self, "btn_gallery_run"):
            self.btn_gallery_run.configure(text="⏳ Hesaplanıyor...", state="disabled")
        default_msg = (
            "✨ Galeri Pro pürüzsüz yarı saydam katmanları & vektör eğrileri planlıyor..."
            if is_gallery
            else (
                "👑 Usta Ressam sahneyi analiz edip insan gibi fırça darbelerini planlıyor..."
                if is_master
                else "🧠 CUDA GPU üzerinde kavisli ressam darbeleri hesaplanıyor..."
            )
        )
        status_msg = status_override or default_msg
        accent_c = "#2dd4bf" if is_gallery else ("#fbbf24" if is_master else "#c084fc")
        self.lbl_status.configure(text=status_msg, fg=accent_c)
        self.lbl_stats.configure(text=status_msg, fg=accent_c)
        # Show immediate busy banner on prev_canvas so a stale previous preview is never mistaken for the new build
        try:
            self.prev_canvas.delete("ai_busy")
            pw_c = max(120, self.prev_canvas.winfo_width())
            self.prev_canvas.create_rectangle(
                pw_c // 2 - 160, 10, pw_c // 2 + 160, 36,
                fill="#0e2a2f" if is_gallery else ("#2a1d0f" if is_master else "#1e1b4b"),
                outline="#14b8a6" if is_gallery else ("#f59e0b" if is_master else "#a855f7"),
                width=1, tags="ai_busy"
            )
            self.prev_canvas.create_text(
                pw_c // 2, 23,
                text=(
                    "⏳ Galeri Pro (Opaklık Glazing) hesaplanıyor..."
                    if is_gallery
                    else ("⏳ Usta Ressam aşama aşama planlıyor..." if is_master else "⏳ Yeni AI önizleme hesaplanıyor...")
                ),
                fill="#ccfbf1" if is_gallery else ("#fef3c7" if is_master else "#e9d5ff"),
                font=("Segoe UI", 9, "bold"), tags="ai_busy"
            )
        except Exception:
            pass

        def _worker():
            try:
                def _prog(pct: float, msg: str):
                    if token == self._ai_token:
                        self.ui_queue.put(("ai_prog", token, pct, msg))

                def _live_prev(img_snap: Image.Image):
                    if token == self._ai_token:
                        self.ui_queue.put(("ai_preview", token, img_snap))

                with self._gpu_lock:
                    if token != self._ai_token:
                        return
                    if is_gallery:
                        plan = build_gallery_pro_plan(
                            img_copy,
                            canvas_rect=rect,
                            mode=mode,
                            palette_swatches=palette_copy,
                            num_colors=num_colors,
                            brush_step=brush_step,
                            skip_white=skip_white,
                            no_white_color=no_white_color,
                            add_outline=add_outline,
                            keep_aspect=keep_aspect,
                            point_delay=pt_delay,
                            stroke_delay=st_delay,
                            roblox_mode=rblx,
                            use_multi_brush=multi_brush,
                            allow_1px=allow_1px,
                            gallery_style=gallery_style,
                            use_opacity_glaze=gallery_opacity,
                            enable_smudge=gallery_smudge,
                            enable_lasso=gallery_lasso,
                            progress_cb=_prog,
                            cancel_check=lambda: token != self._ai_token,
                            preview_cb=_live_prev,
                        )
                    elif is_master:
                        plan = build_master_artist_plan(
                            img_copy,
                            canvas_rect=rect,
                            mode=mode,
                            palette_swatches=palette_copy,
                            num_colors=num_colors,
                            brush_step=brush_step,
                            skip_white=skip_white,
                            no_white_color=no_white_color,
                            add_outline=add_outline,
                            keep_aspect=keep_aspect,
                            point_delay=pt_delay,
                            stroke_delay=st_delay,
                            roblox_mode=rblx,
                            use_multi_brush=multi_brush,
                            allow_1px=allow_1px,
                            expert_mode=master_expert,
                            style_feel=master_style,
                            include_sketch=master_sketch,
                            progress_cb=_prog,
                            cancel_check=lambda: token != self._ai_token,
                            preview_cb=_live_prev,
                        )
                    else:
                        plan = build_ai_artist_plan(
                            img_copy,
                            canvas_rect=rect,
                            mode=mode,
                            palette_swatches=palette_copy,
                            num_colors=num_colors,
                            brush_step=brush_step,
                            skip_white=skip_white,
                            no_white_color=no_white_color,
                            add_outline=add_outline,
                            keep_aspect=keep_aspect,
                            point_delay=pt_delay,
                            stroke_delay=st_delay,
                            roblox_mode=rblx,
                            quality=quality,
                            use_multi_brush=multi_brush,
                            allow_1px=allow_1px,
                            progress_cb=_prog,
                            cancel_check=lambda: token != self._ai_token,
                            preview_cb=_live_prev,
                        )
                if token == self._ai_token:
                    self.ui_queue.put(("ai_done", token, plan, rect, plan_key))
            except Exception as exc:
                self.ui_queue.put(("ai_err", token, str(exc)))

        threading.Thread(target=_worker, daemon=True).start()

    def _schedule_canvas_redraw(self) -> None:
        if self._resize_job:
            try:
                self.root.after_cancel(self._resize_job)
            except Exception:
                pass
        self._resize_job = self.root.after(45, self._redraw_preview_canvases)

    def _snapshot_cpu_params(self, rect: Tuple[int, int, int, int]) -> dict:
        pt_delay, st_delay, rblx = self._current_timings()
        return {
            "img": self._effective_source_image(rect),
            "rect": rect,
            "mode": self.mode_var.get(),
            "outline_style": self.outline_style_var.get(),
            "detail_level": int(self.detail_var.get()),
            "simplify_eps": float(self.simplify_var.get()),
            "num_colors": int(self.num_colors_var.get()),
            "brush_step": int(self.brush_step_var.get()),
            "smooth_edges": bool(self.smooth_edges_var.get()),
            "dither": bool(self.dither_var.get()),
            "skip_white": bool(self.skip_white_var.get()),
            "no_white_color": bool(self.no_white_var.get()),
            "add_outline": bool(self.add_outline_var.get()),
            "keep_aspect": bool(self.keep_aspect_var.get()),
            "use_artist": bool(self.artist_mode_var.get()) and not bool(self.pixel_grid_var.get()),
            "use_fast_smart": bool(self.fast_smart_var.get()) and not bool(self.pixel_grid_var.get()),
            "hd_detail": bool(self.hd_detail_var.get()),
            "pixel_grid": bool(self.pixel_grid_var.get()),
            "grid_cols": int(self.grid_cols_var.get()),
            "grid_rows": int(self.grid_rows_var.get()),
            "palette": list(self.palette),
            "pt_delay": pt_delay,
            "st_delay": st_delay,
            "rblx": rblx,
            "allow_1px": not (rblx and bool(self.no_1px_roblox_var.get())),
        }

    @staticmethod
    def _build_cpu_plan_from_snapshot(p: dict) -> DrawPlan:
        mode = p["mode"]
        use_fast_smart = bool(p.get("use_fast_smart", False))
        use_artist = p["use_artist"]
        if mode == "outline":
            if use_fast_smart:
                return build_fast_smart_outline_plan(
                    p["img"],
                    canvas_rect=p["rect"],
                    outline_style=p["outline_style"],
                    detail_level=p["detail_level"],
                    simplify_eps=p["simplify_eps"],
                    keep_aspect=p["keep_aspect"],
                    point_delay=p["pt_delay"],
                    stroke_delay=p["st_delay"],
                    roblox_mode=p["rblx"],
                )
            if use_artist:
                return build_artist_outline_plan(
                    p["img"],
                    canvas_rect=p["rect"],
                    outline_style=p["outline_style"],
                    detail_level=p["detail_level"],
                    simplify_eps=p["simplify_eps"],
                    keep_aspect=p["keep_aspect"],
                    point_delay=p["pt_delay"],
                    stroke_delay=p["st_delay"],
                    roblox_mode=p["rblx"],
                )
            return build_outline_plan(
                p["img"],
                canvas_rect=p["rect"],
                outline_style=p["outline_style"],
                detail_level=p["detail_level"],
                simplify_eps=p["simplify_eps"],
                keep_aspect=p["keep_aspect"],
                point_delay=p["pt_delay"],
                stroke_delay=p["st_delay"],
                roblox_mode=p["rblx"],
            )
        if mode == "palette":
            if use_fast_smart:
                return build_fast_smart_color_plan(
                    p["img"],
                    canvas_rect=p["rect"],
                    mode="palette",
                    palette_swatches=p["palette"],
                    brush_step=p["brush_step"],
                    skip_white=p["skip_white"],
                    no_white_color=p["no_white_color"],
                    add_outline=p["add_outline"],
                    smooth_edges=p["smooth_edges"],
                    hd_detail_pass=p["hd_detail"],
                    keep_aspect=p["keep_aspect"],
                    point_delay=p["pt_delay"],
                    stroke_delay=p["st_delay"],
                    roblox_mode=p["rblx"],
                )
            if use_artist:
                return build_artist_color_plan(
                    p["img"],
                    canvas_rect=p["rect"],
                    mode="palette",
                    palette_swatches=p["palette"],
                    brush_step=p["brush_step"],
                    skip_white=p["skip_white"],
                    no_white_color=p["no_white_color"],
                    add_outline=p["add_outline"],
                    smooth_edges=p["smooth_edges"],
                    hd_detail_pass=p["hd_detail"],
                    allow_1px=p.get("allow_1px", True),
                    keep_aspect=p["keep_aspect"],
                    point_delay=p["pt_delay"],
                    stroke_delay=p["st_delay"],
                    roblox_mode=p["rblx"],
                )
            return build_palette_plan(
                p["img"],
                canvas_rect=p["rect"],
                palette_swatches=p["palette"],
                brush_step=p["brush_step"],
                dither=p["dither"],
                skip_white=p["skip_white"],
                no_white_color=p["no_white_color"],
                add_outline=p["add_outline"],
                smooth_edges=p["smooth_edges"],
                pixel_grid_mode=p["pixel_grid"],
                grid_cols=p["grid_cols"],
                grid_rows=p["grid_rows"],
                keep_aspect=p["keep_aspect"],
                point_delay=p["pt_delay"],
                stroke_delay=p["st_delay"],
                roblox_mode=p["rblx"],
            )
        # wheel | hex | layers
        if use_fast_smart:
            return build_fast_smart_color_plan(
                p["img"],
                canvas_rect=p["rect"],
                mode=mode,
                num_colors=p["num_colors"],
                brush_step=p["brush_step"],
                skip_white=p["skip_white"],
                no_white_color=p["no_white_color"],
                add_outline=p["add_outline"],
                smooth_edges=p["smooth_edges"],
                hd_detail_pass=p["hd_detail"],
                keep_aspect=p["keep_aspect"],
                point_delay=p["pt_delay"],
                stroke_delay=p["st_delay"],
                roblox_mode=p["rblx"],
            )
        if use_artist:
            return build_artist_color_plan(
                p["img"],
                canvas_rect=p["rect"],
                mode=mode,
                num_colors=p["num_colors"],
                brush_step=p["brush_step"],
                skip_white=p["skip_white"],
                no_white_color=p["no_white_color"],
                add_outline=p["add_outline"],
                smooth_edges=p["smooth_edges"],
                hd_detail_pass=p["hd_detail"],
                allow_1px=p.get("allow_1px", True),
                keep_aspect=p["keep_aspect"],
                point_delay=p["pt_delay"],
                stroke_delay=p["st_delay"],
                roblox_mode=p["rblx"],
            )
        return build_hex_or_layer_plan(
            p["img"],
            canvas_rect=p["rect"],
            mode=mode,
            num_colors=p["num_colors"],
            brush_step=p["brush_step"],
            dither=p["dither"],
            skip_white=p["skip_white"],
            no_white_color=p["no_white_color"],
            add_outline=p["add_outline"],
            smooth_edges=p["smooth_edges"],
            pixel_grid_mode=p["pixel_grid"],
            grid_cols=p["grid_cols"],
            grid_rows=p["grid_rows"],
            keep_aspect=p["keep_aspect"],
            point_delay=p["pt_delay"],
            stroke_delay=p["st_delay"],
            roblox_mode=p["rblx"],
        )

    def _build_preview(self) -> None:
        self._preview_job = None
        if self.source_image is None or self.is_drawing:
            return

        rect = self.canvas_rect or DEFAULT_PREVIEW_RECT
        mode = self.mode_var.get()
        use_ai = self._is_gpu_mode_active()
        if use_ai:
            if self._ai_plan_key != self._current_ai_key(rect):
                self._start_ai_plan_async()
            return

        if mode == "palette" and not self.palette:
            self._cancel_background_jobs(cancel_opt=False, cancel_ai=False, cancel_cpu=True)
            self.current_plan = None
            self._prev_tk_key = None
            self._redraw_preview_canvases()
            self.lbl_stats.configure(
                text="Palet modunda önizleme için önce 'Izgara Tara' veya 'Tek Tek Renk Tıkla' ile oyundaki renk paletini tanıtın.",
                fg="#fbbf24",
            )
            return

        plan_key = self._current_cpu_key(rect)
        if self.current_plan is not None and self._cpu_plan_key == plan_key:
            return

        # Run CPU preview off the main Tkinter thread so sliders, checkboxes & scrolling stay 100% lag-free!
        self._cpu_token += 1
        token = self._cpu_token
        self._cpu_running = True
        snap = self._snapshot_cpu_params(rect)
        self.lbl_stats.configure(text="⏳ Önizleme hesaplanıyor...", fg="#94a3b8")

        def _cpu_worker():
            try:
                with self._cpu_lock:
                    if token != self._cpu_token:
                        return
                    plan = self._build_cpu_plan_from_snapshot(snap)
                if token == self._cpu_token:
                    self.ui_queue.put(("cpu_done", token, plan, rect, plan_key))
            except Exception as exc:
                self.ui_queue.put(("cpu_err", token, str(exc)))

        threading.Thread(target=_cpu_worker, daemon=True).start()

    def _update_stats_bar(self, plan: DrawPlan, rect: Tuple[int, int, int, int]) -> None:
        canvas_txt = f"{rect[2]}×{rect[3]}px" if self.canvas_rect else "Seçilmedi (800×700)"
        use_gallery = bool(self.gallery_mode_var.get()) and not bool(self.pixel_grid_var.get())
        use_master = bool(self.master_mode_var.get()) and not bool(self.pixel_grid_var.get())
        use_ai = bool(self.ai_mode_var.get()) and not bool(self.pixel_grid_var.get())
        use_fast = bool(self.fast_smart_var.get()) and not bool(self.pixel_grid_var.get())
        use_artist = bool(self.artist_mode_var.get()) and not bool(self.pixel_grid_var.get())
        g_style = getattr(plan, "gallery_style", "")
        gal_tag = f"✨ Galeri Pro [{g_style}]   |   " if g_style else "✨ Galeri Pro   |   "
        m_genre = getattr(plan, "master_genre", "")
        master_tag = f"👑 Usta [{m_genre}]   |   " if m_genre else "👑 Usta Ressam   |   "
        tag = (
            gal_tag
            if use_gallery
            else (
                master_tag
                if use_master
                else (
                    ("✨ AI v2   |   " if self.ai_quality_var.get() == "monalisa_v2" else "🧠 AI GPU   |   ")
                    if use_ai
                    else ("⚡ Hızlı Akıllı   |   " if use_fast else ("🎨 Ressam   |   " if use_artist else ""))
                )
            )
        )
        b_vals = [float(l.brush_px) for l in plan.layers if l.brush_px is not None]
        if b_vals:
            b_min, b_max = min(b_vals), max(b_vals)
            if b_max - b_min < 0.8:
                brush_txt = f"Fırça: {b_min:.0f} px   |   "
            else:
                brush_txt = f"Fırça: {b_max:.0f}→{b_min:.0f} px   |   "
        else:
            brush_txt = ""
        n_layers = len(plan.layers)
        n_uniq = len({l.hex_code for l in plan.layers}) if plan.layers else 0
        layer_txt = f"Katman: {n_layers} ({n_uniq} renk)" if n_layers > n_uniq and n_uniq > 0 else f"Renk: {n_layers}"
        self.lbl_stats.configure(
            text=(
                f"{tag}"
                f"Benzerlik: %{plan.similarity_score:.1f}   |   "
                f"{brush_txt}"
                f"Tuval: {canvas_txt}   |   "
                f"{layer_txt}   |   "
                f"Darbe: {plan.total_strokes:,}   |   "
                f"Tahmini Süre: {format_duration(plan.estimated_seconds)}"
            ),
            fg="#34d399" if plan.similarity_score >= 85.0 else "#f8fafc",
        )

    def _fit_to_widget(self, img: Image.Image, canvas: tk.Canvas) -> Optional[ImageTk.PhotoImage]:
        cw = max(100, canvas.winfo_width() - 12)
        ch = max(100, canvas.winfo_height() - 12)
        copy = img.copy()
        copy.thumbnail((cw, ch), Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(copy)

    def _redraw_preview_canvases(self) -> None:
        self._resize_job = None
        ow = max(1, self.orig_canvas.winfo_width())
        oh = max(1, self.orig_canvas.winfo_height())
        pw = max(1, self.prev_canvas.winfo_width())
        ph = max(1, self.prev_canvas.winfo_height())

        if self.source_image is not None and self._orig_rgb_disp is not None:
            o_key = (id(self._orig_rgb_disp), ow, oh)
            if o_key != self._orig_tk_key:
                self._orig_tk = self._fit_to_widget(self._orig_rgb_disp, self.orig_canvas)
                self._orig_tk_key = o_key
                self.orig_canvas.delete("all")
                if self._orig_tk:
                    self.orig_canvas.create_image(ow // 2, oh // 2, image=self._orig_tk)
        else:
            self._orig_tk = None
            self._orig_tk_key = None
            self.orig_canvas.delete("all")

        if self.current_plan is not None:
            p_key = (id(self.current_plan.preview_image), pw, ph)
            if p_key != self._prev_tk_key:
                self._prev_tk = self._fit_to_widget(self.current_plan.preview_image, self.prev_canvas)
                self._prev_tk_key = p_key
                self.prev_canvas.delete("all")
                if self._prev_tk:
                    self.prev_canvas.create_image(pw // 2, ph // 2, image=self._prev_tk)
        else:
            self._prev_tk = None
            self._prev_tk_key = None
            self.prev_canvas.delete("all")

    # --- Drawing Execution ---
    def start_drawing(self) -> None:
        if self.is_drawing:
            return
        if self.source_image is None:
            messagebox.showwarning("Eksik Görsel", "Önce bir görsel yükleyin veya Ctrl+V ile yapıştırın.")
            return
        if self.canvas_rect is None:
            messagebox.showwarning("Eksik Tuval", "Önce 'Ekrandan Tuval Alanı Seç' ile çizilecek tuvali seçin.")
            return

        mode = self.mode_var.get()
        if mode == "palette" and not self.palette:
            messagebox.showwarning("Eksik Palet", "Otomatik Palet modu için önce ekrandan renk paletini tanıtın.")
            return
        if mode == "wheel" and not self.wheel_samples:
            messagebox.showwarning("Eksik Renk Çemberi", "Renk Tekerleği modu için önce '1. Renk Çemberini Seç' ile çemberi seçin.")
            return
        if mode == "wheel" and self.val_bar_rect is None:
            ok = messagebox.askyesno(
                "Parlaklık Çubuğu Seçilmedi",
                "'2. Parlaklık Çubuğunu Seç' seçili değil; koyu/siyah tonlar doğru seçilemeyebilir.\n\nYine de devam edilsin mi?",
            )
            if not ok:
                return
        if mode == "hex" and self.hex_box_xy is None:
            messagebox.showwarning("Eksik HEX Kutusu", "Otomatik #HEX modu için önce '2. HEX Kutusu' noktasını seçin.")
            return
        if mode == "hex" and self.hex_open_xy is not None and self.hex_confirm_xy is None:
            ok = messagebox.askyesno(
                "Kapat/Onay Butonu Eksik Olabilir",
                "'1. Pencere Aç' seçili ama '3. Onay / Kapat (X/Tamam)' seçili değil.\nMS Paint'te 'Tamam', Roblox açılır renk penceresinde 'X' kapatma butonunu seçmeniz gerekir.\n\nYine de devam edilsin mi?",
            )
            if not ok:
                return

        # Cancel any in-flight auto-optimize so it never fires mid-drawing
        self._cancel_background_jobs(cancel_opt=True, cancel_ai=False)

        # Reuse ready plan if exact canvas_rect & settings already built; otherwise build fresh!
        use_ai = self._is_gpu_mode_active()
        if use_ai:
            if self._ai_running:
                messagebox.showinfo("AI GPU Çalışıyor", "AI Ressam (GPU) şu an darbeleri hesaplıyor. Bitince hemen başlatabilirsiniz.")
                return
            need_key = self._current_ai_key(self.canvas_rect)
            if not self.current_plan or self._ai_plan_key != need_key:
                self._start_ai_plan_async()
                messagebox.showinfo(
                    "AI Planı Hesaplanıyor",
                    "Seçili tuval için AI Ressam (GPU) darbeleri şimdi hesaplanıyor (~10–25 sn).\nÖnizleme güncellendiğinde 'ÇİZİMİ BAŞLAT'a tekrar basın.",
                )
                return
            if self.ai_multi_brush_var.get() and self.brush_bar_rect is None:
                ok = messagebox.askyesno(
                    "Fırça Boyutu Çubuğu Seçilmedi",
                    "AI Ressam 'Çoklu Fırça Boyutu (Kalın→İnce)' açık ama '🖌️ Fırça Çubuğu Seç' kalibre edilmedi.\n"
                    "Yine de mevcut sabit fırçayla çizilsin mi?",
                )
                if not ok:
                    return
        else:
            need_cpu_key = self._current_cpu_key(self.canvas_rect)
            if not self.current_plan or self._cpu_plan_key != need_cpu_key:
                self._cancel_background_jobs(cancel_opt=True, cancel_ai=False, cancel_cpu=True)
                try:
                    snap = self._snapshot_cpu_params(self.canvas_rect)
                    plan_sync = self._build_cpu_plan_from_snapshot(snap)
                    self.current_plan = plan_sync
                    self._cpu_plan_key = need_cpu_key
                    self._redraw_preview_canvases()
                    self._update_stats_bar(plan_sync, self.canvas_rect)
                except Exception as exc:
                    messagebox.showerror("Plan Hatası", f"Çizim planı oluşturulamadı:\n{exc}")
                    return

        if not self.current_plan or self.current_plan.total_strokes == 0:
            messagebox.showwarning("Boş Çizim", "Çizilecek çizgi/renk bulunamadı. Ayarları (detay veya beyaz atla) kontrol edin.")
            return

        has_lasso_layers = any(
            str(getattr(l, "tool", "brush") or "brush") == "lasso" for l in self.current_plan.layers
        )
        if has_lasso_layers and (self.lasso_tool_xy is None or self.brush_tool_xy is None):
            messagebox.showwarning(
                "Lasso ve Fırça Butonu Seçilmedi",
                "Bu plan '🪄 Lasso ile temiz blok dolgu' içeriyor ancak '🪄 Lasso' ve '🖌️ Fırça' butonları kalibre edilmedi.\n\n"
                "Lütfen Galeri Pro kartından hem '🪄 Lasso' hem de '🖌️ Fırça' butonunu seçin (veya Lasso tikini kapatıp yeniden hesaplayın).",
            )
            return

        if not use_ai and not bool(self.pixel_grid_var.get()) and self.brush_bar_rect is None:
            b_need = [float(l.brush_px) for l in self.current_plan.layers if l.brush_px is not None]
            if b_need and max(b_need) >= 3.0:
                max_b = int(round(max(b_need)))
                ok = messagebox.askyesno(
                    "Fırça Çubuğu Seçilmedi",
                    f"Bu plan gövdeyi ~{max_b} px kalın fırçayla doldurmak için hazırlandı ama '🖌️ Çubuk Seç' kalibre edilmedi.\n"
                    f"Oyunda fırçanız 1 px ise çizgi araları boş/çizgili görünür.\n\n"
                    f"Yine de mevcut fırçayla devam edilsin mi?",
                )
                if not ok:
                    return

        self.is_drawing = True
        self.stop_event.clear()
        self.pause_event.clear()
        self.layer_continue_event.clear()

        plan = self.current_plan
        pt_delay, st_delay, rblx = self._current_timings()
        use_artist = (
            bool(self.artist_mode_var.get()) or bool(self.fast_smart_var.get()) or use_ai
        ) and not bool(self.pixel_grid_var.get())
        brush_max_px = max(10, int(self.brush_max_px_var.get()))
        brush_lut_copy = list(self.brush_lut)
        auto_verify = bool(self.auto_verify_brush_var.get()) and not bool(self.pixel_grid_var.get())
        hex_include_hash = bool(self.hex_hash_var.get())
        live_visual_fix = bool(self.live_visual_fix_var.get()) and not bool(self.pixel_grid_var.get())
        skip_white_bg = bool(self.skip_white_var.get())
        no_1px_roblox = bool(self.no_1px_roblox_var.get())
        is_fast_mode = bool(self.fast_smart_var.get()) and not use_ai and not bool(self.pixel_grid_var.get())

        # Hide main window cleanly & open click-through Ghost Overlay (if enabled) + compact corner HUD
        self.root.withdraw()
        self._close_ghost_overlay()
        ghost_on = False
        if bool(self.ghost_overlay_var.get()) and plan.preview_image is not None and plan.draw_bounds is not None:
            self._open_ghost_overlay(plan)
            ghost_on = self.ghost_overlay is not None

        self.hud = DrawingHUD(
            self.root,
            canvas_rect=self.canvas_rect,
            on_stop=self.request_stop,
            on_pause=self.toggle_pause,
            on_continue_layer=self.continue_manual_layer,
            on_toggle_ghost=self._toggle_ghost_hud,
            ghost_active=ghost_on,
        )
        self.hud.win.deiconify()
        self.hud.win.lift()

        self.worker_thread = threading.Thread(
            target=self._drawing_worker,
            args=(
                plan,
                pt_delay,
                st_delay,
                rblx,
                use_artist,
                brush_max_px,
                brush_lut_copy,
                auto_verify,
                hex_include_hash,
                live_visual_fix,
                skip_white_bg,
                no_1px_roblox,
                is_fast_mode,
            ),
            daemon=True,
        )
        self.worker_thread.start()

    def repair_existing_canvas(self) -> None:
        """
        Capture the ALREADY-DRAWN live Roblox/Paint canvas on screen, compare pixel-by-pixel against
        the loaded target image, and draw ONLY the missing dark/color/detail strokes on top WITHOUT
        erasing or restarting from scratch!
        """
        if self.is_drawing:
            return
        if self.source_image is None:
            messagebox.showwarning("Eksik Görsel", "Önce orijinal hedef görseli yükleyin veya Ctrl+V ile yapıştırın.")
            return
        if self.canvas_rect is None:
            messagebox.showwarning("Eksik Tuval", "Önce 'Ekrandan Tuval Alanı Seç' ile mevcut çizimin tuvalini seçin.")
            return

        mode = self.mode_var.get()
        if mode == "palette" and not self.palette:
            messagebox.showwarning("Eksik Palet", "Otomatik Palet modu için önce ekrandan renk paletini tanıtın.")
            return
        if mode == "wheel" and not self.wheel_samples:
            messagebox.showwarning("Eksik Renk Çemberi", "Renk Tekerleği modu için önce renk çemberini seçin.")
            return
        if mode == "hex" and self.hex_box_xy is None:
            messagebox.showwarning("Eksik HEX Kutusu", "Otomatik #HEX modu için önce '2. HEX Kutusu' noktasını seçin.")
            return

        self._cancel_background_jobs(cancel_opt=True, cancel_ai=True)
        self.is_drawing = True
        self.stop_event.clear()
        self.pause_event.clear()
        self.layer_continue_event.clear()

        rect = self.canvas_rect
        img_copy = self._effective_source_image(rect)
        keep_aspect = bool(self.keep_aspect_var.get())
        no_white_color = bool(self.no_white_var.get())
        palette_copy = list(self.palette)
        pt_delay, st_delay, rblx = self._current_timings()
        multi_brush = bool(self.ai_multi_brush_var.get())
        brush_max_px = max(10, int(self.brush_max_px_var.get()))
        brush_lut_copy = list(self.brush_lut)
        hex_include_hash = bool(self.hex_hash_var.get())
        skip_white_bg = bool(self.skip_white_var.get())

        self.root.withdraw()
        self._close_ghost_overlay()
        self.hud = DrawingHUD(
            self.root,
            canvas_rect=rect,
            on_stop=self.request_stop,
            on_pause=self.toggle_pause,
            on_continue_layer=self.continue_manual_layer,
            on_toggle_ghost=self._toggle_ghost_hud,
            ghost_active=False,
        )
        self.hud.win.deiconify()
        self.hud.win.lift()

        def _repair_bootstrap() -> None:
            try:
                for sec in (3, 2, 1):
                    self.ui_queue.put(
                        (
                            "hud",
                            f"🩺 Mevcut Tuval Okunuyor: {sec}... (Roblox'u öne getirin)",
                            "Tuvali silmeyin! Sadece eksik çizgiler tamamlanacak • ESC: İptal",
                            0.0,
                            "#0ea5e9",
                            False,
                            False,
                        )
                    )
                    end_t = time.perf_counter() + 1.0
                    while time.perf_counter() < end_t:
                        if self.stop_event.is_set() or is_key_pressed(VK_ESCAPE):
                            self.ui_queue.put(("done", "Canlı onarım iptal edildi."))
                            return
                        time.sleep(0.02)

                from image_processor import fit_image_to_canvas
                from hybrid_master import build_live_canvas_repair_plan

                rblx_eff = rblx or ("roblox" in get_foreground_window_title().lower())
                self._park_cursor_off_canvas(rblx_eff, settle_rblx=0.085, settle_paint=0.060)
                shot_live, vxl, vyl, _, _ = capture_virtual_screen()
                resized_tgt, bounds = fit_image_to_canvas(img_copy, rect, keep_aspect=keep_aspect)
                dx_b, dy_b, dw_b, dh_b = bounds
                x0_c = max(0, dx_b - vxl)
                y0_c = max(0, dy_b - vyl)
                actual_crop = shot_live.crop((x0_c, y0_c, x0_c + dw_b, y0_c + dh_b)).convert("RGB")

                self.ui_queue.put(
                    (
                        "hud",
                        "🩺 Eksik detay & siyah çizgiler analiz ediliyor...",
                        "Birkaç saniye bekleyin (ESC: İptal)",
                        2.0,
                        "#0ea5e9",
                        False,
                        False,
                    )
                )

                repair_plan, sim_b, sim_a = build_live_canvas_repair_plan(
                    target_img=resized_tgt,
                    actual_canvas_img=actual_crop,
                    canvas_rect=rect,
                    draw_bounds=bounds,
                    mode=mode,
                    palette_swatches=palette_copy,
                    no_white_color=no_white_color,
                    point_delay=pt_delay,
                    stroke_delay=st_delay,
                    roblox_mode=rblx_eff,
                    use_multi_brush=multi_brush,
                    max_colors=16,
                    min_de=20.0,
                )
                if self.stop_event.is_set() or is_key_pressed(VK_ESCAPE):
                    self.ui_queue.put(("done", "Canlı onarım iptal edildi."))
                    return
                if repair_plan.total_strokes == 0:
                    self.ui_queue.put(("done", f"Tuval zaten hedefe çok yakın (Ekran uyumu: %{sim_b:.1f})!"))
                    return

                self.ui_queue.put(
                    (
                        "hud",
                        f"🩺 Canlı Onarım Başlıyor (%{sim_b:.1f} → ~%{sim_a:.1f})",
                        f"{len(repair_plan.layers)} katman • {repair_plan.total_strokes:,} eksik darbe tamamlanıyor...",
                        3.0,
                        "#10b981",
                        False,
                        False,
                    )
                )
                # Ensure Roblox is on Brush (B) + 100% Opacity before repairing
                if self.brush_tool_xy is not None:
                    click_at(
                        self.brush_tool_xy[0],
                        self.brush_tool_xy[1],
                        hold_s=0.04 if rblx_eff else 0.025,
                        after_s=0.12 if rblx_eff else 0.05,
                        roblox_mode=rblx_eff,
                    )
                if self.opacity_bar_rect is not None:
                    select_opacity_level(
                        self.opacity_bar_rect,
                        opacity=1.0,
                        high_at_end=self.opacity_high_end,
                        step_delay=0.07 if rblx_eff else 0.04,
                        roblox_mode=rblx_eff,
                        check_abort=lambda: self.stop_event.is_set() or is_key_pressed(VK_ESCAPE),
                    )
                self._drawing_worker(
                    repair_plan,
                    pt_delay,
                    st_delay,
                    rblx_eff,
                    False,  # use_artist=False -> exact draw_polyline for precision repair!
                    brush_max_px,
                    brush_lut_copy,
                    False,  # auto_verify_brush=False -> NEVER poke probe dot onto existing painting!
                    hex_include_hash,
                    False,  # live_visual_fix=False -> this plan itself IS the live visual repair!
                    skip_white_bg,
                    False,  # no_1px_roblox=False -> allow crisp 1px repair lines!
                    False,
                    True,   # skip_countdown=True -> already counted down!
                )
            except Exception as exc:
                self.ui_queue.put(("done", f"Canlı onarım hatası: {exc}"))

        self.worker_thread = threading.Thread(target=_repair_bootstrap, daemon=True)
        self.worker_thread.start()

    def _open_ghost_overlay(self, plan: DrawPlan) -> None:
        self._close_ghost_overlay()
        if plan is None or plan.preview_image is None or plan.draw_bounds is None:
            return
        try:
            self.ghost_overlay = GhostPreviewOverlay(
                self.root,
                preview_img=plan.preview_image,
                draw_bounds=plan.draw_bounds,
                opacity=max(0.12, min(0.65, float(self.ghost_opacity_var.get()) / 100.0)),
                transparent_white=bool(self.skip_white_var.get()),
            )
        except Exception:
            self.ghost_overlay = None

    def _close_ghost_overlay(self) -> None:
        if self.ghost_overlay is not None:
            self.ghost_overlay.close()
            self.ghost_overlay = None

    def _toggle_ghost_preview_btn(self) -> None:
        if self.ghost_overlay is not None:
            self._close_ghost_overlay()
            self.lbl_status.configure(text="👻 Şeffaf hayalet katman kapatıldı.", fg="#94a3b8")
            return
        if not self.canvas_rect:
            messagebox.showwarning("Tuval Seçilmedi", "Önce 'Ekrandan Tuval Alanı Seç' ile çizim tuvalini seçin.")
            return
        if not self.current_plan or self.current_plan.preview_image is None:
            messagebox.showwarning("Önizleme Yok", "Önce bir görsel yükleyip önizleme oluşturun.")
            return
        self._open_ghost_overlay(self.current_plan)
        if self.ghost_overlay is not None:
            self.lbl_status.configure(
                text="👻 Şeffaf hayalet katman tuvale yansıtıldı (tıklama geçirgen) — kapatmak için tekrar tıklayın.",
                fg="#38bdf8",
            )

    def _toggle_ghost_hud(self) -> None:
        if self.ghost_overlay is None:
            if self.current_plan is not None:
                self._open_ghost_overlay(self.current_plan)
            is_on = self.ghost_overlay is not None
        else:
            is_on = self.ghost_overlay.toggle()
        if self.hud and self.hud.btn_ghost is not None:
            self.hud.btn_ghost.configure(
                text="👻 Açık" if is_on else "👻 Kapalı",
                bg="#0e7490" if is_on else "#334155",
            )

    def _on_ghost_opacity_changed(self, _val=None) -> None:
        if self.ghost_overlay is not None:
            self.ghost_overlay.set_opacity(float(self.ghost_opacity_var.get()) / 100.0)

    def request_stop(self) -> None:
        self.stop_event.set()
        self.layer_continue_event.set()
        # Fail-safe cleanup if worker already exited
        if not (self.worker_thread and self.worker_thread.is_alive()):
            self.is_drawing = False
            mouse_up()
            self._close_ghost_overlay()
            if self.hud:
                self.hud.close()
                self.hud = None
            self._restore_root()

    def toggle_pause(self) -> None:
        if self.pause_event.is_set():
            self.pause_event.clear()
        else:
            self.pause_event.set()
        if self.hud:
            paused = self.pause_event.is_set()
            self.ui_queue.put(
                (
                    "hud_pause",
                    paused,
                )
            )

    def continue_manual_layer(self) -> None:
        self.layer_continue_event.set()

    def _copy_text_to_clipboard(self, text: str) -> None:
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.root.update()
        except Exception:
            pass

    def _drawing_worker(
        self,
        plan: DrawPlan,
        pt_delay: float,
        st_delay: float,
        rblx: bool,
        use_artist: bool = False,
        brush_max_px: int = 248,
        brush_lut: Optional[List[Tuple[float, float]]] = None,
        auto_verify_brush: bool = True,
        hex_include_hash: bool = False,
        live_visual_fix: bool = True,
        skip_white_bg: bool = True,
        no_1px_roblox: bool = True,
        is_fast_mode: bool = False,
        skip_countdown: bool = False,
    ) -> None:
        key_state: dict = {}
        watcher_done = threading.Event()

        # Dedicated 15ms background hotkey watcher so quick F8 / ESC taps are NEVER missed
        # during select_hex_color, select_brush_size, screenshots, or sleep calls!
        def _hotkey_watcher() -> None:
            hk_state: dict = {}
            while not watcher_done.is_set() and not self.stop_event.is_set():
                if is_key_pressed(VK_ESCAPE):
                    self.stop_event.set()
                    self.layer_continue_event.set()
                    break
                if is_key_newly_pressed(VK_F8, hk_state):
                    self.toggle_pause()
                time.sleep(0.015)

        watcher_thread = threading.Thread(target=_hotkey_watcher, daemon=True)
        watcher_thread.start()

        def check_control() -> str:
            if self.stop_event.is_set() or is_key_pressed(VK_ESCAPE):
                self.stop_event.set()
                return "stop"
            if self.pause_event.is_set():
                return "pause"
            return "ok"

        paused_accum_s = 0.0

        def wait_if_paused(hud_hex: str = "#38bdf8", hud_pct: float = 0.0) -> bool:
            """Honor F8 pause immediately between layers, color switches & retries. Returns False on ESC."""
            nonlocal paused_accum_s
            st_c = check_control()
            if st_c == "stop":
                return False
            if st_c == "pause":
                mouse_up()
                pause_t0 = time.perf_counter()
                self.ui_queue.put(
                    (
                        "hud",
                        "DURAKLATILDI — F8 ile devam et",
                        "ESC: Çizimi tamamen durdur",
                        hud_pct,
                        hud_hex,
                        False,
                        True,
                    )
                )
                while True:
                    time.sleep(0.03)
                    st_n = check_control()
                    if st_n == "stop":
                        paused_accum_s += max(0.0, time.perf_counter() - pause_t0)
                        return False
                    if st_n == "ok":
                        paused_accum_s += max(0.0, time.perf_counter() - pause_t0)
                        return True
            return True

        try:
            # 3-second countdown so user can focus target window
            if not skip_countdown:
                for sec in (3, 2, 1):
                    self.ui_queue.put(
                        (
                            "hud",
                            f"Başlıyor: {sec}... (Çizim penceresini öne getirin)",
                            "F8: Duraklat  |  ESC: İptal",
                            0.0,
                            "#38bdf8",
                            False,
                            False,
                        )
                    )
                    end_t = time.perf_counter() + 1.0
                    while time.perf_counter() < end_t:
                        if check_control() == "stop":
                            self.ui_queue.put(("done", "Kullanıcı tarafından iptal edildi."))
                            return
                        time.sleep(0.02)

            if not rblx and "roblox" in get_foreground_window_title().lower():
                rblx = True

            total_strokes = max(1, plan.total_strokes)
            done_strokes = 0
            # Weighted work units (color switches + strokes + points) for realistic ETA even at layer 1-30!
            w_layer_eta = 24.0 if rblx else 8.0
            total_work_eta = max(
                1.0,
                len(plan.layers) * w_layer_eta
                + float(total_strokes)
                + float(max(0, plan.total_points)) * 0.06,
            )
            done_work_eta = 0.0
            start_t = time.perf_counter()
            last_ui_update = 0.0
            last_brush_level: Optional[float] = None
            last_opacity: float = 1.0
            current_tool: str = "brush"
            last_hex_code: Optional[str] = None
            hex_session_state: dict = {}
            session_lut: List[Tuple[float, float]] = list(brush_lut) if brush_lut else []
            session_high_end: bool = self.brush_high_end
            brush_verified_once = False
            verified_brush_note = ""
            undo_mode_hint = "ctrl_z"
            locked_scanline_brush: Optional[Tuple[float, float]] = None
            consec_hex_fails = 0
            can_visual_fix = (
                bool(live_visual_fix)
                and plan.mode in ("hex", "palette", "wheel")
                and plan.preview_image is not None
                and plan.draw_bounds is not None
                and plan.draw_bounds[2] >= 32
                and plan.draw_bounds[3] >= 32
            )
            mid_fix_done = False
            visual_fix_note = ""
            adapted_brush_tiers: set[int] = set()
            brush_tier_boost: dict[int, float] = {}
            painted_mask_u8: Optional[np.ndarray] = None
            if can_visual_fix:
                _dx_m, _dy_m, _dw_m, _dh_m = plan.draw_bounds
                painted_mask_u8 = np.zeros((_dh_m, _dw_m), dtype=np.uint8)

            def _capture_clean_draw_bounds() -> Optional[np.ndarray]:
                if plan.draw_bounds is None:
                    return None
                dx_b, dy_b, dw_b, dh_b = plan.draw_bounds
                mouse_up()
                self._park_cursor_off_canvas(rblx, settle_rblx=0.075, settle_paint=0.055)
                need_hide_ghost = (
                    self.ghost_overlay is not None
                    and self.ghost_overlay.visible
                    and not self.ghost_overlay.capture_excluded
                )
                if need_hide_ghost:
                    self.ui_queue.put(("ghost_vis", False))
                    time.sleep(0.09)
                try:
                    shot_v, vxv, vyv, _, _ = capture_virtual_screen()
                finally:
                    if need_hide_ghost:
                        self.ui_queue.put(("ghost_vis", True))
                x0_v, y0_v = max(0, dx_b - vxv), max(0, dy_b - vyv)
                crop_v = shot_v.crop((x0_v, y0_v, x0_v + dw_b, y0_v + dh_b))
                arr_v = np.array(crop_v, dtype=np.uint8)
                if arr_v.shape[:2] != (dh_b, dw_b):
                    return None
                return arr_v

            def _select_repair_color_and_brush(
                rep_b_px: float,
                rep_rgb: Tuple[int, int, int],
                rep_hex: str,
                rep_swatch: Optional[Tuple[int, int]],
                hud_pct: float,
            ) -> bool:
                nonlocal last_brush_level, last_hex_code
                if not wait_if_paused(rep_hex, hud_pct):
                    return False
                if self.brush_bar_rect is not None:
                    eff_mx = 50 if (rblx and not session_lut and brush_max_px == 248) else brush_max_px
                    r_lvl = map_brush_px_to_level(
                        rep_b_px,
                        brush_max_px=eff_mx,
                        brush_lut=session_lut,
                        nonlinear_paint=not rblx,
                    )
                    if last_brush_level is None or abs(r_lvl - last_brush_level) >= 0.005:
                        if not select_brush_size(
                            self.brush_bar_rect,
                            level=r_lvl,
                            high_at_end=session_high_end,
                            step_delay=0.08 if rblx else 0.05,
                            roblox_mode=rblx,
                            check_abort=lambda: check_control() == "stop",
                        ):
                            return False
                        last_brush_level = r_lvl
                if plan.mode == "palette" and rep_swatch is not None:
                    click_at(
                        rep_swatch[0],
                        rep_swatch[1],
                        hold_s=0.035 if rblx else 0.025,
                        after_s=0.08 if rblx else 0.05,
                        roblox_mode=rblx,
                    )
                    return True
                if plan.mode == "wheel" and self.wheel_samples:
                    w_xy, v_xy = map_rgb_to_wheel_and_bar(
                        rep_rgb,
                        self.wheel_samples,
                        val_bar_rect=self.val_bar_rect,
                        val_top_bright=self.val_top_bright,
                        wheel_rect=self.wheel_rect,
                    )
                    return bool(
                        select_wheel_color(
                            w_xy,
                            val_xy=v_xy,
                            step_delay=0.08 if rblx else 0.05,
                            check_abort=lambda: check_control() == "stop",
                        )
                    )
                if plan.mode == "hex" and self.hex_box_xy is not None:
                    if last_hex_code == rep_hex:
                        return True
                    ok_h = select_hex_color(
                        rep_hex,
                        hex_box_xy=self.hex_box_xy,
                        open_picker_xy=self.hex_open_xy,
                        confirm_xy=self.hex_confirm_xy,
                        include_hash=hex_include_hash,
                        step_delay=0.10 if rblx else 0.08,
                        roblox_mode=rblx,
                        check_abort=lambda: check_control() == "stop",
                        session_state=hex_session_state,
                    )
                    if not ok_h:
                        return False
                    if hex_session_state.get("last_applied", True):
                        last_hex_code = rep_hex
                        return True
                    return False
                return True

            def _run_live_visual_repair(
                only_white_in_mask: Optional[np.ndarray] = None,
                max_rounds: int = 2,
                hud_pct: float = 99.0,
                phase_tag: str = "Canlı Görsel Onarım",
            ) -> Tuple[int, float, float]:
                """
                Compare live screen canvas against `plan.preview_image` in blurred OpenCV LAB,
                detect real unpainted white gaps or wrong-color patches (>=20px^2), and smoothly
                repair them directly on Roblox / MS Paint. Returns (repaired_patches, sim_before, sim_after).
                """
                if not can_visual_fix or plan.draw_bounds is None or plan.preview_image is None:
                    return 0, 0.0, 0.0
                dx_b, dy_b, dw_b, dh_b = plan.draw_bounds
                prev_img_rgb = plan.preview_image.convert("RGB")
                if prev_img_rgb.size != (dw_b, dh_b):
                    prev_img_rgb = prev_img_rgb.resize((dw_b, dh_b), Image.Resampling.BILINEAR)
                prev_u8 = np.array(prev_img_rgb, dtype=np.uint8)
                prev_blur_lab = _rgb_array_to_lab(cv2.GaussianBlur(prev_u8, (3, 3), 0.7)).astype(np.float32)

                outer_bg = (
                    _border_background_mask(prev_u8, threshold=238)
                    if skip_white_bg
                    else np.zeros((dh_b, dw_b), dtype=bool)
                )

                # Unique palette from plan layers so repairs always match available swatches/colors
                pal_map: dict[str, Tuple[Tuple[int, int, int], Optional[Tuple[int, int]]]] = {}
                for lyr_p in plan.layers:
                    if lyr_p.hex_code not in pal_map:
                        pal_map[lyr_p.hex_code] = (lyr_p.rgb, lyr_p.swatch_xy)
                if not pal_map:
                    return 0, 0.0, 0.0
                pal_hexes = list(pal_map.keys())
                pal_rgbs = np.array([pal_map[h][0] for h in pal_hexes], dtype=np.uint8)
                pal_swatches = [pal_map[h][1] for h in pal_hexes]

                thin_pts = [p_v for l_v, p_v in session_lut if l_v <= 0.06 and p_v >= 1.0]
                min_real_px = max(3.5 if rblx else 1.5, min(thin_pts) if thin_pts else (3.5 if rblx else 2.0))

                repaired_total = 0
                sim_first = 0.0
                sim_last = 0.0

                for rnd_idx in range(max_rounds):
                    if not wait_if_paused("#06b6d4", hud_pct):
                        return repaired_total, sim_first, sim_last
                    self.ui_queue.put(
                        (
                            "hud",
                            f"🩺 {phase_tag} (Tur {rnd_idx + 1}/{max_rounds})...",
                            "Gerçek tuval önizlemeyle karşılaştırılıyor...",
                            hud_pct,
                            "#06b6d4",
                            False,
                            False,
                        )
                    )
                    act_u8 = _capture_clean_draw_bounds()
                    if act_u8 is None:
                        break
                    cur_sim = compute_similarity_score(prev_img_rgb, Image.fromarray(act_u8), mode="color")
                    if rnd_idx == 0:
                        sim_first = cur_sim
                    sim_last = cur_sim
                    if only_white_in_mask is None and cur_sim >= 96.2:
                        break

                    act_blur_lab = _rgb_array_to_lab(cv2.GaussianBlur(act_u8, (3, 3), 0.7)).astype(np.float32)
                    de_map = np.linalg.norm(prev_blur_lab - act_blur_lab, axis=2)

                    prev_min = np.min(prev_u8, axis=2)
                    act_min = np.min(act_u8, axis=2)
                    if only_white_in_mask is not None:
                        raw_white = (only_white_in_mask > 0) & (~outer_bg) & (prev_min < 230) & (act_min >= 238) & (de_map >= 18.0)
                        raw_wrong = np.zeros_like(raw_white)
                    else:
                        raw_white = (~outer_bg) & (prev_min < 232) & (act_min >= 238) & (de_map >= 18.0)
                        raw_wrong = (~outer_bg) & (act_min < 238) & (de_map >= 26.0)

                    # Keep narrow 2-4px unpainted WHITE cracks 100% intact (NO 3x3 MORPH_OPEN that deletes thin cracks!)
                    nw_cc, nw_lbl, nw_stats, _ = cv2.connectedComponentsWithStats(raw_white.astype(np.uint8) * 255, connectivity=8)
                    min_w_area = 18 if is_fast_mode else 6
                    w_keep = np.zeros(nw_cc, dtype=bool)
                    if nw_cc > 1:
                        w_keep[1:] = nw_stats[1:, cv2.CC_STAT_AREA] >= min_w_area
                    clean_white = w_keep[nw_lbl]

                    # Filter non-white wrong-color patches cleanly so stray noise doesn't trigger dark overpainting
                    if np.any(raw_wrong):
                        wr_u8 = cv2.morphologyEx(raw_wrong.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                        n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(wr_u8, connectivity=8)
                        min_cc_area = 55 if is_fast_mode else 24
                        cc_keep = np.zeros(n_cc, dtype=bool)
                        if n_cc > 1:
                            cc_keep[1:] = cc_stats[1:, cv2.CC_STAT_AREA] >= min_cc_area
                        clean_wrong = cc_keep[cc_lbl]
                    else:
                        clean_wrong = np.zeros_like(clean_white)

                    clean_def = clean_white | clean_wrong
                    def_px = int(np.sum(clean_def))
                    def_frac = 0.0035 if is_fast_mode else (0.0014 if only_white_in_mask is not None else 0.0012)
                    min_total_def = max(240 if is_fast_mode else 90, int(dw_b * dh_b * def_frac))
                    if def_px < min_total_def:
                        break

                    # Masked palette quantization strictly on `clean_def` pixels (~150x faster than full canvas!)
                    def_idx = _quantize_to_palette(
                        prev_u8[clean_def].reshape(1, -1, 3), pal_rgbs, dither=False
                    ).reshape(-1)
                    idx_rep = np.full((dh_b, dw_b), -1, dtype=np.int32)
                    idx_rep[clean_def] = def_idx
                    rep_counts = np.bincount(def_idx, minlength=len(pal_rgbs))
                    max_rep_colors = 4 if is_fast_mode else (8 if only_white_in_mask is not None else 12)
                    rep_order = [
                        ci for ci in np.argsort(-rep_counts).tolist() if int(rep_counts[ci]) >= (36 if is_fast_mode else 16)
                    ][:max_rep_colors]
                    if not rep_order:
                        break
                    # Repair Light -> Dark so bright skin/pink patches are restored cleanly before dark tones
                    rep_order.sort(
                        key=lambda ci_k: (
                            0.299 * float(pal_rgbs[ci_k][0])
                            + 0.587 * float(pal_rgbs[ci_k][1])
                            + 0.114 * float(pal_rgbs[ci_k][2])
                        ),
                        reverse=True,
                    )

                    round_repaired = 0
                    for r_ci_i, ci in enumerate(rep_order, start=1):
                        if not wait_if_paused(pal_hexes[ci], hud_pct):
                            return repaired_total, sim_first, sim_last
                        m_w_c = clean_white & (idx_rep == ci)
                        m_wr_c = clean_wrong & (idx_rep == ci)
                        m_c = m_w_c | m_wr_c
                        dist_m = cv2.distanceTransform(m_c.astype(np.uint8) * 255, cv2.DIST_L2, 3)
                        nz_d = dist_m[dist_m > 0]
                        if not nz_d.size:
                            continue
                        loc_diam = float(np.median(nz_d)) * 2.1
                        rep_b_px = max(min_real_px, min(14.0, loc_diam))
                        r_rep = rep_b_px * 0.5

                        # White unpainted cracks are ALWAYS kept intact so thin white gaps get 100% sealed;
                        # only already-painted `wrong_patches` are eroded inward to avoid dark spillover!
                        safe_wr = np.zeros_like(m_c)
                        if np.any(m_wr_c):
                            d_wr = cv2.distanceTransform(m_wr_c.astype(np.uint8) * 255, cv2.DIST_L2, 3)
                            safe_wr = d_wr >= max(1.0, r_rep * 0.62)
                            if int(np.sum(safe_wr)) < 8 and float(np.max(d_wr)) >= max(1.4, r_rep * 0.44):
                                safe_wr = d_wr >= max(1.0, r_rep * 0.44)
                        safe_m_c = m_w_c | safe_wr

                        if skip_white_bg and np.any(outer_bg):
                            er_obg = max(1, int(round(r_rep * 0.72)))
                            k_obg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_obg + 1, 2 * er_obg + 1))
                            safe_m_c = safe_m_c & (~(cv2.dilate(outer_bg.astype(np.uint8) * 255, k_obg) > 0))
                        if int(np.sum(safe_m_c)) < 6:
                            continue
                        rep_step = max(2, int(round(rep_b_px * 0.46)))
                        rep_strokes = _fill_mask_concentric_spirals(
                            safe_m_c,
                            dx=dx_b,
                            dy=dy_b,
                            brush_step=rep_step,
                            min_area=5,
                            max_spiral_len=180.0,
                        )
                        if not rep_strokes:
                            continue
                        rep_strokes = _sort_strokes_nearest(rep_strokes)
                        self.ui_queue.put(
                            (
                                "hud",
                                f"🩺 {phase_tag} ({r_ci_i}/{len(rep_order)}): {pal_hexes[ci]}",
                                f"{len(rep_strokes)} hata bölgesi onarılıyor (Fırça ~{rep_b_px:.0f}px) • Ekran: %{cur_sim:.1f}",
                                hud_pct,
                                pal_hexes[ci],
                                False,
                                False,
                            )
                        )
                        if not _select_repair_color_and_brush(
                            rep_b_px,
                            tuple(int(v) for v in pal_rgbs[ci]),
                            pal_hexes[ci],
                            pal_swatches[ci],
                            hud_pct,
                        ):
                            if check_control() == "stop":
                                return repaired_total, sim_first, sim_last
                            continue
                        if rblx and rep_strokes[0]:
                            if not hover_settle_on_canvas(rep_strokes[0][0], check_abort=lambda: check_control() == "stop"):
                                return repaired_total, sim_first, sim_last
                        r_fn = draw_human_stroke if use_artist else draw_polyline
                        for st_r in rep_strokes:
                            if not wait_if_paused(pal_hexes[ci], hud_pct):
                                return repaired_total, sim_first, sim_last
                            if not r_fn(
                                st_r,
                                point_delay=pt_delay,
                                stroke_delay=st_delay,
                                roblox_mode=rblx,
                                check_control=check_control,
                            ):
                                return repaired_total, sim_first, sim_last
                        round_repaired += len(rep_strokes)
                        repaired_total += len(rep_strokes)

                    if round_repaired == 0:
                        break
                    # Verify improvement on real screen after this repair round
                    act_after = _capture_clean_draw_bounds()
                    if act_after is not None:
                        sim_after = compute_similarity_score(prev_img_rgb, Image.fromarray(act_after), mode="color")
                        sim_last = sim_after
                        if sim_after <= cur_sim + 0.15:
                            break
                    else:
                        break

                return repaired_total, sim_first, sim_last

            def _ensure_brush_and_full_opacity(hud_pct: float = 98.0, hud_hex: str = "#38bdf8") -> bool:
                """Safely return Roblox/Paint to Brush tool + 100% Opacity before repairs or exit."""
                nonlocal current_tool, last_opacity
                if current_tool != "brush" and self.brush_tool_xy is not None:
                    click_at(
                        self.brush_tool_xy[0],
                        self.brush_tool_xy[1],
                        hold_s=0.04 if rblx else 0.025,
                        after_s=0.10 if rblx else 0.05,
                        roblox_mode=rblx,
                    )
                    current_tool = "brush"
                if self.opacity_bar_rect is not None and last_opacity < 0.98:
                    op_ok = select_opacity_level(
                        self.opacity_bar_rect,
                        opacity=1.0,
                        high_at_end=self.opacity_high_end,
                        step_delay=0.07 if rblx else 0.04,
                        roblox_mode=rblx,
                        check_abort=lambda: check_control() == "stop",
                    )
                    if not op_ok:
                        return False
                    last_opacity = 1.0
                return True

            for layer_idx, layer in enumerate(plan.layers, start=1):
                if not wait_if_paused(layer.hex_code, (done_strokes / total_strokes) * 100.0):
                    self.ui_queue.put(("done", "ESC ile durduruldu."))
                    return

                active_strokes = layer.strokes
                layer_tool = str(getattr(layer, "tool", "brush") or "brush")
                layer_opacity = float(getattr(layer, "opacity", 1.0))

                # Optional Smudge / Lasso tool layers: skip cleanly if tool buttons are not calibrated!
                if layer_tool == "smudge" and (self.smudge_xy is None or self.brush_tool_xy is None):
                    done_strokes += len(active_strokes)
                    continue
                if layer_tool == "lasso" and (self.lasso_tool_xy is None or self.brush_tool_xy is None):
                    done_strokes += len(active_strokes)
                    continue

                # Switch cleanly between Brush, Lasso, and Smudge
                if layer_tool != current_tool:
                    if not wait_if_paused(layer.hex_code, (done_strokes / total_strokes) * 100.0):
                        self.ui_queue.put(("done", "ESC ile durduruldu."))
                        return
                    if layer_tool == "smudge":
                        target_btn = self.smudge_xy
                        tool_hud = "👆 Leke (Smudge) aracına geçiliyor..."
                    elif layer_tool == "lasso":
                        target_btn = self.lasso_tool_xy
                        tool_hud = "🪄 Lasso (Alan Dolgu) aracına geçiliyor..."
                    else:
                        target_btn = self.brush_tool_xy
                        tool_hud = "🖌️ Fırça aracına dönülüyor..."
                    if target_btn is not None:
                        self.ui_queue.put(
                            (
                                "hud",
                                tool_hud,
                                f"Katman {layer_idx}/{len(plan.layers)}",
                                (done_strokes / total_strokes) * 100.0,
                                layer.hex_code,
                                False,
                                False,
                            )
                        )
                        click_at(
                            target_btn[0],
                            target_btn[1],
                            hold_s=0.04 if rblx else 0.025,
                            after_s=0.12 if rblx else 0.05,
                            roblox_mode=rblx,
                        )
                        current_tool = layer_tool
                        # Roblox tools can retain independent thickness/opacity values — always resync sliders!
                        last_brush_level = None
                        last_opacity = -1.0
                        if layer_tool == "brush":
                            last_hex_code = ""

                # Adjust Opacity ('Opaklık') slider automatically when calibrated (e.g. Galeri Pro Glazing!)
                if self.opacity_bar_rect is not None and abs(layer_opacity - last_opacity) >= 0.04:
                    if not wait_if_paused(layer.hex_code, (done_strokes / total_strokes) * 100.0):
                        self.ui_queue.put(("done", "ESC ile durduruldu."))
                        return
                    self.ui_queue.put(
                        (
                            "hud",
                            f"💧 Opaklık: %{int(round(layer_opacity * 100))} (Katman {layer_idx}/{len(plan.layers)})",
                            "Yarı saydam geçiş ayarlanıyor...",
                            (done_strokes / total_strokes) * 100.0,
                            layer.hex_code,
                            False,
                            False,
                        )
                    )
                    op_ok = select_opacity_level(
                        self.opacity_bar_rect,
                        opacity=layer_opacity,
                        high_at_end=self.opacity_high_end,
                        step_delay=0.07 if rblx else 0.04,
                        roblox_mode=rblx,
                        check_abort=lambda: check_control() == "stop",
                    )
                    if not op_ok:
                        self.ui_queue.put(("done", "ESC ile durduruldu."))
                        return
                    last_opacity = layer_opacity
                is_ultra_plan = bool(getattr(plan, "ultra_detail", False))
                eff_no_1px_roblox = bool(no_1px_roblox) and (not is_ultra_plan)
                # When 'Roblox'ta 1px fırça kullanma' is enabled, skip choppy 1px HD staircase layers cleanly!
                if rblx and eff_no_1px_roblox and layer.is_detail and layer.brush_px is not None and layer.brush_px <= 1.25:
                    done_strokes += len(active_strokes)
                    continue
                # On zoomed Roblox canvases where "1 piksel" physically paints 3-4.5 screen px wide,
                # drop isolated 1-px confetti dots & tiny crumbs in 1px HD detail layers so they NEVER
                # blow up into grainy 4x4px speckles ("pütür pütür") — and skip empty layers cleanly!
                if rblx and (not is_ultra_plan) and layer.is_detail and layer.brush_px is not None and layer.brush_px <= 1.25 and active_strokes:
                    thin_pts = [p_v for l_v, p_v in session_lut if l_v <= 0.04 and p_v >= 1.0]
                    min_real_px = min(thin_pts) if thin_pts else 3.0
                    if min_real_px >= 2.2:
                        min_span = max(3.5, min_real_px * 1.15)
                        filtered_st = []
                        for st_c in active_strokes:
                            if len(st_c) < 2:
                                continue
                            xs_c = [p[0] for p in st_c]
                            ys_c = [p[1] for p in st_c]
                            if max(max(xs_c) - min(xs_c), max(ys_c) - min(ys_c)) >= min_span:
                                filtered_st.append(st_c)
                        skipped_c = len(active_strokes) - len(filtered_st)
                        if skipped_c > 0:
                            done_strokes += skipped_c
                        active_strokes = filtered_st
                        if not active_strokes:
                            continue

                pct = (done_strokes / total_strokes) * 100.0
                # Adjust brush size slider automatically across ALL modes (skipped for Lasso Fill!)
                if layer_tool != "lasso" and self.brush_bar_rect is not None and (layer.brush_px is not None or layer.brush_level is not None):
                    eff_max_px = 50 if (rblx and not session_lut and brush_max_px == 248) else brush_max_px
                    if layer.brush_px is not None:
                        eff_layer_px = float(layer.brush_px)
                        if rblx and eff_no_1px_roblox and plan.mode != "outline":
                            # Never drop into Roblox's raw 1-piksel staircase pen on fills/ovals:
                            # keep crisp 2px eye/lash/jewelry lines at smooth 2-piksel (~3px) instead of
                            # blowing them up to 5px+, while lifting broader fills cleanly off 1px!
                            thin_lut = [p_v for l_v, p_v in session_lut if l_v <= 0.06 and p_v >= 1.0]
                            min_r = min(thin_lut) if thin_lut else 3.0
                            is_prec_2px = bool(layer.is_outline or eff_layer_px <= 2.5)
                            smooth_floor_px = max(2.2, min_r * 1.05) if is_prec_2px else max(4.2, min_r * 1.35)
                            eff_layer_px = max(eff_layer_px, smooth_floor_px)
                        if eff_layer_px <= 1.25:
                            target_lvl = 0.0
                        elif locked_scanline_brush is not None and abs(layer.brush_px - locked_scanline_brush[0]) < 0.01:
                            target_lvl = locked_scanline_brush[1]
                        else:
                            target_lvl = map_brush_px_to_level(
                                eff_layer_px,
                                brush_max_px=eff_max_px,
                                brush_lut=session_lut,
                                nonlinear_paint=not rblx,
                            )
                            if rblx and eff_no_1px_roblox and plan.mode != "outline":
                                # Guarantee slider stays off the 0.00 (1 piksel) staircase stop!
                                min_lvl_floor = 0.025 if (layer.is_outline or eff_layer_px <= 2.5) else 0.045
                                target_lvl = max(min_lvl_floor, target_lvl)
                            elif rblx and layer_tool == "brush" and not session_lut and eff_layer_px >= 1.8:
                                # On Roblox discrete integer sliders (e.g. 1..32) with thumb padding,
                                # prevent 2px / 3px / 5px / 10px tiers from rounding down to `1 piksel`
                                # (which is only ~0.5 screen px on zoomed-out canvases and leaves white pinholes!).
                                step_pad = 0.028 if eff_max_px <= 48 else 0.016
                                if eff_layer_px >= 9.0:
                                    floor_fill = 0.095
                                elif eff_layer_px >= 4.5:
                                    floor_fill = 0.068
                                elif eff_layer_px >= 2.8:
                                    floor_fill = 0.072
                                else:
                                    floor_fill = 0.048
                                target_lvl = min(1.0, max(floor_fill, target_lvl + step_pad))
                            b_key_t = int(round(eff_layer_px))
                            if b_key_t in brush_tier_boost:
                                target_lvl = min(1.0, target_lvl + brush_tier_boost[b_key_t])
                        br_label = f"{eff_layer_px:.0f} px (%{int(round(target_lvl * 100))})"
                    else:
                        target_lvl = float(layer.brush_level)
                        br_label = f"%{int(round(target_lvl * 100))}"
                    if last_brush_level is None or abs(target_lvl - last_brush_level) >= 0.004:
                        if not wait_if_paused(layer.hex_code, pct):
                            self.ui_queue.put(("done", "ESC ile durduruldu."))
                            return
                        self.ui_queue.put(
                            (
                                "hud",
                                f"Fırça Boyutu: {br_label} (Katman {layer_idx}/{len(plan.layers)})",
                                f"Fırça otomatik ayarlanıyor • %{pct:.0f}",
                                pct,
                                layer.hex_code,
                                False,
                                False,
                            )
                        )
                        br_ok = select_brush_size(
                            self.brush_bar_rect,
                            level=target_lvl,
                            high_at_end=session_high_end,
                            step_delay=0.09 if rblx else 0.05,
                            roblox_mode=rblx,
                            check_abort=lambda: check_control() == "stop",
                        )
                        if not br_ok:
                            self.ui_queue.put(("done", "ESC ile durduruldu."))
                            return
                        # When transitioning mid-drawing down to 1px HD details/outlines in MS Paint,
                        # add quick Ctrl+Numpad- safety taps (~0.2s, zero canvas marks!) for exact 1.0 px!
                        if (
                            layer.brush_px is not None
                            and layer.brush_px <= 1.2
                            and last_brush_level is not None
                            and last_brush_level > 0.03
                            and not rblx
                            and "paint" in get_foreground_window_title().lower()
                        ):
                            for _ in range(8):
                                if check_control() == "stop":
                                    self.ui_queue.put(("done", "ESC ile durduruldu."))
                                    return
                                press_ctrl_combo(VK_SUBTRACT)
                                time.sleep(0.028)
                            time.sleep(0.08)
                        last_brush_level = target_lvl
                        if plan.mode == "outline" and rblx and layer.strokes and layer.strokes[0]:
                            if not hover_settle_on_canvas(layer.strokes[0][0], check_abort=lambda: check_control() == "stop"):
                                self.ui_queue.put(("done", "ESC ile durduruldu."))
                                return

                # Select color according to mode (Smudge tool needs NO color switch!)
                if layer_tool == "smudge":
                    if rblx and active_strokes and active_strokes[0]:
                        if not hover_settle_on_canvas(active_strokes[0][0], check_abort=lambda: check_control() == "stop"):
                            self.ui_queue.put(("done", "ESC ile durduruldu."))
                            return
                elif plan.mode == "palette" and layer.swatch_xy is not None:
                    self.ui_queue.put(
                        (
                            "hud",
                            f"Renk {layer_idx}/{len(plan.layers)}: {layer.hex_code}",
                            f"Paletten renk seçiliyor • %{pct:.0f}",
                            pct,
                            layer.hex_code,
                            False,
                            False,
                        )
                    )
                    click_at(
                        layer.swatch_xy[0],
                        layer.swatch_xy[1],
                        hold_s=0.035 if rblx else 0.025,
                        after_s=0.09 if rblx else 0.05,
                        roblox_mode=rblx,
                    )
                    if rblx and layer.strokes and layer.strokes[0]:
                        if not hover_settle_on_canvas(layer.strokes[0][0], check_abort=lambda: check_control() == "stop"):
                            self.ui_queue.put(("done", "ESC ile durduruldu."))
                            return

                elif plan.mode == "wheel" and self.wheel_samples:
                    self.ui_queue.put(
                        (
                            "hud",
                            f"Renk {layer_idx}/{len(plan.layers)}: {layer.hex_code}",
                            f"Renk tekerleğinden seçiliyor • %{pct:.0f}",
                            pct,
                            layer.hex_code,
                            False,
                            False,
                        )
                    )
                    wheel_xy, val_xy = map_rgb_to_wheel_and_bar(
                        layer.rgb,
                        self.wheel_samples,
                        val_bar_rect=self.val_bar_rect,
                        val_top_bright=self.val_top_bright,
                        wheel_rect=self.wheel_rect,
                    )
                    wheel_ok = select_wheel_color(
                        wheel_xy,
                        val_xy=val_xy,
                        step_delay=0.08 if rblx else 0.05,
                        check_abort=lambda: check_control() == "stop",
                    )
                    if not wheel_ok:
                        self.ui_queue.put(("done", "ESC ile durduruldu."))
                        return
                    # Hover smoothly onto first stroke point while mouse UP so Roblox never drags a line from color picker
                    if layer.strokes and layer.strokes[0]:
                        if not hover_settle_on_canvas(layer.strokes[0][0], check_abort=lambda: check_control() == "stop"):
                            self.ui_queue.put(("done", "ESC ile durduruldu."))
                            return

                elif plan.mode == "hex" and self.hex_box_xy is not None:
                    if last_hex_code != layer.hex_code:
                        if not wait_if_paused(layer.hex_code, pct):
                            self.ui_queue.put(("done", "ESC ile durduruldu."))
                            return
                        self.ui_queue.put(
                            (
                                "hud",
                                f"Renk {layer_idx}/{len(plan.layers)}: {layer.hex_code}",
                                f"HEX kodu yazılıyor • %{pct:.0f}",
                                pct,
                                layer.hex_code,
                                False,
                                False,
                            )
                        )
                        hex_ok = select_hex_color(
                            layer.hex_code,
                            hex_box_xy=self.hex_box_xy,
                            open_picker_xy=self.hex_open_xy,
                            confirm_xy=self.hex_confirm_xy,
                            include_hash=hex_include_hash,
                            step_delay=0.10 if rblx else 0.08,
                            roblox_mode=rblx,
                            check_abort=lambda: check_control() == "stop",
                            session_state=hex_session_state,
                        )
                        if not hex_ok:
                            self.ui_queue.put(("done", "ESC ile durduruldu."))
                            return
                        # If Roblox dropped modal/focus OR on-screen color circle mismatch, retry up to 2x
                        # (on retry 2, reset cached modal & swatch fingerprints in case Roblox UI shifted!)
                        for _retry_i in range(2):
                            if hex_session_state.get("last_applied", True):
                                break
                            if not wait_if_paused(layer.hex_code, pct):
                                self.ui_queue.put(("done", "ESC ile durduruldu."))
                                return
                            if _retry_i == 1:
                                hex_session_state.pop("open_cfm_patch", None)
                                hex_session_state.pop("open_hex_patch", None)
                                hex_session_state.pop("open_is_color_swatch", None)
                                hex_session_state.pop("swatch_verified_hexes", None)
                            end_rt = time.perf_counter() + 0.26
                            while time.perf_counter() < end_rt:
                                if not wait_if_paused(layer.hex_code, pct):
                                    self.ui_queue.put(("done", "ESC ile durduruldu."))
                                    return
                                time.sleep(0.02)
                            hex_ok = select_hex_color(
                                layer.hex_code,
                                hex_box_xy=self.hex_box_xy,
                                open_picker_xy=self.hex_open_xy,
                                confirm_xy=self.hex_confirm_xy,
                                include_hash=hex_include_hash,
                                step_delay=(0.14 if _retry_i == 0 else 0.18) if rblx else 0.08,
                                roblox_mode=rblx,
                                check_abort=lambda: check_control() == "stop",
                                session_state=hex_session_state,
                            )
                            if not hex_ok:
                                self.ui_queue.put(("done", "ESC ile durduruldu."))
                                return
                        if hex_session_state.get("last_applied", True):
                            last_hex_code = layer.hex_code
                            consec_hex_fails = 0
                        else:
                            consec_hex_fails += 1
                            done_strokes += len(active_strokes)
                            # CRITICAL GUARD: NEVER paint in wrong color, AND NEVER spin endlessly skipping dozens!
                            if consec_hex_fails >= 3:
                                hex_session_state.clear()
                                consec_hex_fails = 0
                                self.pause_event.set()
                                self.ui_queue.put(
                                    (
                                        "hud",
                                        "⚠️ 3 renk üst üste seçilemedi — DURAKLATILDI",
                                        "Roblox renk penceresini kontrol edip F8'e basın (İptal: ESC)",
                                        pct,
                                        layer.hex_code,
                                        False,
                                        True,
                                    )
                                )
                                if not wait_if_paused(layer.hex_code, pct):
                                    self.ui_queue.put(("done", "ESC ile durduruldu."))
                                    return
                            else:
                                self.ui_queue.put(
                                    (
                                        "hud",
                                        f"⚠️ Renk doğrulanamadı ({layer.hex_code})",
                                        f"Yanlış renkle bozmamak için katman {layer_idx} atlandı • %{pct:.0f}",
                                        pct,
                                        layer.hex_code,
                                        False,
                                        False,
                                    )
                                )
                            continue
                    if rblx and active_strokes and active_strokes[0]:
                        if not wait_if_paused(layer.hex_code, pct):
                            self.ui_queue.put(("done", "ESC ile durduruldu."))
                            return
                        if not hover_settle_on_canvas(active_strokes[0][0], check_abort=lambda: check_control() == "stop"):
                            self.ui_queue.put(("done", "ESC ile durduruldu."))
                            return

                elif plan.mode == "layers":
                    # Copy hex to clipboard & wait for F9 or HUD button
                    self.layer_continue_event.clear()
                    self.ui_queue.put(("clipboard", layer.hex_code))
                    self.ui_queue.put(
                        (
                            "hud",
                            f"Renk {layer_idx}/{len(plan.layers)}: {layer.hex_code} (Kopyalandı)",
                            "Bu rengi seçip F9'a bas veya Devam'a tıkla",
                            pct,
                            layer.hex_code,
                            True,
                            False,
                        )
                    )
                    while not self.layer_continue_event.is_set():
                        if check_control() == "stop":
                            self.ui_queue.put(("done", "ESC ile durduruldu."))
                            return
                        if is_key_newly_pressed(VK_F9, key_state):
                            break
                        time.sleep(0.03)
                    time.sleep(0.25)  # brief beat after F9

                # One-time Closed-Loop Live Brush Verification right before first visible layer!
                # Zero slowdown during drawing: 1 quick dot (~0.3s) if LUT exists (catches zoom/tool changes),
                # or up to 3 adaptive dots (~0.9s) if LUT is empty, cleanly undone with Ctrl+Z / Z.
                if (
                    not brush_verified_once
                    and auto_verify_brush
                    and self.brush_bar_rect is not None
                    and plan.canvas_rect is not None
                    and layer.brush_px is not None
                    and layer_tool == "brush"
                    and layer_opacity >= 0.90
                    and plan.mode != "layers"
                    and layer.strokes
                    and layer_idx <= 6
                ):
                    target_px = float(layer.brush_px)
                    cx_c, cy_c, cw_c, ch_c = plan.canvas_rect
                    # Park cursor off-canvas BEFORE capturing `before_c` so Roblox's hover ring never pollutes diffs!
                    self._park_cursor_off_canvas(rblx, settle_rblx=0.065, settle_paint=0.045)
                    shot_b, vxb, vyb, _, _ = capture_virtual_screen()
                    bx0_c, by0_c = max(0, cx_c - vxb), max(0, cy_c - vyb)
                    before_c = np.array(shot_b.crop((bx0_c, by0_c, bx0_c + cw_c, by0_c + ch_c)), dtype=np.int16)
                    if before_c.size == 0:
                        brush_verified_once = True
                        color_contrast = 0.0
                    else:
                        # Verify selected color has clear contrast against canvas center before probing
                        center_rgb = np.median(
                            before_c[max(0, ch_c // 2 - 4) : ch_c // 2 + 5, max(0, cw_c // 2 - 4) : cw_c // 2 + 5].reshape(-1, 3),
                            axis=0,
                        )
                        color_contrast = float(np.max(np.abs(np.array(layer.rgb, dtype=np.float32) - center_rgb)))
                    if before_c.size > 0 and (plan.mode == "outline" or color_contrast >= 36.0):
                        brush_verified_once = True
                        self.ui_queue.put(
                            (
                                "hud",
                                f"Fırça Canlı Doğrulanıyor (Hedef: {target_px:.0f} px)...",
                                "Ekrandan gerçek kalınlık ölçülüyor (~0.5 sn)",
                                pct,
                                layer.hex_code,
                                False,
                                False,
                            )
                        )
                        cur_lvl = last_brush_level if last_brush_level is not None else 0.1
                        has_lut_init = len(session_lut) >= 2
                        # Asymmetric non-undersizing tolerance: NEVER accept 22%-too-thin brushes that open white slivers!
                        tol_px = 0.6 if target_px <= 1.5 else max(1.2, target_px * 0.16)
                        no_undersize = (plan.mode != "outline") and (target_px >= 2.0)
                        best_meas = 0.0
                        best_lvl = cur_lvl
                        brush_auto_corrected = False

                        if target_px <= 1.5:
                            # Exact 1-px lock with multi-strategy recovery (never deadlocks at 0.0!):
                            # 1) Measure already-selected thin stop, 2) check slight inner margin / flipped bar,
                            # 3) MS Paint foreground Ctrl+Numpad- precision fallback!
                            meas_0, undo_ok, undo_mode_hint = self._probe_brush_dot_and_undo(
                                self.brush_bar_rect,
                                plan.canvas_rect,
                                lvl=cur_lvl,
                                high_end=session_high_end,
                                rblx=rblx,
                                before_np=before_c,
                                undo_hint=undo_mode_hint,
                                check_abort=lambda: check_control() == "stop",
                                skip_slider=True,
                            )
                            best_meas = meas_0
                            if meas_0 >= 1.0 and undo_ok and meas_0 > target_px + tol_px:
                                # Re-try deliberate drag to 0.0 + slight inward offset (0.06) in case of margin
                                for cand_lvl in (0.0, 0.06):
                                    if check_control() == "stop":
                                        self.ui_queue.put(("done", "ESC ile durduruldu."))
                                        return
                                    m_c, u_c, undo_mode_hint = self._probe_brush_dot_and_undo(
                                        self.brush_bar_rect,
                                        plan.canvas_rect,
                                        lvl=cand_lvl,
                                        high_end=session_high_end,
                                        rblx=rblx,
                                        before_np=before_c,
                                        undo_hint=undo_mode_hint,
                                        check_abort=lambda: check_control() == "stop",
                                    )
                                    undo_ok = u_c
                                    if m_c >= 1.0 and m_c < best_meas:
                                        best_meas = m_c
                                        best_lvl = cand_lvl
                                    if not undo_ok or best_meas <= target_px + tol_px:
                                        break

                            if best_meas > target_px + tol_px and undo_ok:
                                # Check if the slider direction was accidentally inverted!
                                m_opp, u_opp, undo_mode_hint = self._probe_brush_dot_and_undo(
                                    self.brush_bar_rect,
                                    plan.canvas_rect,
                                    lvl=0.98,
                                    high_end=session_high_end,
                                    rblx=rblx,
                                    before_np=before_c,
                                    undo_hint=undo_mode_hint,
                                    check_abort=lambda: check_control() == "stop",
                                )
                                undo_ok = u_opp
                                if m_opp >= 1.0 and m_opp < best_meas * 0.78:
                                    session_high_end = not session_high_end
                                    best_meas = m_opp
                                    best_lvl = 0.0
                                    if not select_brush_size(
                                        self.brush_bar_rect,
                                        level=0.0,
                                        high_at_end=session_high_end,
                                        step_delay=0.07 if rblx else 0.05,
                                        roblox_mode=rblx,
                                        check_abort=lambda: check_control() == "stop",
                                    ):
                                        self.ui_queue.put(("done", "ESC ile durduruldu."))
                                        return
                                else:
                                    if not select_brush_size(
                                        self.brush_bar_rect,
                                        level=best_lvl,
                                        high_at_end=session_high_end,
                                        step_delay=0.07 if rblx else 0.05,
                                        roblox_mode=rblx,
                                        check_abort=lambda: check_control() == "stop",
                                    ):
                                        self.ui_queue.put(("done", "ESC ile durduruldu."))
                                        return

                            if (
                                best_meas > target_px + tol_px
                                and undo_ok
                                and not rblx
                                and "paint" in get_foreground_window_title().lower()
                            ):
                                # MS Paint built-in Ctrl+Numpad- shrinks active Pencil/Brush cleanly to exact 1 px!
                                n_dec = min(16, max(4, int(round(best_meas - target_px)) + 3))
                                for _ in range(n_dec):
                                    if check_control() == "stop":
                                        self.ui_queue.put(("done", "ESC ile durduruldu."))
                                        return
                                    press_ctrl_combo(VK_SUBTRACT)
                                    time.sleep(0.032)
                                m_kb, _u_kb, undo_mode_hint = self._probe_brush_dot_and_undo(
                                    self.brush_bar_rect,
                                    plan.canvas_rect,
                                    lvl=best_lvl,
                                    high_end=session_high_end,
                                    rblx=rblx,
                                    before_np=before_c,
                                    undo_hint=undo_mode_hint,
                                    check_abort=lambda: check_control() == "stop",
                                    skip_slider=True,
                                )
                                if m_kb >= 1.0:
                                    best_meas = m_kb
                            last_brush_level = best_lvl
                        else:
                            is_scanline_fill = (not use_artist) and (plan.mode != "outline") and (target_px >= 2.0)
                            max_probes = 1 if has_lut_init else (5 if rblx else 3)
                            lo_lvl, hi_lvl = 0.0, 1.0
                            undo_ok = True
                            prev_meas_loop = -1.0
                            slider_cur_lvl = cur_lvl
                            best_err = float("inf")
                            best_safe_lvl: Optional[float] = None
                            best_safe_meas = float("inf")
                            for _pr_i in range(max_probes):
                                if check_control() == "stop":
                                    self.ui_queue.put(("done", "ESC ile durduruldu."))
                                    return
                                meas_px, undo_ok, undo_mode_hint = self._probe_brush_dot_and_undo(
                                    self.brush_bar_rect,
                                    plan.canvas_rect,
                                    lvl=cur_lvl,
                                    high_end=session_high_end,
                                    rblx=rblx,
                                    before_np=before_c,
                                    undo_hint=undo_mode_hint,
                                    check_abort=lambda: check_control() == "stop",
                                    skip_slider=(_pr_i == 0),
                                )
                                if _pr_i > 0:
                                    slider_cur_lvl = cur_lvl
                                if meas_px < 1.0:
                                    # On thin-end overshoots (e.g. 1px Roblox brush too faint), step UP toward hi_lvl
                                    # instead of breaking out and abandoning the slider at 1 piksel!
                                    if not has_lut_init and undo_ok and hi_lvl > cur_lvl + 0.008 and _pr_i + 1 < max_probes:
                                        lo_lvl = max(lo_lvl, cur_lvl)
                                        cur_lvl = min(1.0, 0.5 * (lo_lvl + hi_lvl))
                                        last_brush_level = cur_lvl
                                        continue
                                    break

                                err_now = abs(meas_px - target_px)
                                if err_now < best_err:
                                    best_err = err_now
                                    best_meas = meas_px
                                    best_lvl = cur_lvl
                                # For scanline/printer mode, also remember the thinnest brush >= target_px - 0.5
                                # so we NEVER drop below row spacing and create horizontal white stripes!
                                if meas_px >= max(1.5, target_px - 0.5) and meas_px < best_safe_meas:
                                    best_safe_meas = meas_px
                                    best_safe_lvl = cur_lvl

                                if not has_lut_init:
                                    session_lut.append((cur_lvl, meas_px))

                                if not undo_ok:
                                    break

                                # Never accept an under-sized brush in fill/artist modes (prevents white slivers/stripes!)
                                hit_ok = (
                                    (target_px - 0.5 <= meas_px <= target_px + tol_px)
                                    if no_undersize
                                    else (abs(meas_px - target_px) <= tol_px)
                                )
                                if hit_ok:
                                    best_meas = meas_px
                                    best_lvl = cur_lvl
                                    break

                                if has_lut_init:
                                    # Auto-adapt entire LUT proportionally for zoom level or brush tool change!
                                    lut_pxs = [p_v for _, p_v in session_lut]
                                    expected_px = max(min(lut_pxs), min(max(lut_pxs), target_px))
                                    zoom_ratio = max(0.25, min(4.0, meas_px / max(1.0, expected_px)))
                                    session_lut = [(l_v, p_v * zoom_ratio) for l_v, p_v in session_lut]
                                    cur_lvl = map_brush_px_to_level(
                                        target_px,
                                        brush_max_px=brush_max_px,
                                        brush_lut=session_lut,
                                        nonlinear_paint=not rblx,
                                    )
                                    if not select_brush_size(
                                        self.brush_bar_rect,
                                        level=cur_lvl,
                                        high_at_end=session_high_end,
                                        step_delay=0.07 if rblx else 0.05,
                                        roblox_mode=rblx,
                                        check_abort=lambda: check_control() == "stop",
                                    ):
                                        self.ui_queue.put(("done", "ESC ile durduruldu."))
                                        return
                                    last_brush_level = cur_lvl
                                    slider_cur_lvl = cur_lvl
                                    m_chk, undo_ok, undo_mode_hint = self._probe_brush_dot_and_undo(
                                        self.brush_bar_rect,
                                        plan.canvas_rect,
                                        lvl=cur_lvl,
                                        high_end=session_high_end,
                                        rblx=rblx,
                                        before_np=before_c,
                                        undo_hint=undo_mode_hint,
                                        check_abort=lambda: check_control() == "stop",
                                        skip_slider=True,
                                    )
                                    if m_chk >= 1.0:
                                        best_meas = m_chk
                                        best_lvl = cur_lvl
                                    break
                                else:
                                    # If slider stopped responding at same measurement, only stop if we didn't bracket it
                                    if prev_meas_loop > 0 and abs(meas_px - prev_meas_loop) < 0.5 and (hi_lvl - lo_lvl) < 0.03:
                                        break
                                    prev_meas_loop = meas_px
                                    if meas_px > target_px:
                                        hi_lvl = min(hi_lvl, cur_lvl)
                                        if lo_lvl > 0.0:
                                            cur_lvl = max(0.0, 0.5 * (lo_lvl + hi_lvl))
                                        elif rblx:
                                            cur_lvl = max(0.0, cur_lvl * max(0.25, (target_px - 0.5) / max(1.0, meas_px - 0.5)))
                                        else:
                                            cur_lvl = max(0.0, cur_lvl * (target_px / meas_px) ** 0.6)
                                    else:
                                        lo_lvl = max(lo_lvl, cur_lvl)
                                        base_lvl = max(0.04, cur_lvl)
                                        if hi_lvl < 1.0:
                                            cur_lvl = min(1.0, 0.5 * (lo_lvl + hi_lvl))
                                        elif rblx:
                                            cur_lvl = min(1.0, base_lvl * max(1.12, (target_px - 0.5) / max(1.0, meas_px - 0.5)))
                                        else:
                                            cur_lvl = min(1.0, base_lvl * (target_px / meas_px) ** 0.6)
                                    last_brush_level = cur_lvl

                            # NEVER leave the brush thinner than target if we already measured a safe non-gapping size!
                            if (
                                no_undersize
                                and best_safe_lvl is not None
                                and best_meas < target_px - 0.5
                                and (is_scanline_fill or best_safe_meas <= target_px * 1.45 + 2.0)
                            ):
                                best_lvl = best_safe_lvl
                                best_meas = best_safe_meas

                            # Guarantee the physical slider matches `best_lvl` (never left on a failed/too-thin probe!)
                            if not has_lut_init and best_meas >= 1.0 and abs(best_lvl - slider_cur_lvl) >= 0.004:
                                if not select_brush_size(
                                    self.brush_bar_rect,
                                    level=best_lvl,
                                    high_at_end=session_high_end,
                                    step_delay=0.07 if rblx else 0.05,
                                    roblox_mode=rblx,
                                    check_abort=lambda: check_control() == "stop",
                                ):
                                    self.ui_queue.put(("done", "ESC ile durduruldu."))
                                    return
                                slider_cur_lvl = best_lvl
                            if best_meas >= 1.0:
                                last_brush_level = best_lvl
                                if is_scanline_fill:
                                    # Lock exact verified non-striping slider level across ALL scanline layers
                                    # so Layer 2+ LUT interpolation NEVER rounds down to 1 piksel on Roblox!
                                    locked_scanline_brush = (target_px, best_lvl)

                            # Auto-calibrate a full-range multi-point live LUT on Roblox when the user skipped
                            # 'Otomatik Ölç' — works even when Layer 1 is a thin 3px Sketch (`Eskiz ile başla`)!
                            if not has_lut_init and session_lut:
                                distinct_brushes = {
                                    round(float(l_p.brush_px), 1)
                                    for l_p in plan.layers
                                    if l_p.brush_px is not None
                                }
                                has_multi_brushes = len(distinct_brushes) >= 2
                                max_plan_px = max(distinct_brushes) if distinct_brushes else target_px
                                if rblx and undo_ok and has_multi_brushes:
                                    # Always cover thin (0.0), mid (~0.35), and thick (~0.78) anchors so thick
                                    # base coats (18-24px) NEVER extrapolate from a 0..0.06 sketch probe!
                                    target_anchors = [0.0, 0.35, 0.78] if max_plan_px >= 8.0 else [0.0, 0.35]
                                    extra_probes: List[float] = []
                                    for anc in target_anchors:
                                        tol_a = 0.04 if anc == 0.0 else 0.11
                                        if all(abs(l_v - anc) > tol_a for l_v, _ in session_lut):
                                            extra_probes.append(anc)
                                    probed_extra = False
                                    for ep_lvl in extra_probes:
                                        if not wait_if_paused(layer.hex_code, pct):
                                            self.ui_queue.put(("done", "ESC ile durduruldu."))
                                            return
                                        m_ep, u_ep, undo_mode_hint = self._probe_brush_dot_and_undo(
                                            self.brush_bar_rect,
                                            plan.canvas_rect,
                                            lvl=ep_lvl,
                                            high_end=session_high_end,
                                            rblx=True,
                                            before_np=before_c,
                                            undo_hint=undo_mode_hint,
                                            check_abort=lambda: check_control() == "stop",
                                            skip_slider=False,
                                        )
                                        undo_ok = u_ep
                                        probed_extra = True
                                        if m_ep >= 1.0:
                                            session_lut.append((ep_lvl, m_ep))
                                        if not undo_ok:
                                            break
                                    if probed_extra:
                                        # Restore Layer 1's verified exact brush level right after curve calibration
                                        if best_meas >= 1.0 and (target_px - 0.5 <= best_meas <= target_px + tol_px):
                                            restore_lvl = best_lvl
                                        else:
                                            restore_lvl = map_brush_px_to_level(
                                                target_px,
                                                brush_max_px=eff_max_px,
                                                brush_lut=session_lut,
                                                nonlinear_paint=False,
                                            )
                                            brush_auto_corrected = True
                                        if not select_brush_size(
                                            self.brush_bar_rect,
                                            level=restore_lvl,
                                            high_at_end=session_high_end,
                                            step_delay=0.07,
                                            roblox_mode=True,
                                            check_abort=lambda: check_control() == "stop",
                                        ):
                                            self.ui_queue.put(("done", "ESC ile durduruldu."))
                                            return
                                        last_brush_level = restore_lvl
                                        slider_cur_lvl = restore_lvl

                                min_l = min(l_v for l_v, _ in session_lut)
                                min_p = min(p_v for _, p_v in session_lut)
                                max_p = max(p_v for _, p_v in session_lut)
                                if min_l > 0.01 and max_p > 1.5 and ((not rblx) or min_p <= 2.2):
                                    session_lut.insert(0, (0.0, 1.0))

                                needs_corr = (
                                    (not is_scanline_fill)
                                    and (best_meas < target_px - 0.5 or abs(best_meas - target_px) > tol_px)
                                )
                                if needs_corr and not brush_auto_corrected:
                                    corr_lvl = map_brush_px_to_level(
                                        target_px,
                                        brush_max_px=eff_max_px,
                                        brush_lut=session_lut,
                                        nonlinear_paint=not rblx,
                                    )
                                    if last_brush_level is None or abs(corr_lvl - last_brush_level) >= 0.015:
                                        if not select_brush_size(
                                            self.brush_bar_rect,
                                            level=corr_lvl,
                                            high_at_end=session_high_end,
                                            step_delay=0.07 if rblx else 0.05,
                                            roblox_mode=rblx,
                                            check_abort=lambda: check_control() == "stop",
                                        ):
                                            self.ui_queue.put(("done", "ESC ile durduruldu."))
                                            return
                                        last_brush_level = corr_lvl
                                        brush_auto_corrected = True

                            # Universal MS Paint precision fine-tuner (Ctrl+Numpad- / Ctrl+Numpad+):
                            # Works for ANY target size (3px, 4px, 10px, 24px...) regardless of slider pill padding,
                            # Pencil vs Brush curve, or %93 canvas zoom!
                            if (
                                best_meas >= 1.0
                                and abs(best_meas - target_px) > tol_px
                                and undo_ok
                                and not rblx
                                and "paint" in get_foreground_window_title().lower()
                            ):
                                for _kb_round in range(2):
                                    diff_px = int(round(target_px - best_meas))
                                    if abs(diff_px) == 0:
                                        break
                                    n_taps = min(28, abs(diff_px))
                                    vk_step = VK_ADD if diff_px > 0 else VK_SUBTRACT
                                    for _ in range(n_taps):
                                        if check_control() == "stop":
                                            self.ui_queue.put(("done", "ESC ile durduruldu."))
                                            return
                                        press_ctrl_combo(vk_step)
                                        time.sleep(0.026)
                                    m_kb, undo_ok, undo_mode_hint = self._probe_brush_dot_and_undo(
                                        self.brush_bar_rect,
                                        plan.canvas_rect,
                                        lvl=best_lvl,
                                        high_end=session_high_end,
                                        rblx=rblx,
                                        before_np=before_c,
                                        undo_hint=undo_mode_hint,
                                        check_abort=lambda: check_control() == "stop",
                                        skip_slider=True,
                                    )
                                    if m_kb < 1.0 or not undo_ok:
                                        break
                                    best_meas = m_kb
                                    if abs(best_meas - target_px) <= tol_px:
                                        break

                        if best_meas >= 1.0:
                            is_ok_disp = (
                                (target_px - 0.5 <= best_meas <= target_px + tol_px)
                                if no_undersize
                                else (abs(best_meas - target_px) <= tol_px)
                            )
                            if is_ok_disp:
                                verified_brush_note = f"🔍 Fırça doğrulandı: {best_meas:.0f} px ✓"
                            elif brush_auto_corrected:
                                verified_brush_note = (
                                    f"🔍 Fırça uyarlandı (~{best_meas:.0f}→{target_px:.0f} px)"
                                )
                            else:
                                verified_brush_note = (
                                    f"⚠️ Gerçek fırça ~{best_meas:.0f} px (Hedef: {target_px:.0f} px)"
                                )
                            self.ui_queue.put(
                                (
                                    "hud",
                                    verified_brush_note,
                                    "Çizim başlıyor...",
                                    pct,
                                    layer.hex_code,
                                    False,
                                    False,
                                )
                            )
                        if rblx and layer.strokes and layer.strokes[0]:
                            if not hover_settle_on_canvas(layer.strokes[0][0], check_abort=lambda: check_control() == "stop"):
                                self.ui_queue.put(("done", "ESC ile durduruldu."))
                                return

                # Draw all strokes of this color layer (1px HD detail layers use exact sub-pixel draw_polyline!)
                if not wait_if_paused(layer.hex_code, pct):
                    self.ui_queue.put(("done", "ESC ile durduruldu."))
                    return
                use_polyline_st = (not use_artist) or layer.is_detail
                use_smooth_sp = bool(getattr(layer, "smooth_spline", False))
                st_pt_delay = max(pt_delay, 0.0042) if layer_tool == "smudge" else pt_delay
                for st in active_strokes:
                    if layer_tool == "lasso":
                        ok = draw_lasso_polygon(
                            st,
                            point_delay=pt_delay,
                            stroke_delay=st_delay,
                            roblox_mode=rblx,
                            check_control=check_control,
                        )
                    elif use_polyline_st:
                        ok = draw_polyline(
                            st,
                            point_delay=st_pt_delay,
                            stroke_delay=st_delay,
                            roblox_mode=rblx,
                            check_control=check_control,
                        )
                    else:
                        ok = draw_human_stroke(
                            st,
                            point_delay=st_pt_delay,
                            stroke_delay=st_delay,
                            roblox_mode=rblx,
                            check_control=check_control,
                            smooth_spline=use_smooth_sp,
                        )
                    if not ok:
                        self.ui_queue.put(("done", "ESC ile durduruldu."))
                        return
                    if painted_mask_u8 is not None and not layer.is_outline and layer_tool != "smudge" and plan.draw_bounds is not None:
                        dx_m, dy_m, _dw_m, _dh_m = plan.draw_bounds
                        if layer_tool == "lasso" and len(st) >= 3:
                            pts_m = np.array([(p[0] - dx_m, p[1] - dy_m) for p in st], dtype=np.int32).reshape(-1, 2)
                            cv2.fillPoly(painted_mask_u8, [pts_m], 255, lineType=cv2.LINE_8)
                        else:
                            tk_m = max(2, int(round(float(layer.brush_px or 3.0))))
                            if len(st) == 1:
                                cv2.circle(painted_mask_u8, (st[0][0] - dx_m, st[0][1] - dy_m), max(1, tk_m // 2), 255, -1)
                            elif len(st) >= 2:
                                pts_m = np.array([(p[0] - dx_m, p[1] - dy_m) for p in st], dtype=np.int32).reshape(-1, 1, 2)
                                cv2.polylines(painted_mask_u8, [pts_m], False, 255, thickness=tk_m, lineType=cv2.LINE_8)
                    done_strokes += 1
                    done_work_eta += 1.0 + float(len(st)) * 0.06
                    now = time.perf_counter()
                    if now - last_ui_update >= 0.12:
                        last_ui_update = now
                        pct = (done_strokes / total_strokes) * 100.0
                        active_elapsed = max(0.5, (now - start_t) - paused_accum_s)
                        work_frac = max(1e-4, min(0.999, done_work_eta / total_work_eta))
                        raw_rem = (active_elapsed / work_frac) * (1.0 - work_frac)
                        # Blend gently with plan estimate during first 8% of work so startup brush probes never spike ETA!
                        if plan.estimated_seconds > 0 and work_frac < 0.08:
                            blend_w = work_frac / 0.08
                            est_rem = plan.estimated_seconds * (1.0 - work_frac)
                            rem = blend_w * raw_rem + (1.0 - blend_w) * est_rem
                        else:
                            rem = raw_rem
                        paused = self.pause_event.is_set()
                        self.ui_queue.put(
                            (
                                "hud",
                                f"{'DURAKLATILDI — ' if paused else ''}Renk {layer_idx}/{len(plan.layers)} ({layer.hex_code}) • %{pct:.0f}",
                                f"Darbe: {done_strokes}/{total_strokes}  |  Kalan: {format_duration(rem)}",
                                pct,
                                layer.hex_code,
                                False,
                                paused,
                            )
                        )
                done_work_eta += w_layer_eta

                # 15ms Real-Time Live Brush Adaptation (zero test scratches, zero lag!):
                # Right after the first substantial layer of each brush tier finishes on Roblox,
                # check actual painted coverage along its stroke cores — if Roblox painted too thin
                # (causing oval/spiral gaps!), immediately boost that brush tier for all remaining layers!
                if (
                    rblx
                    and self.brush_bar_rect is not None
                    and plan.draw_bounds is not None
                    and layer.brush_px is not None
                    and layer.brush_px >= 4.0
                    and not layer.is_outline
                    and layer_tool == "brush"
                    and layer_opacity >= 0.90
                    and len(active_strokes) >= 3
                    and last_brush_level is not None
                    and last_brush_level < 0.96
                ):
                    b_tier_k = int(round(max(5.0, float(layer.brush_px)) if no_1px_roblox else float(layer.brush_px)))
                    if b_tier_k not in adapted_brush_tiers:
                        adapted_brush_tiers.add(b_tier_k)
                        act_chk = _capture_clean_draw_bounds()
                        if act_chk is not None:
                            dx_c, dy_c, dw_c, dh_c = plan.draw_bounds
                            exp_m = np.zeros((dh_c, dw_c), dtype=np.uint8)
                            tk_c = max(2, int(round(float(layer.brush_px) * 0.70)))
                            for st_chk in active_strokes[:45]:
                                if len(st_chk) >= 2:
                                    pts_chk = np.array([(p[0] - dx_c, p[1] - dy_c) for p in st_chk], dtype=np.int32).reshape(-1, 1, 2)
                                    cv2.polylines(exp_m, [pts_chk], False, 255, thickness=tk_c, lineType=cv2.LINE_8)
                            exp_bool = exp_m > 0
                            if int(np.sum(exp_bool)) >= 60:
                                tgt_col_lab = _rgb_array_to_lab(np.array([[layer.rgb]], dtype=np.uint8)).astype(np.float32)[0, 0]
                                act_pix_lab = _rgb_array_to_lab(act_chk[exp_bool].reshape(1, -1, 3)).astype(np.float32)[0]
                                cov_frac = float(np.mean(np.linalg.norm(act_pix_lab - tgt_col_lab, axis=1) <= 42.0))
                                if cov_frac < 0.78:
                                    boost_amt = 0.085 if cov_frac < 0.58 else 0.055
                                    brush_tier_boost[b_tier_k] = min(0.22, brush_tier_boost.get(b_tier_k, 0.0) + boost_amt)
                                    self.ui_queue.put(
                                        (
                                            "hud",
                                            f"🎛️ Fırça canlı uyarlandı (+%{int(round(boost_amt*100))})",
                                            f"Boşluk algılandı (%{int(round(cov_frac*100))} doluluk) — sonraki katmanlar kalınlaştırıldı",
                                            (done_strokes / total_strokes) * 100.0,
                                            layer.hex_code,
                                            False,
                                            False,
                                        )
                                    )

                # Mid-drawing live checkpoint (~58% progress): skipped in Fast Mode to keep Fast Mode ultra-fast!
                if (
                    can_visual_fix
                    and not is_fast_mode
                    and not mid_fix_done
                    and painted_mask_u8 is not None
                    and done_strokes >= int(total_strokes * 0.58)
                    and layer_idx < len(plan.layers)
                ):
                    mid_fix_done = True
                    if not _ensure_brush_and_full_opacity((done_strokes / total_strokes) * 100.0, layer.hex_code):
                        self.ui_queue.put(("done", "ESC ile durduruldu."))
                        return
                    _m_rep, _m_s0, _m_s1 = _run_live_visual_repair(
                        only_white_in_mask=painted_mask_u8,
                        max_rounds=1,
                        hud_pct=(done_strokes / total_strokes) * 100.0,
                        phase_tag="Ara Boşluk Kontrolü",
                    )
                    if check_control() == "stop":
                        self.ui_queue.put(("done", "ESC ile durduruldu."))
                        return

            # Always restore Brush tool + 100% Opacity before end-of-drawing visual repair or exit!
            if check_control() != "stop":
                _ensure_brush_and_full_opacity(99.0, "#38bdf8")

            # End-of-drawing Full Visual Diff & Auto-Repair (fast 1-pass in Fast Mode, 2-pass in Quality modes!)
            if can_visual_fix and check_control() != "stop":
                n_rep, sim_b, sim_a = _run_live_visual_repair(
                    only_white_in_mask=None,
                    max_rounds=1 if is_fast_mode else 2,
                    hud_pct=99.5,
                    phase_tag="Hızlı Görsel Kontrol" if is_fast_mode else "Canlı Görsel Onarım",
                )
                if check_control() == "stop":
                    self.ui_queue.put(("done", "ESC ile durduruldu."))
                    return
                if n_rep > 0:
                    visual_fix_note = f"🩺 {n_rep} hata onarıldı (Ekran uyumu: %{sim_b:.1f}→%{sim_a:.1f})"
                elif sim_a > 0.0:
                    visual_fix_note = f"🩺 Ekran kontrolü: %{sim_a:.1f} uyumlu ✓"

            elapsed_total = time.perf_counter() - start_t
            tails = [t for t in (verified_brush_note, visual_fix_note) if t]
            done_tail = (" • " + " • ".join(tails)) if tails else ""
            self.ui_queue.put(("done", f"Çizim tamamlandı! ({format_duration(elapsed_total)}){done_tail}"))
        except Exception as exc:
            self.stop_event.set()
            self.ui_queue.put(("done", f"Hata oluştu: {exc}"))
        finally:
            watcher_done.set()
            mouse_up()

    def _poll_worker_events(self) -> None:
        try:
            while True:
                item = self.ui_queue.get_nowait()
                kind = item[0]
                if kind == "hud" and self.hud:
                    _, title, sub, pct, hx, waiting, paused = item
                    self.hud.update_state(title, sub, pct, hex_color=hx, waiting_layer=waiting, paused=paused)
                elif kind == "hud_pause" and self.hud:
                    paused = item[1]
                    self.hud.btn_pause.configure(text="Devam (F8)" if paused else "Duraklat (F8)")
                    if paused:
                        self.hud.sub_lbl.configure(text="DURAKLATILDI — Devam etmek için F8 • İptal: ESC")
                elif kind == "hud_vis" and self.hud:
                    self.hud.set_visible(bool(item[1]))
                elif kind == "ghost_vis":
                    if self.ghost_overlay is not None:
                        self.ghost_overlay.set_visible(bool(item[1]))
                elif kind == "clipboard":
                    self._copy_text_to_clipboard(item[1])
                elif kind == "test_done":
                    self._restore_root()
                    self.lbl_status.configure(text=item[1], fg="#34d399")
                elif kind == "brush_lut_done":
                    self._restore_root()
                    measured = item[1]
                    if len(measured) >= 2:
                        self.brush_lut = measured
                        self._refresh_brush_label()
                        pts_str = ", ".join(f"%{int(l*100)}→{p:.0f}px" for l, p in measured)
                        self.lbl_status.configure(
                            text=f"🎯 Fırça çubuğu ölçüldü ({len(measured)} nokta): {pts_str}",
                            fg="#34d399",
                        )
                    else:
                        self.lbl_status.configure(
                            text="⚠️ Fırça ölçümünde nokta algılanamadı — tuval boş (beyaz) ve seçili renk koyu (Siyah) olsun!",
                            fg="#fbbf24",
                        )
                elif kind == "cpu_done":
                    _, token, plan, rect, plan_key = item
                    if token == self._cpu_token:
                        self._cpu_running = False
                        use_ai_now = self._is_gpu_mode_active()
                        if not self.is_drawing and not use_ai_now:
                            self.current_plan = plan
                            self._cpu_plan_key = plan_key
                            self._redraw_preview_canvases()
                            self._update_stats_bar(plan, rect)
                elif kind == "cpu_err":
                    _, token, err_msg = item
                    if token == self._cpu_token:
                        self._cpu_running = False
                        self.lbl_stats.configure(text=f"Önizleme hatası: {err_msg}", fg="#f87171")
                elif kind == "opt_prog":
                    _, token, pct, msg = item
                    if token == self._opt_token and not self.is_drawing:
                        self.lbl_status.configure(text=f"{msg} (%{pct:.0f})", fg="#c084fc")
                        self.lbl_stats.configure(text=f"{msg}  •  %{pct:.0f}", fg="#c084fc")
                elif kind == "ai_opt_ready":
                    _, token, ai_res, _rect = item
                    if token == self._opt_token:
                        self.btn_optimize.configure(
                            text="✨ En İyi Ayarı Otomatik Bul (En Yüksek Benzerlik)", state="normal"
                        )
                        if not self.is_drawing and self._is_gpu_mode_active():
                            self._apply_optimized_settings(ai_res["settings"])
                            self._ai_plan_key = None
                            self._start_ai_plan_async(status_override=f"✨ {ai_res['summary']}")
                elif kind == "opt_done":
                    _, token, res, rect = item
                    if token == self._opt_token:
                        self.btn_optimize.configure(
                            text="✨ En İyi Ayarı Otomatik Bul (En Yüksek Benzerlik)", state="normal"
                        )
                        if not self.is_drawing:
                            self._cancel_background_jobs(cancel_opt=False, cancel_ai=False, cancel_cpu=True)
                            self._apply_optimized_settings(res["settings"])
                            plan = res["plan"]
                            self.current_plan = plan
                            self._cpu_plan_key = self._current_cpu_key(rect)
                            self._redraw_preview_canvases()
                            self._update_stats_bar(plan, rect)
                            self.lbl_status.configure(text=f"✨ {res['summary']}", fg="#34d399")
                elif kind == "opt_err":
                    _, token, err_msg = item
                    if token == self._opt_token:
                        self.btn_optimize.configure(
                            text="✨ En İyi Ayarı Otomatik Bul (En Yüksek Benzerlik)", state="normal"
                        )
                        self.lbl_status.configure(text=f"Oto-ayar hatası: {err_msg}", fg="#f87171")
                elif kind == "ai_prog":
                    _, token, pct, msg = item
                    if token == self._ai_token:
                        p_fg = "#2dd4bf" if self.gallery_mode_var.get() else ("#fbbf24" if self.master_mode_var.get() else "#c084fc")
                        self.lbl_status.configure(text=f"{msg} (%{pct:.0f})", fg=p_fg)
                        self.lbl_stats.configure(text=f"{msg}  •  %{pct:.0f}", fg=p_fg)
                elif kind == "ai_preview":
                    _, token, snap_img = item
                    if token == self._ai_token and self._ai_running:
                        pw_p = max(1, self.prev_canvas.winfo_width())
                        ph_p = max(1, self.prev_canvas.winfo_height())
                        self._prev_tk = self._fit_to_widget(snap_img, self.prev_canvas)
                        self._prev_tk_key = None
                        self.prev_canvas.delete("all")
                        if self._prev_tk:
                            self.prev_canvas.create_image(pw_p // 2, ph_p // 2, image=self._prev_tk)
                        is_g = bool(self.gallery_mode_var.get())
                        is_m = bool(self.master_mode_var.get())
                        self.prev_canvas.create_rectangle(
                            pw_p // 2 - 160, 10, pw_p // 2 + 160, 36,
                            fill="#0e2a2f" if is_g else ("#2a1d0f" if is_m else "#1e1b4b"),
                            outline="#14b8a6" if is_g else ("#f59e0b" if is_m else "#a855f7"),
                            width=1, tags="ai_busy"
                        )
                        self.prev_canvas.create_text(
                            pw_p // 2, 23,
                            text=(
                                "⏳ Galeri Pro yarı saydam katmanları boyuyor..."
                                if is_g
                                else ("⏳ Usta Ressam aşama aşama çiziyor..." if is_m else "⏳ Canlı AI v2 önizleme güncelleniyor...")
                            ),
                            fill="#ccfbf1" if is_g else ("#fef3c7" if is_m else "#e9d5ff"),
                            font=("Segoe UI", 9, "bold"), tags="ai_busy"
                        )
                elif kind == "ai_done":
                    _, token, plan, rect, plan_key = item
                    if token == self._ai_token:
                        self._ai_running = False
                        self.btn_ai_run.configure(text="🧠 GPU Hesapla", state="normal")
                        self.btn_master_run.configure(text="👑 Usta Hesapla", state="normal")
                        if hasattr(self, "btn_gallery_run"):
                            self.btn_gallery_run.configure(text="✨ Galeri Hesapla", state="normal")
                        self._ai_plan_key = plan_key
                        self.current_plan = plan
                        self._prev_tk_key = None
                        self._redraw_preview_canvases()
                        self._update_stats_bar(plan, rect)
                        if self.gallery_mode_var.get():
                            g_st = getattr(plan, "gallery_style", "Galeri Pro")
                            done_msg = f"✨ Galeri Pro [{g_st}] hazır! Benzerlik %{plan.similarity_score:.1f} • {plan.total_strokes:,} akıcı darbe"
                        elif self.master_mode_var.get():
                            done_msg = f"👑 Usta Ressam hazır! Benzerlik %{plan.similarity_score:.1f} • {plan.total_strokes:,} kavisli darbe"
                        else:
                            done_msg = f"🧠 AI Ressam (GPU) hazır! Benzerlik %{plan.similarity_score:.1f} • {plan.total_strokes:,} kavisli darbe"
                        self.lbl_status.configure(text=done_msg, fg="#34d399")
                elif kind == "ai_err":
                    _, token, err_msg = item
                    if token == self._ai_token:
                        self._ai_running = False
                        self.prev_canvas.delete("ai_busy")
                        self.btn_ai_run.configure(text="🧠 GPU Hesapla", state="normal")
                        self.btn_master_run.configure(text="👑 Usta Hesapla", state="normal")
                        if hasattr(self, "btn_gallery_run"):
                            self.btn_gallery_run.configure(text="✨ Galeri Hesapla", state="normal")
                        self.lbl_status.configure(text=f"Planlama hatası: {err_msg}", fg="#f87171")
                        self.lbl_stats.configure(text=f"Planlama hatası: {err_msg}", fg="#f87171")
                elif kind == "done":
                    msg = item[1]
                    self.is_drawing = False
                    self._close_ghost_overlay()
                    if self.hud:
                        self.hud.close()
                        self.hud = None
                    self._restore_root()
                    self.lbl_status.configure(text=msg, fg="#34d399" if "tamamlandı" in msg else "#fbbf24")
        except queue.Empty:
            pass
        except Exception as exc:
            self.lbl_status.configure(text=f"Arayüz uyarısı: {exc}", fg="#fbbf24")
        finally:
            try:
                if self.root.winfo_exists():
                    self.root.after(40, self._poll_worker_events)
            except Exception:
                pass

    def _on_close(self) -> None:
        self.stop_event.set()
        self.layer_continue_event.set()
        mouse_up()
        self._close_ghost_overlay()
        if self.hud:
            self.hud.close()
        self.root.destroy()


def main() -> None:
    enable_dpi_awareness()
    root = tk.Tk()
    AutoPainterApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
