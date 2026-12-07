"""
Profile storage for saving/loading calibration setups (canvas rect, palette swatches, HEX box coords, speed settings).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from image_processor import PaletteSwatch


PROFILES_DIR = Path(__file__).resolve().parent / "profiles"


@dataclass
class CalibrationProfile:
    name: str = "Varsayılan"
    canvas_rect: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h)
    palette: List[PaletteSwatch] = field(default_factory=list)
    hex_open_xy: Optional[Tuple[int, int]] = None
    hex_box_xy: Optional[Tuple[int, int]] = None
    hex_confirm_xy: Optional[Tuple[int, int]] = None
    hex_include_hash: bool = False
    wheel_rect: Optional[Tuple[int, int, int, int]] = None
    wheel_samples: List[PaletteSwatch] = field(default_factory=list)
    val_bar_rect: Optional[Tuple[int, int, int, int]] = None
    val_top_bright: bool = True
    brush_bar_rect: Optional[Tuple[int, int, int, int]] = None
    brush_high_end: bool = True
    brush_max_px: int = 248
    brush_lut: List[Tuple[float, float]] = field(default_factory=list)
    auto_verify_brush: bool = True
    opacity_bar_rect: Optional[Tuple[int, int, int, int]] = None
    opacity_high_end: bool = True
    smudge_xy: Optional[Tuple[int, int]] = None
    brush_tool_xy: Optional[Tuple[int, int]] = None
    lasso_tool_xy: Optional[Tuple[int, int]] = None
    roblox_mode: bool = False
    speed_preset: str = "hizli"  # "turbo" | "hizli" | "normal" | "roblox"
    brush_step: int = 3
    num_colors: int = 24
    no_white_color: bool = False
    add_outline: bool = False
    smooth_edges: bool = True
    artist_mode: bool = True
    fast_smart_mode: bool = False
    hd_detail_pass: bool = True
    ai_mode: bool = False
    ai_quality: str = "dengeli"
    master_mode: bool = False
    master_expert: str = "auto"
    master_style: str = "classic"
    master_sketch: bool = True
    gallery_mode: bool = False
    gallery_style: str = "auto"  # "super_hybrid" | "auto" | "glaze" | "cel" | "ultra_detail"
    use_opacity_glaze: bool = True
    use_smudge_blend: bool = False
    use_lasso_fill: bool = False
    fit_mode: str = "fit"  # "fit" | "cover" | "ambient" | "stretch"
    pixel_grid_mode: bool = False
    grid_cols: int = 32
    grid_rows: int = 32

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "canvas_rect": list(self.canvas_rect) if self.canvas_rect else None,
            "palette": [s.to_dict() for s in self.palette],
            "hex_open_xy": list(self.hex_open_xy) if self.hex_open_xy else None,
            "hex_box_xy": list(self.hex_box_xy) if self.hex_box_xy else None,
            "hex_confirm_xy": list(self.hex_confirm_xy) if self.hex_confirm_xy else None,
            "hex_include_hash": self.hex_include_hash,
            "wheel_rect": list(self.wheel_rect) if self.wheel_rect else None,
            "wheel_samples": [s.to_dict() for s in self.wheel_samples],
            "val_bar_rect": list(self.val_bar_rect) if self.val_bar_rect else None,
            "val_top_bright": self.val_top_bright,
            "brush_bar_rect": list(self.brush_bar_rect) if self.brush_bar_rect else None,
            "brush_high_end": self.brush_high_end,
            "brush_max_px": self.brush_max_px,
            "brush_lut": [[float(l), float(p)] for l, p in self.brush_lut],
            "auto_verify_brush": self.auto_verify_brush,
            "opacity_bar_rect": list(self.opacity_bar_rect) if self.opacity_bar_rect else None,
            "opacity_high_end": self.opacity_high_end,
            "smudge_xy": list(self.smudge_xy) if self.smudge_xy else None,
            "brush_tool_xy": list(self.brush_tool_xy) if self.brush_tool_xy else None,
            "lasso_tool_xy": list(self.lasso_tool_xy) if self.lasso_tool_xy else None,
            "roblox_mode": self.roblox_mode,
            "speed_preset": self.speed_preset,
            "brush_step": self.brush_step,
            "num_colors": self.num_colors,
            "no_white_color": self.no_white_color,
            "add_outline": self.add_outline,
            "smooth_edges": self.smooth_edges,
            "artist_mode": self.artist_mode,
            "fast_smart_mode": self.fast_smart_mode,
            "hd_detail_pass": self.hd_detail_pass,
            "ai_mode": self.ai_mode,
            "ai_quality": self.ai_quality,
            "master_mode": self.master_mode,
            "master_expert": self.master_expert,
            "master_style": self.master_style,
            "master_sketch": self.master_sketch,
            "gallery_mode": self.gallery_mode,
            "gallery_style": self.gallery_style,
            "use_opacity_glaze": self.use_opacity_glaze,
            "use_smudge_blend": self.use_smudge_blend,
            "use_lasso_fill": self.use_lasso_fill,
            "fit_mode": self.fit_mode,
            "pixel_grid_mode": self.pixel_grid_mode,
            "grid_cols": self.grid_cols,
            "grid_rows": self.grid_rows,
        }

    @staticmethod
    def from_dict(d: Dict) -> "CalibrationProfile":
        def _pt(val) -> Optional[Tuple[int, int]]:
            if val and len(val) == 2:
                return (int(val[0]), int(val[1]))
            return None

        def _rect(val) -> Optional[Tuple[int, int, int, int]]:
            if val and len(val) == 4:
                return (int(val[0]), int(val[1]), int(val[2]), int(val[3]))
            return None

        canvas_rect = _rect(d.get("canvas_rect"))
        return CalibrationProfile(
            name=str(d.get("name", "Profil")),
            canvas_rect=canvas_rect,
            palette=[PaletteSwatch.from_dict(x) for x in d.get("palette", [])],
            hex_open_xy=_pt(d.get("hex_open_xy")),
            hex_box_xy=_pt(d.get("hex_box_xy")),
            hex_confirm_xy=_pt(d.get("hex_confirm_xy")),
            hex_include_hash=bool(d.get("hex_include_hash", False)),
            wheel_rect=_rect(d.get("wheel_rect")),
            wheel_samples=[PaletteSwatch.from_dict(x) for x in d.get("wheel_samples", [])],
            val_bar_rect=_rect(d.get("val_bar_rect")),
            val_top_bright=bool(d.get("val_top_bright", True)),
            brush_bar_rect=_rect(d.get("brush_bar_rect")),
            brush_high_end=bool(d.get("brush_high_end", True)),
            brush_max_px=int(d.get("brush_max_px", 248)),
            brush_lut=[(float(x[0]), float(x[1])) for x in d.get("brush_lut", []) if len(x) == 2],
            auto_verify_brush=bool(d.get("auto_verify_brush", True)),
            opacity_bar_rect=_rect(d.get("opacity_bar_rect")),
            opacity_high_end=bool(d.get("opacity_high_end", True)),
            smudge_xy=_pt(d.get("smudge_xy")),
            brush_tool_xy=_pt(d.get("brush_tool_xy")),
            lasso_tool_xy=_pt(d.get("lasso_tool_xy")),
            roblox_mode=bool(d.get("roblox_mode", False)),
            speed_preset=str(d.get("speed_preset", "hizli")),
            brush_step=int(d.get("brush_step", 3)),
            num_colors=int(d.get("num_colors", 24)),
            no_white_color=bool(d.get("no_white_color", False)),
            add_outline=bool(d.get("add_outline", False)),
            smooth_edges=bool(d.get("smooth_edges", True)),
            artist_mode=bool(d.get("artist_mode", True)),
            fast_smart_mode=bool(d.get("fast_smart_mode", False)),
            hd_detail_pass=bool(d.get("hd_detail_pass", True)),
            ai_mode=bool(d.get("ai_mode", False)),
            ai_quality=str(d.get("ai_quality", "dengeli")),
            master_mode=bool(d.get("master_mode", False)),
            master_expert=str(d.get("master_expert", "auto")),
            master_style=str(d.get("master_style", "classic")),
            master_sketch=bool(d.get("master_sketch", True)),
            gallery_mode=bool(d.get("gallery_mode", False)),
            gallery_style=str(d.get("gallery_style", "auto")),
            use_opacity_glaze=bool(d.get("use_opacity_glaze", True)),
            use_smudge_blend=bool(d.get("use_smudge_blend", False)),
            use_lasso_fill=bool(d.get("use_lasso_fill", False)),
            fit_mode=str(d.get("fit_mode", "fit")),
            pixel_grid_mode=bool(d.get("pixel_grid_mode", False)),
            grid_cols=int(d.get("grid_cols", 32)),
            grid_rows=int(d.get("grid_rows", 32)),
        )


def _safe_filename(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_", " ") else "_" for ch in name).strip()
    return cleaned or "profil"


def list_profiles() -> List[str]:
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(p.stem for p in PROFILES_DIR.glob("*.json"))


def save_profile(profile: CalibrationProfile) -> Path:
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    path = PROFILES_DIR / f"{_safe_filename(profile.name)}.json"
    path.write_text(json.dumps(profile.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_profile(name: str) -> Optional[CalibrationProfile]:
    path = PROFILES_DIR / f"{_safe_filename(name)}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return CalibrationProfile.from_dict(data)
