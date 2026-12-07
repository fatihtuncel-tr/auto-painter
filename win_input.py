"""
Windows native mouse/keyboard automation, DPI awareness, 1ms timer resolution, and global hotkeys.
Uses pure Win32 SendInput (without conflicting SetCursorPos calls) so Windows 11 MS Paint (WinUI3),
browsers, and Roblox 2D canvases reliably receive continuous drag/pointer events.
"""

from __future__ import annotations

import atexit
import ctypes
from ctypes import wintypes
import math
import random
import time
from typing import Callable, Optional, Tuple

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
winmm = ctypes.windll.winmm

_TIMER_ENABLED = False


def enable_high_res_timer() -> None:
    """Set Windows multimedia timer resolution to 1ms so short sleeps don't stall for 15.6ms."""
    global _TIMER_ENABLED
    if not _TIMER_ENABLED:
        try:
            winmm.timeBeginPeriod(1)
            _TIMER_ENABLED = True
            atexit.register(disable_high_res_timer)
        except Exception:
            pass


def disable_high_res_timer() -> None:
    global _TIMER_ENABLED
    if _TIMER_ENABLED:
        try:
            winmm.timeEndPeriod(1)
        except Exception:
            pass
        _TIMER_ENABLED = False


# --- DPI Awareness ---
def enable_dpi_awareness() -> None:
    """Enable per-monitor DPI awareness so screen coordinates match physical pixels."""
    enable_high_res_timer()
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                user32.SetProcessDPIAware()
            except Exception:
                pass


# --- Virtual Screen Geometry ---
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79


def get_virtual_screen_rect() -> Tuple[int, int, int, int]:
    """Return (left, top, width, height) of the entire Windows virtual desktop."""
    vx = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
    vy = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
    vw = user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)
    vh = user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)
    return vx, vy, vw, vh


# --- Win32 SendInput Structures ---
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
KEYEVENTF_SCANCODE = 0x0008

VK_ESCAPE = 0x1B
VK_RETURN = 0x0D
VK_BACK = 0x08
VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12
VK_END = 0x23
VK_DELETE = 0x2E
VK_A = 0x41
VK_V = 0x56
VK_Z = 0x5A
VK_ADD = 0x6B
VK_SUBTRACT = 0x6D
VK_F8 = 0x77
VK_F9 = 0x78
_EXTENDED_VKS = {VK_END, VK_DELETE}

# Configure 64-bit safe ctypes signatures for foreground keyboard-layout lookup (needed for '#' on TR-Q / US)
try:
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetKeyboardLayout.argtypes = [wintypes.DWORD]
    user32.GetKeyboardLayout.restype = ctypes.c_void_p
    user32.VkKeyScanExW.argtypes = [ctypes.c_wchar, ctypes.c_void_p]
    user32.VkKeyScanExW.restype = ctypes.c_short
    user32.VkKeyScanW.argtypes = [ctypes.c_wchar]
    user32.VkKeyScanW.restype = ctypes.c_short
except Exception:
    pass


def get_foreground_window_title() -> str:
    """Return the title of the currently focused Windows window (e.g. 'Untitled - Paint')."""
    try:
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, buf, 256)
        return buf.value or ""
    except Exception:
        return ""


def read_clipboard_png_bytes() -> Optional[bytes]:
    """
    Read native Windows 'PNG' / 'image/png' clipboard data directly so transparent PNGs copied
    from Chrome, Edge, Opera, remove.bg, Photopea, or Discord preserve their true alpha channel
    (Pillow's ImageGrab.grabclipboard() reads legacy CF_DIB which strips alpha!).
    Returns None when a file drop (CF_HDROP) is on the clipboard or no PNG format exists.
    """
    try:
        kernel32 = ctypes.windll.kernel32
        reg_fmt = user32.RegisterClipboardFormatW
        reg_fmt.argtypes = [wintypes.LPCWSTR]
        reg_fmt.restype = wintypes.UINT

        open_cb = user32.OpenClipboard
        open_cb.argtypes = [wintypes.HWND]
        open_cb.restype = wintypes.BOOL

        close_cb = user32.CloseClipboard
        close_cb.argtypes = []
        close_cb.restype = wintypes.BOOL

        is_avail = user32.IsClipboardFormatAvailable
        is_avail.argtypes = [wintypes.UINT]
        is_avail.restype = wintypes.BOOL

        get_data = user32.GetClipboardData
        get_data.argtypes = [wintypes.UINT]
        get_data.restype = wintypes.HANDLE

        g_lock = kernel32.GlobalLock
        g_lock.argtypes = [wintypes.HANDLE]
        g_lock.restype = ctypes.c_void_p

        g_unlock = kernel32.GlobalUnlock
        g_unlock.argtypes = [wintypes.HANDLE]
        g_unlock.restype = wintypes.BOOL

        g_size = kernel32.GlobalSize
        g_size.argtypes = [wintypes.HANDLE]
        g_size.restype = ctypes.c_size_t

        # Let file copies from Explorer load via file path directly
        if is_avail(15):  # CF_HDROP
            return None

        chosen_fmt = 0
        for fmt_name in ("PNG", "image/png"):
            fid = int(reg_fmt(fmt_name))
            if fid and is_avail(fid):
                chosen_fmt = fid
                break
        if not chosen_fmt:
            return None

        if not open_cb(None):
            return None
        try:
            h_mem = get_data(chosen_fmt)
            if not h_mem:
                return None
            size = int(g_size(h_mem))
            if size <= 0 or size > 64 * 1024 * 1024:
                return None
            ptr = g_lock(h_mem)
            if not ptr:
                return None
            try:
                return ctypes.string_at(ptr, size)
            finally:
                g_unlock(h_mem)
        finally:
            close_cb()
    except Exception:
        return None

ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("u", _INPUT_UNION),
    ]


def _send_input(*inputs: INPUT) -> int:
    arr = (INPUT * len(inputs))(*inputs)
    return int(user32.SendInput(len(inputs), ctypes.byref(arr), ctypes.sizeof(INPUT)))


def _to_abs_coords(x: int, y: int) -> Tuple[int, int]:
    vx, vy, vw, vh = get_virtual_screen_rect()
    nx = int(round((x - vx + 0.5) * 65535.0 / max(1, vw)))
    ny = int(round((y - vy + 0.5) * 65535.0 / max(1, vh)))
    nx = max(0, min(65535, nx))
    ny = max(0, min(65535, ny))
    return nx, ny


def move_mouse(x: int, y: int) -> None:
    """
    Move cursor using PURE SendInput (no preceding SetCursorPos).
    Calling SetCursorPos beforehand caused zero-delta SendInput moves that Windows 11 Paint ignored!
    """
    ix, iy = int(round(x)), int(round(y))
    nx, ny = _to_abs_coords(ix, iy)
    inp = INPUT(
        type=INPUT_MOUSE,
        mi=MOUSEINPUT(
            dx=nx,
            dy=ny,
            mouseData=0,
            dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
            time=0,
            dwExtraInfo=0,
        ),
    )
    _send_input(inp)


def move_mouse_relative(dx: int, dy: int) -> None:
    """Emit a raw hardware-style relative mouse delta (wakes up Roblox UserInputService & GuiObject hit-testing!)."""
    inp = INPUT(
        type=INPUT_MOUSE,
        mi=MOUSEINPUT(
            dx=int(dx),
            dy=int(dy),
            mouseData=0,
            dwFlags=MOUSEEVENTF_MOVE,
            time=0,
            dwExtraInfo=0,
        ),
    )
    _send_input(inp)


def roblox_wake_cursor(
    x: int,
    y: int,
    delay_s: float = 0.010,
    jiggle_gap_s: float = 0.006,
    check_abort: Optional[Callable[[], bool]] = None,
) -> bool:
    """
    Position cursor at (x, y) and emit a tiny ±1px relative delta so Roblox Windows Client
    immediately updates its internal mouse coordinates and GuiObject hover state.
    """
    move_mouse(x, y)
    if not precise_sleep(delay_s, check_abort):
        return False
    move_mouse_relative(1, 0)
    if not precise_sleep(jiggle_gap_s, check_abort):
        return False
    move_mouse_relative(-1, 0)
    if not precise_sleep(delay_s, check_abort):
        return False
    return True


def mouse_down(x: Optional[int] = None, y: Optional[int] = None) -> None:
    if x is not None and y is not None:
        move_mouse(x, y)
    inp = INPUT(
        type=INPUT_MOUSE,
        mi=MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=MOUSEEVENTF_LEFTDOWN, time=0, dwExtraInfo=0),
    )
    _send_input(inp)


def mouse_up() -> None:
    inp = INPUT(
        type=INPUT_MOUSE,
        mi=MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=MOUSEEVENTF_LEFTUP, time=0, dwExtraInfo=0),
    )
    _send_input(inp)


def click_at(x: int, y: int, hold_s: float = 0.02, after_s: float = 0.03, roblox_mode: bool = False) -> None:
    if roblox_mode:
        roblox_wake_cursor(x, y, delay_s=0.015)
    else:
        move_mouse(x, y)
        time.sleep(0.012)
    mouse_down()
    if hold_s > 0:
        time.sleep(hold_s)
    mouse_up()
    if roblox_mode:
        time.sleep(0.025)
        move_mouse_relative(1, 0)
        time.sleep(0.008)
        move_mouse_relative(-1, 0)
    if after_s > 0:
        time.sleep(after_s)


def _key_event(vk: int, key_up: bool = False) -> INPUT:
    """Emit keyboard event with BOTH wVk and real hardware wScan (required by Roblox Client!)."""
    scan = int(user32.MapVirtualKeyW(vk, 0)) & 0xFF
    flags = 0
    if vk in _EXTENDED_VKS:
        flags |= KEYEVENTF_EXTENDEDKEY
    if key_up:
        flags |= KEYEVENTF_KEYUP
    return INPUT(
        type=INPUT_KEYBOARD,
        ki=KEYBDINPUT(
            wVk=vk,
            wScan=scan,
            dwFlags=flags,
            time=0,
            dwExtraInfo=0,
        ),
    )


def press_key(vk: int, hold_s: float = 0.018) -> None:
    _send_input(_key_event(vk, False))
    time.sleep(hold_s)
    _send_input(_key_event(vk, True))


def press_ctrl_combo(vk: int, hold_s: float = 0.020) -> None:
    _send_input(_key_event(VK_CONTROL, False))
    try:
        time.sleep(max(0.020, hold_s))
        _send_input(_key_event(vk, False))
        time.sleep(hold_s)
        _send_input(_key_event(vk, True))
        time.sleep(max(0.014, hold_s * 0.7))
    finally:
        _send_input(_key_event(VK_CONTROL, True))


def _type_special_char_hardware(ch: str, hold_s: float = 0.024) -> bool:
    """
    Type a punctuation character (such as '#') using the foreground window's active keyboard
    layout via VkKeyScanExW (e.g. AltGr+3 on Turkish-Q, Shift+3 on US English) so Roblox's
    hardware/DirectInput keyboard handler reliably receives it. Returns True if sent.
    """
    try:
        hwnd = user32.GetForegroundWindow()
        tid = user32.GetWindowThreadProcessId(hwnd, None) if hwnd else 0
        hkl = user32.GetKeyboardLayout(tid)
        res = int(user32.VkKeyScanExW(ch, hkl)) if hkl else int(user32.VkKeyScanW(ch))
    except Exception:
        return False

    if res == -1:
        return False

    vk = res & 0xFF
    shift_state = (res >> 8) & 0xFF
    if vk == 0 or vk == 0xFF:
        return False

    mods = []
    if shift_state & 0x01:
        mods.append(VK_SHIFT)
    if shift_state & 0x02:
        mods.append(VK_CONTROL)
    if shift_state & 0x04:
        mods.append(VK_MENU)

    pressed_mods = []
    try:
        for mod_vk in mods:
            _send_input(_key_event(mod_vk, False))
            pressed_mods.append(mod_vk)
        if pressed_mods:
            time.sleep(max(0.020, hold_s))
        _send_input(_key_event(vk, False))
        time.sleep(hold_s)
        _send_input(_key_event(vk, True))
        if pressed_mods:
            time.sleep(max(0.016, hold_s * 0.7))
    finally:
        for mod_vk in reversed(pressed_mods):
            _send_input(_key_event(mod_vk, True))
    return True


def type_hex_text(
    text: str,
    char_delay: float = 0.018,
    hold_s: Optional[float] = None,
    roblox_mode: bool = False,
    check_abort: Optional[Callable[[], bool]] = None,
) -> bool:
    """
    Type hex characters using real hardware scan codes (0-9 / A-F and layout-mapped '#')
    so MS Paint, browsers, and Roblox TextBoxes (60 FPS DirectInput) reliably receive
    every character. Returns False if aborted via check_abort.
    """
    key_hold = float(hold_s) if hold_s is not None else (0.026 if roblox_mode else 0.014)
    for ch in text.upper():
        if check_abort and check_abort():
            return False
        if "0" <= ch <= "9" or "A" <= ch <= "F":
            vk = ord(ch)
            _send_input(_key_event(vk, False))
            time.sleep(key_hold)
            _send_input(_key_event(vk, True))
        else:
            sent_hw = roblox_mode and _type_special_char_hardware(ch, hold_s=key_hold)
            if not sent_hw:
                code = ord(ch)
                down = INPUT(
                    type=INPUT_KEYBOARD,
                    ki=KEYBDINPUT(wVk=0, wScan=code, dwFlags=KEYEVENTF_UNICODE, time=0, dwExtraInfo=0),
                )
                up = INPUT(
                    type=INPUT_KEYBOARD,
                    ki=KEYBDINPUT(
                        wVk=0,
                        wScan=code,
                        dwFlags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                        time=0,
                        dwExtraInfo=0,
                    ),
                )
                _send_input(down)
                if roblox_mode:
                    time.sleep(key_hold)
                _send_input(up)
        if char_delay > 0:
            if not precise_sleep(char_delay, check_abort):
                return False
    return True


def is_key_pressed(vk: int) -> bool:
    """Return True if key is currently held down (global, works in any window/game)."""
    return bool(user32.GetAsyncKeyState(vk) & 0x8000)


def is_key_newly_pressed(vk: int, prev_state: dict) -> bool:
    """Edge-triggered global key check."""
    now = is_key_pressed(vk)
    was = prev_state.get(vk, False)
    prev_state[vk] = now
    return now and not was


def precise_sleep(duration: float, check_abort: Optional[Callable[[], bool]] = None) -> bool:
    """Sleep accurately while remaining responsive to abort checks. Returns False if aborted."""
    if duration <= 0:
        return not (check_abort and check_abort())
    end = time.perf_counter() + duration
    while True:
        if check_abort and check_abort():
            return False
        rem = end - time.perf_counter()
        if rem <= 0:
            return True
        if rem > 0.012:
            time.sleep(0.008)
        elif rem > 0.002:
            time.sleep(0.001)
        else:
            pass


def draw_polyline(
    points: list[Tuple[int, int]],
    point_delay: float = 0.002,
    stroke_delay: float = 0.005,
    roblox_mode: bool = False,
    max_segment_px: int = 120,
    check_control: Optional[Callable[[], str]] = None,
) -> bool:
    """
    Draw a single continuous stroke across `points`.
    Uses minimal overhead and sparse interpolation for straight MS Paint fills (5-8x faster),
    while keeping dense safe interpolation in `roblox_mode`.
    `check_control()` returns 'ok', 'pause', or 'stop'.
    Returns False if stopped.
    """
    if not points:
        return True

    def _poll() -> str:
        return check_control() if check_control else "ok"

    def _wait_if_paused() -> bool:
        state = _poll()
        if state == "stop":
            return False
        if state == "pause":
            mouse_up()
            while True:
                time.sleep(0.03)
                st = _poll()
                if st == "stop":
                    return False
                if st == "ok":
                    return True
        return True

    if not _wait_if_paused():
        return False

    x0, y0 = points[0]
    if roblox_mode:
        # Scale wake timings with a 60-FPS-safe floor so Roblox never misses stroke entry
        wake_d = max(0.0045, point_delay * 1.8)
        jiggle_d = max(0.0025, point_delay * 1.0)
        if not roblox_wake_cursor(x0, y0, delay_s=wake_d, jiggle_gap_s=jiggle_d, check_abort=lambda: _poll() == "stop"):
            return False
    else:
        move_mouse(x0, y0)
        pre_down = max(0.0012, min(0.004, point_delay * 0.9))
        if not precise_sleep(pre_down, lambda: _poll() == "stop"):
            return False

    mouse_down()
    try:
        # Single dot click (in Roblox: perform a crisp 2px micro-drag so Roblox triggers its real
        # drag-capsule brush width instead of stamping an undersized click-only point!)
        if len(points) == 1:
            if roblox_mode:
                # Guarantee >= 40ms held micro-L stroke so Roblox commits even when FPS dips to 30-45 under 20k+ strokes!
                dot_half = max(0.015, point_delay * 3.8)
                jiggle_dot = max(0.008, point_delay * 2.2)
                if not precise_sleep(dot_half, lambda: _poll() == "stop"):
                    return False
                move_mouse(x0 + 1, y0)
                if not precise_sleep(jiggle_dot, lambda: _poll() == "stop"):
                    return False
                move_mouse(x0 + 1, y0 + 1)
                if not precise_sleep(jiggle_dot, lambda: _poll() == "stop"):
                    return False
                move_mouse(x0, y0)
                if not precise_sleep(dot_half, lambda: _poll() == "stop"):
                    return False
            else:
                dot_hold = max(0.0025, point_delay * 1.2)
                if not precise_sleep(dot_hold, lambda: _poll() == "stop"):
                    return False
            return True

        # Wait after mouse_down so WinUI3 MS Paint / Roblox latches stroke start at (x0, y0)
        if roblox_mode:
            post_down = min(0.032, max(0.022, point_delay * 6.0))
        else:
            post_down = max(0.0018, min(0.005, point_delay * 1.2))
        if not precise_sleep(post_down, lambda: _poll() == "stop"):
            return False

        # Subdivide strokes densely enough for Roblox's RenderStepped polling even on 144/240 FPS presets
        is_straight_fill = len(points) == 2
        if is_straight_fill:
            if roblox_mode:
                seg_limit = 32 if point_delay >= 0.005 else (44 if point_delay >= 0.003 else 56)
            else:
                seg_limit = max(140, max_segment_px)
        elif roblox_mode:
            seg_limit = 14 if point_delay >= 0.005 else 18
        else:
            seg_limit = max(24, min(60, max_segment_px))

        prev_x, prev_y = x0, y0
        drag_start_t = time.perf_counter()

        for px, py in points[1:]:
            state = _poll()
            if state == "stop":
                return False
            if state == "pause":
                mouse_up()
                if not _wait_if_paused():
                    return False
                if roblox_mode:
                    if not roblox_wake_cursor(prev_x, prev_y, delay_s=0.015, check_abort=lambda: _poll() == "stop"):
                        return False
                else:
                    move_mouse(prev_x, prev_y)
                    time.sleep(0.008)
                mouse_down()
                time.sleep(0.022 if roblox_mode else 0.008)

            dist = math.hypot(px - prev_x, py - prev_y)
            if dist > seg_limit or (roblox_mode and len(points) == 2 and dist >= 2.0):
                steps = max(2, int(math.ceil(dist / max(6.0, seg_limit))))
                step_wait = max(0.0032, point_delay) if roblox_mode else max(0.0008, point_delay * 0.65)
                for s in range(1, steps + 1):
                    if _poll() == "stop":
                        return False
                    t = s / steps
                    ix = int(round(prev_x + (px - prev_x) * t))
                    iy = int(round(prev_y + (py - prev_y) * t))
                    move_mouse(ix, iy)
                    if not precise_sleep(step_wait, lambda: _poll() == "stop"):
                        return False
            else:
                move_mouse(px, py)
                wait_pt = max(0.0032, point_delay) if roblox_mode else point_delay
                if wait_pt > 0:
                    if not precise_sleep(wait_pt, lambda: _poll() == "stop"):
                        return False

            prev_x, prev_y = px, py

        # Settle at end point BEFORE mouse_up so Roblox ALWAYS sees >=1.5 full frames between Down & Up
        # even when canvas FPS drops to 30-50 FPS after 20,000+ strokes!
        if roblox_mode:
            span_dist = math.hypot(prev_x - x0, prev_y - y0)
            is_short_st = span_dist < 10.0
            min_drag_s = min(0.042, max(0.032, point_delay * 8.0)) if is_short_st else min(0.034, max(0.024, point_delay * 6.5))
            rem_drag = min_drag_s - (time.perf_counter() - drag_start_t)
            if rem_drag > 0.001:
                if not precise_sleep(rem_drag, lambda: _poll() == "stop"):
                    return False
            end_d = min(0.026, max(0.018, point_delay * 4.5)) if is_short_st else min(0.022, max(0.014, point_delay * 4.0))
            if span_dist < 4.0:
                jiggle_d = max(0.004, point_delay * 1.2)
                move_mouse_relative(1, 0)
                if not precise_sleep(jiggle_d, lambda: _poll() == "stop"):
                    return False
                move_mouse_relative(-1, 0)
            if not precise_sleep(end_d, lambda: _poll() == "stop"):
                return False
        else:
            end_settle = max(0.0015, min(0.004, point_delay * 0.9))
            if not precise_sleep(end_settle, lambda: _poll() == "stop"):
                return False
    finally:
        mouse_up()

    # Release + relative delta while UP, scaled cleanly to FPS preset (240 / 144 / 60 FPS)
    if roblox_mode:
        pre_j = max(0.005, stroke_delay * 0.35)
        jiggle_d = max(0.0022, point_delay * 0.85)
        post_j = max(0.006, stroke_delay * 0.45)
        if not precise_sleep(pre_j, lambda: _poll() == "stop"):
            return False
        move_mouse_relative(1, 0)
        if not precise_sleep(jiggle_d, lambda: _poll() == "stop"):
            return False
        move_mouse_relative(-1, 0)
        if not precise_sleep(post_j, lambda: _poll() == "stop"):
            return False
    elif stroke_delay > 0:
        if not precise_sleep(stroke_delay, lambda: _poll() == "stop"):
            return False
    return True


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", _BITMAPINFOHEADER),
        ("bmiColors", wintypes.DWORD * 3),
    ]


# 64-bit safe ctypes signatures for native Win32 GDI BitBlt / GetDIBits
try:
    user32.GetDC.argtypes = [wintypes.HWND]
    user32.GetDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.ReleaseDC.restype = ctypes.c_int
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.BitBlt.argtypes = [
        wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD,
    ]
    gdi32.BitBlt.restype = wintypes.BOOL
    gdi32.GetDIBits.argtypes = [
        wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
        ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT,
    ]
    gdi32.GetDIBits.restype = ctypes.c_int
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.DeleteDC.restype = wintypes.BOOL
except Exception:
    pass


def _gdi_grab_rgb_bytes(x0: int, y0: int, w: int, h: int) -> Optional[bytes]:
    """
    Ultra-fast (<1ms) native Win32 GDI BitBlt grab of ONLY the tiny (w x h) screen ROI!
    Avoids PIL.ImageGrab.grab's hidden full-desktop BitBlt (~25-35ms per call).
    Returns packed RGB bytes (length w*h*3) or None on fallback.
    """
    if w <= 0 or h <= 0:
        return None
    hdc_scr = None
    hdc_mem = None
    hbmp = None
    old_obj = None
    try:
        hdc_scr = user32.GetDC(None)
        if not hdc_scr:
            return None
        hdc_mem = gdi32.CreateCompatibleDC(hdc_scr)
        if not hdc_mem:
            return None
        hbmp = gdi32.CreateCompatibleBitmap(hdc_scr, int(w), int(h))
        if not hbmp:
            return None
        old_obj = gdi32.SelectObject(hdc_mem, hbmp)
        # SRCCOPY = 0x00CC0020
        if not gdi32.BitBlt(hdc_mem, 0, 0, int(w), int(h), hdc_scr, int(x0), int(y0), 0x00CC0020):
            return None

        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = int(w)
        bmi.bmiHeader.biHeight = -int(h)  # top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = 0  # BI_RGB

        buf = ctypes.create_string_buffer(int(w) * int(h) * 4)
        # DIB_RGB_COLORS = 0
        lines = int(gdi32.GetDIBits(hdc_mem, hbmp, 0, int(h), buf, ctypes.byref(bmi), 0))
        if lines != int(h):
            return None
        raw = buf.raw
        # Convert BGRA -> packed RGB in C-speed slice
        out = bytearray(int(w) * int(h) * 3)
        out[0::3] = raw[2::4]
        out[1::3] = raw[1::4]
        out[2::3] = raw[0::4]
        return bytes(out)
    except Exception:
        return None
    finally:
        if old_obj and hdc_mem:
            try:
                gdi32.SelectObject(hdc_mem, old_obj)
            except Exception:
                pass
        if hbmp:
            try:
                gdi32.DeleteObject(hbmp)
            except Exception:
                pass
        if hdc_mem:
            try:
                gdi32.DeleteDC(hdc_mem)
            except Exception:
                pass
        if hdc_scr:
            try:
                user32.ReleaseDC(None, hdc_scr)
            except Exception:
                pass


def _grab_patch_bytes(cx: int, cy: int, half_w: int = 36, half_h: int = 18) -> Optional[bytes]:
    """Sub-millisecond (<1ms) screen patch grab around (cx, cy) to verify modal dialogs opened/closed."""
    w = half_w * 2
    h = half_h * 2
    raw = _gdi_grab_rgb_bytes(cx - half_w, cy - half_h, w, h)
    if raw is not None:
        return raw
    try:
        from PIL import ImageGrab

        shot = ImageGrab.grab(
            bbox=(cx - half_w, cy - half_h, cx + half_w, cy + half_h),
            all_screens=True,
        )
        return shot.convert("RGB").tobytes()
    except Exception:
        return None


def _sample_screen_rgb(cx: int, cy: int, half: int = 3) -> Optional[Tuple[int, int, int]]:
    """Sub-millisecond (<1ms) median RGB sample around (cx, cy) for closed-loop color verification."""
    w = half * 2 + 1
    raw = _gdi_grab_rgb_bytes(cx - half, cy - half, w, w)
    if raw is None:
        try:
            from PIL import ImageGrab

            shot = ImageGrab.grab(
                bbox=(cx - half, cy - half, cx + half + 1, cy + half + 1),
                all_screens=True,
            ).convert("RGB")
            raw = shot.tobytes()
        except Exception:
            return None
    if not raw or len(raw) < 3:
        return None
    rs = sorted(raw[0::3])
    gs = sorted(raw[1::3])
    bs = sorted(raw[2::3])
    mid = len(rs) // 2
    return (int(rs[mid]), int(gs[mid]), int(bs[mid]))


def _patch_mean_diff(a: Optional[bytes], b: Optional[bytes]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    total = 0
    step = 9  # sample every 3rd pixel (RGB) -> sub-millisecond in pure Python
    cnt = 0
    for i in range(0, len(a), step):
        total += abs(a[i] - b[i])
        cnt += 1
    return total / max(1, cnt)


def select_hex_color(
    hex_code: str,
    hex_box_xy: Tuple[int, int],
    open_picker_xy: Optional[Tuple[int, int]] = None,
    confirm_xy: Optional[Tuple[int, int]] = None,
    include_hash: bool = False,
    step_delay: float = 0.08,
    roblox_mode: bool = False,
    check_abort: Optional[Callable[[], bool]] = None,
    session_state: Optional[dict] = None,
) -> bool:
    """
    Click a HEX color input box in MS Paint, browsers, or Roblox modal/inline TextBox and apply the color.
    Safety & reliability guarantees:
      - Visually verifies modal color dialog ("Renkleri Düzenle" in Paint or "Renk Tekerleği" modal in Roblox)
        actually OPENED (never toggled CLOSED!) using a cached `open_cfm_patch` fingerprint (`X` / `Tamam` button)
        across the drawing session in `session_state`.
      - If a previous close click missed and the modal is ALREADY open, skips `open_picker_xy` instead of
        toggling it closed — preventing unfocused 'E' (Silgi/Eraser) / 'G' (Fill) hotkeys from EVER hitting
        the Roblox canvas!
      - MS Paint path (non-Roblox): NEVER sends Ctrl+A or Delete (zero risk of wiping the MS Paint canvas!).
      - Roblox path (`roblox_mode=True` or foreground window is Roblox, never MS Paint):
        1. Single clean Roblox-safe click on `hex_box_xy` + visual clear check (retries focus+clear once if missed).
        2. Triple-layer full clear (Ctrl+A + Backspace, then 9x Backspace + 9x Delete with >=22ms 60-FPS-safe holds).
        3. Hardware-scancode typing (>=26ms hold, layout-aware '#' via VkKeyScanExW).
        4. ALWAYS sends Enter (VK_RETURN) so Roblox TextBox.FocusLost(enterPressed=true) commits the color,
           then clicks `confirm_xy` (e.g. red 'X' close button) up to 3x until `X` visually disappears!
    Returns False if aborted via ESC.
    """
    clean = hex_code.strip().lstrip("#").upper()
    value = f"#{clean}" if include_hash else clean
    hx, hy = int(hex_box_xy[0]), int(hex_box_xy[1])

    def _detect_roblox_target() -> bool:
        fg = get_foreground_window_title().lower()
        if "roblox" in fg:
            return True
        if "paint" in fg:
            # Never emit Ctrl+A / Delete in MS Paint even if user forgot to uncheck Roblox mode
            return False
        return bool(roblox_mode)

    is_roblox_target = _detect_roblox_target()

    mouse_up()
    before_hex_patch: Optional[bytes] = None
    before_cfm_patch: Optional[bytes] = None
    open_hex_patch: Optional[bytes] = None
    open_cfm_patch: Optional[bytes] = None
    cx_btn = int(confirm_xy[0]) if confirm_xy is not None else None
    cy_btn = int(confirm_xy[1]) if confirm_xy is not None else None

    # Cached reference fingerprint of the OPEN modal's confirm/X button (captured on Layer 1 when modal opens)
    ref_open_cfm: Optional[bytes] = session_state.get("open_cfm_patch") if session_state is not None else None
    ref_open_hex: Optional[bytes] = session_state.get("open_hex_patch") if session_state is not None else None

    # Tight patch strictly inside the X/Tamam button & HEX input (never overlaps painted canvas outside modal!)
    CFM_HW, CFM_HH = 14, 10
    HEX_HW, HEX_HH = 36, 12

    def _is_modal_visually_open() -> Optional[bool]:
        """Return True if cached confirm/X fingerprint matches current screen, False if closed, None if unknown."""
        if ref_open_cfm is not None and cx_btn is not None and cy_btn is not None:
            cur_c = _grab_patch_bytes(cx_btn, cy_btn, half_w=CFM_HW, half_h=CFM_HH)
            if cur_c is not None and len(cur_c) == len(ref_open_cfm):
                if _patch_mean_diff(ref_open_cfm, cur_c) < 18.0:
                    return True
                # Double-check HEX box before declaring closed (guards against semi-transparent backdrop behind X!)
                if ref_open_hex is not None:
                    cur_h = _grab_patch_bytes(hx, hy, half_w=HEX_HW, half_h=HEX_HH)
                    if cur_h is not None and len(cur_h) == len(ref_open_hex) and _patch_mean_diff(ref_open_hex, cur_h) < 18.0:
                        return True
                return False
        if ref_open_hex is not None:
            cur_h = _grab_patch_bytes(hx, hy, half_w=HEX_HW, half_h=HEX_HH)
            if cur_h is not None and len(cur_h) == len(ref_open_hex):
                return _patch_mean_diff(ref_open_hex, cur_h) < 18.0
        return None

    if open_picker_xy is not None:
        # Step A: If the modal is ALREADY stuck open from a dropped close click, NEVER click open_picker_xy
        # (clicking the color-wheel icon while open would TOGGLE the modal CLOSED and leak 'E'/Eraser keys!).
        already_open_state = _is_modal_visually_open()
        if already_open_state is True:
            dialog_opened = True
            open_hex_patch = _grab_patch_bytes(hx, hy, half_w=HEX_HW, half_h=HEX_HH)
            if cx_btn is not None and cy_btn is not None:
                open_cfm_patch = _grab_patch_bytes(cx_btn, cy_btn, half_w=CFM_HW, half_h=CFM_HH)
        else:
            before_hex_patch = _grab_patch_bytes(hx, hy, half_w=HEX_HW, half_h=HEX_HH)
            if cx_btn is not None and cy_btn is not None:
                before_cfm_patch = _grab_patch_bytes(cx_btn, cy_btn, half_w=CFM_HW, half_h=CFM_HH)
            dialog_opened = False
            for _attempt in range(2):
                if check_abort and check_abort():
                    return False
                click_at(
                    open_picker_xy[0],
                    open_picker_xy[1],
                    hold_s=0.048 if is_roblox_target else 0.032,
                    after_s=0.0,
                    roblox_mode=is_roblox_target,
                )
                is_roblox_target = _detect_roblox_target()
                deadline = time.perf_counter() + (1.20 if is_roblox_target else 0.90)
                while time.perf_counter() < deadline:
                    if not precise_sleep(0.028, check_abort):
                        return False
                    vis_open = _is_modal_visually_open()
                    if vis_open is True:
                        dialog_opened = True
                        settle_s = 0.075 if is_roblox_target else 0.055
                        if not precise_sleep(settle_s, check_abort):
                            return False
                        open_hex_patch = _grab_patch_bytes(hx, hy, half_w=HEX_HW, half_h=HEX_HH)
                        if cx_btn is not None and cy_btn is not None:
                            open_cfm_patch = _grab_patch_bytes(cx_btn, cy_btn, half_w=CFM_HW, half_h=CFM_HH)
                        break

                    # Fallback live diff check: if HEX box + X button BOTH jumped sharply right after clicking
                    # open_picker_xy, the modal genuinely opened even if canvas color behind the popup changed!
                    cur_hex = _grab_patch_bytes(hx, hy, half_w=HEX_HW, half_h=HEX_HH)
                    cur_cfm = _grab_patch_bytes(cx_btn, cy_btn, half_w=CFM_HW, half_h=CFM_HH) if (cx_btn is not None and cy_btn is not None) else None
                    if before_hex_patch is None or cur_hex is None:
                        if vis_open is False:
                            continue
                        if not precise_sleep(0.24 if is_roblox_target else 0.20, check_abort):
                            return False
                        dialog_opened = True
                        break
                    d_hex = _patch_mean_diff(before_hex_patch, cur_hex)
                    d_cfm = _patch_mean_diff(before_cfm_patch, cur_cfm) if (before_cfm_patch is not None and cur_cfm is not None) else 0.0
                    opened_by_diff = (max(d_hex, d_cfm) >= 6.0) if vis_open is None else (d_hex >= 10.0 and (cur_cfm is None or d_cfm >= 10.0))
                    if opened_by_diff:
                        dialog_opened = True
                        settle_s = 0.12 if is_roblox_target else 0.06
                        if not precise_sleep(settle_s, check_abort):
                            return False
                        open_hex_patch = _grab_patch_bytes(hx, hy, half_w=HEX_HW, half_h=HEX_HH)
                        if cx_btn is not None and cy_btn is not None:
                            open_cfm_patch = _grab_patch_bytes(cx_btn, cy_btn, half_w=CFM_HW, half_h=CFM_HH)
                        if session_state is not None:
                            if open_cfm_patch is not None:
                                session_state["open_cfm_patch"] = open_cfm_patch
                                ref_open_cfm = open_cfm_patch
                            if open_hex_patch is not None:
                                session_state["open_hex_patch"] = open_hex_patch
                                ref_open_hex = open_hex_patch
                        break
                if dialog_opened:
                    break

        if not dialog_opened:
            # SAFETY ABORT: Modal NEVER opened — NEVER send 'E' (Eraser) / keys to bare Roblox/Paint canvas!
            if session_state is not None:
                session_state["last_applied"] = False
            return True

    if is_roblox_target:
        # Fast & Safe Roblox TextBox path:
        #   1) Focus click -> Ctrl+A + Backspace -> visually verify cleared!
        #   2) Skip redundant 7xBS+7xDel (-680ms!) whenever Ctrl+A+BS already cleared the box cleanly!
        #   3) Fallback 7xBS+7xDel ONLY if text is still visible; abort typing if box refused focus!
        def _is_box_cleared(before_p: Optional[bytes], after_p: Optional[bytes]) -> bool:
            if before_p is None or after_p is None:
                return True
            had_text = (max(before_p) - min(before_p)) >= 80
            if not had_text:
                return True
            after_contrast = max(after_p) - min(after_p)
            return after_contrast < 65 or _patch_mean_diff(before_p, after_p) >= 2.2

        def _focus_and_clear_roblox(before_p: Optional[bytes], force_full: bool = False) -> bool:
            click_at(hx, hy, hold_s=0.048, after_s=0.0, roblox_mode=True)
            if not precise_sleep(0.068, check_abort):
                return False

            # Fast Layer 1 clear: Ctrl+A + Backspace (60-FPS-safe holds >= 26ms)
            press_ctrl_combo(VK_A, hold_s=0.026)
            if not precise_sleep(0.028, check_abort):
                return False
            press_key(VK_BACK, hold_s=0.026)
            if not precise_sleep(0.032, check_abort):
                return False

            if not force_full and before_p is not None:
                chk_p = _grab_patch_bytes(hx, hy, half_w=46, half_h=15)
                if _is_box_cleared(before_p, chk_p):
                    return True

            # Fallback Layer 2 & 3 clear (only if Ctrl+A+BS left characters behind!)
            for _ in range(7):
                if check_abort and check_abort():
                    return False
                press_key(VK_BACK, hold_s=0.020)
                if not precise_sleep(0.014, check_abort):
                    return False
            for _ in range(7):
                if check_abort and check_abort():
                    return False
                press_key(VK_DELETE, hold_s=0.020)
                if not precise_sleep(0.014, check_abort):
                    return False
            if not precise_sleep(0.030, check_abort):
                return False
            return True

        hex_before_focus = _grab_patch_bytes(hx, hy, half_w=46, half_h=15)
        if not _focus_and_clear_roblox(hex_before_focus, force_full=False):
            return False

        # Visual focus sanity check: if visible '#xxxxxx' text inside the TextBox didn't change at all,
        # Roblox dropped the focus click — retry focus+clear ONCE, and if text STILL hasn't cleared,
        # abort typing safely so 'E' (Silgi/Eraser) NEVER leaks into Roblox!
        if hex_before_focus is not None:
            has_visible_text = (max(hex_before_focus) - min(hex_before_focus)) >= 80
            hex_after_clear = _grab_patch_bytes(hx, hy, half_w=46, half_h=15)
            if has_visible_text and hex_after_clear is not None and _patch_mean_diff(hex_before_focus, hex_after_clear) < 0.7:
                if _is_modal_visually_open() is False:
                    if session_state is not None:
                        session_state["last_applied"] = False
                    return True
                if not _focus_and_clear_roblox(hex_before_focus, force_full=True):
                    return False
                hex_after_clear2 = _grab_patch_bytes(hx, hy, half_w=46, half_h=15)
                if hex_after_clear2 is not None and _patch_mean_diff(hex_before_focus, hex_after_clear2) < 0.7:
                    # TextBox still refused focus — NEVER send A-F / 'E' (Silgi)! Skip typing & close modal below.
                    if session_state is not None:
                        session_state["last_applied"] = False
                    value = ""

        if value:
            if not type_hex_text(
                value,
                char_delay=0.024,
                hold_s=0.024,
                roblox_mode=True,
                check_abort=check_abort,
            ):
                return False
            if not precise_sleep(0.065, check_abort):
                return False

            # ALWAYS commit Roblox TextBox with Enter so FocusLost(enterPressed=true) applies the color
            # BEFORE clicking the modal's 'X' / close button!
            press_key(VK_RETURN, hold_s=0.032)
            if not precise_sleep(0.092, check_abort):
                return False
    else:
        # MS Paint / standard path: double-click selects word safely without Ctrl+A or Delete!
        click_at(hx, hy, hold_s=0.025, after_s=0.03, roblox_mode=False)
        if not precise_sleep(0.04, check_abort):
            return False
        click_at(hx, hy, hold_s=0.025, after_s=0.0, roblox_mode=False)
        if not precise_sleep(max(0.08, step_delay), check_abort):
            return False

        # Clear existing HEX text safely with End + Backspace ONLY (ZERO Ctrl+A, ZERO Delete!)
        press_key(VK_END, hold_s=0.014)
        if not precise_sleep(0.02, check_abort):
            return False
        for _ in range(9):
            if check_abort and check_abort():
                return False
            press_key(VK_BACK, hold_s=0.012)
            time.sleep(0.008)
        if not precise_sleep(0.03, check_abort):
            return False

        if not type_hex_text(value, char_delay=0.018, roblox_mode=False, check_abort=check_abort):
            return False
        if not precise_sleep(0.06, check_abort):
            return False

    if session_state is not None:
        session_state["last_applied"] = bool(value)

    if confirm_xy is not None:
        # Check whether pressing Enter already auto-closed the modal so we never click bare canvas.
        already_closed = False
        if is_roblox_target:
            if _is_modal_visually_open() is False:
                already_closed = True
            elif open_cfm_patch is not None and before_cfm_patch is not None and cx_btn is not None and cy_btn is not None:
                cur_cfm_enter = _grab_patch_bytes(cx_btn, cy_btn, half_w=CFM_HW, half_h=CFM_HH)
                if cur_cfm_enter is not None and len(cur_cfm_enter) == len(open_cfm_patch):
                    d_from_open = _patch_mean_diff(open_cfm_patch, cur_cfm_enter)
                    d_to_before = _patch_mean_diff(before_cfm_patch, cur_cfm_enter)
                    if d_from_open >= 10.0 and d_to_before < d_from_open * 0.65:
                        already_closed = True

        if not already_closed:
            pre_close_hex = _grab_patch_bytes(hx, hy, half_w=HEX_HW, half_h=HEX_HH) if open_hex_patch is not None else None
            pre_close_cfm = (
                _grab_patch_bytes(cx_btn, cy_btn, half_w=CFM_HW, half_h=CFM_HH)
                if (open_cfm_patch is not None and cx_btn is not None and cy_btn is not None)
                else None
            )
            close_hold = 0.048 if is_roblox_target else 0.032
            max_close_tries = 3 if is_roblox_target else 2

            for _c_attempt in range(max_close_tries):
                if check_abort and check_abort():
                    return False
                click_at(
                    confirm_xy[0],
                    confirm_xy[1],
                    hold_s=close_hold,
                    after_s=0.0,
                    roblox_mode=is_roblox_target,
                )
                if pre_close_hex is None and pre_close_cfm is None and ref_open_cfm is None:
                    if not precise_sleep(max(0.24, step_delay * 2.5), check_abort):
                        return False
                    break
                closed = False
                deadline = time.perf_counter() + (1.00 if is_roblox_target else 0.85)
                while time.perf_counter() < deadline:
                    if not precise_sleep(0.028, check_abort):
                        return False
                    # Strongest proof: cached open X/Tamam button fingerprint has vanished!
                    if ref_open_cfm is not None and cx_btn is not None and cy_btn is not None:
                        cur_c_ref = _grab_patch_bytes(cx_btn, cy_btn, half_w=CFM_HW, half_h=CFM_HH)
                        if cur_c_ref is not None and len(cur_c_ref) == len(ref_open_cfm) and _patch_mean_diff(ref_open_cfm, cur_c_ref) >= 18.0:
                            closed = True
                            break
                    cur_h_after = _grab_patch_bytes(hx, hy, half_w=HEX_HW, half_h=HEX_HH) if pre_close_hex is not None else None
                    cur_c_after = (
                        _grab_patch_bytes(cx_btn, cy_btn, half_w=CFM_HW, half_h=CFM_HH)
                        if (pre_close_cfm is not None and cx_btn is not None and cy_btn is not None)
                        else None
                    )
                    dh_c = _patch_mean_diff(pre_close_hex, cur_h_after) if (pre_close_hex is not None and cur_h_after is not None) else 0.0
                    dc_c = _patch_mean_diff(pre_close_cfm, cur_c_after) if (pre_close_cfm is not None and cur_c_after is not None) else 0.0
                    if is_roblox_target and pre_close_hex is not None:
                        cfm_reverted = (
                            before_cfm_patch is not None
                            and cur_c_after is not None
                            and dc_c >= 8.0
                            and _patch_mean_diff(before_cfm_patch, cur_c_after) < dc_c * 0.70
                        )
                        if dh_c >= 7.0 or cfm_reverted:
                            closed = True
                            break
                    elif max(dh_c, dc_c) >= 6.0:
                        closed = True
                        break
                if closed:
                    if not precise_sleep(0.065 if is_roblox_target else 0.055, check_abort):
                        return False
                    break
    elif not is_roblox_target:
        press_key(VK_RETURN, hold_s=0.025)
        if not precise_sleep(max(0.10, step_delay), check_abort):
            return False

    # Closed-Loop On-Screen Swatch Color Verification (self-calibrating for Roblox Doodle color circle!):
    # Verifies the ACTUAL pixel color at `open_picker_xy` matches the requested HEX RGB so a dropped digit,
    # dropped Enter, or stale dark color can NEVER paint a face layer in the wrong color!
    if (
        is_roblox_target
        and open_picker_xy is not None
        and session_state is not None
        and session_state.get("last_applied", False)
        and len(clean) == 6
    ):
        try:
            tgt_rgb = (int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16))
            act_rgb = _sample_screen_rgb(int(open_picker_xy[0]), int(open_picker_xy[1]), half=3)
            if act_rgb is not None:
                max_ch_err = max(
                    abs(act_rgb[0] - tgt_rgb[0]),
                    abs(act_rgb[1] - tgt_rgb[1]),
                    abs(act_rgb[2] - tgt_rgb[2]),
                )
                # If Roblox UI hasn't finished repainting the color circle yet, wait briefly & re-sample once!
                if max_ch_err > 28 and session_state.get("open_is_color_swatch", False):
                    if not precise_sleep(0.16, check_abort):
                        return False
                    act_rgb2 = _sample_screen_rgb(int(open_picker_xy[0]), int(open_picker_xy[1]), half=3)
                    if act_rgb2 is not None:
                        act_rgb = act_rgb2
                        max_ch_err = max(
                            abs(act_rgb[0] - tgt_rgb[0]),
                            abs(act_rgb[1] - tgt_rgb[1]),
                            abs(act_rgb[2] - tgt_rgb[2]),
                        )
                if max_ch_err <= 26:
                    seen_cols = session_state.setdefault("swatch_verified_hexes", set())
                    seen_cols.add(clean)
                    if len(seen_cols) >= 2:
                        session_state["open_is_color_swatch"] = True
                elif session_state.get("open_is_color_swatch", False) and max_ch_err > 44:
                    # Confirmed mismatch on Roblox's active color circle -> mark NOT applied so caller retries/skips!
                    session_state["last_applied"] = False
                    session_state["actual_rgb"] = act_rgb
        except Exception:
            pass

    return True


def _clean_ui_click(
    x: int,
    y: int,
    hold_s: float = 0.035,
    check_abort: Optional[Callable[[], bool]] = None,
) -> bool:
    """
    Roblox-proof UI click: wakes Roblox's GuiObject hit-tester at (x, y) via a relative mouse
    delta BEFORE mouse_down, nudges ±1px relative while held so ColorWheel/Slider registers exact (x, y),
    then releases and emits a post-up relative tick so drag state terminates 100% cleanly.
    """
    if not roblox_wake_cursor(x, y, delay_s=0.020, check_abort=check_abort):
        return False
    mouse_down()
    try:
        if not precise_sleep(hold_s, check_abort):
            return False
        move_mouse_relative(1, 0)
        if not precise_sleep(0.015, check_abort):
            return False
        move_mouse_relative(-1, 0)
        if not precise_sleep(0.018, check_abort):
            return False
    finally:
        mouse_up()
    # Confirm release with a post-up relative tick so Roblox never keeps wheel/slider dragging!
    if not precise_sleep(0.035, check_abort):
        return False
    move_mouse_relative(1, 0)
    if not precise_sleep(0.012, check_abort):
        return False
    move_mouse_relative(-1, 0)
    if not precise_sleep(0.035, check_abort):
        return False
    return True


def select_wheel_color(
    wheel_xy: Tuple[int, int],
    val_xy: Optional[Tuple[int, int]] = None,
    step_delay: float = 0.06,
    check_abort: Optional[Callable[[], bool]] = None,
) -> bool:
    """
    Select a color from an HSV color wheel + vertical brightness/value bar (e.g. Roblox Speed Draw).
    Uses relative mouse deltas so Roblox updates cursor location accurately on both controls.
    Returns False if aborted via ESC.
    """
    mouse_up()
    if not precise_sleep(0.06, check_abort):
        return False
    if val_xy is not None:
        if not _clean_ui_click(val_xy[0], val_xy[1], hold_s=0.035, check_abort=check_abort):
            return False
        if not precise_sleep(step_delay, check_abort):
            return False
    if not _clean_ui_click(wheel_xy[0], wheel_xy[1], hold_s=0.035, check_abort=check_abort):
        return False
    if not precise_sleep(max(0.06, step_delay), check_abort):
        return False
    return True


def map_brush_px_to_level(
    target_px: float,
    brush_max_px: int = 248,
    brush_lut: Optional[list[Tuple[float, float]]] = None,
    nonlinear_paint: bool = True,
) -> float:
    """
    Convert a desired canvas brush diameter (in pixels) to a normalized slider position [0.0..1.0].
      - Uses exact piecewise-linear interpolation on `brush_lut` (from 1-click Auto-Measure) when present.
      - Otherwise applies Windows 11 MS Paint's non-linear power curve (1..248px, exp=1.85) when
        `nonlinear_paint=True` and `brush_max_px >= 150`, or linear scaling for Roblox sliders.
    """
    px = max(1.0, float(target_px))
    if brush_lut and len(brush_lut) >= 2:
        pts = sorted((float(l), float(p)) for l, p in brush_lut)
        mono_l = [pts[0][0]]
        mono_p = [pts[0][1]]
        for l_v, p_v in pts[1:]:
            if p_v >= mono_p[-1] + 0.3:
                mono_l.append(l_v)
                mono_p.append(p_v)
        if len(mono_p) >= 2:
            if px <= mono_p[0]:
                if mono_p[0] > 1.0:
                    return max(0.0, mono_l[0] * (px - 1.0) / max(0.5, mono_p[0] - 1.0))
                return max(0.0, mono_l[0])
            if px >= mono_p[-1]:
                # Extrapolate linearly upward toward 1.0 when LUT spans a meaningful slider range;
                # if LUT only probed a narrow thin-end sliver (e.g. 3px sketch at 0..0.06), interpolate
                # smoothly toward brush_max_px instead of projecting an extreme slope onto thick brushes!
                if mono_l[-1] < 0.995:
                    l_lo, p_lo = mono_l[-2], mono_p[-2]
                    l_hi, p_hi = mono_l[-1], mono_p[-1]
                    if (l_hi - mono_l[0]) >= 0.14 and l_hi >= 0.20 and p_hi > p_lo + 0.3 and l_hi > l_lo + 0.005:
                        slope_l_per_px = (l_hi - l_lo) / (p_hi - p_lo)
                        ext_lvl = l_hi + (px - p_hi) * slope_l_per_px
                        return max(l_hi, min(1.0, ext_lvl))
                    est_top_px = max(float(brush_max_px), p_hi * 2.2)
                    frac_up = (px - p_hi) / max(1.0, est_top_px - p_hi)
                    return max(l_hi, min(1.0, l_hi + frac_up * (1.0 - l_hi)))
                return min(1.0, mono_l[-1])
            for i in range(len(mono_p) - 1):
                if mono_p[i] <= px <= mono_p[i + 1]:
                    frac = (px - mono_p[i]) / max(1e-5, mono_p[i + 1] - mono_p[i])
                    return max(0.0, min(1.0, mono_l[i] + frac * (mono_l[i + 1] - mono_l[i])))

    mx = max(10.0, float(brush_max_px))
    norm = max(0.0, min(1.0, (px - 1.0) / max(1.0, mx - 1.0)))
    if nonlinear_paint and mx >= 150.0:
        return max(0.0, min(1.0, norm ** (1.0 / 1.85)))
    return norm


def _grab_bar_image(brush_bar_rect: Tuple[int, int, int, int]):
    """Sub-millisecond (<1ms) RGB capture of a brush slider bar (padded by 2px so round knobs are fully visible)."""
    try:
        from PIL import Image

        bx, by, bw, bh = brush_bar_rect
        x0, y0 = bx - 2, by - 2
        w_b, h_b = bw + 4, bh + 4
        raw = _gdi_grab_rgb_bytes(x0, y0, w_b, h_b)
        if raw is not None:
            return Image.frombytes("RGB", (w_b, h_b), raw), x0, y0
        from PIL import ImageGrab

        img = ImageGrab.grab(bbox=(x0, y0, x0 + w_b, y0 + h_b), all_screens=True).convert("RGB")
        return img, x0, y0
    except Exception:
        return None, 0, 0


def _find_slider_knob_xy(
    img,
    x0: int,
    y0: int,
    brush_bar_rect: Tuple[int, int, int, int],
    is_horiz: bool,
) -> Optional[Tuple[int, int]]:
    """
    Locate the visual center of the slider thumb knob (white circle/pill or colored outlier)
    inside `brush_bar_rect` so drag-knob-only Roblox sliders can be grabbed directly!
    """
    if img is None:
        return None
    bx, by, bw, bh = brush_bar_rect
    iw, ih = img.size
    length = bw if is_horiz else bh
    if length < 8 or iw < 4 or ih < 4:
        return None

    px = img.load()
    ox = bx - x0
    oy = by - y0

    prof_rgb: list[Tuple[float, float, float]] = []
    white_vals: list[float] = []

    if is_horiz:
        ry0 = max(0, oy + bh // 4)
        ry1 = min(ih, oy + max(bh // 4 + 1, (bh * 3) // 4))
        for c in range(bw):
            ix = max(0, min(iw - 1, ox + c))
            sr = sg = sb = 0
            cnt = 0
            for iy in range(ry0, ry1):
                r, g, b = px[ix, iy]
                sr += r
                sg += g
                sb += b
                cnt += 1
            if cnt == 0:
                prof_rgb.append((0.0, 0.0, 0.0))
                white_vals.append(0.0)
            else:
                mr, mg, mb = sr / cnt, sg / cnt, sb / cnt
                prof_rgb.append((mr, mg, mb))
                white_vals.append(min(mr, mg, mb))
    else:
        rx0 = max(0, ox + bw // 4)
        rx1 = min(iw, ox + max(bw // 4 + 1, (bw * 3) // 4))
        for r_i in range(bh):
            iy = max(0, min(ih - 1, oy + r_i))
            sr = sg = sb = 0
            cnt = 0
            for ix in range(rx0, rx1):
                r, g, b = px[ix, iy]
                sr += r
                sg += g
                sb += b
                cnt += 1
            if cnt == 0:
                prof_rgb.append((0.0, 0.0, 0.0))
                white_vals.append(0.0)
            else:
                mr, mg, mb = sr / cnt, sg / cnt, sb / cnt
                prof_rgb.append((mr, mg, mb))
                white_vals.append(min(mr, mg, mb))

    # 5-px box smoothing suppresses 1-px anti-aliasing specks
    def _smooth(vals: list[float]) -> list[float]:
        n = len(vals)
        out = []
        for i in range(n):
            a = max(0, i - 2)
            b = min(n, i + 3)
            out.append(sum(vals[a:b]) / max(1, b - a))
        return out

    sm_w = _smooth(white_vals)
    lo_i = 2 if length > 12 else 0
    hi_i = (length - 2) if length > 12 else length
    inner_w = sm_w[lo_i:hi_i]
    if not inner_w:
        return None
    med_w = sorted(inner_w)[len(inner_w) // 2]
    max_w = max(inner_w)

    is_white_knob = (max_w - med_w) >= 26.0
    if is_white_knob:
        scores = sm_w
    else:
        # Fallback for colored/dark knob on a uniform light/neutral track
        rs = sorted(v[0] for v in prof_rgb[lo_i:hi_i])
        gs = sorted(v[1] for v in prof_rgb[lo_i:hi_i])
        bs = sorted(v[2] for v in prof_rgb[lo_i:hi_i])
        mid = len(rs) // 2
        mr, mg, mb = rs[mid], gs[mid], bs[mid]
        diff_vals = [abs(r - mr) + abs(g - mg) + abs(b - mb) for (r, g, b) in prof_rgb]
        scores = _smooth(diff_vals)
        if max(scores[lo_i:hi_i]) - sorted(scores[lo_i:hi_i])[mid] < 20.0:
            return None

    # Find centroid of the peak contiguous run containing the global maximum
    peak_idx = max(range(lo_i, hi_i), key=lambda i: scores[i])
    peak_val = scores[peak_idx]
    thr = peak_val - 12.0
    l_idx = peak_idx
    while l_idx > lo_i and scores[l_idx - 1] >= thr:
        l_idx -= 1
    r_idx = peak_idx
    while r_idx + 1 < hi_i and scores[r_idx + 1] >= thr:
        r_idx += 1
    center_i = int(round((l_idx + r_idx) * 0.5))

    # Also locate the true perpendicular center of the knob so slightly off-center selection
    # boxes still hit the dead-center of thin 8-10px Roblox slider tracks & knobs!
    if is_horiz:
        center_perp = int(round(bh * 0.5))
        if is_white_knob and bh >= 8:
            c0 = max(0, ox + center_i - 1)
            c1 = min(iw, ox + center_i + 2)
            row_w: list[float] = []
            for r_i in range(bh):
                iy = max(0, min(ih - 1, oy + r_i))
                sv = 0.0
                cnt_r = 0
                for ix in range(c0, c1):
                    rv, gv, bv = px[ix, iy]
                    sv += float(min(rv, gv, bv))
                    cnt_r += 1
                row_w.append(sv / max(1, cnt_r))
            pk_y = max(range(bh), key=lambda i: row_w[i])
            if row_w[pk_y] >= med_w + 22.0:
                thr_y = max(med_w + 16.0, row_w[pk_y] - 32.0)
                ly = pk_y
                while ly > 0 and row_w[ly - 1] >= thr_y:
                    ly -= 1
                ry = pk_y
                while ry + 1 < bh and row_w[ry + 1] >= thr_y:
                    ry += 1
                center_perp = max(2, min(bh - 3, int(round((ly + ry) * 0.5))))
        return bx + center_i, by + center_perp

    center_perp = int(round(bw * 0.5))
    if is_white_knob and bw >= 8:
        r0 = max(0, oy + center_i - 1)
        r1 = min(ih, oy + center_i + 2)
        col_w: list[float] = []
        for c_i in range(bw):
            ix = max(0, min(iw - 1, ox + c_i))
            sv = 0.0
            cnt_c = 0
            for iy in range(r0, r1):
                rv, gv, bv = px[ix, iy]
                sv += float(min(rv, gv, bv))
                cnt_c += 1
            col_w.append(sv / max(1, cnt_c))
        pk_x = max(range(bw), key=lambda i: col_w[i])
        if col_w[pk_x] >= med_w + 22.0:
            thr_x = max(med_w + 16.0, col_w[pk_x] - 32.0)
            lx = pk_x
            while lx > 0 and col_w[lx - 1] >= thr_x:
                lx -= 1
            rx = pk_x
            while rx + 1 < bw and col_w[rx + 1] >= thr_x:
                rx += 1
            center_perp = max(2, min(bw - 3, int(round((lx + rx) * 0.5))))
    return bx + center_perp, by + center_i


def select_brush_size(
    brush_bar_rect: Tuple[int, int, int, int],
    level: float,  # 0.0 (thin) .. 1.0 (thick)
    high_at_end: bool = True,
    step_delay: float = 0.05,
    roblox_mode: bool = False,
    check_abort: Optional[Callable[[], bool]] = None,
) -> bool:
    """
    Set brush thickness on a horizontal or vertical slider bar (Windows 11 MS Paint WinUI3,
    browsers, Roblox Speed Draw / Free Draw / Doodle Mural).
    Supports BOTH click-to-jump AND drag-knob-only Roblox sliders (via automatic ~2ms visual
    white-knob detection + direct thumb drag fallback whenever a track click doesn't move it!).
    """
    bx, by, bw, bh = brush_bar_rect
    lvl = max(0.0, min(1.0, float(level)))
    is_horiz = bw >= bh
    track = max(1.0, float((bw if is_horiz else bh) - 1))
    pad = min(6.0, max(2.0, track * 0.02))
    span = max(1.0, track - 2.0 * pad)

    def _xy_for_lvl(v: float, edge_override: Optional[str] = None) -> Tuple[int, int]:
        if is_horiz:
            ty_c = int(round(by + bh * 0.5))
            if edge_override == "min":
                return (bx if high_at_end else bx + bw - 1), ty_c
            if edge_override == "max":
                return (bx + bw - 1 if high_at_end else bx), ty_c
            pos = v if high_at_end else (1.0 - v)
            return int(round(bx + pad + pos * span)), ty_c
        else:
            tx_c = int(round(bx + bw * 0.5))
            if edge_override == "min":
                return tx_c, (by + bh - 1 if high_at_end else by)
            if edge_override == "max":
                return tx_c, (by if high_at_end else by + bh - 1)
            pos = (1.0 - v) if high_at_end else v
            return tx_c, int(round(by + pad + pos * span))

    mouse_up()
    eff_roblox = bool(roblox_mode) or ("roblox" in get_foreground_window_title().lower())
    if eff_roblox:
        # Capture ~2ms pre-state and visually locate the white slider knob so BOTH rail clicks AND
        # direct knob drags align to the true centerline of thin Roblox rails and verify knob landing!
        bar_before_img, b_x0, b_y0 = _grab_bar_image(brush_bar_rect)
        bar_before_bytes = bar_before_img.tobytes() if bar_before_img is not None else None
        before_knob = _find_slider_knob_xy(bar_before_img, b_x0, b_y0, brush_bar_rect, is_horiz)

        is_extreme = lvl <= 0.005 or lvl >= 0.995
        if is_extreme:
            is_low = lvl <= 0.005
            sx, sy = _xy_for_lvl(0.06 if is_low else 0.94)
            ex, ey = _xy_for_lvl(lvl, edge_override="min" if is_low else "max")
            if before_knob is not None:
                if is_horiz:
                    sy = ey = before_knob[1]
                else:
                    sx = ex = before_knob[0]
            if is_horiz:
                dir_sign = -1 if (is_low == high_at_end) else 1
                expect_pos = float(bx + 4 if dir_sign < 0 else bx + bw - 5)
                ex = ex + dir_sign * 10
            else:
                dir_sign = 1 if (is_low == high_at_end) else -1
                expect_pos = float(by + bh - 5 if dir_sign > 0 else by + 4)
                ey = ey + dir_sign * 10
            dest_x, dest_y = ex, ey
            if not roblox_wake_cursor(sx, sy, delay_s=0.024, check_abort=check_abort):
                return False
            mouse_down()
            try:
                if not precise_sleep(0.065, check_abort):
                    return False
                steps = 6
                for s in range(1, steps + 1):
                    if check_abort and check_abort():
                        return False
                    t = s / steps
                    ix = int(round(sx + (ex - sx) * t))
                    iy = int(round(sy + (ey - sy) * t))
                    move_mouse(ix, iy)
                    if not precise_sleep(0.030, check_abort):
                        return False
                move_mouse_relative(dir_sign * 2 if is_horiz else 0, 0 if is_horiz else dir_sign * 2)
                if not precise_sleep(0.055, check_abort):
                    return False
            finally:
                mouse_up()
            if not precise_sleep(0.022, check_abort):
                return False
            move_mouse_relative(1, 0)
            if not precise_sleep(0.008, check_abort):
                return False
            move_mouse_relative(-1, 0)
        else:
            tx, ty = _xy_for_lvl(lvl)
            if before_knob is not None:
                if is_horiz:
                    ty = before_knob[1]
                else:
                    tx = before_knob[0]
            dest_x, dest_y = tx, ty
            expect_pos = float(tx if is_horiz else ty)
            if not roblox_wake_cursor(tx, ty, delay_s=0.024, check_abort=check_abort):
                return False
            mouse_down()
            try:
                if not precise_sleep(0.060, check_abort):
                    return False
                # Real relative delta wakes Roblox GuiObject/Slider drag handlers cleanly
                move_mouse_relative(2 if is_horiz else 0, 0 if is_horiz else 2)
                if not precise_sleep(0.024, check_abort):
                    return False
                move_mouse_relative(-2 if is_horiz else 0, 0 if is_horiz else -2)
                if not precise_sleep(0.045, check_abort):
                    return False
            finally:
                mouse_up()
            # Settle & emit zero-net relative tick after release so Roblox commits slider before cursor moves off!
            if not precise_sleep(0.022, check_abort):
                return False
            move_mouse_relative(1, 0)
            if not precise_sleep(0.008, check_abort):
                return False
            move_mouse_relative(-1, 0)

        # Closed-Loop Visual Knob Verification + Direct Knob-Grab Drag (immune to 3D background motion
        # behind semi-transparent Roblox sidebars, hover glow, or drag-only KALINLIK sliders!)
        if bar_before_bytes is not None:
            off_x = max(4, dest_x) if is_horiz else (bx - 24 if bx > 30 else bx + bw + 24)
            off_y = (by - 24 if by > 30 else by + bh + 24) if is_horiz else max(4, dest_y)
            move_mouse(off_x, off_y)
            if not precise_sleep(0.045, check_abort):
                return False
            bar_after_img, a_x0, a_y0 = _grab_bar_image(brush_bar_rect)
            bar_after_bytes = bar_after_img.tobytes() if bar_after_img is not None else None
            after_knob = _find_slider_knob_xy(bar_after_img, a_x0, a_y0, brush_bar_rect, is_horiz)
            # Tight knob landing tolerance so medium/thick brushes NEVER silently under-size by 10-12px!
            tol_bar_px = 3.0 if lvl < 0.25 else max(4.5, span * 0.022)

            if after_knob is not None:
                cur_pos = float(after_knob[0] if is_horiz else after_knob[1])
                need_drag = abs(cur_pos - expect_pos) > tol_bar_px
            else:
                need_drag = bool(
                    bar_after_bytes is not None
                    and _patch_mean_diff(bar_before_bytes, bar_after_bytes) < 2.2
                    and before_knob is not None
                )

            if need_drag:
                cur_knob = after_knob if after_knob is not None else before_knob
                for _drag_try in range(2):
                    if cur_knob is None:
                        break
                    kx, ky = cur_knob
                    target_x = dest_x if is_horiz else kx
                    target_y = ky if is_horiz else dest_y
                    if math.hypot(target_x - kx, target_y - ky) < 2.0:
                        break
                    if not roblox_wake_cursor(kx, ky, delay_s=0.024, check_abort=check_abort):
                        return False
                    mouse_down()
                    try:
                        if not precise_sleep(0.065, check_abort):
                            return False
                        drag_steps = 10
                        for s in range(1, drag_steps + 1):
                            if check_abort and check_abort():
                                return False
                            t = s / drag_steps
                            ix = int(round(kx + (target_x - kx) * t))
                            iy = int(round(ky + (target_y - ky) * t))
                            move_mouse(ix, iy)
                            if not precise_sleep(0.022, check_abort):
                                return False
                        # Commit final knob coordinate in Roblox before releasing drag
                        move_mouse_relative(1 if is_horiz else 0, 0 if is_horiz else 1)
                        if not precise_sleep(0.015, check_abort):
                            return False
                        move_mouse_relative(-1 if is_horiz else 0, 0 if is_horiz else -1)
                        if not precise_sleep(0.045, check_abort):
                            return False
                    finally:
                        mouse_up()
                    if not precise_sleep(0.022, check_abort):
                        return False
                    move_mouse_relative(1, 0)
                    if not precise_sleep(0.008, check_abort):
                        return False
                    move_mouse_relative(-1, 0)

                    move_mouse(off_x, off_y)
                    if not precise_sleep(0.045, check_abort):
                        return False
                    bar_chk_img, c_x0, c_y0 = _grab_bar_image(brush_bar_rect)
                    cur_knob = _find_slider_knob_xy(bar_chk_img, c_x0, c_y0, brush_bar_rect, is_horiz)
                    if cur_knob is None:
                        break
                    chk_pos = float(cur_knob[0] if is_horiz else cur_knob[1])
                    if abs(chk_pos - expect_pos) <= tol_bar_px + 2.0:
                        break
    elif lvl <= 0.14 or lvl >= 0.86:
        # WinUI3 MS Paint / Desktop: grab safely inside active rail (28% from target end) & smoothly drag
        # to target/stop so Win11 Paint's pill padding/icons never block extreme 1px / max selection!
        is_low = lvl <= 0.14
        sx, sy = _xy_for_lvl(0.28 if is_low else 0.72)
        if lvl <= 0.025:
            ex, ey = _xy_for_lvl(lvl, edge_override="min")
        elif lvl >= 0.975:
            ex, ey = _xy_for_lvl(lvl, edge_override="max")
        else:
            ex, ey = _xy_for_lvl(lvl)
        move_mouse(sx, sy)
        if not precise_sleep(0.024, check_abort):
            return False
        mouse_down()
        try:
            if not precise_sleep(0.048, check_abort):
                return False
            steps = 8
            for s in range(1, steps + 1):
                if check_abort and check_abort():
                    return False
                t = s / steps
                ix = int(round(sx + (ex - sx) * t))
                iy = int(round(sy + (ey - sy) * t))
                move_mouse(ix, iy)
                if not precise_sleep(0.009, check_abort):
                    return False
            if not precise_sleep(0.038, check_abort):
                return False
        finally:
            mouse_up()
    else:
        tx, ty = _xy_for_lvl(lvl)
        move_mouse(tx, ty)
        if not precise_sleep(0.022, check_abort):
            return False
        mouse_down()
        try:
            if not precise_sleep(0.045, check_abort):
                return False
            # Micro-nudge along track while held so drag-only & WinUI3 sliders always commit!
            nx = tx + (2 if is_horiz else 0)
            ny = ty + (0 if is_horiz else 2)
            move_mouse(nx, ny)
            if not precise_sleep(0.016, check_abort):
                return False
            move_mouse(tx, ty)
            if not precise_sleep(0.030, check_abort):
                return False
        finally:
            mouse_up()

    if eff_roblox:
        if not precise_sleep(0.020, check_abort):
            return False
        move_mouse_relative(1, 0)
        if not precise_sleep(0.008, check_abort):
            return False
        move_mouse_relative(-1, 0)
    if step_delay > 0:
        if not precise_sleep(step_delay, check_abort):
            return False
    return True


def select_opacity_level(
    bar_rect: Tuple[int, int, int, int],
    opacity: float,
    high_at_end: bool = True,
    step_delay: float = 0.06,
    roblox_mode: bool = False,
    check_abort: Optional[Callable[[], bool]] = None,
) -> bool:
    """
    Set the target app's Opacity ('Opaklık') slider to `opacity` in [0.05..1.0].
    Reuses the exact verified drag-and-commit mechanics of `select_brush_size`.
    """
    lvl = max(0.05, min(1.0, float(opacity)))
    return select_brush_size(
        brush_bar_rect=bar_rect,
        level=lvl,
        high_at_end=high_at_end,
        step_delay=step_delay,
        roblox_mode=roblox_mode,
        check_abort=check_abort,
    )


def hover_settle_on_canvas(
    target_xy: Tuple[int, int],
    check_abort: Optional[Callable[[], bool]] = None,
) -> bool:
    """
    Move cursor while mouse button is UP onto `target_xy` with relative mouse wake-up ticks so
    Roblox fires MouseLeave on the color picker and updates canvas hover to `target_xy` BEFORE mouse_down.
    """
    tx, ty = int(target_xy[0]), int(target_xy[1])
    mouse_up()
    if not roblox_wake_cursor(tx, ty, delay_s=0.025, check_abort=check_abort):
        return False
    if not precise_sleep(0.025, check_abort):
        return False
    return True


# ---------------------------------------------------------------------------
# Human Hand Kinematics (Ressam Modu — Curved Air Glide + Ease-In/Out + Organic Motion)
# ---------------------------------------------------------------------------
def get_cursor_pos() -> Tuple[int, int]:
    """Return current physical Windows cursor position (x, y)."""
    pt = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return int(pt.x), int(pt.y)


def glide_mouse_human(
    target_x: int,
    target_y: int,
    check_abort: Optional[Callable[[], bool]] = None,
) -> float:
    """
    Visibly glide the lifted cursor along a gentle curved quadratic Bezier arc with smoothstep
    ease-in/ease-out, just like a real artist moving their hand to the next stroke.
    Returns travel distance in pixels (or -1.0 if aborted).
    """
    sx, sy = get_cursor_pos()
    tx, ty = int(round(target_x)), int(round(target_y))
    dx = tx - sx
    dy = ty - sy
    dist = math.hypot(dx, dy)
    if dist < 4.0:
        move_mouse(tx, ty)
        return dist

    # Gentle wrist arc perpendicular to travel direction
    nx = -dy / dist
    ny = dx / dist
    bow = min(22.0, dist * random.uniform(0.035, 0.085)) * random.choice((-1.0, 1.0))
    cx = (sx + tx) * 0.5 + nx * bow
    cy = (sy + ty) * 0.5 + ny * bow

    steps = max(3, min(14, int(round(dist / 32.0))))
    step_dt = random.uniform(0.0045, 0.0075)
    for i in range(1, steps + 1):
        if check_abort and check_abort():
            return -1.0
        u = i / steps
        # Smoothstep ease-in / ease-out
        t = u * u * (3.0 - 2.0 * u)
        omt = 1.0 - t
        px = omt * omt * sx + 2.0 * omt * t * cx + t * t * tx
        py = omt * omt * sy + 2.0 * omt * t * cy + t * t * ty
        move_mouse(int(round(px)), int(round(py)))
        if not precise_sleep(step_dt, check_abort):
            return -1.0
    return dist


def _humanize_stroke_points(
    points: list[Tuple[int, int]],
    step_px: float = 10.0,
) -> list[Tuple[int, int, float]]:
    """
    Convert raw polyline vertices into smoothly resampled (x, y, turn_factor) waypoints:
      - Applies 1 pass of corner-preserving Chaikin smoothing for organic flowing wrist curves.
      - Adds a subtle low-frequency organic wrist bow (±0.5px) on long spans so lines aren't laser-rigid.
      - Computes local turning sharpness `turn_factor` in [0..1] so the hand naturally slows around tight curves.
    """
    if len(points) <= 1:
        return [(points[0][0], points[0][1], 0.0)] if points else []

    # 1. Gentle Chaikin corner smoothing on long sweeping curves ONLY;
    # preserve tight small ovals/hearts/spirals (n1/n2 < 7px) 100% intact so rings NEVER shrink apart!
    pts: list[Tuple[float, float]] = [(float(p[0]), float(p[1])) for p in points]
    xs_all = [p[0] for p in pts]
    ys_all = [p[1] for p in pts]
    bbox_span = max(max(xs_all) - min(xs_all), max(ys_all) - min(ys_all))
    is_compact_shape = bbox_span < 95.0
    if len(pts) >= 3 and not is_compact_shape:
        smoothed: list[Tuple[float, float]] = [pts[0]]
        for i in range(1, len(pts) - 1):
            p_prev, p_cur, p_next = pts[i - 1], pts[i], pts[i + 1]
            v1x, v1y = p_cur[0] - p_prev[0], p_cur[1] - p_prev[1]
            v2x, v2y = p_next[0] - p_cur[0], p_next[1] - p_cur[1]
            n1, n2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            if n1 >= 7.0 and n2 >= 7.0:
                cos_a = (v1x * v2x + v1y * v2y) / (n1 * n2)
                if cos_a > 0.35:
                    # Smooth gentle curve
                    q = (0.75 * p_cur[0] + 0.25 * p_prev[0], 0.75 * p_cur[1] + 0.25 * p_prev[1])
                    r = (0.75 * p_cur[0] + 0.25 * p_next[0], 0.75 * p_cur[1] + 0.25 * p_next[1])
                    smoothed.append(q)
                    smoothed.append(r)
                    continue
            smoothed.append(p_cur)
        smoothed.append(pts[-1])
        pts = smoothed

    # 2. Resample uniformly along arc length (tight 4.5px on tiny ovals/hearts <32px, 6.5px on medium <95px)
    eff_step = min(step_px, 4.5) if bbox_span < 32.0 else (min(step_px, 6.5) if is_compact_shape else step_px)
    out: list[Tuple[int, int, float]] = [(int(round(pts[0][0])), int(round(pts[0][1])), 0.0)]
    bow_phase = random.uniform(0.0, math.tau)
    bow_amp = 0.0 if is_compact_shape else random.uniform(0.12, 0.35)
    arc = 0.0

    for i in range(1, len(pts)):
        x0, y0 = pts[i - 1]
        x1, y1 = pts[i]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len < 0.5:
            continue

        # Compute turn sharpness into next segment (2/3 power law of human drawing)
        turn = 0.0
        if i + 1 < len(pts):
            x2, y2 = pts[i + 1]
            n2 = math.hypot(x2 - x1, y2 - y1)
            if n2 > 0.5:
                cos_t = ((x1 - x0) * (x2 - x1) + (y1 - y0) * (y2 - y1)) / (seg_len * n2)
                turn = max(0.0, min(1.0, (1.0 - cos_t) * 0.65))

        nx, ny = -(y1 - y0) / seg_len, (x1 - x0) / seg_len
        n_sub = max(1, int(math.ceil(seg_len / max(3.0, eff_step))))
        for s in range(1, n_sub + 1):
            t = s / n_sub
            arc += seg_len / n_sub
            px = x0 + (x1 - x0) * t
            py = y0 + (y1 - y0) * t
            # Fade organic hand micro-bow to 0 at stroke endpoints so lines connect cleanly
            if s < n_sub and seg_len > 24.0:
                env = math.sin(math.pi * t)
                wob = math.sin(arc * 0.045 + bow_phase) * bow_amp * env
                px += nx * wob
                py += ny * wob
            ix, iy = int(round(px)), int(round(py))
            if ix != out[-1][0] or iy != out[-1][1]:
                out.append((ix, iy, turn if s == n_sub else 0.0))

    return out


def _catmull_rom_resample(
    points: list[Tuple[int, int]],
    step_px: float = 5.5,
) -> list[Tuple[int, int, float]]:
    """
    Zero-jitter, overshoot-proof centripetal Catmull-Rom spline resampler for silky-smooth curves.
    Automatically splits at sharp corners (turn > ~63 deg) and long straight edges so rectangular
    borders & spiral turns NEVER balloon outside the canvas or leave curved crescent gaps, while
    gentle organic curves remain 100% silky Catmull-Rom smooth!
    """
    if len(points) <= 1:
        return [(points[0][0], points[0][1], 0.0)] if points else []

    # Remove duplicate adjacent points so centripetal knots stay strictly increasing
    pts: list[Tuple[float, float]] = [(float(points[0][0]), float(points[0][1]))]
    for px, py in points[1:]:
        fx, fy = float(px), float(py)
        if math.hypot(fx - pts[-1][0], fy - pts[-1][1]) >= 0.75:
            pts.append((fx, fy))
    if len(pts) == 1:
        return [(int(round(pts[0][0])), int(round(pts[0][1])), 0.0)]

    # Overall stroke bounding box: spline must NEVER overshoot outside the stroke's own bounds!
    min_bx = min(p[0] for p in pts)
    max_bx = max(p[0] for p in pts)
    min_by = min(p[1] for p in pts)
    max_by = max(p[1] for p in pts)

    # Split polyline at sharp corners or long straight edges so 90-degree corners stay crisp & straight
    sub_chains: list[list[Tuple[float, float]]] = []
    cur_chain: list[Tuple[float, float]] = [pts[0]]
    for k in range(1, len(pts) - 1):
        cur_chain.append(pts[k])
        v1x = pts[k][0] - pts[k - 1][0]
        v1y = pts[k][1] - pts[k - 1][1]
        v2x = pts[k + 1][0] - pts[k][0]
        v2y = pts[k + 1][1] - pts[k][1]
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        if l1 > 1e-3 and l2 > 1e-3:
            cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
            # Break on sharp corners (> ~63 deg) OR long straight segments (> 65 px) meeting any real bend
            if cos_a < 0.45 or (max(l1, l2) > 65.0 and cos_a < 0.88):
                sub_chains.append(cur_chain)
                cur_chain = [pts[k]]
    cur_chain.append(pts[-1])
    sub_chains.append(cur_chain)

    dense: list[Tuple[float, float, float]] = [(pts[0][0], pts[0][1], 0.0)]

    for chain_idx, ch in enumerate(sub_chains):
        if len(ch) < 2:
            continue
        if len(ch) == 2:
            x0, y0 = ch[0]
            x1, y1 = ch[1]
            d = math.hypot(x1 - x0, y1 - y0)
            n_sub = max(1, int(math.ceil(d / max(2.5, step_px))))
            end_turn = 0.65 if chain_idx < len(sub_chains) - 1 else 0.0
            for s in range(1, n_sub + 1):
                t = s / n_sub
                dense.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, end_turn if s == n_sub else 0.0))
            continue

        # Phantom end-points via linear reflection so tangents at start/end remain natural
        ext = [(2.0 * ch[0][0] - ch[1][0], 2.0 * ch[0][1] - ch[1][1])] + ch + [
            (2.0 * ch[-1][0] - ch[-2][0], 2.0 * ch[-1][1] - ch[-2][1])
        ]
        for i in range(1, len(ext) - 2):
            p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
            seg_d = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            if seg_d < 0.5:
                continue
            # Centripetal parameterization (alpha = 0.5) prevents cusps & self-intersections
            d01 = max(1e-3, math.hypot(p1[0] - p0[0], p1[1] - p0[1]) ** 0.5)
            d12 = max(1e-3, seg_d ** 0.5)
            d23 = max(1e-3, math.hypot(p3[0] - p2[0], p3[1] - p2[1]) ** 0.5)
            t0 = 0.0
            t1 = d01
            t2 = t1 + d12
            t3 = t2 + d23

            # Local turn sharpness at p2
            v1x, v1y = p2[0] - p1[0], p2[1] - p1[1]
            v2x, v2y = p3[0] - p2[0], p3[1] - p2[1]
            n2 = math.hypot(v2x, v2y)
            turn = 0.0
            if n2 > 0.5:
                cos_t = (v1x * v2x + v1y * v2y) / (seg_d * n2)
                turn = max(0.0, min(1.0, (1.0 - cos_t) * 0.60))

            n_sub = max(2, int(math.ceil(seg_d / max(2.5, step_px))))
            for s in range(1, n_sub + 1):
                t = t1 + (t2 - t1) * (s / n_sub)
                a1x = (t1 - t) / (t1 - t0) * p0[0] + (t - t0) / (t1 - t0) * p1[0]
                a1y = (t1 - t) / (t1 - t0) * p0[1] + (t - t0) / (t1 - t0) * p1[1]
                a2x = (t2 - t) / (t2 - t1) * p1[0] + (t - t1) / (t2 - t1) * p2[0]
                a2y = (t2 - t) / (t2 - t1) * p1[1] + (t - t1) / (t2 - t1) * p2[1]
                a3x = (t3 - t) / (t3 - t2) * p2[0] + (t - t2) / (t3 - t2) * p3[0]
                a3y = (t3 - t) / (t3 - t2) * p2[1] + (t - t2) / (t3 - t2) * p3[1]
                b1x = (t2 - t) / (t2 - t0) * a1x + (t - t0) / (t2 - t0) * a2x
                b1y = (t2 - t) / (t2 - t0) * a1y + (t - t0) / (t2 - t0) * a2y
                b2x = (t3 - t) / (t3 - t1) * a2x + (t - t1) / (t3 - t1) * a3x
                b2y = (t3 - t) / (t3 - t1) * a2y + (t - t1) / (t3 - t1) * a3y
                cx = (t2 - t) / (t2 - t1) * b1x + (t - t1) / (t2 - t1) * b2x
                cy = (t2 - t) / (t2 - t1) * b1y + (t - t1) / (t2 - t1) * b2y
                # Strict bounding-box clamp guarantees ZERO off-canvas spline overshoot
                cx = max(min_bx, min(max_bx, cx))
                cy = max(min_by, min(max_by, cy))
                dense.append((cx, cy, turn if s == n_sub else 0.0))

    # Deduplicate to integer pixel coordinates cleanly
    out_sp: list[Tuple[int, int, float]] = [(int(round(dense[0][0])), int(round(dense[0][1])), 0.0)]
    for fx, fy, tn in dense[1:]:
        ix, iy = int(round(fx)), int(round(fy))
        if ix != out_sp[-1][0] or iy != out_sp[-1][1]:
            out_sp.append((ix, iy, tn))
    return out_sp


def draw_human_stroke(
    points: list[Tuple[int, int]],
    point_delay: float = 0.002,
    stroke_delay: float = 0.006,
    roblox_mode: bool = False,
    check_control: Optional[Callable[[], str]] = None,
    smooth_spline: bool = False,
) -> bool:
    """
    Draw a single stroke with realistic human artist kinematics:
      - Curved visible air-glide between strokes (cursor never teleports!)
      - Minimum-Jerk ease-in / cruise / ease-out velocity curve
      - Natural corner slowing (2/3 Power Law) & subtle organic wrist pauses
      - Full Roblox 240/144/60 FPS compatibility via proportional relative wake-up ticks
    """
    if not points:
        return True

    def _poll() -> str:
        return check_control() if check_control else "ok"

    def _wait_if_paused() -> bool:
        state = _poll()
        if state == "stop":
            return False
        if state == "pause":
            mouse_up()
            while True:
                time.sleep(0.03)
                st = _poll()
                if st == "stop":
                    return False
                if st == "ok":
                    return True
        return True

    if not _wait_if_paused():
        return False

    x0, y0 = points[0]
    # 1. Visible organic air-glide from current cursor to start of stroke
    if roblox_mode:
        # Brisk smooth glide for Roblox (avoids 15+ min cumulative air-wait while still gliding cleanly!)
        sx_cur, sy_cur = get_cursor_pos()
        travel_dist = math.hypot(x0 - sx_cur, y0 - sy_cur)
        if travel_dist >= 8.0:
            g_steps = max(2, min(6, int(round(travel_dist / 55.0))))
            for gi in range(1, g_steps + 1):
                if _poll() == "stop":
                    return False
                gu = gi / g_steps
                move_mouse(int(round(sx_cur + (x0 - sx_cur) * gu)), int(round(sy_cur + (y0 - sy_cur) * gu)))
                if not precise_sleep(0.0025, lambda: _poll() == "stop"):
                    return False
        if travel_dist > 170.0:
            if not precise_sleep(0.018, lambda: _poll() == "stop"):
                return False
    else:
        travel_dist = glide_mouse_human(x0, y0, check_abort=lambda: _poll() == "stop")
        if travel_dist < 0:
            return False

        # Natural "reposition/inspect" pause when hand moves to a distant part of canvas
        if travel_dist > 170.0:
            if not precise_sleep(random.uniform(0.075, 0.145), lambda: _poll() == "stop"):
                return False
        elif travel_dist > 45.0:
            if not precise_sleep(random.uniform(0.022, 0.052), lambda: _poll() == "stop"):
                return False

    if roblox_mode:
        wake_d = max(0.0045, point_delay * 1.8)
        jiggle_d = max(0.0025, point_delay * 1.0)
        if not roblox_wake_cursor(x0, y0, delay_s=wake_d, jiggle_gap_s=jiggle_d, check_abort=lambda: _poll() == "stop"):
            return False
    else:
        if not precise_sleep(random.uniform(0.005, 0.012), lambda: _poll() == "stop"):
            return False

    if smooth_spline:
        sp_step = (6.5 if point_delay >= 0.005 else (5.5 if point_delay >= 0.003 else 5.0)) if roblox_mode else 4.0
        waypoints = _catmull_rom_resample(points, step_px=sp_step)
    else:
        if roblox_mode:
            step_px = 8.0 if point_delay >= 0.005 else (10.0 if point_delay >= 0.003 else 11.0)
        else:
            step_px = 9.0
        waypoints = _humanize_stroke_points(points, step_px=step_px)

    mouse_down()
    try:
        if len(waypoints) <= 1:
            if roblox_mode:
                # Crisp 2px micro-drag so Roblox triggers full drag-capsule width (matching drag strokes!)
                dot_half = max(0.009, point_delay * 2.5)
                jiggle_dot = max(0.004, point_delay * 1.4)
                if not precise_sleep(dot_half, lambda: _poll() == "stop"):
                    return False
                move_mouse(x0 + 1, y0)
                if not precise_sleep(jiggle_dot, lambda: _poll() == "stop"):
                    return False
                move_mouse(x0, y0)
                if not precise_sleep(dot_half, lambda: _poll() == "stop"):
                    return False
            else:
                dot_hold = random.uniform(0.010, 0.020)
                if not precise_sleep(dot_hold, lambda: _poll() == "stop"):
                    return False
            return True

        post_down = min(0.028, max(0.018, point_delay * 5.0)) if roblox_mode else random.uniform(0.005, 0.011)
        if not precise_sleep(post_down, lambda: _poll() == "stop"):
            return False

        base_dt = max(0.0024, point_delay * 1.35)
        n_pts = len(waypoints) - 1
        prev_x, prev_y = x0, y0
        drag_start_t = time.perf_counter()

        for idx_p, (px, py, turn) in enumerate(waypoints[1:], start=1):
            state = _poll()
            if state == "stop":
                return False
            if state == "pause":
                mouse_up()
                if not _wait_if_paused():
                    return False
                if roblox_mode:
                    if not roblox_wake_cursor(prev_x, prev_y, delay_s=0.015, check_abort=lambda: _poll() == "stop"):
                        return False
                else:
                    move_mouse(prev_x, prev_y)
                    time.sleep(0.008)
                mouse_down()
                time.sleep(0.022 if roblox_mode else 0.008)

            move_mouse(px, py)
            prev_x, prev_y = px, py

            # Minimum-jerk velocity profile: slower at stroke entry & exit, faster sweep in middle
            u = idx_p / max(1, n_pts)
            bell = math.sin(math.pi * u)  # 0 at ends, 1 in middle
            speed_factor = 1.65 - 0.85 * bell  # 1.65x slower at ends, 0.80x brisker in middle
            curve_factor = 1.0 + 0.70 * turn   # naturally slow down around tight facial/corner curves
            dt = base_dt * speed_factor * curve_factor * random.uniform(0.88, 1.14)
            # On Roblox, hold sharp corners (>=65 deg) for a full input frame (~14ms) so the game
            # never polls past the corner vertex and clips a diagonal pinhole triangle!
            if roblox_mode and turn >= 0.45:
                dt = max(dt, 0.014)
            if not precise_sleep(dt, lambda: _poll() == "stop"):
                return False

        if roblox_mode:
            min_drag_s = min(0.034, max(0.022, point_delay * 6.2))
            rem_drag = min_drag_s - (time.perf_counter() - drag_start_t)
            if rem_drag > 0.001:
                if not precise_sleep(rem_drag, lambda: _poll() == "stop"):
                    return False
            end_d = min(0.022, max(0.012, point_delay * 4.0))
            # Only emit held ±1px wake on micro-strokes (<3px span) to avoid adding +1px burrs to smooth curves
            span_dist = math.hypot(prev_x - x0, prev_y - y0)
            if span_dist < 3.0:
                jiggle_d = max(0.0025, point_delay * 0.95)
                move_mouse_relative(1, 0)
                if not precise_sleep(jiggle_d, lambda: _poll() == "stop"):
                    return False
                move_mouse_relative(-1, 0)
            if not precise_sleep(end_d, lambda: _poll() == "stop"):
                return False
        else:
            if not precise_sleep(random.uniform(0.005, 0.012), lambda: _poll() == "stop"):
                return False
    finally:
        mouse_up()

    if roblox_mode:
        pre_j = max(0.005, stroke_delay * 0.35)
        jiggle_d = max(0.0022, point_delay * 0.85)
        post_j = max(0.006, stroke_delay * 0.45)
        if not precise_sleep(pre_j, lambda: _poll() == "stop"):
            return False
        move_mouse_relative(1, 0)
        if not precise_sleep(jiggle_d, lambda: _poll() == "stop"):
            return False
        move_mouse_relative(-1, 0)
        if not precise_sleep(post_j, lambda: _poll() == "stop"):
            return False
    else:
        breath = stroke_delay + random.uniform(0.012, 0.036)
        if not precise_sleep(breath, lambda: _poll() == "stop"):
            return False

    return True


def draw_lasso_polygon(
    points: Sequence[Tuple[int, int]],
    point_delay: float = 0.0020,
    stroke_delay: float = 0.0080,
    roblox_mode: bool = False,
    check_control: Optional[Callable[[], str]] = None,
) -> bool:
    """
    Execute a single Roblox `LASSO` (Lasso Fill) polygon smoothly and deterministically:
      1. Smooth air-glide to start vertex `(x0, y0)` + Roblox cursor wake.
      2. Hold `mouse_down`, trace every edge of the closed polygon steadily back to `(x0, y0)`,
         then release `mouse_up`.
      3. Pause briefly (~45ms) and perform ONE crisp zero-drag commit click so Roblox immediately
         finalizes the dashed selection into a razor-sharp solid/translucent fill!
    """
    if len(points) < 3:
        return True

    def _poll() -> str:
        return check_control() if check_control else "ok"

    def _wait_if_paused() -> bool:
        state = _poll()
        if state == "stop":
            return False
        if state == "pause":
            mouse_up()
            while True:
                time.sleep(0.03)
                st = _poll()
                if st == "stop":
                    return False
                if st == "ok":
                    return True
        return True

    if not _wait_if_paused():
        return False

    closed_pts = list(points)
    if closed_pts[0] != closed_pts[-1]:
        closed_pts.append(closed_pts[0])

    # Resample perimeter cleanly along polygon edges (never overshoots outside canvas bounds!)
    step_px = 8.0 if roblox_mode else 6.0
    waypoints: List[Tuple[int, int]] = [closed_pts[0]]
    for i in range(1, len(closed_pts)):
        ax, ay = closed_pts[i - 1]
        bx, by = closed_pts[i]
        d = math.hypot(bx - ax, by - ay)
        if d < 0.5:
            continue
        steps = max(1, int(math.ceil(d / step_px)))
        for s_i in range(1, steps + 1):
            u = s_i / float(steps)
            wx = int(round(ax + (bx - ax) * u))
            wy = int(round(ay + (by - ay) * u))
            if wx != waypoints[-1][0] or wy != waypoints[-1][1]:
                waypoints.append((wx, wy))
    if waypoints[-1] != closed_pts[0]:
        waypoints.append(closed_pts[0])
    if len(waypoints) < 3:
        return True

    x0, y0 = waypoints[0]
    if roblox_mode:
        sx_cur, sy_cur = get_cursor_pos()
        travel_dist = math.hypot(x0 - sx_cur, y0 - sy_cur)
        if travel_dist >= 8.0:
            g_steps = max(2, min(6, int(round(travel_dist / 55.0))))
            for gi in range(1, g_steps + 1):
                if _poll() == "stop":
                    return False
                gu = gi / g_steps
                move_mouse(int(round(sx_cur + (x0 - sx_cur) * gu)), int(round(sy_cur + (y0 - sy_cur) * gu)))
                if not precise_sleep(0.0025, lambda: _poll() == "stop"):
                    return False
        wake_d = max(0.0045, point_delay * 1.8)
        jiggle_d = max(0.0025, point_delay * 1.0)
        if not roblox_wake_cursor(x0, y0, delay_s=wake_d, jiggle_gap_s=jiggle_d, check_abort=lambda: _poll() == "stop"):
            return False
    else:
        travel_dist = glide_mouse_human(x0, y0, check_abort=lambda: _poll() == "stop")
        if travel_dist < 0:
            return False
        if not precise_sleep(0.008, lambda: _poll() == "stop"):
            return False

    base_dt = max(0.0028, point_delay * 1.45)
    post_down = min(0.028, max(0.020, point_delay * 5.2)) if roblox_mode else 0.008

    mouse_down()
    try:
        if not precise_sleep(post_down, lambda: _poll() == "stop"):
            return False
        drag_start_t = time.perf_counter()
        for px, py in waypoints[1:]:
            state = _poll()
            if state == "stop":
                return False
            if state == "pause":
                # Release cleanly on pause; user can resume safely on next shape
                mouse_up()
                if not _wait_if_paused():
                    return False
                return True
            move_mouse(px, py)
            if not precise_sleep(base_dt, lambda: _poll() == "stop"):
                return False
        if roblox_mode:
            min_drag_s = min(0.036, max(0.024, point_delay * 6.5))
            rem_drag = min_drag_s - (time.perf_counter() - drag_start_t)
            if rem_drag > 0.001:
                if not precise_sleep(rem_drag, lambda: _poll() == "stop"):
                    return False
            if not precise_sleep(min(0.022, max(0.014, point_delay * 4.0)), lambda: _poll() == "stop"):
                return False
        else:
            if not precise_sleep(0.008, lambda: _poll() == "stop"):
                return False
    finally:
        mouse_up()

    # Deterministic 1-click commit so Roblox immediately clears the dashed outline and fills!
    if not precise_sleep(0.045 if roblox_mode else 0.015, lambda: _poll() == "stop"):
        return False
    if roblox_mode:
        mouse_down()
        try:
            if not precise_sleep(0.024, lambda: _poll() == "stop"):
                return False
        finally:
            mouse_up()
        settle_s = max(0.055, stroke_delay * 1.6)
        if not precise_sleep(settle_s, lambda: _poll() == "stop"):
            return False
    else:
        if not precise_sleep(max(0.020, stroke_delay), lambda: _poll() == "stop"):
            return False

    return True
