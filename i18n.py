"""
Display-only Turkish -> English translation for the Tkinter UI.

The source code keeps its Turkish strings. Text is translated at the moment it is
handed to Tkinter, so application logic (combobox indexes, profiles, drawing)
is not affected. Strings without a translation are shown unchanged.
"""

from __future__ import annotations

import re
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

from i18n_en import EN

LANGUAGES = {"tr": "Türkçe", "en": "English"}
_SETTINGS_FILE = Path(__file__).resolve().parent / "profiles" / "language.txt"


def _system_language() -> str:
    """Windows display language: Turkish -> 'tr', anything else -> 'en'."""
    try:
        import ctypes

        primary_id = ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF
        return "tr" if primary_id == 0x1F else "en"  # 0x1F = LANG_TURKISH
    except (AttributeError, OSError):
        pass  # not Windows
    try:
        import locale

        return "tr" if (locale.getlocale()[0] or "").lower().startswith("tr") else "en"
    except Exception:
        return "en"


def _load_language() -> str:
    """The user's saved choice wins; on first launch follow the system language."""
    try:
        code = _SETTINGS_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return _system_language()
    return code if code in LANGUAGES else _system_language()


_lang = _load_language()
_installed = False

_EXACT = {tr: en for tr, en in EN.items() if "{}" not in tr}


def _compile_templates():
    """'{}' marks a variable part. English may reorder parts with {0}, {1}, ..."""
    compiled = []
    for tr, en in EN.items():
        if "{}" not in tr:
            continue
        parts = tr.split("{}")
        pattern = re.escape(parts[0])
        for before, after in zip(parts, parts[1:]):
            # A value right after '%' is always a number.
            pattern += (r"([\d.]+)" if before.endswith("%") else "(.*?)") + re.escape(after)
        compiled.append((sum(map(len, parts)), re.compile(pattern, re.DOTALL), en))
    compiled.sort(key=lambda item: item[0], reverse=True)  # most specific first
    return [(rx, en) for _n, rx, en in compiled]


_TEMPLATES = _compile_templates()

# Composite status lines are translated piece by piece.
_SEPARATORS = (r"(\n+)", r"(\s+\|\s+)", r"(\s+•\s+)", r"( \+ )", r"(, )")


def _to_english(text: str) -> str:
    if text in _EXACT:
        return _EXACT[text]
    for separator in _SEPARATORS[:2]:
        if re.search(separator, text) and not any(rx.fullmatch(text) for rx, _en in _TEMPLATES):
            return _translate_pieces(text, separator)
    for rx, en in _TEMPLATES:
        match = rx.fullmatch(text)
        if match:
            return en.format(*[_to_english(g) for g in match.groups()])
    for separator in _SEPARATORS[2:]:
        if re.search(separator, text):
            return _translate_pieces(text, separator)
    return text


def _translate_pieces(text: str, separator: str) -> str:
    pieces = re.split(separator, text)
    return "".join(p if i % 2 else _to_english(p) for i, p in enumerate(pieces))


def tr(text):
    if _lang != "en" or not isinstance(text, str) or not text:
        return text
    return _to_english(text)


# --- Tkinter hooks ---

def _translate_options(widget, options: dict) -> dict:
    """Translate 'text' / 'values' and remember the originals for live switching."""
    for key in ("text", "values"):
        if key not in options:
            continue
        value = options[key]
        if key == "text" and isinstance(value, str):
            widget.__dict__.setdefault("_i18n_src", {})[key] = value
            options[key] = tr(value)
        elif key == "values" and isinstance(value, (list, tuple)):
            widget.__dict__.setdefault("_i18n_src", {})[key] = list(value)
            options[key] = [tr(v) for v in value]
    return options


def install() -> None:
    """Hook Tkinter once. Must run before any widget is created."""
    global _installed
    if _installed:
        return
    _installed = True

    widget_init = tk.BaseWidget.__init__

    def _init(self, master, widgetName, cnf={}, kw={}, extra=()):
        options = _translate_options(self, {**(cnf or {}), **(kw or {})})
        widget_init(self, master, widgetName, options, {}, extra)

    tk.BaseWidget.__init__ = _init

    misc_configure = tk.Misc._configure

    def _configure(self, cmd, cnf, kw):
        if isinstance(cnf, dict) or kw:
            options = {**(cnf if isinstance(cnf, dict) else {}), **(kw or {})}
            if isinstance(cmd, tuple):  # canvas/item configure: not tracked
                if isinstance(options.get("text"), str):
                    options["text"] = tr(options["text"])
            else:
                options = _translate_options(self, options)
            return misc_configure(self, cmd, options, None)
        return misc_configure(self, cmd, cnf, kw)

    tk.Misc._configure = _configure

    create_text = tk.Canvas.create_text

    def _create_text(self, *args, **kw):
        if "text" in kw:
            kw["text"] = tr(kw["text"])
        return create_text(self, *args, **kw)

    tk.Canvas.create_text = _create_text

    wm_title = tk.Wm.wm_title

    def _title(self, string=None):
        if string is None:
            return wm_title(self)
        self._i18n_title = string
        return wm_title(self, tr(string))

    tk.Wm.wm_title = tk.Wm.title = _title

    for module, names in (
        (messagebox, ("showinfo", "showwarning", "showerror", "askyesno", "askokcancel")),
        (simpledialog, ("askstring",)),
    ):
        for name in names:
            setattr(module, name, _wrap_dialog(getattr(module, name)))

    ask_open = filedialog.askopenfilename

    def _ask_open(**kw):
        if "title" in kw:
            kw["title"] = tr(kw["title"])
        if "filetypes" in kw:
            kw["filetypes"] = [(tr(label), pattern) for label, pattern in kw["filetypes"]]
        return ask_open(**kw)

    filedialog.askopenfilename = _ask_open


def _wrap_dialog(func):
    def _dialog(title=None, message=None, *args, **kw):
        return func(tr(title), tr(message), *args, **kw)

    return _dialog


# --- Language switching ---

def _retranslate(widget) -> None:
    if isinstance(widget, (tk.Tk, tk.Toplevel)) and hasattr(widget, "_i18n_title"):
        widget.title(widget._i18n_title)
    source = dict(getattr(widget, "_i18n_src", {}))
    if source:
        selected = widget.current() if isinstance(widget, ttk.Combobox) else -1
        widget.configure(**source)
        if selected >= 0:
            widget.current(selected)
    for child in widget.winfo_children():
        _retranslate(child)


def set_language(code: str, root: tk.Misc) -> None:
    global _lang
    if code not in LANGUAGES or code == _lang:
        return
    _lang = code
    _retranslate(root)
    try:
        _SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        _SETTINGS_FILE.write_text(code, encoding="utf-8")
    except OSError:
        pass


def current_language() -> str:
    """'tr' or 'en'."""
    return _lang


def build_language_selector(parent: tk.Misc) -> ttk.Combobox:
    combo = ttk.Combobox(parent, values=list(LANGUAGES.values()), state="readonly", width=8)
    combo.current(list(LANGUAGES).index(_lang))

    def _on_selected(_event):
        set_language(list(LANGUAGES)[combo.current()], combo.winfo_toplevel())
        combo.selection_clear()

    combo.bind("<<ComboboxSelected>>", _on_selected)
    return combo
