"""
How AutoPainter Studio is running, and what to tell the user when PyTorch is missing.

* The portable .exe (PyInstaller) ships WITHOUT PyTorch on purpose - it would add 2-3 GB - and it
  cannot see packages installed on the user's own Python. Its GPU engines need Quick Install.
* Running from source (`python app.py`) uses whatever PyTorch that Python has. If it is missing,
  Quick Install can add the right build for the graphics card.
"""

from __future__ import annotations

import os
import subprocess
import sys
import webbrowser
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
QUICK_INSTALL_SCRIPT = APP_DIR / "quick_install.py"

_REPO_URL = "https://github.com/fatihtuncel-tr/auto-painter"
_GUIDE_URLS = {
    "en": _REPO_URL + "#-try-it-in-2-minutes",
    "tr": _REPO_URL + "/blob/main/README.tr.md#-2-dakikada-dene",
}


def is_portable_build() -> bool:
    """True inside the PyInstaller .exe."""
    return bool(getattr(sys, "frozen", False))


def can_start_quick_install() -> bool:
    """Quick Install needs a real Python (not the .exe) and the script next to the app."""
    return os.name == "nt" and not is_portable_build() and QUICK_INSTALL_SCRIPT.is_file()


def torch_missing_status() -> str:
    """One-line status shown next to the AI engines when PyTorch cannot be imported."""
    if is_portable_build():
        return "Taşınabilir sürümde PyTorch yok (GPU için Hızlı Kurulum)"
    if can_start_quick_install():
        return "PyTorch bulunamadı (Hızlı Kurulum: quick_install.bat)"
    return "PyTorch bulunamadı (pip install torch gerekli)"


def torch_missing_message(feature: str) -> str:
    """Dialog text explaining why `feature` is unavailable and what to do about it."""
    if is_portable_build():
        return "\n\n".join(
            [
                f"{feature} için PyTorch gerekli, ama taşınabilir sürüm yalnızca CPU motorlarını içerir.",
                "GPU motorlarını kullanmak için Hızlı Kurulum'u çalıştırın: Python'u, PyTorch'u ve modelleri tek tıkla kurar.",
                "Kurulum rehberi tarayıcıda açılsın mı?",
            ]
        )
    if can_start_quick_install():
        return "\n\n".join(
            [
                f"{feature} için PyTorch gerekli, ama bu bilgisayarda bulunamadı.",
                "Hızlı Kurulum şimdi başlatılsın mı? GPU'nuza uygun sürümü kendisi seçer (NVIDIA kartta yaklaşık 3 GB indirme).",
                "Kurulum ayrı bir pencerede çalışır; bitince uygulamayı yeniden başlatın.",
            ]
        )
    return f"{feature} için PyTorch kurulu olmalıdır."


def guide_url() -> str:
    """Install guide in the README that matches the interface language."""
    try:
        import i18n

        language = i18n.current_language()
    except Exception:
        language = "en"
    return _GUIDE_URLS.get(language, _GUIDE_URLS["en"])


def start_quick_install() -> bool:
    """Run Quick Install in its own console window, using the Python that runs the app."""
    python = Path(sys.executable)
    if python.name.lower() == "pythonw.exe":
        python = python.with_name("python.exe")  # progress needs a console
    try:
        subprocess.Popen(
            [str(python), str(QUICK_INSTALL_SCRIPT), "--no-shortcut", "--pause"],
            cwd=str(APP_DIR),
            creationflags=subprocess.CREATE_NEW_CONSOLE,
        )
    except (OSError, ValueError):
        return False
    return True


def offer_torch_install(feature: str) -> None:
    """Tell the user PyTorch is missing for `feature` and offer the quickest fix."""
    from tkinter import messagebox

    title = "PyTorch Gerekli"
    message = torch_missing_message(feature)
    if is_portable_build():
        if messagebox.askyesno(title, message):
            webbrowser.open(guide_url())
    elif can_start_quick_install():
        if messagebox.askyesno(title, message) and not start_quick_install():
            messagebox.showerror("Hızlı Kurulum", "Hızlı Kurulum başlatılamadı. quick_install.bat dosyasına çift tıklayın.")
    else:
        messagebox.showwarning(title, message)
