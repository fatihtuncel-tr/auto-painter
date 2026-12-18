#!/usr/bin/env python3
"""
AutoPainter Studio - Quick Install  /  Hizli Kurulum
====================================================

Gets the AI (GPU) engines running with one command:

  1. looks at your graphics card and picks the matching PyTorch build
     (NVIDIA -> CUDA build, anything else -> the small CPU build)
  2. installs PyTorch + TorchVision from the official PyTorch download server
  3. installs Ultralytics (YOLO person/background segmentation for Master Artist)
  4. downloads the pre-trained AI models (SHA-256 verified)
  5. checks that everything works and puts a shortcut on your desktop

Windows users normally just double-click `quick_install.bat`: it also finds (or installs) Python,
creates a private virtual environment and then runs this script inside it.

    python quick_install.py              # ask before the big downloads
    python quick_install.py --yes        # no questions
    python quick_install.py --dry-run    # show the plan, change nothing
    python quick_install.py --build cpu  # force cpu / cu126 / cu128

Why not simply `pip install torch`? On Windows that gives a CPU-only build, and installing
Ultralytics afterwards can silently swap a CUDA PyTorch for a CPU one. This script installs the
right build first and keeps TorchVision on the same build.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
PYTORCH_INDEX = "https://download.pytorch.org/whl/"
VERSION_TUPLE = Tuple[int, int]

# tag -> (label, approx. download GB, approx. disk GB). Sizes are from the PyTorch download server.
BUILDS: Dict[str, Tuple[str, float, float]] = {
    "cu128": ("CUDA 12.8", 2.8, 5.0),
    "cu126": ("CUDA 12.6", 2.7, 5.0),
    "cpu": ("CPU", 0.2, 0.8),
}
EXTRAS_GB = 0.6  # Ultralytics + its dependencies + the model files

MESSAGES: Dict[str, Tuple[str, str]] = {
    # key: (Turkish, English)
    "intro": (
        "GPU/AI motorları için gereken her şeyi kurar: PyTorch, Ultralytics ve hazır modeller.",
        "Sets up everything the GPU/AI engines need: PyTorch, Ultralytics and the pre-trained models.",
    ),
    "py_too_old": (
        "Python 3.10 veya daha yenisi gerekli (bulunan: {0}).",
        "Python 3.10 or newer is required (found: {0}).",
    ),
    "not_64bit": ("64 bit Python gerekli.", "64-bit Python is required."),
    "row_python": ("Python", "Python"),
    "row_gpu": ("Ekran kartı", "Graphics card"),
    "row_build": ("PyTorch sürümü", "PyTorch build"),
    "row_extra": ("Ayrıca", "Also installs"),
    "no_nvidia": ("NVIDIA kartı bulunamadı", "no NVIDIA card found"),
    "gpu_detail": (
        "hesaplama kapasitesi {0}, sürücü CUDA {1} destekliyor",
        "compute capability {0}, driver supports CUDA {1}",
    ),
    "gpu_unknown": ("bilinmiyor", "unknown"),
    "build_line": (
        "{0} (yaklaşık {1} GB indirme, diskte ~{2} GB)",
        "{0} (about {1} GB download, ~{2} GB on disk)",
    ),
    "extras_line": (
        "TorchVision, Ultralytics (YOLO), hazır AI modelleri (~135 MB)",
        "TorchVision, Ultralytics (YOLO), pre-trained AI models (~135 MB)",
    ),
    "why_forced": ("Sürüm --build ile seçildi.", "Build chosen with --build."),
    "why_no_gpu": (
        "NVIDIA ekran kartı yok; küçük CPU sürümü kurulacak. AI motorları CPU'da çalışır ama yavaştır. "
        "CPU motorları (Galeri Pro, Ressam Modu...) PyTorch'a hiç ihtiyaç duymaz.",
        "No NVIDIA graphics card found, so the small CPU build will be installed. The AI engines work on CPU "
        "but slowly. The CPU engines (Gallery Pro, Artist Mode...) don't need PyTorch at all.",
    ),
    "why_no_driver": (
        "NVIDIA kartı var ({0}) ama sürücüsü kurulu değil. nvidia.com'dan sürücüyü kurup Hızlı Kurulum'u "
        "yeniden çalıştırın. Şimdilik CPU sürümü kurulacak.",
        "An NVIDIA card ({0}) was found, but its driver is missing. Install the driver from nvidia.com and run "
        "Quick Install again. The CPU build will be installed for now.",
    ),
    "why_driver_old": (
        "NVIDIA sürücünüz GPU'lu PyTorch için eski (CUDA 12.0 veya üstü gerekli, sürücü: {0}). "
        "Sürücüyü nvidia.com'dan güncelleyip Hızlı Kurulum'u yeniden çalıştırın. Şimdilik CPU sürümü kurulacak.",
        "Your NVIDIA driver is too old for GPU PyTorch (CUDA 12.0 or newer is needed, driver: {0}). "
        "Update it from nvidia.com and run Quick Install again. The CPU build will be installed for now.",
    ),
    "why_old_gpu": (
        "Kartınız eski nesil (hesaplama kapasitesi {0}); onu hâlâ destekleyen son sürüm CUDA 12.6.",
        "Your card is an older generation (compute capability {0}); CUDA 12.6 is the last build that still supports it.",
    ),
    "why_driver_mid": (
        "Sürücünüz CUDA {0} destekliyor; CUDA 12.6 sürümü kurulacak. Sürücüyü güncellemeniz önerilir.",
        "Your driver supports CUDA {0}; the CUDA 12.6 build will be installed. Updating the driver is recommended.",
    ),
    "dry_run": ("Deneme modu: hiçbir şey kurulmadı.", "Dry run: nothing was installed."),
    "not_enough_disk": (
        "Diskte yeterli yer yok: {0} GB boş, yaklaşık {1} GB gerekli.",
        "Not enough disk space: {0} GB free, about {1} GB needed.",
    ),
    "ask_continue": ("Kuruluma devam edilsin mi?", "Continue with the installation?"),
    "ask_models": (
        "Hazır AI modelleri indirilsin mi (~135 MB)?",
        "Download the pre-trained AI models (~135 MB)?",
    ),
    "ask_shortcut": (
        "Masaüstüne 'AutoPainter Studio' kısayolu eklensin mi?",
        "Add an 'AutoPainter Studio' shortcut to the desktop?",
    ),
    "ask_start": ("AutoPainter Studio şimdi açılsın mı?", "Start AutoPainter Studio now?"),
    "cancelled": ("Kurulum iptal edildi.", "Installation cancelled."),
    "step_torch": ("PyTorch kuruluyor (birkaç dakika sürebilir)", "Installing PyTorch (this can take a few minutes)"),
    "torch_present": (
        "PyTorch zaten kurulu ve uygun ({0}).",
        "PyTorch is already installed and suitable ({0}).",
    ),
    "step_ultra": ("Ultralytics kuruluyor", "Installing Ultralytics"),
    "step_models": ("Hazır AI modelleri indiriliyor", "Downloading the pre-trained AI models"),
    "step_verify": ("Kurulum kontrol ediliyor", "Checking the installation"),
    "step_shortcut": ("Masaüstü kısayolu oluşturuluyor", "Creating the desktop shortcut"),
    "pip_failed": (
        "Kurulum başarısız oldu. İnternet bağlantınızı ve boş disk alanını kontrol edip tekrar deneyin.",
        "The installation failed. Check your internet connection and free disk space, then try again.",
    ),
    "models_failed": (
        "Modeller indirilemedi. Daha sonra modelleri_indir.bat ile tekrar deneyebilirsiniz.",
        "The models could not be downloaded. You can retry later with modelleri_indir.bat.",
    ),
    "ultra_failed": (
        "Ultralytics kurulamadı; Usta Ressam yine çalışır ama kişi/arka plan ayrımı olmadan.",
        "Ultralytics could not be installed; Master Artist still works, just without person/background separation.",
    ),
    "verify_torch": ("PyTorch {0}", "PyTorch {0}"),
    "verify_gpu_ok": ("GPU çalışıyor: {0}", "GPU works: {0}"),
    "verify_gpu_broken": (
        "GPU bulundu ama hesaplama başarısız oldu ({0}). Sürücüyü güncelleyin; o zamana kadar AI motorları CPU'da çalışmaz/yavaş çalışır.",
        "A GPU was found but a test calculation failed ({0}). Update the driver; until then the AI engines may not work or run slowly.",
    ),
    "verify_cpu": ("GPU kullanılmıyor (CPU modu).", "No GPU in use (CPU mode)."),
    "verify_no_cuda_though_nvidia": (
        "NVIDIA kartı var ama PyTorch CUDA'yı göremiyor. Sürücüyü güncelleyip bilgisayarı yeniden başlatın.",
        "An NVIDIA card is present but PyTorch cannot see CUDA. Update the driver and restart the computer.",
    ),
    "verify_app": ("Uygulama durumu: {0}", "App status: {0}"),
    "verify_failed": (
        "Kontrol başarısız: PyTorch içe aktarılamadı.",
        "Check failed: PyTorch could not be imported.",
    ),
    "done_title": ("KURULUM TAMAM", "ALL DONE"),
    "done_shortcut": (
        "Masaüstündeki 'AutoPainter Studio' kısayoluna çift tıklayın.",
        "Double-click 'AutoPainter Studio' on your desktop.",
    ),
    "done_bat": (
        "veya bu klasördeki baslat.bat dosyasını çalıştırın.",
        "or run baslat.bat in this folder.",
    ),
    "done_problem": (
        "KURULUM TAMAMLANAMADI - yukarıdaki uyarılara bakın",
        "INSTALLATION INCOMPLETE - see the warnings above",
    ),
    "done_bat_only": (
        "Uygulamayı bu klasördeki baslat.bat ile başlatın.",
        "Start the app with baslat.bat in this folder.",
    ),
    "done_restart": (
        "Uygulama açıksa kapatıp yeniden başlatın.",
        "If the app is open, close it and start it again.",
    ),
    "shortcut_failed": (
        "Kısayol oluşturulamadı; baslat.bat ile başlatabilirsiniz.",
        "Could not create the shortcut; you can start the app with baslat.bat.",
    ),
    "press_enter": ("Kapatmak için Enter'a basın...", "Press Enter to close..."),
}


# ----------------------------------------------------------------------------------------------
# Console helpers
# ----------------------------------------------------------------------------------------------

_LANG = "en"
_ASSUME_YES = False


def detect_language() -> str:
    """Turkish on Turkish Windows, English everywhere else."""
    try:
        import ctypes

        return "tr" if (ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF) == 0x1F else "en"
    except (AttributeError, OSError):
        pass
    try:
        import locale

        return "tr" if (locale.getlocale()[0] or "").lower().startswith("tr") else "en"
    except Exception:
        return "en"


def t(key: str, *args) -> str:
    text = MESSAGES[key][0 if _LANG == "tr" else 1]
    return text.format(*args) if args else text


def say(text: str = "") -> None:
    print(text, flush=True)


def ok(text: str) -> None:
    say(f"  [OK] {text}")


def warn(text: str) -> None:
    say(f"  [!]  {text}")


def step(number: int, total: int, text: str) -> None:
    say()
    say(f"[{number}/{total}] {text}")


def ask(question: str, default: bool = True) -> bool:
    if _ASSUME_YES:
        return default
    hint = ("[E/h]" if default else "[e/H]") if _LANG == "tr" else ("[Y/n]" if default else "[y/N]")
    try:
        answer = input(f"{question} {hint} ").strip().lower()
    except EOFError:
        return default
    if not answer:
        return default
    return answer in ("y", "yes", "e", "evet")


# ----------------------------------------------------------------------------------------------
# Graphics card detection and PyTorch build choice (pure functions - unit tested)
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Gpu:
    name: str
    compute_cap: Optional[VERSION_TUPLE]  # e.g. (8, 6)
    driver_cuda: Optional[VERSION_TUPLE]  # newest CUDA the driver supports, e.g. (13, 5)


@dataclass(frozen=True)
class Choice:
    tag: str  # "cu128" | "cu126" | "cpu"
    reason: str  # key into MESSAGES (without the "why_" prefix) or "modern"
    detail: str = ""


def parse_cuda_version(text: str) -> Optional[VERSION_TUPLE]:
    """Reads 'CUDA Version: 12.8' (older drivers) or 'CUDA UMD Version: 13.5' (newer drivers)."""
    match = re.search(r"CUDA\s+(?:UMD\s+)?Version:\s*(\d+)\.(\d+)", text)
    return (int(match.group(1)), int(match.group(2))) if match else None


def parse_gpu_rows(csv_text: str) -> List[Tuple[str, Optional[VERSION_TUPLE]]]:
    """Parses `nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader` (compute_cap optional)."""
    rows: List[Tuple[str, Optional[VERSION_TUPLE]]] = []
    for line in csv_text.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if not parts or not parts[0]:
            continue
        cap = re.fullmatch(r"(\d+)\.(\d+)", parts[1]) if len(parts) > 1 else None
        rows.append((parts[0], (int(cap.group(1)), int(cap.group(2))) if cap else None))
    return rows


def fmt_version(version: Optional[VERSION_TUPLE]) -> str:
    return f"{version[0]}.{version[1]}" if version else "?"


def pick_build(gpu: Optional[Gpu], forced: Optional[str] = None, nvidia_without_driver: Optional[str] = None) -> Choice:
    """Choose the PyTorch build for this PC.

    * CUDA 12.8 build: Turing (RTX 20 / GTX 16) and newer, incl. RTX 50 - needs a driver with CUDA >= 12.8.
    * CUDA 12.6 build: the last one that still supports Maxwell/Pascal/Volta (GTX 9xx/10xx, V100);
      also fine for modern cards on drivers between CUDA 12.0 and 12.7.
    * CPU build: no NVIDIA card, or a driver too old/missing for GPU PyTorch.
    """
    if forced:
        return Choice(forced, "forced")
    if gpu is None:
        if nvidia_without_driver:
            return Choice("cpu", "no_driver", nvidia_without_driver)
        return Choice("cpu", "no_gpu")
    cuda, cap = gpu.driver_cuda, gpu.compute_cap
    if cuda is None or cuda < (12, 0):
        return Choice("cpu", "driver_old", fmt_version(cuda))
    if cap is not None and cap >= (10, 0):  # Blackwell (RTX 50) only exists in CUDA >= 12.8 builds
        if cuda >= (12, 8):
            return Choice("cu128", "modern")
        return Choice("cpu", "driver_old", fmt_version(cuda))
    if cap is not None and cap < (7, 5):
        return Choice("cu126", "old_gpu", fmt_version(cap))
    if cuda >= (12, 8):
        return Choice("cu128", "modern")
    return Choice("cu126", "driver_mid", fmt_version(cuda))


def needs_torch_install(choice: Choice, installed: Optional[dict]) -> bool:
    """Skip the big download when a suitable PyTorch is already there."""
    if not installed:
        return True
    if choice.tag == "cpu":
        return False  # any PyTorch will do
    return not installed.get("cuda_build")  # a CPU-only build must be replaced by a CUDA build


# ----------------------------------------------------------------------------------------------
# System queries
# ----------------------------------------------------------------------------------------------


def run_capture(cmd: Sequence[str], timeout: int = 30, env: Optional[dict] = None, cwd: Optional[Path] = None) -> Optional[str]:
    """stdout of a command, or None if it failed."""
    try:
        done = subprocess.run(
            list(cmd), capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, env=env, cwd=str(cwd) if cwd else None,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


def utf8_env(extra: Optional[dict] = None) -> dict:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    env.update(extra or {})
    return env


def find_nvidia_smi() -> Optional[str]:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    for base in (os.environ.get("SystemRoot", r"C:\Windows"), os.environ.get("ProgramFiles", r"C:\Program Files")):
        for relative in (r"System32\nvidia-smi.exe", r"NVIDIA Corporation\NVSMI\nvidia-smi.exe"):
            candidate = Path(base) / relative
            if candidate.is_file():
                return str(candidate)
    return None


def detect_gpu() -> Optional[Gpu]:
    exe = find_nvidia_smi()
    if not exe:
        return None
    rows_text = run_capture([exe, "--query-gpu=name,compute_cap", "--format=csv,noheader"])
    if rows_text is None:  # old drivers do not know compute_cap
        rows_text = run_capture([exe, "--query-gpu=name", "--format=csv,noheader"])
    rows = parse_gpu_rows(rows_text or "")
    if not rows:
        return None
    name, cap = max(rows, key=lambda row: row[1] or (0, 0))  # CUDA puts the fastest card first
    return Gpu(name, cap, parse_cuda_version(run_capture([exe]) or ""))


def nvidia_card_without_driver() -> Optional[str]:
    """Name of an NVIDIA adapter Windows knows about when nvidia-smi is missing (driver not installed)."""
    if os.name != "nt":
        return None
    out = run_capture(["powershell", "-NoProfile", "-NonInteractive", "-Command", "(Get-CimInstance Win32_VideoController).Name"], timeout=45)
    for line in (out or "").splitlines():
        if "nvidia" in line.lower():
            return line.strip()
    return None


_TORCH_PROBE = r"""
import json
import torch
info = {"torch": torch.__version__, "cuda_build": torch.version.cuda, "cuda": bool(torch.cuda.is_available())}
if info["cuda"]:
    info["device"] = torch.cuda.get_device_name(0)
    try:
        info["kernel_ok"] = bool((torch.ones(8, device="cuda") * 2).sum().item() == 16)
    except Exception as exc:
        info["kernel_ok"] = False
        info["error"] = str(exc)[:300]
print("@@" + json.dumps(info))
"""


def probe_torch() -> Optional[dict]:
    """Facts about the PyTorch installed for this Python (None when it is not installed)."""
    out = run_capture([sys.executable, "-c", _TORCH_PROBE], timeout=300, env=utf8_env())
    for line in reversed((out or "").splitlines()):
        if line.startswith("@@"):
            try:
                return json.loads(line[2:])
            except ValueError:
                return None
    return None


# ----------------------------------------------------------------------------------------------
# Installation steps
# ----------------------------------------------------------------------------------------------


def pip_command(*args: str) -> List[str]:
    return [sys.executable, "-m", "pip", *args, "--disable-pip-version-check", "--retries", "10", "--timeout", "60"]


def torch_install_command(tag: str) -> List[str]:
    # --index-url (never --extra-index-url): PyPI would win with a newer CPU-only torch.
    return pip_command("install", "--upgrade", "torch", "torchvision", "--index-url", PYTORCH_INDEX + tag)


def run_visible(cmd: Sequence[str]) -> bool:
    """Runs a command with its output shown in this console."""
    try:
        return subprocess.run(list(cmd), cwd=str(ROOT)).returncode == 0
    except OSError:
        return False


def create_desktop_shortcut(target_dir: Optional[Path] = None) -> Optional[Path]:
    if os.name != "nt":
        return None
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    if not pythonw.is_file():
        pythonw = Path(sys.executable)
    script = "; ".join([
        "$dir = $env:AP_DIR; if (-not $dir) { $dir = [Environment]::GetFolderPath('Desktop') }",
        "$link = Join-Path $dir 'AutoPainter Studio.lnk'",
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($link)",
        "$s.TargetPath = $env:AP_TARGET; $s.Arguments = $env:AP_ARGS; $s.WorkingDirectory = $env:AP_WORKDIR",
        "$s.Description = 'AutoPainter Studio'; $s.Save()",
        "[IO.File]::WriteAllText($env:AP_RESULT, $link)",
    ])
    fd, result_path = tempfile.mkstemp(suffix=".txt")
    os.close(fd)
    env = utf8_env({
        "AP_DIR": str(target_dir) if target_dir else "",
        "AP_TARGET": str(pythonw),
        "AP_ARGS": f'"{ROOT / "app.py"}"',
        "AP_WORKDIR": str(ROOT),
        "AP_RESULT": result_path,
    })
    try:
        run_capture(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], timeout=60, env=env)
        text = Path(result_path).read_text(encoding="utf-8").strip()
    except OSError:
        text = ""
    finally:
        try:
            os.unlink(result_path)
        except OSError:
            pass
    link = Path(text) if text else None
    return link if link and link.is_file() else None


def verify_installation(gpu: Optional[Gpu], choice: Choice) -> bool:
    info = probe_torch()
    if not info:
        warn(t("verify_failed"))
        return False
    ok(t("verify_torch", info["torch"]))
    if info.get("cuda") and info.get("kernel_ok"):
        ok(t("verify_gpu_ok", info.get("device", "CUDA")))
    elif info.get("cuda"):  # the app would pick this GPU and then fail, so this is not a healthy install
        warn(t("verify_gpu_broken", info.get("error", "?")))
        return False
    elif gpu is not None and choice.tag != "cpu":  # a CUDA build was installed but cannot see the card
        warn(t("verify_no_cuda_though_nvidia"))
    else:
        ok(t("verify_cpu"))
    status = run_capture(
        [sys.executable, "-c", "import ai_painter, master_artist; print(ai_painter.get_ai_status_text()[0])"],
        timeout=300, env=utf8_env(), cwd=ROOT,
    )
    if status:
        ok(t("verify_app", status.strip().splitlines()[-1]))
    return True


# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AutoPainter Studio - Quick Install")
    parser.add_argument("--yes", "-y", action="store_true", help="do not ask questions (answers 'yes' / the default)")
    parser.add_argument("--dry-run", action="store_true", help="show what would be installed, change nothing")
    parser.add_argument("--build", choices=sorted(BUILDS), help="force a PyTorch build instead of auto-detecting")
    parser.add_argument("--no-models", action="store_true", help="skip the pre-trained model download")
    parser.add_argument("--no-ultralytics", action="store_true", help="skip Ultralytics (YOLO)")
    parser.add_argument("--no-shortcut", action="store_true", help="do not create a desktop shortcut")
    parser.add_argument("--shortcut-dir", type=Path, help="create the shortcut here instead of on the desktop")
    parser.add_argument("--pause", action="store_true", help="wait for Enter at the end (for windows that close by themselves)")
    parser.add_argument("--lang", choices=("tr", "en"), help="message language (default: Windows language)")
    return parser.parse_args(argv)


def show_plan(gpu: Optional[Gpu], choice: Choice, args: argparse.Namespace) -> None:
    label, download_gb, disk_gb = BUILDS[choice.tag]
    say()
    say(f"  {t('row_python'):<16}{platform.python_version()}  ({sys.executable})")
    if gpu:
        say(f"  {t('row_gpu'):<16}{gpu.name}  ({t('gpu_detail', fmt_version(gpu.compute_cap), fmt_version(gpu.driver_cuda))})")
    else:
        say(f"  {t('row_gpu'):<16}{t('no_nvidia')}")
    say(f"  {t('row_build'):<16}{t('build_line', label, download_gb, disk_gb)}")
    if not args.no_ultralytics or not args.no_models:
        say(f"  {t('row_extra'):<16}{t('extras_line')}")
    if choice.reason != "modern":
        say()
        warn(t(f"why_{choice.reason}", choice.detail))


def main(argv: Optional[Sequence[str]] = None) -> int:
    global _LANG, _ASSUME_YES
    args = parse_args(argv)
    _LANG = args.lang or detect_language()
    _ASSUME_YES = args.yes
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass

    say("=" * 64)
    say("  AutoPainter Studio - " + ("Hızlı Kurulum" if _LANG == "tr" else "Quick Install"))
    say("=" * 64)
    say(t("intro"))

    if sys.version_info < (3, 10):
        say(t("py_too_old", platform.python_version()))
        return 1
    if sys.maxsize <= 2**32:
        say(t("not_64bit"))
        return 1

    gpu = detect_gpu()
    orphan_adapter = None if (gpu or args.build) else nvidia_card_without_driver()
    choice = pick_build(gpu, args.build, orphan_adapter)
    show_plan(gpu, choice, args)

    _label, download_gb, disk_gb = BUILDS[choice.tag]
    installed = probe_torch()
    do_torch = needs_torch_install(choice, installed)
    need_gb = (disk_gb + EXTRAS_GB) if do_torch else EXTRAS_GB
    free_gb = shutil.disk_usage(ROOT).free / 1e9
    if args.dry_run:
        say()
        if do_torch:
            say("  $ " + " ".join(torch_install_command(choice.tag)))
        else:
            say("  " + t("torch_present", installed["torch"]))
        say()
        say(t("dry_run"))
        return 0
    if free_gb < need_gb:
        say()
        warn(t("not_enough_disk", f"{free_gb:.1f}", f"{need_gb:.1f}"))
        return 1

    say()
    if not ask(t("ask_continue")):
        say(t("cancelled"))
        return 1
    want_models = not args.no_models and ask(t("ask_models"))
    want_shortcut = (not args.no_shortcut) and os.name == "nt" and ask(t("ask_shortcut"))

    steps = 2 + (not args.no_ultralytics) + want_models + want_shortcut
    number = 0

    number += 1
    step(number, steps, t("step_torch"))
    if do_torch:
        if installed:  # a CPU build may carry a newer version number than the CUDA wheels, so remove it first
            run_visible(pip_command("uninstall", "-y", "torch", "torchvision"))
        if not run_visible(torch_install_command(choice.tag)):
            warn(t("pip_failed"))
            return finish(args, 1)
    else:
        ok(t("torch_present", installed["torch"]))

    if not args.no_ultralytics:
        number += 1
        step(number, steps, t("step_ultra"))
        if not run_visible(pip_command("install", "ultralytics")):
            warn(t("ultra_failed"))

    if want_models:
        number += 1
        step(number, steps, t("step_models"))
        if not run_visible([sys.executable, str(ROOT / "download_models.py")]):
            warn(t("models_failed"))

    number += 1
    step(number, steps, t("step_verify"))
    healthy = verify_installation(gpu, choice)

    link: Optional[Path] = None
    if want_shortcut:
        number += 1
        step(number, steps, t("step_shortcut"))
        link = create_desktop_shortcut(args.shortcut_dir)
        if link:
            ok(str(link))
        else:
            warn(t("shortcut_failed"))

    say()
    say("=" * 64)
    say("  " + (t("done_title") if healthy else t("done_problem")))
    say("=" * 64)
    if link:
        say("  " + t("done_shortcut"))
        say("  " + t("done_bat"))
    else:
        say("  " + t("done_bat_only"))
    say("  " + t("done_restart"))
    return finish(args, 0 if healthy else 1)


def finish(args: argparse.Namespace, code: int) -> int:
    if args.pause and not _ASSUME_YES:
        try:
            input("\n" + t("press_enter"))
        except EOFError:
            pass
    return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        say("\n" + t("cancelled"))
        sys.exit(130)
