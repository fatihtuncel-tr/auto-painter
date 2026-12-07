"""
One-click pre-trained AI model downloader for AutoPainter Studio.
Downloads official verified PyTorch (.pt) weights from GitHub Releases into `models/`.

Usage:
    python download_models.py              # Download all 3 pre-trained models (~135 MB)
    python download_models.py --monalisa   # Download only Paint Transformer++ (19.4 MB)
    python download_models.py --force      # Re-download even if already present
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List

REPO = "fatihtuncel-tr/auto-painter"
RELEASE_TAG = "v1.0.0"
BASE_URL = f"https://github.com/{REPO}/releases/download/{RELEASE_TAG}"
MODELS_DIR = Path(__file__).resolve().parent / "models"

MODELS: List[Dict[str, object]] = [
    {
        "key": "monalisa",
        "filename": "artist_transformer.pt",
        "size_bytes": 19405378,
        "sha256": "aa43326413e373567d79a917bbe7bdf079134341fd21c36f36a5dc67e8f766e8",
        "desc": "Paint Transformer++ (64x64) — Mona Lisa Ultra & AI v2 Ultra GPU engine",
    },
    {
        "key": "portrait",
        "filename": "master_portrait.pt",
        "size_bytes": 57596847,
        "sha256": "ee65788323d16b7ca85b21a3f81e6642269c0727cc3435160788009a12375712",
        "desc": "Master Artist Portrait Specialist (128x128) — Faces, eyes & classical portraits",
    },
    {
        "key": "anime",
        "filename": "master_anime.pt",
        "size_bytes": 57596349,
        "sha256": "7299589ba1055dc01d5c8f39ddcdf087912fe9d507b56fcda454326331a59c6d",
        "desc": "Master Artist Anime Specialist (128x128) — Anime, cel-shading & illustrations",
    },
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _format_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def _download_one(entry: Dict[str, object], force: bool = False) -> bool:
    filename = str(entry["filename"])
    expected_sha = str(entry["sha256"])
    expected_size = int(entry["size_bytes"])
    desc = str(entry["desc"])
    dest = MODELS_DIR / filename
    tmp = MODELS_DIR / f"{filename}.part"
    url = f"{BASE_URL}/{filename}"

    print(f"\n[{filename}] {desc}")
    if dest.exists() and not force:
        if _sha256_file(dest) == expected_sha:
            print(f"  OK — Already installed and SHA-256 verified ({_format_mb(dest.stat().st_size)}).")
            return True
        print("  Existing file checksum mismatch; re-downloading...")

    print(f"  Downloading from {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "AutoPainter-Studio-Downloader/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or expected_size)
            downloaded = 0
            while True:
                buf = resp.read(256 * 1024)
                if not buf:
                    break
                out.write(buf)
                downloaded += len(buf)
                pct = min(100.0, (downloaded / max(1, total)) * 100.0)
                bar_len = 28
                filled = int(bar_len * pct / 100.0)
                bar = "#" * filled + "-" * (bar_len - filled)
                sys.stdout.write(
                    f"\r  [{bar}] {pct:5.1f}%  ({_format_mb(downloaded)} / {_format_mb(total)})"
                )
                sys.stdout.flush()
        sys.stdout.write("\n")
    except urllib.error.HTTPError as exc:
        if tmp.exists():
            tmp.unlink()
        print(f"  ERROR: HTTP {exc.code} while downloading {filename} ({exc.reason}).")
        print(f"  Manual download: https://github.com/{REPO}/releases/tag/{RELEASE_TAG}")
        return False
    except Exception as exc:
        if tmp.exists():
            tmp.unlink()
        print(f"  ERROR: Download failed ({exc}).")
        return False

    actual_sha = _sha256_file(tmp)
    if actual_sha != expected_sha:
        tmp.unlink()
        print(f"  ERROR: SHA-256 verification failed for {filename}!")
        print(f"    Expected: {expected_sha}")
        print(f"    Got:      {actual_sha}")
        return False

    tmp.replace(dest)
    print(f"  OK — Saved & SHA-256 verified: {dest}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download pre-trained PyTorch (.pt) models for AutoPainter Studio from GitHub Releases."
    )
    parser.add_argument(
        "--monalisa",
        action="store_true",
        help="Download only artist_transformer.pt (19.4 MB) for Mona Lisa & AI v2 Ultra.",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=[str(m["key"]) for m in MODELS],
        help="Download specific models by key (monalisa, portrait, anime).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist and pass verification.",
    )
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if args.only:
        selected = [m for m in MODELS if m["key"] in set(args.only)]
    elif args.monalisa:
        selected = [m for m in MODELS if m["key"] == "monalisa"]
    else:
        selected = list(MODELS)

    total_mb = sum(int(m["size_bytes"]) for m in selected) / (1024 * 1024)
    print(f"AutoPainter Studio — Pre-Trained Model Downloader ({RELEASE_TAG})")
    print(f"Target folder: {MODELS_DIR}  |  Selected: {len(selected)} file(s) (~{total_mb:.1f} MB)")

    ok_all = True
    for entry in selected:
        if not _download_one(entry, force=args.force):
            ok_all = False

    if ok_all:
        print("\nAll selected models are ready! Launch AutoPainter Studio with `python app.py` or `baslat.bat`.")
        return 0
    print("\nSome downloads failed. Check your internet connection or download manually from GitHub Releases.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
