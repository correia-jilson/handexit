#!/usr/bin/env python3
"""Download MediaPipe's gesture_recognizer.task into models/.

Usage: python scripts/download_model.py [--force]
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
    "gesture_recognizer/float16/latest/gesture_recognizer.task"
)
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DEST = MODELS_DIR / "gesture_recognizer.task"
MIN_BYTES = 1_000_000  # the real model is ~8 MB

log = logging.getLogger("download_model")


def is_valid_model(path: Path) -> bool:
    """A .task file is a zip bundle; check size and that it opens as a zip."""
    return path.is_file() and path.stat().st_size >= MIN_BYTES and zipfile.is_zipfile(path)


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".part", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        log.info("Downloading %s", url)
        with urllib.request.urlopen(url, timeout=60) as resp, tmp_path.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while chunk := resp.read(1 << 16):
                out.write(chunk)
                done += len(chunk)
                if total:
                    sys.stderr.write(f"\r  {done / 1e6:5.1f} / {total / 1e6:.1f} MB")
            sys.stderr.write("\n")
        if not is_valid_model(tmp_path):
            raise RuntimeError("downloaded file doesn't look like a MediaPipe .task bundle")
        tmp_path.replace(dest)
    finally:
        tmp_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    args = ap.parse_args(argv)

    if is_valid_model(DEST) and not args.force:
        log.info("Model already present: %s (use --force to re-download)", DEST)
        return 0
    try:
        download(MODEL_URL, DEST)
    except Exception as exc:  # noqa: BLE001 - report any network/file error clearly
        log.error("Download failed: %s", exc)
        log.error("You can download it manually from:\n  %s\nand save it as:\n  %s", MODEL_URL, DEST)
        return 1
    log.info("Saved %s (%.1f MB)", DEST, DEST.stat().st_size / 1e6)
    return 0


if __name__ == "__main__":
    sys.exit(main())
