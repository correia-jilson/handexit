"""Excuse sounds through the speakers (``afplay``), so the mic picks them up naturally."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from handexit.config import PROJECT_ROOT

log = logging.getLogger(__name__)

SOUNDS_DIR = PROJECT_ROOT / "assets" / "sounds"
EXTENSIONS = (".wav", ".mp3", ".aiff", ".m4a", ".caf")


class SoundError(RuntimeError):
    pass


def find_sound(name: str, sounds_dir: Path = SOUNDS_DIR) -> Path | None:
    for ext in EXTENSIONS:
        p = sounds_dir / f"{name}{ext}"
        if p.is_file():
            return p
    return None


class SoundPlayer:
    def __init__(self, sounds_dir: Path = SOUNDS_DIR) -> None:
        self.sounds_dir = sounds_dir
        self._procs: list[subprocess.Popen[bytes]] = []

    def resolve(self, name: str) -> Path:
        path = find_sound(name, self.sounds_dir)
        if path is None:
            raise SoundError(f"sound {name!r} not found in {self.sounds_dir}. "
                             "Run: python scripts/make_sounds.py")
        return path

    def play(self, name: str) -> Path:
        """Start playing ``name`` without blocking; returns the file used."""
        path = self.resolve(name)
        self._procs = [p for p in self._procs if p.poll() is None]
        self._procs.append(subprocess.Popen(["afplay", str(path)],
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        return path

    def stop_all(self) -> None:
        for p in self._procs:
            if p.poll() is None:
                p.terminate()
        self._procs.clear()
