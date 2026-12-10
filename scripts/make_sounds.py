#!/usr/bin/env python3
"""Synthesize placeholder excuse sounds with numpy → assets/sounds/*.wav.

- doorbell.wav:   two-tone "ding-dong" chime with bell-like harmonics and decay
- phone_ring.wav: classic phone ring (440 + 480 Hz warbling), two rings
- pew.wav:        laser "pew" (fast downward pitch sweep)

Usage: python scripts/make_sounds.py [--force]
"""

from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SOUNDS_DIR = ROOT / "assets" / "sounds"
RATE = 44100


def _bell(freq: float, dur: float, decay: float = 3.0) -> np.ndarray:
    t = np.arange(int(RATE * dur)) / RATE
    # Bell partials (slightly inharmonic) with faster decay for higher partials.
    partials = [(1.0, 1.0, 1.0), (2.0, 0.5, 1.6), (3.01, 0.25, 2.2), (4.2, 0.12, 3.0)]
    tone = sum(a * np.sin(2 * np.pi * freq * m * t) * np.exp(-decay * k * t) for m, a, k in partials)
    attack = np.minimum(1.0, t / 0.005)
    return tone * attack


def doorbell() -> np.ndarray:
    ding = _bell(659.25, 1.2)   # E5
    dong = _bell(523.25, 1.8)   # C5
    out = np.zeros(int(RATE * 2.4))
    out[: len(ding)] += ding
    start = int(RATE * 0.55)
    out[start: start + len(dong)] += dong[: len(out) - start]
    return out


def phone_ring() -> np.ndarray:
    def ring(dur: float) -> np.ndarray:
        t = np.arange(int(RATE * dur)) / RATE
        tone = np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 480 * t)
        warble = 0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 20 * t))  # 20 Hz on/off "trill"
        env = np.minimum(1.0, np.minimum(t, dur - t) / 0.02)
        return tone * (0.35 + 0.65 * warble) * env

    gap = np.zeros(int(RATE * 0.9))
    return np.concatenate([ring(1.4), gap, ring(1.4), np.zeros(int(RATE * 0.2))])


def pew() -> np.ndarray:
    dur = 0.28
    t = np.arange(int(RATE * dur)) / RATE
    freq = 300 + 1500 * np.exp(-t / 0.06)        # 1800 Hz → 300 Hz
    phase = 2 * np.pi * np.cumsum(freq) / RATE
    tone = np.sin(phase) + 0.3 * np.sign(np.sin(phase))  # a little square-wave bite
    env = np.minimum(1.0, t / 0.004) * np.exp(-t / 0.09)
    return np.concatenate([tone * env, np.zeros(int(RATE * 0.05))])


def write_wav(path: Path, samples: np.ndarray, peak: float = 0.8) -> None:
    samples = samples / max(1e-9, float(np.max(np.abs(samples)))) * peak
    data = (samples * 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(data.tobytes())


SOUNDS = {"doorbell": doorbell, "phone_ring": phone_ring, "pew": pew}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    ap.add_argument("--out", type=Path, default=SOUNDS_DIR, help="output directory")
    args = ap.parse_args(argv)
    for name, make in SOUNDS.items():
        path = args.out / f"{name}.wav"
        if path.exists() and not args.force:
            print(f"exists  {path} (use --force to regenerate)")
            continue
        write_wav(path, make())
        print(f"wrote   {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
