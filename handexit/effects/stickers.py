"""Big one-shot stickers: a glowing emoji that pops in, holds and fades (✅ checkmark)."""

from __future__ import annotations

import cv2
import numpy as np

from handexit.effects.base import blit_rgba
from handexit.emoji import resize_sprite


def _ease_out_back(t: float, overshoot: float = 1.8) -> float:
    """0→1 with a little overshoot past 1 before settling (a "pop")."""
    t = min(max(t, 0.0), 1.0) - 1.0
    return 1.0 + (overshoot + 1.0) * t ** 3 + overshoot * t ** 2


def make_glow(sprite: np.ndarray, color: tuple[int, int, int], pad_frac: float = 0.3) -> np.ndarray:
    """A soft BGRA halo of ``color`` around the sprite's shape, ``pad_frac`` larger each side."""
    h, w = sprite.shape[:2]
    pad = max(2, int(max(h, w) * pad_frac))
    alpha = np.zeros((h + 2 * pad, w + 2 * pad), np.float32)
    alpha[pad:pad + h, pad:pad + w] = sprite[:, :, 3] / 255.0
    k = pad | 1  # odd kernel
    alpha = cv2.GaussianBlur(alpha, (k, k), 0)
    alpha = np.clip(alpha * 1.8, 0, 1)
    glow = np.zeros((*alpha.shape, 4), np.uint8)
    glow[:, :, :3] = color
    glow[:, :, 3] = (alpha * 255).astype(np.uint8)
    return glow


class PopSticker:
    """A big emoji that pops in at ``center`` with a pulsing glow, then fades out."""

    z = 20  # above particles

    def __init__(self, sprite: np.ndarray, center: tuple[float, float], frame_size: tuple[int, int],
                 life: float = 1.2, size_frac: float = 0.34,
                 glow_color: tuple[int, int, int] = (110, 235, 110), pop_s: float = 0.28) -> None:
        w, h = frame_size
        self.frame_size = frame_size
        self.side = max(8, int(min(w, h) * size_frac))
        self.base = resize_sprite(sprite, int(self.side * 1.15))  # room for the overshoot
        self.glow = make_glow(self.base, glow_color)
        # Keep the whole sticker on screen.
        half = self.side / 2
        self.cx = float(np.clip(center[0], half, max(half, w - half)))
        self.cy = float(np.clip(center[1], half, max(half, h - half)))
        self.life = life
        self.pop_s = pop_s
        self.age = 0.0
        self.done = False

    @property
    def particle_count(self) -> int:
        return 0

    def drop_oldest(self, n: int) -> int:
        return 0

    def update(self, dt: float) -> None:
        self.age += dt
        self.done = self.age >= self.life

    def scale(self) -> float:
        return max(0.05, _ease_out_back(self.age / self.pop_s))

    def opacity(self) -> float:
        fade_start = self.life * 0.55
        if self.age <= fade_start:
            return 1.0
        return max(0.0, 1.0 - (self.age - fade_start) / (self.life - fade_start))

    def draw(self, frame: np.ndarray) -> None:
        if self.done:
            return
        size = self.side * self.scale()
        opacity = self.opacity()
        pulse = 0.75 + 0.25 * np.sin(self.age * 12)
        gscale = size / max(self.base.shape[:2]) * max(self.glow.shape[:2])
        blit_rgba(frame, resize_sprite(self.glow, max(2, int(gscale))), self.cx, self.cy, opacity * pulse)
        blit_rgba(frame, resize_sprite(self.base, max(2, int(size))), self.cx, self.cy, opacity)


class Checkmark(PopSticker):
    """✅ that pops in with a green glow and fades over ~1.2 s."""
