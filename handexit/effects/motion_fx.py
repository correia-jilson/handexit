"""Effects for motion gestures: 👋 "Hi!", a spinning emoji ring and a 💥 explosion."""

from __future__ import annotations

import numpy as np

from handexit.effects.base import blit_rgba, rotate_sprite
from handexit.effects.cards import text_sprite
from handexit.effects.stickers import _ease_out_back
from handexit.emoji import resize_sprite


def _fade(age: float, life: float, fade_in: float, fade_out: float) -> float:
    if age < fade_in:
        return age / fade_in
    if age > life - fade_out:
        return max(0.0, (life - age) / fade_out)
    return 1.0


class WaveHello:
    """A waving 👋 at the hand with "Hi!" popping up above it (~1.8 s)."""

    z = 20

    def __init__(self, sprite: np.ndarray, center: tuple[float, float], frame_size: tuple[int, int],
                 text: str = "Hi!", life: float = 1.8) -> None:
        w, h = frame_size
        self.frame_size = frame_size
        self.side = int(min(w, h) * 0.22)
        self.base = resize_sprite(sprite, int(self.side * 1.2))
        self.text = text_sprite(text, 140, color=(255, 255, 255), stroke=(140, 70, 20))
        half = self.side / 2
        self.cx = float(np.clip(center[0], half, max(half, w - half)))
        self.cy = float(np.clip(center[1], self.side, max(self.side, h - half)))
        self.life = life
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

    def opacity(self) -> float:
        return _fade(self.age, self.life, 0.05, 0.45)

    def draw(self, frame: np.ndarray) -> None:
        if self.done:
            return
        scale = max(0.05, _ease_out_back(self.age / 0.25))
        angle = 22 * np.sin(self.age * 2 * np.pi * 2.5)  # wave back and forth
        sprite = rotate_sprite(resize_sprite(self.base, max(2, int(self.side * scale))), angle)
        blit_rgba(frame, sprite, self.cx, self.cy, self.opacity())

    def draw_overlay(self, frame: np.ndarray, flipped: bool = False) -> None:
        if self.done:
            return
        w = frame.shape[1]
        x = w - self.cx if flipped else self.cx  # text goes where the hand is, either way round
        scale = max(0.05, _ease_out_back((self.age - 0.1) / 0.3))
        text = resize_sprite(self.text, max(2, int(self.side * 1.1 * scale)))
        y = max(text.shape[0] / 2, self.cy - self.side * 0.95)
        blit_rgba(frame, text, x, y, self.opacity())


class EmojiRing:
    """A ring of emoji spinning around the person (a tilted orbit), for ~2 s."""

    z = 15

    def __init__(self, sprite: np.ndarray, frame_size: tuple[int, int], count: int = 10,
                 life: float = 2.0, center: tuple[float, float] = (0.5, 0.5),
                 spin: float = 2.4) -> None:
        w, h = frame_size
        self.frame_size = frame_size
        self.cx, self.cy = center[0] * w, center[1] * h
        self.rx, self.ry = 0.34 * w, 0.12 * h  # flattened circle: an orbit seen from the front
        self.size = max(4, int(h * 0.11))
        self.base = resize_sprite(sprite, self.size)
        self.count = max(1, int(count))
        self.life = life
        self.spin = spin  # rad/s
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

    def positions(self) -> list[tuple[float, float, float]]:
        """(x, y, depth) per emoji; depth −1 (behind the person) … 1 (in front)."""
        out = []
        for i in range(self.count):
            a = self.age * self.spin + 2 * np.pi * i / self.count
            out.append((self.cx + self.rx * np.cos(a), self.cy + self.ry * np.sin(a), float(np.sin(a))))
        return out

    def draw(self, frame: np.ndarray) -> None:
        if self.done:
            return
        fade = _fade(self.age, self.life, 0.25, 0.4)
        # Far side first, so near emoji overlap far ones.
        for x, y, depth in sorted(self.positions(), key=lambda p: p[2]):
            k = 0.7 + 0.3 * depth
            sprite = resize_sprite(self.base, max(2, int(self.size * k)))
            blit_rgba(frame, sprite, x, y, fade * (0.55 + 0.45 * (depth + 1) / 2))
