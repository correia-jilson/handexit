"""Full-frame cards and text: "Be right back" screen, "Thank you!" and a camera flash.

Text is rendered once with Pillow (a rounded system font if available) into a BGRA
sprite and drawn in ``draw_overlay`` so it never reads backwards in the virtual camera.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from handexit.effects.base import blit_rgba
from handexit.effects.particles import Sparkles
from handexit.effects.stickers import _ease_out_back
from handexit.emoji import resize_sprite, trim_alpha

log = logging.getLogger(__name__)

FONT_CANDIDATES = (
    Path("/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf"),
    Path("/System/Library/Fonts/Avenir Next.ttc"),
    Path("/System/Library/Fonts/Helvetica.ttc"),
)


def _font(px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(str(path), px)
        except OSError:
            continue
    log.debug("No system font found; using Pillow's default")
    return ImageFont.load_default(size=px)


@lru_cache(maxsize=32)
def text_sprite(text: str, px: int = 120, color: tuple[int, int, int] = (255, 255, 255),
                stroke: tuple[int, int, int] = (40, 30, 30), stroke_frac: float = 0.06) -> np.ndarray:
    """``text`` as a trimmed BGRA sprite, ``px`` tall-ish, with an outline (BGR colours)."""
    font = _font(px)
    sw = max(1, int(px * stroke_frac))
    pad = px // 2 + sw
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    x0, y0, x1, y1 = probe.textbbox((0, 0), text, font=font, stroke_width=sw)
    img = Image.new("RGBA", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), (0, 0, 0, 0))
    rgb = (color[2], color[1], color[0], 255)
    srgb = (stroke[2], stroke[1], stroke[0], 255)
    ImageDraw.Draw(img).text((pad - x0, pad - y0), text, font=font, fill=rgb,
                             stroke_width=sw, stroke_fill=srgb)
    bgra = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGBA2BGRA)
    return trim_alpha(bgra)


class _NoParticles:
    @property
    def particle_count(self) -> int:
        return 0

    def drop_oldest(self, n: int) -> int:
        return 0


class BrbScreen(_NoParticles):
    """A blurred freeze of the moment it was turned on, with "Be right back" on top.

    Stays up until :meth:`turn_off` (the second ``time_out``), fading in and out.
    """

    z = 5  # covers live video and video effects; particles still show on top

    def __init__(self, frame_size: tuple[int, int], title: str = "Be right back",
                 subtitle: str = "I'll be back in a moment", fade_s: float = 0.35) -> None:
        self.frame_size = frame_size
        self.title = title
        self.subtitle = subtitle
        self.fade_s = fade_s
        self.level = 0.0   # 0 = invisible, 1 = fully shown
        self.target = 1.0
        self.card: np.ndarray | None = None
        self.done = False

    @property
    def on(self) -> bool:
        return self.target > 0

    def turn_off(self) -> None:
        self.target = 0.0

    def update(self, dt: float) -> None:
        step = dt / self.fade_s if self.fade_s > 0 else 1.0
        if self.level < self.target:
            self.level = min(self.target, self.level + step)
        else:
            self.level = max(self.target, self.level - step)
        self.done = self.target == 0 and self.level <= 0

    @staticmethod
    def make_card(frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (max(1, w // 12), max(1, h // 12)), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), 2.0)
        card = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        tint = np.array((70, 40, 30), np.float32)  # dark blue-ish
        return (card.astype(np.float32) * 0.45 + tint * 0.55).astype(np.uint8)

    def draw(self, frame: np.ndarray) -> None:
        if self.card is None or self.card.shape != frame.shape:
            self.card = self.make_card(frame)  # freeze the moment it was turned on
        if self.level <= 0:
            return
        if self.level >= 1:
            frame[:] = self.card
        else:
            cv2.addWeighted(self.card, self.level, frame, 1 - self.level, 0, dst=frame)

    def draw_overlay(self, frame: np.ndarray, flipped: bool = False) -> None:
        if self.level <= 0:
            return
        h, w = frame.shape[:2]
        title = resize_sprite(text_sprite(self.title, 120), int(w * 0.55))
        sub = resize_sprite(text_sprite(self.subtitle, 60, color=(230, 220, 210)), int(w * 0.36))
        blit_rgba(frame, title, w / 2, h * 0.46, self.level)
        blit_rgba(frame, sub, w / 2, h * 0.46 + title.shape[0] * 0.5 + sub.shape[0], self.level * 0.9)


class ThankYou:
    """ "Thank you!" pops in near the top with sparkles, then fades (~2 s)."""

    z = 20

    def __init__(self, frame_size: tuple[int, int], text: str = "Thank you!", life: float = 2.0,
                 rng: np.random.Generator | None = None) -> None:
        self.frame_size = frame_size
        self.text = text
        self.life = life
        self.rng = rng or np.random.default_rng()
        self.age = 0.0
        self.done = False
        w, h = frame_size
        self.center = (w / 2, h * 0.24)
        self.sprite = text_sprite(text, 140, color=(120, 220, 255), stroke=(60, 30, 120))
        self.width = int(w * 0.6)
        self._bursts = [0.0, 0.45, 0.9]  # when to throw more sparkles
        self.sparkles: list[Sparkles] = []

    @property
    def particle_count(self) -> int:
        return sum(s.particle_count for s in self.sparkles)

    def drop_oldest(self, n: int) -> int:
        dropped = 0
        for s in self.sparkles:
            if dropped >= n:
                break
            dropped += s.drop_oldest(n - dropped)
        self.sparkles = [s for s in self.sparkles if not s.done]
        return dropped

    def update(self, dt: float) -> None:
        self.age += dt
        w, h = self.frame_size
        while self._bursts and self.age >= self._bursts[0]:
            self._bursts.pop(0)
            x = self.center[0] + self.rng.uniform(-0.25, 0.25) * w
            y = self.center[1] + self.rng.uniform(-0.06, 0.06) * h
            self.sparkles.append(Sparkles((x, y), self.frame_size, count=24, rng=self.rng))
        for s in self.sparkles:
            s.update(dt)
        self.sparkles = [s for s in self.sparkles if not s.done]
        self.done = self.age >= self.life and not self.sparkles

    def scale(self) -> float:
        return max(0.05, _ease_out_back(self.age / 0.3))

    def opacity(self) -> float:
        start = self.life * 0.7
        if self.age <= start:
            return 1.0
        return max(0.0, 1.0 - (self.age - start) / (self.life - start))

    def draw(self, frame: np.ndarray) -> None:
        for s in self.sparkles:
            s.draw(frame)

    def draw_overlay(self, frame: np.ndarray, flipped: bool = False) -> None:
        if self.age >= self.life:
            return
        sprite = resize_sprite(self.sprite, max(2, int(self.width * self.scale())))
        blit_rgba(frame, sprite, *self.center, self.opacity())


class Flash(_NoParticles):
    """A quick white camera flash."""

    z = 30  # on top of everything

    def __init__(self, life: float = 0.35, strength: float = 0.9) -> None:
        self.life = life
        self.strength = strength
        self.age = 0.0
        self.done = False

    def update(self, dt: float) -> None:
        self.age += dt
        self.done = self.age >= self.life

    def alpha(self) -> float:
        return self.strength * max(0.0, 1.0 - self.age / self.life) ** 2

    def draw(self, frame: np.ndarray) -> None:
        a = self.alpha()
        if a <= 0:
            return
        white = np.full_like(frame, 255)
        cv2.addWeighted(white, a, frame, 1 - a, 0, dst=frame)
