"""Fake bad connection: freeze, pixelate, jitter, RGB split, black frames, and a banner.

The first frame drawn is frozen; the effect then cycles through glitch modes over the
frozen image (refreshing it now and then, like a stuttering stream) and overlays a
Zoom-style "Your internet connection is unstable" banner in the top-left corner. Over
the last ``fade_s`` it fades back to live video.

The banner is text, so it's drawn by :meth:`Glitch.draw_overlay`, which the pipeline
calls on the frame *after* any mirroring for output, so it always reads correctly.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from handexit.effects.base import blit_rgba
from handexit.emoji import EmojiRenderer, resize_sprite

log = logging.getLogger(__name__)

BANNER_TEXT = "Your internet connection is unstable"
BANNER_FONTS = (Path("/System/Library/Fonts/HelveticaNeue.ttc"),
                Path("/System/Library/Fonts/Helvetica.ttc"))
MODES = ("frozen", "pixelate", "jitter", "rgb", "pixelate_jitter", "pixelate_rgb", "black")
_MODE_WEIGHTS = np.array([0.18, 0.2, 0.18, 0.14, 0.12, 0.12, 0.06])


def pixelate(img: np.ndarray, factor: int = 16) -> np.ndarray:
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // factor), max(1, h // factor)), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def slice_jitter(img: np.ndarray, rng: np.random.Generator, slices: int = 10, max_shift: float = 0.06) -> np.ndarray:
    out = img.copy()
    h, w = img.shape[:2]
    for _ in range(slices):
        y0 = int(rng.integers(0, h))
        y1 = min(h, y0 + int(rng.integers(max(1, h // 60), max(2, h // 8))))
        shift = int(rng.integers(-int(w * max_shift) - 1, int(w * max_shift) + 1))
        out[y0:y1] = np.roll(img[y0:y1], shift, axis=1)
    return out


def rgb_split(img: np.ndarray, offset: int) -> np.ndarray:
    out = img.copy()
    if offset:
        out[:, :, 0] = np.roll(img[:, :, 0], -offset, axis=1)  # blue left
        out[:, :, 2] = np.roll(img[:, :, 2], offset, axis=1)   # red right
    return out


def render_banner(width: int, emoji: EmojiRenderer | None = None, text: str = BANNER_TEXT) -> np.ndarray:
    """BGRA banner image: dark rounded box with ⚠️ and white text, sized for ``width``."""
    s = max(0.4, width / 1280)
    font_px = max(10, int(22 * s))
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont | None = None
    for path in BANNER_FONTS:
        try:
            font = ImageFont.truetype(str(path), font_px)
            break
        except OSError:
            continue
    if font is None:  # pragma: no cover - macOS always has Helvetica
        font = ImageFont.load_default(font_px)

    pad = int(14 * s)
    icon = int(font_px * 1.2)
    l, t, r, b = font.getbbox(text)
    tw, th = r - l, b - t
    bw, bh = pad * 3 + icon + tw, max(icon, th) + 2 * pad
    img = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, bw - 1, bh - 1), radius=int(10 * s), fill=(28, 28, 30, 215))
    d.text((pad * 2 + icon - l, (bh - th) // 2 - t), text, font=font, fill=(255, 255, 255, 255))
    banner = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGBA2BGRA)

    sprite = resize_sprite(emoji.get("⚠️"), icon) if emoji is not None else None
    if sprite is not None:
        # Composite the icon onto the banner (alpha over alpha).
        y0 = (bh - sprite.shape[0]) // 2
        x0 = pad
        roi = banner[y0:y0 + sprite.shape[0], x0:x0 + sprite.shape[1]]
        a = sprite[:, :, 3:4].astype(np.float32) / 255
        roi[:, :, :3] = (roi[:, :, :3] * (1 - a) + sprite[:, :, :3] * a).astype(np.uint8)
        roi[:, :, 3] = np.maximum(roi[:, :, 3], sprite[:, :, 3])
    return banner


class Glitch:
    z = 0  # full-screen: drawn before particles

    def __init__(self, frame_size: tuple[int, int], duration_ms: int = 8000,
                 emoji: EmojiRenderer | None = None, fade_s: float = 0.6,
                 rng: np.random.Generator | None = None) -> None:
        self.frame_size = frame_size
        self.duration = max(0.1, duration_ms / 1000)
        self.fade_s = min(fade_s, self.duration / 2)
        self.rng = rng or np.random.default_rng()
        self.banner = render_banner(frame_size[0], emoji)
        self.age = 0.0
        self.done = False
        self._frozen: np.ndarray | None = None
        self._mode = "frozen"
        self._mode_left = 0.4
        self._refresh_left = float(self.rng.uniform(1.2, 2.5))
        self._grab_live = False
        self._overlay_opacity = 0.0

    @property
    def particle_count(self) -> int:
        return 0

    def drop_oldest(self, n: int) -> int:
        return 0

    @property
    def mode(self) -> str:
        return self._mode

    def update(self, dt: float) -> None:
        self.age += dt
        self._mode_left -= dt
        self._refresh_left -= dt
        if self._mode_left <= 0:
            self._mode = str(self.rng.choice(MODES, p=_MODE_WEIGHTS / _MODE_WEIGHTS.sum()))
            self._mode_left = 0.12 if self._mode == "black" else float(self.rng.uniform(0.15, 0.55))
        if self._refresh_left <= 0:
            self._grab_live = True
            self._refresh_left = float(self.rng.uniform(1.2, 2.5))
        self.done = self.age >= self.duration

    def _glitched(self, img: np.ndarray) -> np.ndarray:
        m = self._mode
        if m == "black":
            return np.zeros_like(img)
        out = img
        if "pixelate" in m:
            out = pixelate(out, 16)
        if "jitter" in m:
            out = slice_jitter(out, self.rng)
        if "rgb" in m:
            out = rgb_split(out, max(2, int(self.frame_size[0] * 0.008)))
        return out if out is not img else img.copy()

    def draw(self, frame: np.ndarray) -> None:
        if self.done:
            return
        if self._frozen is None or self._grab_live or self._frozen.shape != frame.shape:
            self._frozen = frame.copy()
            self._grab_live = False
        out = self._glitched(self._frozen)

        remaining = self.duration - self.age
        if remaining < self.fade_s:
            a = max(0.0, remaining / self.fade_s)  # 1 → 0: glitch → live
            cv2.addWeighted(out, a, frame, 1 - a, 0, dst=frame)
        else:
            a = 1.0
            frame[:] = out
        self._overlay_opacity = a

    def draw_overlay(self, frame: np.ndarray, flipped: bool = False) -> None:
        """The banner, top-left. Call on the frame in its final (output) orientation."""
        if self.done or self._overlay_opacity <= 0:
            return
        w = frame.shape[1]
        margin = int(16 * max(0.4, w / 1280))
        bh, bw = self.banner.shape[:2]
        blit_rgba(frame, self.banner, margin + bw / 2, margin + bh / 2, self._overlay_opacity)
