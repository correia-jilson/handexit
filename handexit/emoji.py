"""Render emoji to BGRA sprites with Pillow and the Apple Color Emoji font, cached as PNGs.

Apple Color Emoji is a bitmap font that only loads at certain sizes; 160 is the largest.
Sprites are trimmed to their opaque area and saved as
``assets/emoji_cache/<codepoints>.png``. If the font can't be loaded, a coloured circle
with the text on it is used instead (and a warning is logged once).
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from handexit.config import PROJECT_ROOT

log = logging.getLogger(__name__)

APPLE_EMOJI_FONT = Path("/System/Library/Fonts/Apple Color Emoji.ttc")
EMOJI_CACHE_DIR = PROJECT_ROOT / "assets" / "emoji_cache"
FONT_SIZE = 160

# Fallback colours (BGR) for a few emoji we use; anything else gets grey.
_FALLBACK_COLORS = {
    "❤️": (60, 40, 230), "❤": (60, 40, 230), "👍": (60, 200, 255), "👎": (60, 200, 255),
    "⚠️": (0, 200, 255), "✅": (80, 190, 60), "🔥": (30, 120, 255), "💥": (40, 90, 240),
    "🍀": (60, 170, 50), "💗": (180, 105, 255),
}


def codepoints(emoji: str) -> str:
    """'👍' → '1f44d'; '❤️' → '2764-fe0f'."""
    return "-".join(f"{ord(c):x}" for c in emoji)


def trim_alpha(img: np.ndarray, threshold: int = 0) -> np.ndarray:
    """Crop a BGRA image to the bounding box of pixels with alpha > ``threshold``."""
    ys, xs = np.nonzero(img[:, :, 3] > threshold)
    if len(xs) == 0:
        return img
    return img[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1].copy()


def resize_sprite(sprite: np.ndarray, max_side: int) -> np.ndarray:
    """Scale a sprite so its longer side is ``max_side`` pixels (at least 1)."""
    h, w = sprite.shape[:2]
    max_side = max(1, int(max_side))
    scale = max_side / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(sprite, size, interpolation=interp)


class EmojiRenderer:
    def __init__(
        self,
        font_path: Path = APPLE_EMOJI_FONT,
        cache_dir: Path | None = EMOJI_CACHE_DIR,
        size: int = FONT_SIZE,
    ) -> None:
        self.font_path = font_path
        self.cache_dir = cache_dir
        self.size = size
        self._font: ImageFont.FreeTypeFont | None = None
        self._font_failed = False
        self._memory: dict[str, np.ndarray] = {}

    def get(self, emoji: str) -> np.ndarray:
        """Full-size BGRA sprite (uint8, H×W×4) for ``emoji``."""
        sprite = self._memory.get(emoji)
        if sprite is not None:
            return sprite
        sprite = self._load_cached(emoji)
        if sprite is None:
            sprite = self._render(emoji)
            if sprite is None:
                sprite = self._fallback(emoji)
            else:
                self._save_cached(emoji, sprite)
        self._memory[emoji] = sprite
        return sprite

    def sized(self, emoji: str, max_side: int) -> np.ndarray:
        return resize_sprite(self.get(emoji), max_side)

    # ------------------------------------------------------------------ internals

    def _cache_path(self, emoji: str) -> Path | None:
        return None if self.cache_dir is None else self.cache_dir / f"{codepoints(emoji)}.png"

    def _load_cached(self, emoji: str) -> np.ndarray | None:
        path = self._cache_path(emoji)
        if path is None or not path.is_file():
            return None
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None or img.ndim != 3 or img.shape[2] != 4:
            log.debug("Ignoring bad emoji cache file %s", path)
            return None
        return img

    def _save_cached(self, emoji: str, sprite: np.ndarray) -> None:
        path = self._cache_path(emoji)
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), sprite)
        except OSError as exc:  # pragma: no cover - read-only checkout etc.
            log.debug("Couldn't cache emoji %s: %s", emoji, exc)

    def _load_font(self) -> ImageFont.FreeTypeFont | None:
        if self._font is None and not self._font_failed:
            try:
                self._font = ImageFont.truetype(str(self.font_path), self.size)
            except OSError as exc:
                self._font_failed = True
                log.warning("Couldn't load emoji font %s (%s); using plain circles instead.",
                            self.font_path, exc)
        return self._font

    def _render(self, emoji: str) -> np.ndarray | None:
        font = self._load_font()
        if font is None:
            return None
        pad = self.size // 4
        canvas = Image.new("RGBA", (self.size * 2 + 2 * pad, self.size + 2 * pad), (0, 0, 0, 0))
        ImageDraw.Draw(canvas).text((pad, pad), emoji, font=font, embedded_color=True)
        rgba = np.asarray(canvas)
        if not rgba[:, :, 3].any():
            log.warning("Emoji font has no glyph for %r; using a plain circle.", emoji)
            return None
        bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        return trim_alpha(bgra)

    def _fallback(self, emoji: str) -> np.ndarray:
        s = self.size
        img = np.zeros((s, s, 4), np.uint8)
        color = _FALLBACK_COLORS.get(emoji, (160, 160, 160))
        cv2.circle(img, (s // 2, s // 2), s // 2 - 2, (*color, 255), -1, cv2.LINE_AA)
        text = emoji.encode("ascii", "ignore").decode() or "?"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 4)
        cv2.putText(img, text, ((s - tw) // 2, (s + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, 2.0,
                    (255, 255, 255, 255), 4, cv2.LINE_AA)
        return img
