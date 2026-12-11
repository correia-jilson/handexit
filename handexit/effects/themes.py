"""Effect themes: particle colours and emoji sets, cycled with swipe gestures.

A theme only restyles *decoration*: confetti, fireworks and sparkle colours, and the
sprites of hearts, mini hearts, flames and the emoji ring. Emoji you chose for a burst
in ``gestures.yaml`` (👍, 💥, 🍀, …) keep their meaning and aren't swapped.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from handexit.effects.particles import CONFETTI_COLORS, FIREWORK_COLORS, Sparkles


@dataclass(frozen=True)
class Theme:
    name: str
    label: str
    confetti: np.ndarray = field(default_factory=lambda: CONFETTI_COLORS)
    fireworks: list[tuple[int, int, int]] = field(default_factory=lambda: list(FIREWORK_COLORS))
    sparkles: np.ndarray = field(default_factory=lambda: Sparkles.COLORS)
    emoji: dict[str, str] = field(default_factory=dict)  # base emoji → themed emoji

    def sprite(self, base: str) -> str:
        return self.emoji.get(base, base)


def _bgr(*rgb: tuple[int, int, int]) -> np.ndarray:
    return np.array([(b, g, r) for r, g, b in rgb], dtype=np.float32)


THEMES: tuple[Theme, ...] = (
    Theme("default", "Default"),
    Theme(
        "party", "Party",
        confetti=_bgr((255, 0, 170), (0, 230, 255), (255, 230, 0), (140, 255, 0), (255, 120, 0)),
        fireworks=[(170, 0, 255), (255, 230, 0), (0, 230, 255), (0, 255, 140)],
        sparkles=_bgr((255, 120, 230), (120, 240, 255), (255, 250, 150)),
        emoji={"❤️": "🎈", "💗": "🎉", "🔥": "🎊", "⭐": "🥳"},
    ),
    Theme(
        "spooky", "Spooky",
        confetti=_bgr((255, 120, 0), (130, 40, 200), (40, 40, 40), (120, 220, 60)),
        fireworks=[(0, 120, 255), (200, 40, 130), (60, 220, 120)],
        sparkles=_bgr((255, 160, 40), (190, 120, 255), (160, 255, 120)),
        emoji={"❤️": "🎃", "💗": "👻", "🔥": "🦇", "⭐": "👻"},
    ),
    Theme(
        "winter", "Winter",
        confetti=_bgr((255, 255, 255), (190, 230, 255), (140, 200, 255), (220, 220, 240)),
        fireworks=[(255, 255, 255), (255, 230, 180), (255, 200, 140)],
        sparkles=_bgr((255, 255, 255), (200, 235, 255)),
        emoji={"❤️": "❄️", "💗": "⛄", "🔥": "❄️", "⭐": "❄️"},
    ),
)
THEME_NAMES = tuple(t.name for t in THEMES)


def theme_named(name: str) -> Theme:
    return next((t for t in THEMES if t.name == name), THEMES[0])


def next_theme(current: Theme, step: int = 1) -> Theme:
    i = THEME_NAMES.index(current.name)
    return THEMES[(i + step) % len(THEMES)]
