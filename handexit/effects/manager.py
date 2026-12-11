"""Active-effect list: spawning from bindings, z-order, lifetimes and the particle cap."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from handexit.effects.base import Effect, to_pixels
from handexit.effects.cards import BrbScreen, Flash, ThankYou
from handexit.effects.motion_fx import EmojiRing, WaveHello
from handexit.effects.stickers import PopSticker
from handexit.effects.themes import THEMES, Theme, next_theme
from handexit.effects.emoji_burst import EmojiBurst, Flames, mini_hearts
from handexit.effects.glitch import Glitch
from handexit.effects.particles import Confetti, Fireworks, Hearts, Sparkles
from handexit.effects.stickers import Checkmark
from handexit.effects.zoom import FaceZoom
from handexit.emoji import EmojiRenderer

log = logging.getLogger(__name__)

DEFAULT_GLITCH_MS = 8000
MAX_DT = 0.1  # s; a stalled frame doesn't teleport particles


class EffectManager:
    def __init__(self, frame_size: tuple[int, int], max_particles: int = 400,
                 emoji: EmojiRenderer | None = None, rng: np.random.Generator | None = None) -> None:
        self.frame_size = frame_size  # (width, height)
        self.max_particles = max_particles
        self.emoji = emoji or EmojiRenderer()
        self.rng = rng or np.random.default_rng()
        self.effects: list[Effect] = []
        self.theme: Theme = THEMES[0]

    def cycle_theme(self, step: int = 1) -> Theme:
        """Switch to the next (or previous) theme; affects effects spawned from now on."""
        self.theme = next_theme(self.theme, step)
        log.info("Theme: %s", self.theme.label)
        return self.theme

    # ------------------------------------------------------------------ spawning

    def spawn(self, name: str, params: dict[str, Any] | None = None,
              position: tuple[float, float] | None = None,
              duration_ms: int | None = None) -> Effect | None:
        """Create effect ``name`` (from a binding) at normalized ``position``."""
        params = params or {}
        size = self.frame_size
        center = to_pixels(position, size)
        effect: Effect | None
        if name == "emoji_burst":
            sprite = self.emoji.get(str(params.get("emoji", "👍")))
            effect = EmojiBurst(sprite, center, size, count=int(params.get("count", 12)), rng=self.rng)
            if params.get("sparkle"):
                self.add(Sparkles(center, size, rng=self.rng, colors=self.theme.sparkles))
        elif name == "particles":
            kind = params.get("kind")
            t = self.theme
            if kind == "confetti":
                effect = Confetti(center, size, rng=self.rng, colors=t.confetti)
            elif kind == "hearts":
                effect = Hearts(self.emoji.get(t.sprite("❤️")), center, size, rng=self.rng)
            elif kind == "fireworks":
                effect = Fireworks(size, rng=self.rng, colors=t.fireworks)
            elif kind == "mini_hearts":
                effect = mini_hearts(self.emoji.get(t.sprite("💗")), center, size, rng=self.rng)
            else:
                log.error("Unknown particle kind %r", kind)
                return None
        elif name == "glitch":
            # Only one glitch at a time: a new one restarts the timer.
            self.effects = [e for e in self.effects if not isinstance(e, Glitch)]
            effect = Glitch(size, duration_ms or DEFAULT_GLITCH_MS, emoji=self.emoji, rng=self.rng)
        elif name == "checkmark":
            effect = Checkmark(self.emoji.get("✅"), center, size)
        elif name == "flames":
            effect = Flames(self.emoji.get(self.theme.sprite("🔥")), size, rng=self.rng)
        elif name == "face_zoom":
            # One zoom at a time: a new one restarts it.
            self.effects = [e for e in self.effects if not isinstance(e, FaceZoom)]
            hold_s = (duration_ms or 3000) / 1000
            effect = FaceZoom(size, zoom=float(params.get("zoom", 1.6)), hold_s=hold_s)
        elif name == "brb_screen":
            # A toggle: the second one turns the card off (it fades out, then finishes).
            current = next((e for e in self.effects if isinstance(e, BrbScreen) and e.on), None)
            if current is not None:
                current.turn_off()
                return current
            effect = BrbScreen(size)
        elif name == "thank_you":
            effect = ThankYou(size, text=str(params.get("text", "Thank you!")), rng=self.rng)
        elif name == "flash":
            effect = Flash()
        elif name == "wave_hello":
            effect = WaveHello(self.emoji.get("👋"), center, size, text=str(params.get("text", "Hi!")))
        elif name == "emoji_ring":
            sprite = self.emoji.get(self.theme.sprite(str(params.get("emoji", "⭐"))))
            effect = EmojiRing(sprite, size, count=int(params.get("count", 10)))
        elif name == "explosion":
            # A big 💥 that pops at the hand, with a burst of sparks around it.
            self.add(Fireworks(size, sparks_per_burst=60, rng=self.rng, colors=self.theme.fireworks,
                               centers=[center]))
            effect = PopSticker(self.emoji.get("💥"), center, size, life=0.8, size_frac=0.3,
                                glow_color=(40, 140, 255), pop_s=0.15)
        else:
            log.error("Unknown effect %r", name)
            return None
        self.add(effect)
        log.debug("Spawned %s (%d particles, %d effects active)", name,
                  effect.particle_count, len(self.effects))
        return effect

    def add(self, effect: Effect) -> None:
        self.effects.append(effect)
        self._enforce_cap()

    # ------------------------------------------------------------------ per frame

    @property
    def particle_count(self) -> int:
        return sum(e.particle_count for e in self.effects)

    def brb_on(self) -> bool:
        return any(isinstance(e, BrbScreen) and e.on for e in self.effects)

    def has(self, cls: type) -> bool:
        return any(isinstance(e, cls) for e in self.effects)

    def update(self, dt: float) -> None:
        dt = float(np.clip(dt, 0.0, MAX_DT))
        for e in self.effects:
            e.update(dt)
        self.effects = [e for e in self.effects if not e.done]

    def draw(self, frame: np.ndarray) -> None:
        for e in sorted(self.effects, key=lambda e: e.z):  # stable: older first within a layer
            e.draw(frame)

    def draw_overlays(self, frame: np.ndarray, flipped: bool = False) -> None:
        """Text overlays (e.g. the glitch banner), on the frame in output orientation.

        ``flipped``: the frame is the mirror image of the one effects were drawn on (the
        un-mirrored virtual-camera frame), so overlays placed at a hand flip their x.
        """
        for e in sorted(self.effects, key=lambda e: e.z):
            overlay = getattr(e, "draw_overlay", None)
            if overlay is not None:
                overlay(frame, flipped)

    def clear(self) -> None:
        self.effects.clear()

    def _enforce_cap(self) -> None:
        excess = self.particle_count - self.max_particles
        # Drop the oldest particles first: walk effects oldest → newest.
        for e in self.effects:
            if excess <= 0:
                break
            excess -= e.drop_oldest(excess)
        self.effects = [e for e in self.effects if not e.done]
