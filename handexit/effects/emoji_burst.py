"""Sprite particles: an emoji burst from the hand, and floating sprites (hearts)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from handexit.effects.base import blit_rgba, rotate_sprite
from handexit.emoji import resize_sprite


@dataclass
class SpriteParticle:
    x: float
    y: float
    vx: float
    vy: float
    size: float          # px, longer side at birth
    life: float          # s
    angle: float = 0.0   # deg
    spin: float = 0.0    # deg/s
    age: float = 0.0     # s; negative = not born yet (staggered spawn)
    sway_amp: float = 0.0
    sway_freq: float = 0.0
    phase: float = 0.0

    @property
    def alive(self) -> bool:
        return self.age < self.life


class SpriteParticles:
    """Base for effects made of moving, rotating, fading sprites."""

    z = 10
    gravity = 0.0          # px/s², scaled by frame width / 1280
    shrink_to = 1.0        # size multiplier at end of life
    fade_from = 0.6        # fraction of life where fading starts

    def __init__(self, sprite: np.ndarray, frame_size: tuple[int, int],
                 particles: list[SpriteParticle]) -> None:
        self.frame_size = frame_size
        self.scale = frame_size[0] / 1280
        self.particles = particles
        biggest = max((p.size for p in particles), default=1.0)
        self._base = resize_sprite(sprite, max(2, int(biggest)))  # resize from here each frame
        self.done = not particles

    @property
    def particle_count(self) -> int:
        return len(self.particles)

    def drop_oldest(self, n: int) -> int:
        if n <= 0 or not self.particles:
            return 0
        n = min(n, len(self.particles))
        self.particles.sort(key=lambda p: p.age, reverse=True)
        del self.particles[:n]
        self.done = not self.particles
        return n

    def update(self, dt: float) -> None:
        g = self.gravity * self.scale
        for p in self.particles:
            p.age += dt
            if p.age <= 0:
                continue
            p.vy += g * dt
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.angle += p.spin * dt
        w, h = self.frame_size
        margin = max(w, h) * 0.5
        self.particles = [p for p in self.particles
                          if p.alive and -margin < p.x < w + margin and p.y < h + margin]
        self.done = not self.particles

    def draw(self, frame: np.ndarray) -> None:
        for p in self.particles:
            if p.age < 0:
                continue
            t = p.age / p.life
            size = p.size * (1.0 + (self.shrink_to - 1.0) * t)
            if size < 2:
                continue
            opacity = 1.0 if t < self.fade_from else max(0.0, (1.0 - t) / (1.0 - self.fade_from))
            sprite = rotate_sprite(resize_sprite(self._base, int(size)), p.angle)
            x = p.x + p.sway_amp * np.sin(2 * np.pi * p.sway_freq * p.age + p.phase)
            blit_rgba(frame, sprite, x, p.y, opacity)


class EmojiBurst(SpriteParticles):
    """8–15 emoji fly up from the hand, spin, shrink and fade out over ~1.5 s."""

    gravity = 1400.0
    shrink_to = 0.45
    fade_from = 0.55

    def __init__(self, sprite: np.ndarray, center: tuple[float, float], frame_size: tuple[int, int],
                 count: int = 12, life: float = 1.5, rng: np.random.Generator | None = None) -> None:
        rng = rng or np.random.default_rng()
        s = frame_size[0] / 1280
        count = int(np.clip(count, 1, 50))
        particles = [
            SpriteParticle(
                x=center[0] + rng.uniform(-20, 20) * s,
                y=center[1] + rng.uniform(-20, 20) * s,
                vx=rng.uniform(-560, 560) * s,
                vy=rng.uniform(-1050, -600) * s,
                size=rng.uniform(70, 120) * s,
                life=life * rng.uniform(0.85, 1.0),
                angle=rng.uniform(-25, 25),
                spin=rng.uniform(-240, 240),
                age=-rng.uniform(0, 0.12),
            )
            for _ in range(count)
        ]
        super().__init__(sprite, frame_size, particles)


class FloatingSprites(SpriteParticles):
    """Sprites (❤️) that drift upward from the hand with a sine-wave sway."""

    gravity = -60.0  # slight upward acceleration
    shrink_to = 0.8
    fade_from = 0.5

    def __init__(self, sprite: np.ndarray, center: tuple[float, float], frame_size: tuple[int, int],
                 count: int = 14, life: float = 2.6, rng: np.random.Generator | None = None) -> None:
        rng = rng or np.random.default_rng()
        s = frame_size[0] / 1280
        particles = [
            SpriteParticle(
                x=center[0] + rng.uniform(-90, 90) * s,
                y=center[1] + rng.uniform(-30, 30) * s,
                vx=rng.uniform(-25, 25) * s,
                vy=rng.uniform(-260, -150) * s,
                size=rng.uniform(45, 95) * s,
                life=life * rng.uniform(0.8, 1.0),
                angle=rng.uniform(-15, 15),
                spin=rng.uniform(-20, 20),
                age=-rng.uniform(0, 0.7),
                sway_amp=rng.uniform(15, 40) * s,
                sway_freq=rng.uniform(0.6, 1.3),
                phase=rng.uniform(0, 2 * np.pi),
            )
            for _ in range(count)
        ]
        super().__init__(sprite, frame_size, particles)
