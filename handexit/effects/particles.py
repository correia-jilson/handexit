"""Particle effects: confetti, hearts (via FloatingSprites) and fireworks."""

from __future__ import annotations

import cv2
import numpy as np

from handexit.effects.emoji_burst import FloatingSprites

# Bright BGR palettes.
CONFETTI_COLORS = np.array([
    (66, 66, 244), (60, 180, 255), (70, 220, 120), (240, 170, 60),
    (220, 90, 200), (60, 230, 250), (250, 250, 250),
], dtype=np.float32)
FIREWORK_COLORS = [(80, 80, 255), (80, 220, 255), (255, 200, 90), (120, 255, 120), (255, 120, 230)]

Hearts = FloatingSprites  # ❤️ sprites floating up with a sine sway


class _ArrayParticles:
    """Struct-of-arrays particle store: every attribute is a NumPy array of length n."""

    z = 10
    _fields: tuple[str, ...] = ()

    def __init__(self) -> None:
        self.done = False

    @property
    def particle_count(self) -> int:
        return int(len(self.age))  # type: ignore[attr-defined]

    def _keep(self, mask: np.ndarray) -> None:
        for name in self._fields:
            setattr(self, name, getattr(self, name)[mask])
        self.done = self.particle_count == 0

    def drop_oldest(self, n: int) -> int:
        count = self.particle_count
        if n <= 0 or count == 0:
            return 0
        n = min(n, count)
        order = np.argsort(-self.age, kind="stable")  # type: ignore[attr-defined]
        mask = np.ones(count, bool)
        mask[order[:n]] = False
        self._keep(mask)
        return n


class Confetti(_ArrayParticles):
    """Coloured rectangles that burst up from the hand, tumble and fall."""

    _fields = ("pos", "vel", "angle", "spin", "tumble", "tumble_speed", "color", "dims", "age", "life")

    def __init__(self, center: tuple[float, float], frame_size: tuple[int, int], count: int = 140,
                 life: float = 3.0, rng: np.random.Generator | None = None,
                 colors: np.ndarray | None = None) -> None:
        super().__init__()
        rng = rng or np.random.default_rng()
        self.frame_size = frame_size
        self.s = s = frame_size[0] / 1280
        n = int(count)
        ang = rng.uniform(-np.pi * 0.85, -np.pi * 0.15, n)  # upward cone
        speed = rng.uniform(450, 1100, n) * s
        self.pos = np.column_stack([np.full(n, center[0]), np.full(n, center[1])]) \
            + rng.normal(0, 12 * s, (n, 2))
        self.vel = np.column_stack([np.cos(ang) * speed, np.sin(ang) * speed])
        self.angle = rng.uniform(0, 2 * np.pi, n)
        self.spin = rng.uniform(-8, 8, n)
        self.tumble = rng.uniform(0, 2 * np.pi, n)
        self.tumble_speed = rng.uniform(6, 14, n)
        palette = CONFETTI_COLORS if colors is None else np.asarray(colors, np.float32)
        self.color = palette[rng.integers(0, len(palette), n)]
        self.dims = np.column_stack([rng.uniform(8, 14, n), rng.uniform(4, 7, n)]) * s
        self.age = -rng.uniform(0, 0.1, n)
        self.life = rng.uniform(0.75, 1.0, n) * life
        self.done = n == 0

    def update(self, dt: float) -> None:
        self.age = self.age + dt
        born = self.age > 0
        drag = np.exp(-1.6 * dt)
        self.vel[born] *= drag
        self.vel[born, 1] += 1300 * self.s * dt
        # Terminal velocity plus a little side-to-side flutter.
        self.vel[:, 1] = np.minimum(self.vel[:, 1], 380 * self.s)
        self.pos[born] += self.vel[born] * dt
        self.angle[born] += self.spin[born] * dt
        self.tumble[born] += self.tumble_speed[born] * dt
        w, h = self.frame_size
        self._keep((self.age < self.life) & (self.pos[:, 1] < h + 40 * self.s))

    def draw(self, frame: np.ndarray) -> None:
        for i in np.nonzero(self.age > 0)[0]:
            t = self.age[i] / self.life[i]
            shrink = 1.0 if t < 0.8 else max(0.0, (1 - t) / 0.2)
            hw = self.dims[i, 0] / 2 * shrink
            hh = self.dims[i, 1] / 2 * abs(np.cos(self.tumble[i])) * shrink + 0.5
            if hw < 0.5:
                continue
            c, s_ = np.cos(self.angle[i]), np.sin(self.angle[i])
            corners = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
            rot = corners @ np.array([[c, s_], [-s_, c]]) + self.pos[i]
            cv2.fillConvexPoly(frame, np.round(rot).astype(np.int32),
                               tuple(float(v) for v in self.color[i]), cv2.LINE_AA)


class Fireworks(_ArrayParticles):
    """2–3 radial bursts at random spots in the upper part of the frame, with trails."""

    _fields = ("pos", "vel", "trail", "color", "age", "life")
    TRAIL = 6

    def __init__(self, frame_size: tuple[int, int], bursts: int | None = None,
                 sparks_per_burst: int = 70, rng: np.random.Generator | None = None,
                 colors: list[tuple[int, int, int]] | None = None,
                 centers: list[tuple[float, float]] | None = None) -> None:
        super().__init__()
        rng = rng or np.random.default_rng()
        self.frame_size = frame_size
        w, h = frame_size
        self.s = s = w / 1280
        palette = colors or FIREWORK_COLORS
        if centers is not None:
            nb = len(centers)
        else:
            nb = int(bursts if bursts is not None else rng.integers(2, 4))
        pos, vel, color, age, life = [], [], [], [], []
        for b in range(nb):
            if centers is not None:
                cx, cy = centers[b]
            else:
                cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.15, 0.5) * h
            ang = rng.uniform(0, 2 * np.pi, sparks_per_burst)
            speed = rng.uniform(150, 420, sparks_per_burst) * s
            pos.append(np.tile([cx, cy], (sparks_per_burst, 1)))
            vel.append(np.column_stack([np.cos(ang) * speed, np.sin(ang) * speed]))
            col = palette[int(rng.integers(0, len(palette)))]
            color.append(np.tile(col, (sparks_per_burst, 1)).astype(np.float32))
            age.append(np.full(sparks_per_burst, -0.3 * b if centers is None else 0.0))
            life.append(rng.uniform(1.0, 1.6, sparks_per_burst))
        self.pos = np.concatenate(pos).astype(np.float64) if pos else np.zeros((0, 2))
        self.vel = np.concatenate(vel) if vel else np.zeros((0, 2))
        self.color = np.concatenate(color) if color else np.zeros((0, 3), np.float32)
        self.age = np.concatenate(age) if age else np.zeros(0)
        self.life = np.concatenate(life) if life else np.zeros(0)
        self.trail = np.repeat(self.pos[:, None, :], self.TRAIL, axis=1)
        self.done = self.particle_count == 0

    def update(self, dt: float) -> None:
        self.age = self.age + dt
        born = self.age > 0
        self.vel[born] *= np.exp(-1.8 * dt)
        self.vel[born, 1] += 160 * self.s * dt
        self.pos[born] += self.vel[born] * dt
        self.trail[born] = np.roll(self.trail[born], 1, axis=1)
        self.trail[born, 0] = self.pos[born]
        self._keep(self.age < self.life)

    def draw(self, frame: np.ndarray) -> None:
        """Sparks are light: drawn on a black layer and *added* to the frame."""
        live = np.nonzero(self.age > 0)[0]
        if len(live) == 0:
            return
        layer = np.zeros_like(frame)
        thick = max(1, round(2 * self.s))
        for i in live:
            fade = max(0.0, 1.0 - self.age[i] / self.life[i]) ** 0.7
            base = self.color[i] * fade
            pts = np.round(self.trail[i]).astype(np.int32)
            for k in range(self.TRAIL - 1):
                c = tuple(float(v) * (1 - k / self.TRAIL) for v in base)
                cv2.line(layer, tuple(pts[k]), tuple(pts[k + 1]), c, thick, cv2.LINE_AA)
            head = tuple(float(v) for v in (base * 0.8 + 110 * fade))
            cv2.circle(layer, tuple(pts[0]), thick + 1, head, -1, cv2.LINE_AA)
        cv2.add(frame, layer, dst=frame)


class Sparkles(_ArrayParticles):
    """Twinkling four-point stars that drift out from a point (additive light)."""

    _fields = ("pos", "vel", "size", "twinkle", "color", "age", "life")
    z = 11
    COLORS = np.array([(255, 255, 255), (170, 245, 255), (120, 230, 255)], dtype=np.float32)

    def __init__(self, center: tuple[float, float], frame_size: tuple[int, int], count: int = 36,
                 life: float = 1.3, rng: np.random.Generator | None = None,
                 colors: np.ndarray | None = None) -> None:
        super().__init__()
        rng = rng or np.random.default_rng()
        self.frame_size = frame_size
        self.s = s = frame_size[0] / 1280
        n = int(count)
        ang = rng.uniform(0, 2 * np.pi, n)
        speed = rng.uniform(60, 320, n) * s
        self.pos = np.column_stack([np.full(n, center[0], float), np.full(n, center[1], float)]) \
            + rng.normal(0, 25 * s, (n, 2))
        self.vel = np.column_stack([np.cos(ang) * speed, np.sin(ang) * speed - 80 * s])
        self.size = rng.uniform(6, 16, n) * s
        self.twinkle = rng.uniform(0, 2 * np.pi, n)
        palette = self.COLORS if colors is None else np.asarray(colors, np.float32)
        self.color = palette[rng.integers(0, len(palette), n)]
        self.age = -rng.uniform(0, 0.4, n)
        self.life = rng.uniform(0.6, 1.0, n) * life
        self.done = n == 0

    def update(self, dt: float) -> None:
        self.age = self.age + dt
        born = self.age > 0
        self.vel[born] *= np.exp(-2.0 * dt)
        self.pos[born] += self.vel[born] * dt
        self.twinkle = self.twinkle + 14 * dt
        self._keep(self.age < self.life)

    def draw(self, frame: np.ndarray) -> None:
        live = np.nonzero(self.age > 0)[0]
        if len(live) == 0:
            return
        layer = np.zeros_like(frame)
        for i in live:
            fade = max(0.0, 1.0 - self.age[i] / self.life[i])
            k = fade * (0.55 + 0.45 * np.sin(self.twinkle[i]))
            r = max(1.0, self.size[i] * (0.6 + 0.4 * k))
            c = tuple(float(v) * k for v in self.color[i])
            x, y = self.pos[i]
            for dx, dy in ((r, 0), (0, r)):
                p0 = (int(round(x - dx)), int(round(y - dy)))
                p1 = (int(round(x + dx)), int(round(y + dy)))
                cv2.line(layer, p0, p1, c, max(1, round(1.5 * self.s)), cv2.LINE_AA)
            cv2.circle(layer, (int(round(x)), int(round(y))), max(1, int(r / 4)), c, -1, cv2.LINE_AA)
        cv2.add(frame, layer, dst=frame)
