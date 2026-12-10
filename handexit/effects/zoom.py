"""Face zoom: smoothly punch in on the upper-centre of the frame, hold, then ease back."""

from __future__ import annotations

import cv2
import numpy as np


def _smoothstep(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


class FaceZoom:
    """Zoom ``zoom``× on ``focus`` (normalized; default the upper centre where a face
    usually is) for ``hold_s`` seconds, with eased transitions in and out."""

    z = 1  # full-frame video effect: before particles, after a glitch freeze

    def __init__(self, frame_size: tuple[int, int], zoom: float = 1.6, hold_s: float = 3.0,
                 ease_in_s: float = 0.45, ease_out_s: float = 0.6,
                 focus: tuple[float, float] = (0.5, 0.38)) -> None:
        self.frame_size = frame_size
        self.zoom = max(1.0, zoom)
        self.ease_in_s = ease_in_s
        self.hold_s = hold_s
        self.ease_out_s = ease_out_s
        self.focus = focus
        self.age = 0.0
        self.done = False

    @property
    def total_s(self) -> float:
        return self.ease_in_s + self.hold_s + self.ease_out_s

    @property
    def particle_count(self) -> int:
        return 0

    def drop_oldest(self, n: int) -> int:
        return 0

    def factor(self) -> float:
        """Current zoom factor (1 = none)."""
        t = self.age
        if t < self.ease_in_s:
            k = _smoothstep(t / self.ease_in_s)
        elif t < self.ease_in_s + self.hold_s:
            k = 1.0
        else:
            k = 1.0 - _smoothstep((t - self.ease_in_s - self.hold_s) / self.ease_out_s)
        return 1.0 + (self.zoom - 1.0) * k

    def update(self, dt: float) -> None:
        self.age += dt
        self.done = self.age >= self.total_s

    def crop_box(self, w: int, h: int) -> tuple[int, int, int, int]:
        """(x0, y0, x1, y1) of the source region, kept inside the frame."""
        f = self.factor()
        cw, ch = max(1, int(round(w / f))), max(1, int(round(h / f)))
        cx, cy = self.focus[0] * w, self.focus[1] * h
        x0 = int(np.clip(round(cx - cw / 2), 0, w - cw))
        y0 = int(np.clip(round(cy - ch / 2), 0, h - ch))
        return x0, y0, x0 + cw, y0 + ch

    def draw(self, frame: np.ndarray) -> None:
        if self.done or self.factor() <= 1.001:
            return
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = self.crop_box(w, h)
        crop = frame[y0:y1, x0:x1]
        frame[:] = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
