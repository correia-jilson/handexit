"""Effect protocol and drawing helpers shared by all effects.

Every effect implements ``update(dt)``, ``draw(frame)`` and ``done``. Frames are BGR
uint8 and are modified in place. ``draw`` works in the mirrored (selfie) view, where hand
positions live. Effects with text may also define ``draw_overlay(frame)``, called on the
frame in its final orientation (after un-mirroring for the virtual camera), so the text
never reads backwards. Drawing must never write outside the frame: all
helpers here clip to the frame edges.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import cv2
import numpy as np


@runtime_checkable
class Effect(Protocol):
    done: bool
    z: int  # draw order: lower first (full-screen video effects < particles)

    def update(self, dt: float) -> None: ...

    def draw(self, frame: np.ndarray) -> None: ...

    @property
    def particle_count(self) -> int: ...

    def drop_oldest(self, n: int) -> int:
        """Remove up to ``n`` of the oldest particles; return how many were removed."""
        ...


def blit_rgba(frame: np.ndarray, sprite: np.ndarray, cx: float, cy: float, opacity: float = 1.0) -> None:
    """Alpha-blend a BGRA ``sprite`` centred at (``cx``, ``cy``), clipped to the frame."""
    if opacity <= 0:
        return
    fh, fw = frame.shape[:2]
    sh, sw = sprite.shape[:2]
    x0 = int(round(cx - sw / 2))
    y0 = int(round(cy - sh / 2))
    fx0, fy0 = max(0, x0), max(0, y0)
    fx1, fy1 = min(fw, x0 + sw), min(fh, y0 + sh)
    if fx1 <= fx0 or fy1 <= fy0:
        return
    sub = sprite[fy0 - y0: fy1 - y0, fx0 - x0: fx1 - x0]
    alpha = sub[:, :, 3:4].astype(np.float32) * (min(1.0, opacity) / 255.0)
    roi = frame[fy0:fy1, fx0:fx1]
    blended = roi.astype(np.float32) * (1.0 - alpha) + sub[:, :, :3].astype(np.float32) * alpha
    roi[:] = blended.astype(np.uint8)


def rotate_sprite(sprite: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate a BGRA sprite around its centre, growing the canvas so nothing is cut off."""
    if abs(angle_deg) < 0.5:
        return sprite
    h, w = sprite.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos) + 1, int(h * cos + w * sin) + 1
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(sprite, m, (nw, nh), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def to_pixels(position: tuple[float, float] | None, frame_size: tuple[int, int],
              default: tuple[float, float] = (0.5, 0.6)) -> tuple[float, float]:
    """Normalized (x, y) → pixel coordinates for a (width, height) frame."""
    x, y = position if position is not None else default
    w, h = frame_size
    return float(np.clip(x, 0, 1)) * w, float(np.clip(y, 0, 1)) * h
