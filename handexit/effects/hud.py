"""Heads-up display drawn on the local preview: hand skeletons, gesture labels, status.

The HUD is for the user only; by default it never reaches the virtual camera
(``output.hud_in_vcam: false``). It draws hold-progress rings at the wrist, the 3-2-1
confirm countdown, short toasts and the status pill.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from handexit.config import CUSTOM_GESTURES
from handexit.tracking.engine import CountdownView, EngineState, HoldView
from handexit.tracking.types import HAND_CONNECTIONS, WRIST, HandFrame

FONT = cv2.FONT_HERSHEY_SIMPLEX

# BGR colours.
RIGHT_COLOR = (80, 200, 255)   # orange-ish
LEFT_COLOR = (255, 180, 80)    # blue-ish
CUSTOM_COLOR = (180, 105, 255)  # pink, for custom gestures
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (90, 210, 90)
AMBER = (0, 190, 255)
RED = (70, 70, 230)

CUSTOM_LABELS = CUSTOM_GESTURES  # drawn in pink


def to_pixels(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """Normalized (21, ≥2) landmarks → (21, 2) int32 pixel coordinates."""
    pts = landmarks[:, :2] * np.array([width, height], dtype=np.float32)
    return np.round(pts).astype(np.int32)


def draw_text(
    frame: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float = 0.6,
    color: tuple[int, int, int] = WHITE,
    thickness: int = 1,
) -> None:
    """Text with a dark outline so it reads on any background."""
    cv2.putText(frame, text, org, FONT, scale, BLACK, thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def draw_hand(frame: np.ndarray, hand: HandFrame) -> None:
    h, w = frame.shape[:2]
    pts = to_pixels(hand.landmarks, w, h)
    color = RIGHT_COLOR if hand.handedness == "Right" else LEFT_COLOR
    scale = max(1, round(w / 640))
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, tuple(pts[a]), tuple(pts[b]), color, 2 * scale, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, tuple(p), 3 * scale, WHITE, -1, cv2.LINE_AA)
        cv2.circle(frame, tuple(p), 3 * scale, color, 1, cv2.LINE_AA)

    label = f"{hand.handedness[0]}: {hand.gesture}"
    if hand.gesture != "none":
        label += f" {hand.score:.2f}"
    label_color = CUSTOM_COLOR if hand.gesture in CUSTOM_LABELS else (
        WHITE if hand.gesture == "none" else GREEN)
    x, y = pts[WRIST]
    y_text = int(min(h - 10, y + 30 * scale))
    x_text = int(np.clip(x - 60 * scale, 5, max(5, w - 220 * scale)))
    draw_text(frame, label, (x_text, y_text), 0.6 * scale, label_color, scale)


def draw_hands(frame: np.ndarray, hands: list[HandFrame]) -> None:
    for hand in hands:
        draw_hand(frame, hand)


def draw_status(
    frame: np.ndarray, *, dry_run: bool, paused: bool = False, fps: float | None = None,
    vcam: bool | None = None,
) -> None:
    """Status pill in the top-right corner: ● LIVE / ⏸ PAUSED, DRY RUN, VCAM and fps."""
    h, w = frame.shape[:2]
    scale = max(1.0, w / 1280)
    parts: list[tuple[str, tuple[int, int, int]]] = []
    if paused:
        parts.append(("|| PAUSED", AMBER))
    else:
        parts.append(("* LIVE", GREEN))
    if dry_run:
        parts.append(("DRY RUN", AMBER))
    if vcam is not None:
        parts.append(("VCAM", GREEN) if vcam else ("NO VCAM", (150, 150, 150)))
    if fps is not None:
        parts.append((f"{fps:4.1f} fps", WHITE))

    font_scale, thick, pad, gap = 0.55 * scale, max(1, round(scale)), int(10 * scale), int(14 * scale)
    sizes = [cv2.getTextSize(t, FONT, font_scale, thick)[0] for t, _ in parts]
    total_w = sum(s[0] for s in sizes) + gap * (len(parts) - 1) + 2 * pad
    text_h = max(s[1] for s in sizes)
    x0, y0 = w - total_w - int(12 * scale), int(12 * scale)
    x1, y1 = x0 + total_w, y0 + text_h + 2 * pad
    if x0 < 0:
        return
    roi = frame[y0:y1, x0:x1]
    roi[:] = (roi.astype(np.uint16) * 2 // 5).astype(np.uint8)  # darken background
    x = x0 + pad
    for (text, color), (tw, _) in zip(parts, sizes):
        cv2.putText(frame, text, (x, y1 - pad), FONT, font_scale, color, thick, cv2.LINE_AA)
        x += tw + gap


# --------------------------------------------------------------------------- engine overlays

GESTURE_EMOJI_TEXT = {  # OpenCV can't draw emoji; short readable names instead
    "open_palm": "OPEN PALM", "victory": "VICTORY", "point_up": "POINT UP",
    "thumb_up": "THUMB UP", "thumb_down": "THUMB DOWN", "fist": "FIST",
    "love_you": "LOVE YOU", "call_me": "CALL ME", "heart_hands": "HEART",
    "ok_sign": "OK", "rock_on": "ROCK ON", "finger_heart": "FINGER HEART",
    "finger_gun": "FINGER GUN", "pinch": "PINCH", "crossed_fingers": "FINGERS CROSSED",
    "x_cross": "X CROSS", "both_palms": "BOTH PALMS", "time_out": "TIME OUT", "pray": "PRAY",
    "finger_frame": "FRAME",
}


def _px(pos: tuple[float, float], frame: np.ndarray) -> tuple[int, int]:
    h, w = frame.shape[:2]
    return (int(np.clip(pos[0], 0, 1) * w), int(np.clip(pos[1], 0, 1) * h))


def draw_progress_ring(
    frame: np.ndarray,
    center: tuple[int, int],
    progress: float,
    radius: int,
    color: tuple[int, int, int] = GREEN,
    thickness: int = 6,
) -> None:
    """A ring that fills clockwise from 12 o'clock as ``progress`` goes 0 → 1."""
    progress = float(np.clip(progress, 0.0, 1.0))
    cv2.circle(frame, center, radius, (60, 60, 60), thickness, cv2.LINE_AA)
    if progress > 0:
        cv2.ellipse(frame, center, (radius, radius), -90, 0, 360 * progress, color,
                    thickness, cv2.LINE_AA)


def draw_holds(frame: np.ndarray, holds: tuple[HoldView, ...]) -> None:
    w = frame.shape[1]
    radius = max(12, int(w * 0.03))
    for hold in holds:
        if hold.position is None:
            continue
        draw_progress_ring(frame, _px(hold.position, frame), hold.progress, radius,
                           thickness=max(3, radius // 6))


def draw_countdown(frame: np.ndarray, cd: CountdownView) -> None:
    """Big digit in the middle of the frame with a draining ring and a cancel hint."""
    h, w = frame.shape[:2]
    center = (w // 2, h // 2)
    radius = int(min(w, h) * 0.16)
    # Dim the whole frame a little so the countdown stands out.
    frame[:] = (frame.astype(np.uint16) * 3 // 5).astype(np.uint8)
    frac = cd.remaining_ms / cd.total_ms if cd.total_ms else 0.0
    draw_progress_ring(frame, center, frac, radius, RED, max(4, radius // 8))

    digit = str(cd.seconds_left)
    scale = radius / 28
    thick = max(2, int(scale * 2))
    (tw, th), _ = cv2.getTextSize(digit, FONT, scale, thick)
    draw_text(frame, digit, (center[0] - tw // 2, center[1] + th // 2), scale, WHITE, thick)

    s = max(0.5, w / 1600)
    title = cd.label.replace("_", " ").upper()
    hint = "make a FIST or drop your hands to cancel"
    for text, dy, color in ((title, -radius - int(25 * s), AMBER), (hint, radius + int(45 * s), WHITE)):
        (tw, _), _ = cv2.getTextSize(text, FONT, 0.9 * s, max(1, round(2 * s)))
        draw_text(frame, text, (center[0] - tw // 2, center[1] + dy), 0.9 * s, color, max(1, round(2 * s)))


def draw_engine(frame: np.ndarray, state: EngineState) -> None:
    if state.countdown is not None:
        draw_countdown(frame, state.countdown)
    draw_holds(frame, state.holds)


# --------------------------------------------------------------------------- toasts


@dataclass
class Toast:
    text: str
    until_ms: int
    color: tuple[int, int, int]


class Toasts:
    """Short messages stacked at the bottom of the preview."""

    def __init__(self, max_items: int = 4) -> None:
        self._items: deque[Toast] = deque(maxlen=max_items)

    def add(self, text: str, now_ms: int, duration_ms: int = 2500,
            color: tuple[int, int, int] = WHITE) -> None:
        self._items.append(Toast(text, now_ms + duration_ms, color))

    def active(self, now_ms: int) -> list[Toast]:
        while self._items and self._items[0].until_ms <= now_ms:
            self._items.popleft()
        return [t for t in self._items if t.until_ms > now_ms]

    def draw(self, frame: np.ndarray, now_ms: int) -> None:
        h, w = frame.shape[:2]
        s = max(0.5, w / 1600)
        thick = max(1, round(2 * s))
        y = h - int(20 * s)
        for toast in reversed(self.active(now_ms)):
            (tw, th), _ = cv2.getTextSize(toast.text, FONT, 0.8 * s, thick)
            x = max(5, (w - tw) // 2)
            pad = int(8 * s)
            y0, y1 = max(0, y - th - pad), min(h, y + pad)
            x0, x1 = max(0, x - pad), min(w, x + tw + pad)
            if y1 > y0 and x1 > x0:
                roi = frame[y0:y1, x0:x1]
                roi[:] = (roi.astype(np.uint16) * 2 // 5).astype(np.uint8)
            cv2.putText(frame, toast.text, (x, y), FONT, 0.8 * s, toast.color, thick, cv2.LINE_AA)
            y -= th + 3 * pad
            if y < th:
                break
