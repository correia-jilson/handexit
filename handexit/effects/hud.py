"""Heads-up display drawn on the local preview: hand skeletons, gesture labels, status.

The HUD is for the user only; by default it never reaches the virtual camera
(``output.hud_in_vcam: false``). Hold-progress rings and countdowns arrive in Phase 3.
"""

from __future__ import annotations

import cv2
import numpy as np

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

CUSTOM_LABELS = frozenset({"call_me", "heart_hands"})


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
    frame: np.ndarray, *, dry_run: bool, paused: bool = False, fps: float | None = None
) -> None:
    """Status pill in the top-right corner: ● LIVE / ⏸ PAUSED, plus DRY RUN and fps."""
    h, w = frame.shape[:2]
    scale = max(1.0, w / 1280)
    parts: list[tuple[str, tuple[int, int, int]]] = []
    if paused:
        parts.append(("|| PAUSED", AMBER))
    else:
        parts.append(("* LIVE", GREEN))
    if dry_run:
        parts.append(("DRY RUN", AMBER))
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
