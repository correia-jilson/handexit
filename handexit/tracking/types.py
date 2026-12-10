"""Shared tracking data types and MediaPipe hand-landmark constants."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

Handedness = Literal["Left", "Right"]

# MediaPipe's 21 hand landmarks.
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# Skeleton edges, for drawing.
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # pinky + palm
)

# MediaPipe built-in labels → canonical snake_case names.
MEDIAPIPE_LABELS: dict[str, str] = {
    "Closed_Fist": "fist",
    "Open_Palm": "open_palm",
    "Pointing_Up": "point_up",
    "Thumb_Down": "thumb_down",
    "Thumb_Up": "thumb_up",
    "Victory": "victory",
    "ILoveYou": "love_you",
    "None": "none",
}


@dataclass
class HandFrame:
    """One detected hand in one frame.

    ``handedness`` is the user's real hand ("Right" = the user's right hand), already
    corrected for mirroring. ``landmarks`` are normalized to the frame: x and y in 0–1
    (x left→right as shown on screen, y top→bottom), z relative depth.
    """

    handedness: Handedness
    landmarks: np.ndarray  # (21, 3) float32
    gesture: str
    score: float

    def with_gesture(self, gesture: str, score: float) -> HandFrame:
        return replace(self, gesture=gesture, score=score)


# Where on the hand an effect is placed (binding ``params.anchor``): landmark indices
# whose mean is used.
ANCHOR_LANDMARKS: dict[str, tuple[int, ...]] = {
    "wrist": (WRIST,),
    "index_tip": (INDEX_TIP,),
    "thumb_tip": (THUMB_TIP,),
    "palm": (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP),
    "fingertips": (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP),
}
