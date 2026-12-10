"""Gestures MediaPipe doesn't know, built from rules on the 21 hand landmarks.

- ``call_me`` 🤙: thumb and pinky extended; index, middle and ring curled.
- ``heart_hands`` ❤️: two hands; index tips touching and thumb tips touching.

Every distance is divided by the hand size (wrist → middle-finger MCP), so the rules
work at any distance from the camera. Landmarks are normalized separately on x (by
width) and y (by height), so x is first scaled by the frame's aspect ratio to get
undistorted distances. Depth (z) is ignored: it's too noisy to help.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from handexit.tracking.types import (
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_PIP,
    PINKY_TIP,
    RING_PIP,
    RING_TIP,
    THUMB_IP,
    THUMB_TIP,
    WRIST,
    HandFrame,
)

log = logging.getLogger(__name__)

# finger name → (PIP joint, tip)
FINGERS: dict[str, tuple[int, int]] = {
    "index": (INDEX_PIP, INDEX_TIP),
    "middle": (MIDDLE_PIP, MIDDLE_TIP),
    "ring": (RING_PIP, RING_TIP),
    "pinky": (PINKY_PIP, PINKY_TIP),
}


@dataclass(frozen=True)
class RuleThresholds:
    # Finger extended if |wrist→tip| ≥ extended_ratio · |wrist→PIP|; curled if ≤ curled_ratio.
    extended_ratio: float = 1.15
    curled_ratio: float = 1.0
    # Thumb extended if its tip is ≥ this many hand sizes from the index MCP and the tip
    # is farther from the wrist than the IP joint (the thumb isn't folded).
    thumb_out: float = 0.6
    # heart_hands: index-tip pair and thumb-tip pair each closer than this (hand sizes).
    heart_touch: float = 0.35
    # heart_hands: the index-tip and thumb-tip meeting points must be at least this far
    # apart (hand sizes), which rules out fists or flat hands pressed together.
    heart_min_gap: float = 0.5
    # Ignore hands smaller than this (normalized height units): too far away to judge.
    min_hand_size: float = 0.02


def _points(hand: HandFrame, aspect: float) -> np.ndarray:
    """(21, 2) landmark xy in undistorted units (x scaled by width/height)."""
    pts = hand.landmarks[:, :2].astype(np.float64)
    return pts * np.array([aspect, 1.0])


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def hand_size(pts: np.ndarray) -> float:
    """Wrist → middle-finger MCP distance."""
    return _dist(pts[WRIST], pts[MIDDLE_MCP])


def finger_ratio(pts: np.ndarray, finger: str) -> float:
    """|wrist→tip| / |wrist→PIP|: ≈1.3–1.5 when straight, < 1 when curled."""
    pip, tip = FINGERS[finger]
    d_pip = _dist(pts[WRIST], pts[pip])
    return _dist(pts[WRIST], pts[tip]) / d_pip if d_pip > 1e-9 else 0.0


def thumb_extended(pts: np.ndarray, size: float, t: RuleThresholds) -> bool:
    out = _dist(pts[THUMB_TIP], pts[INDEX_MCP]) / size
    straight = _dist(pts[WRIST], pts[THUMB_TIP]) > _dist(pts[WRIST], pts[THUMB_IP])
    return out >= t.thumb_out and straight


def is_call_me(hand: HandFrame, aspect: float = 16 / 9, t: RuleThresholds = RuleThresholds()) -> bool:
    pts = _points(hand, aspect)
    size = hand_size(pts)
    if size < t.min_hand_size:
        return False
    if not thumb_extended(pts, size, t):
        return False
    if finger_ratio(pts, "pinky") < t.extended_ratio:
        return False
    return all(finger_ratio(pts, f) <= t.curled_ratio for f in ("index", "middle", "ring"))


def is_heart_hands(
    a: HandFrame, b: HandFrame, aspect: float = 16 / 9, t: RuleThresholds = RuleThresholds()
) -> bool:
    pa, pb = _points(a, aspect), _points(b, aspect)
    size = (hand_size(pa) + hand_size(pb)) / 2
    if size < t.min_hand_size:
        return False
    index_gap = _dist(pa[INDEX_TIP], pb[INDEX_TIP]) / size
    thumb_gap = _dist(pa[THUMB_TIP], pb[THUMB_TIP]) / size
    if index_gap > t.heart_touch or thumb_gap > t.heart_touch:
        return False
    index_meet = (pa[INDEX_TIP] + pb[INDEX_TIP]) / 2
    thumb_meet = (pa[THUMB_TIP] + pb[THUMB_TIP]) / 2
    return _dist(index_meet, thumb_meet) / size >= t.heart_min_gap


class CustomGestures:
    """Adds custom labels to the recognizer's output."""

    def __init__(self, heart_hands_threshold: float = 0.35, thresholds: RuleThresholds | None = None) -> None:
        base = thresholds or RuleThresholds()
        self.t = RuleThresholds(**{**base.__dict__, "heart_touch": heart_hands_threshold})

    def classify(self, hands: list[HandFrame], aspect: float = 16 / 9) -> list[HandFrame]:
        """Return a new list where hands matching a custom rule carry its label.

        ``heart_hands`` is checked first and labels *both* hands involved; ``call_me``
        then applies per hand. Custom labels get score 1.0 (rules have no confidence).
        """
        out = list(hands)

        paired: set[int] = set()
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                if i in paired or j in paired:
                    continue
                if is_heart_hands(out[i], out[j], aspect, self.t):
                    out[i] = out[i].with_gesture("heart_hands", 1.0)
                    out[j] = out[j].with_gesture("heart_hands", 1.0)
                    paired.update((i, j))

        for i, h in enumerate(out):
            if i not in paired and is_call_me(h, aspect, self.t):
                out[i] = h.with_gesture("call_me", 1.0)
        return out
