"""Synthetic MediaPipe-style hand landmarks for tests.

Hands are built in "hand units" (wrist at the origin, wrist → middle MCP = 1, fingers
pointing up = −y), then rotated, scaled, placed and converted to normalized frame
coordinates (x divided by the aspect ratio, as MediaPipe's x is normalized by width).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from handexit.tracking.types import HandFrame

FIXTURES = Path(__file__).parent / "fixtures"

# MCP positions in hand units (right hand, palm facing camera, mirrored view).
_MCP = {"index": (-0.25, -0.95), "middle": (0.0, -1.0), "ring": (0.22, -0.93), "pinky": (0.42, -0.85)}
_BASE = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
_LEN = {"index": 1.0, "middle": 1.08, "ring": 1.0, "pinky": 0.78}  # segment length scale
_FAN = {"index": -0.12, "middle": 0.0, "ring": 0.1, "pinky": 0.22}  # splay (x per unit up)

ALL_FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def _finger(name: str, extended: bool) -> list[tuple[float, float, float]]:
    mx, my = _MCP[name]
    k = _LEN[name]
    if extended:
        d = np.array([_FAN[name], -1.0])
        d /= np.linalg.norm(d)
        pip = np.array([mx, my]) + d * 0.45 * k
        dip = pip + d * 0.28 * k
        tip = dip + d * 0.25 * k
        zs = (0.0, 0.0, 0.0)
    else:
        # Proximal phalanx goes up a bit, then the finger folds back toward the palm.
        pip = np.array([mx, my - 0.35 * k])
        dip = np.array([mx, my - 0.15 * k])
        tip = np.array([mx, my + 0.05 * k])
        zs = (-0.05, -0.1, -0.08)
    return [(pip[0], pip[1], zs[0]), (dip[0], dip[1], zs[1]), (tip[0], tip[1], zs[2])]


def _thumb(extended: bool) -> list[tuple[float, float, float]]:
    cmc = (-0.35, -0.25, 0.0)
    if extended:
        return [cmc, (-0.6, -0.42, 0.0), (-0.85, -0.58, 0.0), (-1.1, -0.7, 0.0)]
    return [cmc, (-0.45, -0.45, -0.03), (-0.35, -0.65, -0.06), (-0.15, -0.75, -0.08)]


def hand_units(extended: set[str] | frozenset[str]) -> np.ndarray:
    """(21, 3) landmarks in hand units for a right hand with the given fingers extended."""
    pts = np.zeros((21, 3))
    pts[1:5] = _thumb("thumb" in extended)
    for name, base in _BASE.items():
        pts[base] = (*_MCP[name], 0.0)
        pts[base + 1: base + 4] = _finger(name, name in extended)
    return pts


def place(
    units: np.ndarray,
    *,
    center: tuple[float, float] = (0.5, 0.6),
    size: float = 0.18,
    angle_deg: float = 0.0,
    mirror_x: bool = False,
    aspect: float = 16 / 9,
) -> np.ndarray:
    """Hand units → normalized landmarks. ``center`` is the wrist position (normalized),
    ``size`` the hand size in normalized-height units, ``angle_deg`` a clockwise roll."""
    pts = units.copy()
    if mirror_x:
        pts[:, 0] *= -1
    a = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    xy = pts[:, :2] @ rot.T * size
    out = np.zeros((21, 3), dtype=np.float32)
    out[:, 0] = center[0] + xy[:, 0] / aspect
    out[:, 1] = center[1] + xy[:, 1]
    out[:, 2] = pts[:, 2] * size
    return out


def make_hand(
    extended: set[str] | frozenset[str] | tuple[str, ...] = (),
    *,
    handedness: str = "Right",
    gesture: str = "none",
    score: float = 0.0,
    **place_kw: object,
) -> HandFrame:
    units = hand_units(frozenset(extended))
    place_kw.setdefault("mirror_x", handedness == "Left")
    lms = place(units, **place_kw)  # type: ignore[arg-type]
    return HandFrame(handedness=handedness, landmarks=lms, gesture=gesture, score=score)  # type: ignore[arg-type]


def make_heart(
    *, center: tuple[float, float] = (0.5, 0.5), size: float = 0.18, touch_gap: float = 0.0,
    aspect: float = 16 / 9,
) -> tuple[HandFrame, HandFrame]:
    """Two hands forming a heart around ``center``: index tips meet at the top, thumb tips
    at the bottom. ``touch_gap`` (hand units) pulls each pair of tips apart."""
    hands = []
    for side, sign in (("Right", 1.0), ("Left", -1.0)):
        world = hand_units(frozenset({"thumb", "index"}))
        world[:, 0] *= -sign            # fingers lean toward the midline
        world[:, 0] += sign * 0.9       # wrist off to one side of the heart
        world[:, 1] += 0.6              # wrist below the heart's centre
        world[8, :2] = (sign * touch_gap / 2, -0.6)   # index tip: top of the heart
        world[4, :2] = (sign * touch_gap / 2, 0.4)    # thumb tip: bottom point
        lms = place(world, center=center, size=size, aspect=aspect)
        hands.append(HandFrame(handedness=side, landmarks=lms, gesture="none", score=0.0))  # type: ignore[arg-type]
    return hands[0], hands[1]


def load_fixture(name: str) -> list[HandFrame]:
    """Load hands from ``tests/fixtures/<name>.json`` (list of {handedness, gesture, score, landmarks})."""
    data = json.loads((FIXTURES / f"{name}.json").read_text())
    return [
        HandFrame(
            handedness=h["handedness"],
            landmarks=np.asarray(h["landmarks"], dtype=np.float32),
            gesture=h.get("gesture", "none"),
            score=float(h.get("score", 0.0)),
        )
        for h in data["hands"]
    ]


# --------------------------------------------------------------------------- named poses

def _custom_units(points: dict[int, tuple[float, float]], extended: set[str]) -> np.ndarray:
    """Start from ``extended`` fingers, then move individual landmarks (hand units)."""
    pts = hand_units(frozenset(extended))
    for i, (x, y) in points.items():
        pts[i, :2] = (x, y)
    return pts


# Thumb bent so its tip sits at the index tip (ring 👌) or across the index DIP (🫰).
_OK = {1: (-0.35, -0.25), 2: (-0.55, -0.5), 3: (-0.65, -0.85), 4: (-0.6, -1.22),
       6: (-0.35, -1.35), 7: (-0.5, -1.45), 8: (-0.58, -1.3)}
_FINGER_HEART = {2: (-0.55, -0.5), 3: (-0.6, -1.0), 4: (-0.45, -1.55),
                 6: (-0.3, -1.35), 7: (-0.38, -1.6), 8: (-0.48, -1.72)}
_PINCH = {2: (-0.55, -0.5), 3: (-0.4, -1.0), 4: (-0.15, -1.4),
          6: (-0.28, -1.3), 7: (-0.2, -1.45), 8: (-0.12, -1.5),
          10: (0.0, -1.4), 11: (-0.01, -1.55), 12: (-0.02, -1.6),
          14: (0.2, -1.3), 15: (0.12, -1.45), 16: (0.06, -1.52),
          18: (0.35, -1.15), 19: (0.22, -1.35), 20: (0.1, -1.42)}
# Index leans over the middle finger so their order across the palm flips at the tips.
_CROSSED = {6: (-0.17, -1.38), 7: (-0.08, -1.65), 8: (0.03, -1.88),
            10: (-0.03, -1.45), 11: (-0.06, -1.75), 12: (-0.08, -2.0)}

# name → (hand units, MediaPipe label it would plausibly get, extra place() kwargs)
POSES: dict[str, tuple[np.ndarray, str, dict[str, object]]] = {
    # built-in gestures
    "open_palm": (hand_units(frozenset(ALL_FINGERS)), "open_palm", {}),
    "fist": (hand_units(frozenset()), "fist", {}),
    "point_up": (hand_units(frozenset({"index"})), "point_up", {}),
    "thumb_up": (hand_units(frozenset({"thumb"})), "thumb_up", {"angle_deg": 50}),
    "thumb_down": (hand_units(frozenset({"thumb"})), "thumb_down", {"angle_deg": -130}),
    "victory": (hand_units(frozenset({"index", "middle"})), "victory", {}),
    "love_you": (hand_units(frozenset({"thumb", "index", "pinky"})), "love_you", {}),
    # custom one-hand gestures (MediaPipe labels are guesses: the rules must override)
    "call_me": (hand_units(frozenset({"thumb", "pinky"})), "none", {}),
    "ok_sign": (_custom_units(_OK, {"middle", "ring", "pinky"}), "open_palm", {}),
    "rock_on": (hand_units(frozenset({"index", "pinky"})), "love_you", {}),
    "finger_heart": (_custom_units(_FINGER_HEART, set()), "none", {}),
    # Mirrored + rotated a quarter turn: index points sideways, thumb points up.
    "finger_gun": (hand_units(frozenset({"thumb", "index"})), "point_up",
                   {"angle_deg": -90, "mirror_x": True}),
    "pinch": (_custom_units(_PINCH, set()), "none", {}),
    "crossed_fingers": (_custom_units(_CROSSED, {"index", "middle"}), "victory", {}),
}
ONE_HAND_POSES = tuple(POSES)


def make_pose(name: str, *, handedness: str = "Right", gesture: str | None = None,
              **place_kw: object) -> HandFrame:
    """A hand showing pose ``name``, labelled as MediaPipe plausibly would."""
    units, label, extra = POSES[name]
    kw = {**extra, **place_kw}
    mirror = bool(kw.pop("mirror_x", False)) != (handedness == "Left")
    angle = float(kw.pop("angle_deg", 0.0))  # type: ignore[arg-type]
    if handedness == "Left":
        angle = -angle  # mirror image of the same pose
    lms = place(units, mirror_x=mirror, angle_deg=angle, **kw)  # type: ignore[arg-type]
    return HandFrame(handedness=handedness, landmarks=lms,  # type: ignore[arg-type]
                     gesture=gesture if gesture is not None else label, score=0.9)


# --------------------------------------------------------------------------- two-hand poses


def _hand(units: np.ndarray, handedness: str, label: str, **place_kw: object) -> HandFrame:
    lms = place(units, **place_kw)  # type: ignore[arg-type]
    return HandFrame(handedness=handedness, landmarks=lms, gesture=label, score=0.9)  # type: ignore[arg-type]


def _shift_to(hand: HandFrame, landmark: int, target: tuple[float, float]) -> HandFrame:
    """Translate ``hand`` so ``landmark`` lands on normalized ``target``."""
    lms = hand.landmarks.copy()
    lms[:, :2] += np.asarray(target, np.float32) - lms[landmark, :2]
    return HandFrame(hand.handedness, lms, hand.gesture, hand.score)


def make_two(name: str, *, center: tuple[float, float] = (0.5, 0.6), size: float = 0.15,
             aspect: float = 16 / 9, tilt: float = 0.0) -> tuple[HandFrame, HandFrame]:
    """(right, left) hands forming two-hand gesture ``name`` around ``center``.

    ``tilt`` rolls the whole pose (degrees, clockwise) around ``center``. Hands carry the
    one-hand label MediaPipe would plausibly give each of them on its own.
    """
    cx, cy = center
    kw = {"size": size, "aspect": aspect}
    dx = size / aspect  # one hand size, in normalized x units
    if name == "heart_hands":
        a, b = make_heart(center=center, size=size, aspect=aspect)
        r, l = a, b
    elif name == "both_palms":
        open_ = hand_units(frozenset(ALL_FINGERS))
        r = _hand(open_, "Right", "open_palm", center=(cx + 1.3 * dx, cy), **kw)
        l = _hand(open_, "Left", "open_palm", center=(cx - 1.3 * dx, cy), mirror_x=True, **kw)
    elif name == "pray":
        # Palms pressed together, seen side-on: each hand is squashed to a narrow strip.
        flat = hand_units(frozenset(ALL_FINGERS))
        flat[:, 0] *= 0.25
        r = _hand(flat, "Right", "open_palm", center=(cx + 0.08 * dx, cy), **kw)
        l = _hand(flat, "Left", "open_palm", center=(cx - 0.08 * dx, cy), mirror_x=True, **kw)
    elif name == "x_cross":
        point = hand_units(frozenset({"index"}))
        # Index fingers lean in at 45° and cross about halfway along.
        r = _hand(point, "Right", "point_up", center=(cx + 1.2 * dx, cy), angle_deg=-45, **kw)
        l = _hand(point, "Left", "point_up", center=(cx - 1.2 * dx, cy), angle_deg=45,
                  mirror_x=True, **kw)
    elif name == "time_out":
        flat = hand_units(frozenset(ALL_FINGERS))
        # Bar: right hand level, fingers pointing left, its wrist right of centre.
        r = _hand(flat, "Right", "open_palm", center=(cx + 1.0 * dx, cy - 0.9 * size),
                  angle_deg=-90, **kw)
        # Stem: left hand upright, fingertips just under the middle of the bar.
        l = _hand(flat, "Left", "open_palm", center=(cx, cy + 1.5 * size), mirror_x=True, **kw)
        bar = r.landmarks[[0, 12], :2].mean(axis=0)
        tips = l.landmarks[[8, 12], :2].mean(axis=0)
        l = _shift_to(l, 0, tuple(l.landmarks[0, :2] + (bar - tips) + (0, 0.25 * size)))
    elif name == "finger_frame":
        ell = hand_units(frozenset({"thumb", "index"}))
        # Right hand at the top-right corner: index points left, thumb points down.
        r = _hand(ell, "Right", "none", center=(cx + 1.8 * dx, cy - 0.8 * size), angle_deg=-90, **kw)
        # Left hand at the bottom-left corner: index points right, thumb points up.
        l = _hand(ell, "Left", "none", center=(cx - 1.8 * dx, cy + 0.8 * size), angle_deg=90, **kw)
    else:
        raise KeyError(name)
    if tilt:
        r, l = (_rotate_about(h, center, tilt, aspect) for h in (r, l))
    return r, l


def _rotate_about(hand: HandFrame, center: tuple[float, float], deg: float, aspect: float) -> HandFrame:
    a = np.deg2rad(deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    xy = hand.landmarks[:, :2].astype(np.float64) - center
    xy[:, 0] *= aspect
    xy = xy @ rot.T
    xy[:, 0] /= aspect
    lms = hand.landmarks.copy()
    lms[:, :2] = xy + center
    return HandFrame(hand.handedness, lms, hand.gesture, hand.score)


TWO_HAND_POSES = ("heart_hands", "both_palms", "pray", "x_cross", "time_out", "finger_frame")
