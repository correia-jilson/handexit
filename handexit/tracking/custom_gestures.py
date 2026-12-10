"""Gestures MediaPipe doesn't know, built from rules on the 21 hand landmarks.

One hand:

- ``call_me`` 🤙: thumb and pinky extended; index, middle and ring curled.
- ``ok_sign`` 👌: thumb and index tips touching; middle, ring and pinky extended.
- ``rock_on`` 🤘: index and pinky extended; middle and ring curled; thumb tucked.
- ``finger_heart`` 🫰: thumb tip crossing the index near its tip, away from the palm;
  middle, ring and pinky curled.
- ``finger_gun`` 👉: index extended roughly horizontally, thumb extended and pointing up;
  middle, ring and pinky curled.
- ``pinch`` 🤌: all five fingertips clustered together, out beyond the palm.
- ``crossed_fingers`` 🤞: index and middle extended and crossed (or tips touching);
  ring and pinky curled.

Two hands (checked first; they win over the one-hand labels of the hands involved):

- ``pray`` 🙏: palms together, fingers up, wrists and fingertips close.
- ``heart_hands`` ❤️: index tips touching and thumb tips touching.
- ``x_cross`` ✖️: two pointing index fingers crossing each other mid-finger.
- ``time_out`` T: one flat hand horizontal, the other's fingertips touching it from below.
- ``finger_frame`` 🖼: two L-shapes (thumb + index) at opposite corners of a rectangle.
- ``both_palms`` 👐: two open palms side by side, fingers up, not touching.

Every distance is divided by the hand size (wrist → middle-finger MCP), so the rules
work at any distance from the camera. Landmarks are normalized separately on x (by
width) and y (by height), so x is first scaled by the frame's aspect ratio to get
undistorted distances. Depth (z) is ignored: it's too noisy to help.

The one-hand rules are written to be mutually exclusive (see the confusion tests): each
one pins down which fingers are extended or curled, so a hand matches at most one.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, fields
from typing import Callable

import numpy as np

from handexit.tracking.types import (
    INDEX_DIP,
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_MCP,
    RING_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RING_PIP,
    RING_TIP,
    THUMB_IP,
    THUMB_MCP,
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
TIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)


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
    # ok_sign / finger_heart: thumb tip this close (hand sizes) to the index tip counts as touching.
    touch: float = 0.3
    # finger_heart: the touch point must be at least this far from the wrist (hand
    # sizes). A fist also has the thumb near the index, but tucked in against the palm.
    finger_heart_reach: float = 1.25
    # pinch: every fingertip within this radius (hand sizes) of the tips' centre ...
    pinch_radius: float = 0.3
    # ... and that centre at least this far from the wrist (rules out a fist).
    pinch_reach: float = 1.1
    # crossed_fingers: index and middle tips closer than this (hand sizes) count as
    # crossed even if their order across the palm hasn't flipped.
    crossed_touch: float = 0.15
    # finger_gun: index within this many degrees of horizontal ...
    gun_max_tilt_deg: float = 35.0
    # ... and the thumb tip at least this far (hand sizes) above the index knuckle ...
    gun_thumb_rise: float = 0.3
    # ... and at least this far (hand sizes) from the index finger itself. A finger
    # heart 🫰 also has the thumb out and the index straight, but the thumb lies on it.
    gun_thumb_gap: float = 0.45
    # heart_hands vs pray: palm centres at least this far apart (hand sizes) means
    # there's a hole between the hands (a heart); closer means palms pressed (pray).
    palms_touch: float = 0.9
    # pray: wrists and middle fingertips each closer than this (hand sizes).
    pray_touch: float = 1.0
    # "Up" / "level" for pray, both_palms and time_out: within this many degrees.
    upright_deg: float = 40.0
    # both_palms: palm centres at least this far apart (not touching) ...
    palms_min_gap: float = 1.2
    # ... at most this far apart (raised about shoulder-width apart is ~5–7 hand sizes;
    # hands at opposite edges of the frame are ~12) ...
    palms_max_gap: float = 9.0
    # ... and at most this far apart vertically (hand sizes).
    palms_max_dy: float = 1.5
    # x_cross: the crossing point must lie in this part of each finger (MCP=0 → tip=1),
    # so fingertips merely touching (e.g. heart hands) don't count.
    cross_span: tuple[float, float] = (0.2, 0.95)
    # x_cross: the fingers meet at least this steeply (degrees); two fingers pointing
    # straight at each other (e.g. two finger guns) aren't an X.
    cross_min_angle: float = 35.0
    # time_out: the upright hand's fingertips within this distance (hand sizes) of the
    # flat hand, along this stretch of it (wrist=0 → middle fingertip=1).
    tee_touch: float = 0.6
    tee_span: tuple[float, float] = (0.15, 0.95)
    # finger_frame: angle between each hand's thumb and index (degrees) ...
    frame_angle: tuple[float, float] = (45.0, 135.0)
    # ... and the two corners at least this far apart (hand sizes).
    frame_min_diag: float = 1.5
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


class _Hand:
    """Precomputed measurements for the one-hand rules."""

    def __init__(self, hand: HandFrame, aspect: float, t: RuleThresholds) -> None:
        self.t = t
        self.pts = _points(hand, aspect)
        self.size = hand_size(self.pts)
        self.valid = self.size >= t.min_hand_size
        if self.valid:
            self.ratio = {f: finger_ratio(self.pts, f) for f in FINGERS}
            self.thumb_out = thumb_extended(self.pts, self.size, t)

    def extended(self, *fingers: str) -> bool:
        return all(self.ratio[f] >= self.t.extended_ratio for f in fingers)

    def curled(self, *fingers: str) -> bool:
        return all(self.ratio[f] <= self.t.curled_ratio for f in fingers)

    def d(self, a: int | np.ndarray, b: int | np.ndarray) -> float:
        """Distance in hand sizes between two landmarks (indices) or points."""
        pa = self.pts[a] if isinstance(a, int) else a
        pb = self.pts[b] if isinstance(b, int) else b
        return _dist(pa, pb) / self.size


def _segment_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(ab @ ab)
    k = 0.0 if denom < 1e-12 else float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
    return _dist(p, a + k * ab)


def _thumb_touch(h: _Hand) -> float:
    """Distance (hand sizes) from the thumb tip to the index's last segment (DIP–tip)."""
    return _segment_dist(h.pts[THUMB_TIP], h.pts[INDEX_DIP], h.pts[INDEX_TIP]) / h.size


def _thumb_to_index(h: _Hand) -> float:
    """Distance (hand sizes) from the thumb tip to the whole index finger (PIP–tip)."""
    p = h.pts[THUMB_TIP]
    return min(_segment_dist(p, h.pts[INDEX_PIP], h.pts[INDEX_DIP]),
               _segment_dist(p, h.pts[INDEX_DIP], h.pts[INDEX_TIP])) / h.size


def _call_me(h: _Hand) -> bool:
    return h.thumb_out and h.extended("pinky") and h.curled("index", "middle", "ring")


def _ok_sign(h: _Hand) -> bool:
    return h.extended("middle", "ring", "pinky") and h.d(THUMB_TIP, INDEX_TIP) <= h.t.touch


def _rock_on(h: _Hand) -> bool:
    return not h.thumb_out and h.extended("index", "pinky") and h.curled("middle", "ring")


def _finger_heart(h: _Hand) -> bool:
    if not h.curled("middle", "ring", "pinky"):
        return False
    if _thumb_touch(h) > h.t.touch:
        return False
    touch_point = (h.pts[THUMB_TIP] + h.pts[INDEX_TIP]) / 2
    return h.d(WRIST, touch_point) >= h.t.finger_heart_reach


def _finger_gun(h: _Hand) -> bool:
    if not (h.thumb_out and h.extended("index") and h.curled("middle", "ring", "pinky")):
        return False
    dx, dy = h.pts[INDEX_TIP] - h.pts[INDEX_MCP]
    tilt = np.degrees(np.arctan2(abs(dy), abs(dx)))
    if tilt > h.t.gun_max_tilt_deg:
        return False
    rise = (h.pts[INDEX_MCP][1] - h.pts[THUMB_TIP][1]) / h.size  # y grows downward
    return rise >= h.t.gun_thumb_rise and _thumb_to_index(h) >= h.t.gun_thumb_gap


def _pinch(h: _Hand) -> bool:
    tips = h.pts[list(TIPS)]
    centre = tips.mean(axis=0)
    radius = max(_dist(p, centre) for p in tips) / h.size
    return radius <= h.t.pinch_radius and h.d(WRIST, centre) >= h.t.pinch_reach


def _crossed_fingers(h: _Hand) -> bool:
    if not (h.extended("index", "middle") and h.curled("ring", "pinky")):
        return False
    # Order of index vs middle across the palm (index MCP → pinky MCP axis): crossing
    # flips it between the knuckles and the tips.
    across = h.pts[PINKY_MCP] - h.pts[INDEX_MCP]
    knuckles = float((h.pts[INDEX_MCP] - h.pts[MIDDLE_MCP]) @ across)
    tips = float((h.pts[INDEX_TIP] - h.pts[MIDDLE_TIP]) @ across)
    return knuckles * tips < 0 or h.d(INDEX_TIP, MIDDLE_TIP) <= h.t.crossed_touch


# Checked in order; the rules are mutually exclusive, so the order only matters as a
# tie-break if thresholds are tuned so far that two overlap.
ONE_HAND_RULES: dict[str, Callable[[_Hand], bool]] = {
    "pinch": _pinch,
    "ok_sign": _ok_sign,
    "finger_heart": _finger_heart,
    "crossed_fingers": _crossed_fingers,
    "rock_on": _rock_on,
    "finger_gun": _finger_gun,
    "call_me": _call_me,
}
ONE_HAND_GESTURES = frozenset(ONE_HAND_RULES)


def one_hand_gesture(hand: HandFrame, aspect: float = 16 / 9,
                     t: RuleThresholds = RuleThresholds()) -> str | None:
    """The custom one-hand gesture ``hand`` shows, or None."""
    h = _Hand(hand, aspect, t)
    if not h.valid:
        return None
    for name, rule in ONE_HAND_RULES.items():
        if rule(h):
            return name
    return None


def _one(name: str) -> Callable[..., bool]:
    rule = ONE_HAND_RULES[name]

    def check(hand: HandFrame, aspect: float = 16 / 9, t: RuleThresholds = RuleThresholds()) -> bool:
        h = _Hand(hand, aspect, t)
        return h.valid and rule(h)

    check.__name__ = f"is_{name}"
    return check


is_call_me = _one("call_me")
is_ok_sign = _one("ok_sign")
is_rock_on = _one("rock_on")
is_finger_heart = _one("finger_heart")
is_finger_gun = _one("finger_gun")
is_pinch = _one("pinch")
is_crossed_fingers = _one("crossed_fingers")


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
    if _dist(index_meet, thumb_meet) / size < t.heart_min_gap:
        return False
    # Palms pressed together (🙏) also have index and thumb tips touching: a heart
    # needs the hole between the hands.
    return _dist(_palm_xy(pa), _palm_xy(pb)) / size >= t.palms_touch


def _palm_xy(pts: np.ndarray) -> np.ndarray:
    return pts[[WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]].mean(axis=0)


# --------------------------------------------------------------------------- two hands


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v * 0.0


def _angle_from(v: np.ndarray, ref: tuple[float, float]) -> float:
    """Angle in degrees between vector ``v`` and direction ``ref``."""
    c = float(np.clip(_unit(v) @ np.array(ref), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def _pointing(h: _Hand) -> np.ndarray:
    """Direction the hand points: wrist → middle fingertip."""
    return h.pts[MIDDLE_TIP] - h.pts[WRIST]


def _upright(h: _Hand) -> bool:
    return _angle_from(_pointing(h), (0.0, -1.0)) <= h.t.upright_deg  # −y is up


def _level(h: _Hand) -> bool:
    a = _angle_from(_pointing(h), (1.0, 0.0))
    return min(a, 180.0 - a) <= h.t.upright_deg


def _flat(h: _Hand) -> bool:
    return h.extended("index", "middle", "ring", "pinky")


def _open_palm(h: _Hand) -> bool:
    return _flat(h) and h.thumb_out


def _palm_centre(h: _Hand) -> np.ndarray:
    return h.pts[[WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]].mean(axis=0)


def _pair(a: HandFrame, b: HandFrame, aspect: float, t: RuleThresholds) -> tuple[_Hand, _Hand, float] | None:
    ha, hb = _Hand(a, aspect, t), _Hand(b, aspect, t)
    if not (ha.valid and hb.valid):
        return None
    return ha, hb, (ha.size + hb.size) / 2


def _segment_param(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> tuple[float, float] | None:
    """Where segments p0→p1 and q0→q1 cross, as fractions along each; None if parallel."""
    r, s = p1 - p0, q1 - q0
    denom = r[0] * s[1] - r[1] * s[0]
    if abs(denom) < 1e-12:
        return None
    d = q0 - p0
    return (d[0] * s[1] - d[1] * s[0]) / denom, (d[0] * r[1] - d[1] * r[0]) / denom


def is_pray(a: HandFrame, b: HandFrame, aspect: float = 16 / 9, t: RuleThresholds = RuleThresholds()) -> bool:
    pair = _pair(a, b, aspect, t)
    if pair is None:
        return False
    ha, hb, size = pair
    if not all(h.extended("middle") and _upright(h) for h in (ha, hb)):
        return False
    return (_dist(_palm_centre(ha), _palm_centre(hb)) / size < t.palms_touch
            and _dist(ha.pts[WRIST], hb.pts[WRIST]) / size <= t.pray_touch
            and _dist(ha.pts[MIDDLE_TIP], hb.pts[MIDDLE_TIP]) / size <= t.pray_touch)


def is_both_palms(a: HandFrame, b: HandFrame, aspect: float = 16 / 9, t: RuleThresholds = RuleThresholds()) -> bool:
    pair = _pair(a, b, aspect, t)
    if pair is None:
        return False
    ha, hb, size = pair
    if not all(_open_palm(h) and _upright(h) for h in (ha, hb)):
        return False
    gap = _palm_centre(ha) - _palm_centre(hb)
    return (t.palms_min_gap <= float(np.linalg.norm(gap)) / size <= t.palms_max_gap
            and abs(gap[1]) / size <= t.palms_max_dy)


def is_x_cross(a: HandFrame, b: HandFrame, aspect: float = 16 / 9, t: RuleThresholds = RuleThresholds()) -> bool:
    pair = _pair(a, b, aspect, t)
    if pair is None:
        return False
    ha, hb, _ = pair
    if not all(h.extended("index") and h.curled("middle", "ring", "pinky") for h in (ha, hb)):
        return False
    da = ha.pts[INDEX_TIP] - ha.pts[INDEX_MCP]
    db = hb.pts[INDEX_TIP] - hb.pts[INDEX_MCP]
    ang = _angle_from(da, tuple(_unit(db)))  # type: ignore[arg-type]
    if min(ang, 180.0 - ang) < t.cross_min_angle:
        return False
    hit = _segment_param(ha.pts[INDEX_MCP], ha.pts[INDEX_TIP], hb.pts[INDEX_MCP], hb.pts[INDEX_TIP])
    lo, hi = t.cross_span
    return hit is not None and lo <= hit[0] <= hi and lo <= hit[1] <= hi


def _tee(bar: _Hand, stem: _Hand, size: float, t: RuleThresholds) -> bool:
    if not (_flat(bar) and _level(bar) and _flat(stem) and _upright(stem)):
        return False
    tips = (stem.pts[INDEX_TIP] + stem.pts[MIDDLE_TIP]) / 2
    a, b = bar.pts[WRIST], bar.pts[MIDDLE_TIP]
    ab = b - a
    k = float((tips - a) @ ab / max(1e-12, float(ab @ ab)))
    if not t.tee_span[0] <= k <= t.tee_span[1]:
        return False
    if _dist(tips, a + k * ab) / size > t.tee_touch:
        return False
    # The stem comes from below: its wrist is well under the bar.
    return stem.pts[WRIST][1] > (a + k * ab)[1] + size


def is_time_out(a: HandFrame, b: HandFrame, aspect: float = 16 / 9, t: RuleThresholds = RuleThresholds()) -> bool:
    pair = _pair(a, b, aspect, t)
    if pair is None:
        return False
    ha, hb, size = pair
    return _tee(ha, hb, size, t) or _tee(hb, ha, size, t)


def is_finger_frame(a: HandFrame, b: HandFrame, aspect: float = 16 / 9,
                    t: RuleThresholds = RuleThresholds()) -> bool:
    pair = _pair(a, b, aspect, t)
    if pair is None:
        return False
    ha, hb, size = pair
    dirs = []
    for h in (ha, hb):
        if not (h.thumb_out and h.extended("index") and h.curled("middle", "ring", "pinky")):
            return False
        idx = _unit(h.pts[INDEX_TIP] - h.pts[INDEX_MCP])
        thb = _unit(h.pts[THUMB_TIP] - h.pts[THUMB_MCP])
        if not t.frame_angle[0] <= _angle_from(idx, tuple(thb)) <= t.frame_angle[1]:  # type: ignore[arg-type]
            return False
        dirs.append((idx, thb))
    diag = hb.pts[INDEX_MCP] - ha.pts[INDEX_MCP]
    if float(np.linalg.norm(diag)) / size < t.frame_min_diag:
        return False
    (ia, ta), (ib, tb) = dirs
    # Each hand's thumb and index point into the rectangle (towards the other corner),
    # and the two index fingers point roughly opposite ways.
    return (ia @ diag > 0 and ta @ diag > 0 and ib @ -diag > 0 and tb @ -diag > 0
            and float(ia @ ib) < -0.5)


# Checked in order. pray comes before heart_hands: palms pressed together also have
# index tips and thumb tips touching.
TWO_HAND_RULES: dict[str, Callable[[HandFrame, HandFrame, float, RuleThresholds], bool]] = {
    "pray": is_pray,
    "heart_hands": is_heart_hands,
    "x_cross": is_x_cross,
    "time_out": is_time_out,
    "finger_frame": is_finger_frame,
    "both_palms": is_both_palms,
}


TWO_HAND_GESTURES = frozenset(TWO_HAND_RULES)


class CustomGestures:
    """Adds custom labels to the recognizer's output."""

    def __init__(self, heart_hands_threshold: float = 0.35, thresholds: RuleThresholds | None = None) -> None:
        base = thresholds or RuleThresholds()
        values = {f.name: getattr(base, f.name) for f in fields(base)}
        self.t = RuleThresholds(**{**values, "heart_touch": heart_hands_threshold})

    def classify(self, hands: list[HandFrame], aspect: float = 16 / 9) -> list[HandFrame]:
        """Return a new list where hands matching a custom rule carry its label.

        Two-hand gestures are checked first and label *both* hands involved; those hands
        are then skipped by the one-hand rules, so a two-hand gesture always wins. A
        matching custom rule overrides MediaPipe's built-in label. Custom labels get
        score 1.0 (rules have no confidence).
        """
        out = list(hands)

        paired: set[int] = set()
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                if i in paired or j in paired:
                    continue
                for name, rule in TWO_HAND_RULES.items():
                    if rule(out[i], out[j], aspect, self.t):
                        out[i] = out[i].with_gesture(name, 1.0)
                        out[j] = out[j].with_gesture(name, 1.0)
                        paired.update((i, j))
                        break

        for i, h in enumerate(out):
            if i in paired:
                continue
            name = one_hand_gesture(h, aspect, self.t)
            if name is not None:
                out[i] = h.with_gesture(name, 1.0)
        return out
