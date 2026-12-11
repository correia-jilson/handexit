"""Motion gestures from a short history of each hand (pure logic, no I/O).

- ``wave`` 👋: an open hand changing horizontal direction ≥ 3 times within 1.5 s.
- ``swipe_left`` / ``swipe_right``: an open hand moving > 30% of the frame width
  within 400 ms (left/right as seen in the mirrored preview).
- ``fist_burst`` 💥: a fist that opens into an open palm within 600 ms.
- ``air_circle``: the index fingertip of a pointing hand drawing one roughly
  circular loop within 2 s.

Positions are measured in *frame-width units*: x as normalized, y divided by the
aspect ratio, so a circle in the air is round in these units and "30% of the frame
width" is 0.3 in any direction.

Hand shapes come from the MediaPipe label when it is one of open_palm / fist /
point_up, and otherwise from the landmarks (finger straightness, see
:func:`hand_shape`): a moving hand is often blurred enough that MediaPipe's label
drops to "none" while its landmarks are still good.

After a motion gesture fires, its hand's history is cleared so the same movement
can't fire twice, and the static gestures it passes through (an open palm while
waving, …) are reported in :attr:`MotionHit.suppress` so the engine doesn't also
treat them as held gestures.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from handexit.tracking.custom_gestures import FINGERS, finger_ratio, hand_size
from handexit.tracking.types import (
    INDEX_MCP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_TIP,
    PINKY_MCP,
    PINKY_TIP,
    RING_MCP,
    RING_TIP,
    WRIST,
    HandFrame,
)

Point = tuple[float, float]

MOTION_GESTURES = frozenset({"wave", "swipe_left", "swipe_right", "fist_burst", "air_circle"})

# Static gestures each motion gesture passes through: they mustn't fire as holds.
SUPPRESSES: dict[str, frozenset[str]] = {
    "wave": frozenset({"open_palm"}),
    "swipe_left": frozenset({"open_palm"}),
    "swipe_right": frozenset({"open_palm"}),
    "fist_burst": frozenset({"fist", "open_palm"}),
    "air_circle": frozenset({"point_up"}),
}


@dataclass(frozen=True)
class MotionSettings:
    history_ms: int = 2000
    lost_ms: int = 300           # forget a hand not seen for this long
    # wave
    wave_ms: int = 1500
    wave_reversals: int = 3
    wave_amplitude: float = 0.04  # min swing (frame widths) for a direction change
    # swipe
    swipe_ms: int = 400
    swipe_distance: float = 0.30
    swipe_rest_ms: int = 700   # ignore the hand's return stroke after a swipe
    # fist_burst
    burst_ms: int = 600          # last fist frame → first open frame
    burst_fire_ms: int = 400     # fire within this long of the hand opening (no late bursts)
    burst_min_fist_frames: int = 3
    # air_circle
    circle_ms: int = 2000
    circle_min_radius: float = 0.025   # frame widths: smaller is jitter
    circle_max_spread: float = 0.45    # radius std / mean: how round it must be
    circle_min_turn: float = 0.85      # fraction of a full turn
    circle_min_samples: int = 10
    # share of samples in a window that must carry the right label (tracking flickers)
    label_ratio: float = 0.6
    # landmark shape thresholds (|wrist→tip| / |wrist→PIP|)
    straight_ratio: float = 1.15
    bent_ratio: float = 1.0


SHAPE_LABELS = {"open_palm": "open", "fist": "fist", "point_up": "point"}


def hand_shape(lms: np.ndarray, aspect: float, s: MotionSettings | None = None) -> str:
    """'open', 'fist', 'point' or 'other' from finger straightness alone (any rotation)."""
    s = s or MotionSettings()
    pts = lms[:, :2].astype(np.float64) * np.array([aspect, 1.0])
    if hand_size(pts) < 1e-3:
        return "other"
    r = {f: finger_ratio(pts, f) for f in FINGERS}
    straight = {f for f, v in r.items() if v >= s.straight_ratio}
    bent = {f for f, v in r.items() if v <= s.bent_ratio}
    if len(straight) >= 3 and not bent:
        return "open"
    if len(bent) == 4:
        return "fist"
    if "index" in straight and {"middle", "ring", "pinky"} <= bent:
        return "point"
    return "other"


@dataclass(frozen=True)
class Sample:
    t: int
    wrist: Point    # frame-width units
    palm: Point     # normalized (for effect placement)
    tip: Point      # index fingertip, frame-width units
    gesture: str
    kind: str = "other"           # open | fist | point | other (label, else landmarks)
    fingers: Point = (0.0, 0.0)   # mean of the four fingertips, frame-width units


@dataclass(frozen=True)
class MotionHit:
    gesture: str
    position: Point | None   # normalized frame position for the effect
    hand: str
    suppress: frozenset[str] = field(default_factory=frozenset)


class SwingCounter:
    """Counts direction reversals of a 1-D signal, ignoring swings under ``amplitude``."""

    def __init__(self, amplitude: float) -> None:
        self.amplitude = amplitude
        self.reset()

    def reset(self) -> None:
        self.reversals = 0
        self._dir = 0                 # +1 rising, −1 falling, 0 unknown
        self._extreme: float | None = None
        self._start: float | None = None

    def push(self, x: float) -> int:
        if self._extreme is None:
            self._extreme = self._start = x
            return self.reversals
        if self._dir == 0:
            assert self._start is not None
            if abs(x - self._start) >= self.amplitude:
                self._dir = 1 if x > self._start else -1
                self._extreme = x
            return self.reversals
        if (x - self._extreme) * self._dir > 0:
            self._extreme = x                     # still going the same way
        elif abs(x - self._extreme) >= self.amplitude:
            self.reversals += 1                   # turned back far enough
            self._dir = -self._dir
            self._extreme = x
        return self.reversals


def count_reversals(xs: list[float], amplitude: float) -> int:
    c = SwingCounter(amplitude)
    for x in xs:
        c.push(x)
    return c.reversals


def _share(samples: list[Sample], kind: str) -> float:
    return sum(s.kind == kind for s in samples) / len(samples) if samples else 0.0


class MotionTracker:
    def __init__(self, settings: MotionSettings | None = None, aspect: float = 16 / 9) -> None:
        self.s = settings or MotionSettings()
        self.aspect = aspect
        self.history: dict[str, deque[Sample]] = {}
        self._last_seen: dict[str, int] = {}
        self._last_swipe: dict[str, int] = {}

    # ------------------------------------------------------------------ input

    def _key(self, hand: HandFrame, seen: set[str]) -> str:
        key = hand.handedness
        n = 2
        while key in seen:  # two hands with the same label (rare): keep them apart
            key = f"{hand.handedness}{n}"
            n += 1
        seen.add(key)
        return key

    def _sample(self, hand: HandFrame, now_ms: int) -> Sample:
        lms = hand.landmarks
        w = (float(lms[WRIST, 0]), float(lms[WRIST, 1]) / self.aspect)
        tip = (float(lms[INDEX_TIP, 0]), float(lms[INDEX_TIP, 1]) / self.aspect)
        palm = lms[[WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP], :2].mean(axis=0)
        f = lms[[INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP], :2].mean(axis=0)
        fingers = (float(f[0]), float(f[1]) / self.aspect)
        kind = SHAPE_LABELS.get(hand.gesture) or hand_shape(lms, self.aspect, self.s)
        return Sample(now_ms, w, (float(palm[0]), float(palm[1])), tip, hand.gesture, kind, fingers)

    def update(self, hands: list[HandFrame], now_ms: int) -> list[MotionHit]:
        seen: set[str] = set()
        for hand in hands:
            key = self._key(hand, seen)
            hist = self.history.setdefault(key, deque())
            hist.append(self._sample(hand, now_ms))
            self._last_seen[key] = now_ms
        for key in list(self.history):
            if now_ms - self._last_seen.get(key, now_ms) > self.s.lost_ms:
                del self.history[key]  # hand gone: its motion is over
                continue
            hist = self.history[key]
            while hist and now_ms - hist[0].t > self.s.history_ms:
                hist.popleft()

        hits: list[MotionHit] = []
        for key in seen:
            hit = self._detect(key, now_ms)
            if hit is not None:
                hits.append(hit)
                self.history[key].clear()  # a movement fires once
                if hit.gesture.startswith("swipe"):
                    self._last_swipe[key] = now_ms
        return hits

    def clear(self) -> None:
        self.history.clear()
        self._last_seen.clear()
        self._last_swipe.clear()

    # ------------------------------------------------------------------ detectors

    def _window(self, key: str, now_ms: int, ms: int) -> list[Sample]:
        return [s for s in self.history.get(key, ()) if now_ms - s.t <= ms]

    def _detect(self, key: str, now_ms: int) -> MotionHit | None:
        for name, detector in (("fist_burst", self._fist_burst), ("swipe", self._swipe),
                               ("wave", self._wave), ("air_circle", self._air_circle)):
            result = detector(key, now_ms)
            if result is not None:
                gesture, pos = result
                return MotionHit(gesture, pos, key, SUPPRESSES[gesture])
        return None

    def _fist_burst(self, key: str, now_ms: int) -> tuple[str, Point | None] | None:
        hist = list(self.history.get(key, ()))
        if len(hist) < 2 or hist[-1].kind != "open" or hist[-2].kind != "open":
            return None
        last_fist = max((i for i, smp in enumerate(hist) if smp.kind == "fist"), default=None)
        if last_fist is None:
            return None
        end = hist[last_fist].t
        # A real fist (several frames in the second before it opened), not a flicker.
        n_fist = sum(smp.kind == "fist" and end - smp.t <= 1000 for smp in hist)
        if n_fist < self.s.burst_min_fist_frames:
            return None
        # Opened quickly: the first open frame after the fist came within burst_ms.
        opened = next((smp for smp in hist[last_fist + 1:] if smp.kind == "open"), None)
        if opened is None or opened.t - end > self.s.burst_ms:
            return None
        if now_ms - opened.t > self.s.burst_fire_ms:
            return None
        return "fist_burst", hist[-1].palm

    def _swipe(self, key: str, now_ms: int) -> tuple[str, Point | None] | None:
        last = self._last_swipe.get(key)
        if last is not None and now_ms - last < self.s.swipe_rest_ms:
            return None  # bringing the hand back after a swipe isn't a swipe the other way
        win = self._window(key, now_ms, self.s.swipe_ms)
        if len(win) < 3 or _share(win, "open") < 0.6:
            return None
        now = win[-1].wrist
        for s in win[:-1]:
            dx = now[0] - s.wrist[0]
            dy = now[1] - s.wrist[1]
            if abs(dx) > self.s.swipe_distance and abs(dx) > 2 * abs(dy):
                return ("swipe_right" if dx > 0 else "swipe_left"), win[-1].palm
        return None

    def _wave(self, key: str, now_ms: int) -> tuple[str, Point | None] | None:
        win = self._window(key, now_ms, self.s.wave_ms)
        if len(win) < 6 or _share(win, "open") < self.s.label_ratio:
            return None
        wrist_xs = [s.wrist[0] for s in win]
        if max(wrist_xs) - min(wrist_xs) > self.s.swipe_distance:
            return None  # big sweeping moves are swipes (and their return strokes), not a wave
        # Fingertips: a wave often pivots at the wrist, so the wrist barely moves.
        xs = [s.fingers[0] for s in win if s.kind == "open"]
        if count_reversals(xs, self.s.wave_amplitude) >= self.s.wave_reversals:
            return "wave", win[-1].palm
        return None

    def _air_circle(self, key: str, now_ms: int) -> tuple[str, Point | None] | None:
        win = self._window(key, now_ms, self.s.circle_ms)
        if len(win) < self.s.circle_min_samples or _share(win, "point") < self.s.label_ratio:
            return None
        pts = np.array([s.tip for s in win if s.kind == "point"])
        if len(pts) < self.s.circle_min_samples:
            return None
        # The loop may have started anywhere in the window: try later and later starts.
        for start in range(0, len(pts) - self.s.circle_min_samples + 1, 2):
            if is_loop(pts[start:], self.s):
                return "air_circle", None
        return None


def is_loop(pts: np.ndarray, s: MotionSettings) -> bool:
    """Do (N, 2) points trace roughly one circle (in any direction)?"""
    centre = pts.mean(axis=0)
    d = pts - centre
    r = np.hypot(d[:, 0], d[:, 1])
    mean_r = float(r.mean())
    if mean_r < s.circle_min_radius or float(r.std()) / mean_r > s.circle_max_spread:
        return False
    ang = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    turn = abs(float(ang[-1] - ang[0])) / (2 * math.pi)
    # Mostly one-directional: the angle shouldn't wander back and forth.
    steps = np.diff(ang)
    one_way = abs(float(steps.sum())) >= 0.8 * float(np.abs(steps).sum())
    return turn >= s.circle_min_turn and one_way
