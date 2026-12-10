"""Gesture engine: smoothing, hold timers, cooldowns, confirm countdowns and pause.

Pure logic, no I/O: ``update(hands, now_ms) -> list[Event]``. Feed it the recognizer's
hands every frame with a monotonic millisecond clock; it decides when bindings trigger.

Per binding:

    IDLE ──present & not cooling──▶ HOLDING ──hold_ms──▶ (confirm_ms? CONFIRMING) ──▶ Triggered
      ▲                               │ released                 │ fist / hands left / pause
      │                               ▼                          ▼
      └──────── released ◀──── LATCHED (after trigger)        Cancelled

- **Smoothing:** a gesture is *present* only if it appears in ≥ ``ratio`` of the last
  ``window`` frames, which rejects flicker.
- **Latch:** after triggering, a binding re-arms only once its gesture is released, so
  holding a gesture doesn't fire it again every cooldown.
- **Countdown:** while a confirm countdown runs, every other binding is suspended. A
  smoothed ``fist`` or all hands leaving the frame cancels it; the fist is then latched
  so it doesn't also fire its own binding.
- **Pause:** bindings whose action is ``toggle_pause`` keep working while paused; all
  others are idle. :meth:`GestureEngine.toggle_pause` does the same from a key/hotkey.
"""

from __future__ import annotations

import enum
import math
from collections import Counter, deque
from dataclasses import dataclass
from typing import Iterable, Union

from handexit.config import Binding
from handexit.tracking.types import WRIST, HandFrame

Point = tuple[float, float]  # normalized (x, y)

CANCEL_GESTURE = "fist"
PAUSE_ACTION = "toggle_pause"


# --------------------------------------------------------------------------- events


@dataclass(frozen=True)
class GestureStarted:
    gesture: str
    at_ms: int


@dataclass(frozen=True)
class HoldProgress:
    gesture: str
    progress: float  # 0..1
    position: Point | None


@dataclass(frozen=True)
class CountdownStarted:
    gesture: str
    total_ms: int


@dataclass(frozen=True)
class CountdownProgress:
    gesture: str
    remaining_ms: int
    total_ms: int


@dataclass(frozen=True)
class Triggered:
    binding: Binding
    position: Point | None
    at_ms: int

    @property
    def gesture(self) -> str:
        return self.binding.gesture


class CancelReason(str, enum.Enum):
    RELEASED = "released"      # gesture let go during the hold
    FIST = "fist"              # cancel gesture during a countdown
    HANDS_LEFT = "hands_left"  # all hands out of frame during a countdown
    PAUSED = "paused"          # engine paused mid-hold or mid-countdown
    PREEMPTED = "preempted"    # another binding's countdown started


@dataclass(frozen=True)
class Cancelled:
    gesture: str
    reason: CancelReason
    during_countdown: bool = False


@dataclass(frozen=True)
class PauseToggled:
    paused: bool
    source: str  # "gesture", "key", "hotkey", …


Event = Union[GestureStarted, HoldProgress, CountdownStarted, CountdownProgress, Triggered,
              Cancelled, PauseToggled]


# --------------------------------------------------------------------------- state views (for the HUD)


@dataclass(frozen=True)
class HoldView:
    gesture: str
    progress: float
    position: Point | None


@dataclass(frozen=True)
class CountdownView:
    gesture: str
    label: str
    remaining_ms: int
    total_ms: int
    position: Point | None

    @property
    def seconds_left(self) -> int:
        return max(1, math.ceil(self.remaining_ms / 1000))


@dataclass(frozen=True)
class EngineState:
    paused: bool
    holds: tuple[HoldView, ...] = ()
    countdown: CountdownView | None = None


# --------------------------------------------------------------------------- smoothing


class PresenceSmoother:
    """Sliding window over the last ``window`` frames of detected gestures."""

    def __init__(self, window: int = 8, ratio: float = 0.7) -> None:
        if window < 1 or not 0 < ratio <= 1:
            raise ValueError("window must be ≥ 1 and ratio in (0, 1]")
        self.window = window
        self.needed = max(1, math.ceil(ratio * window - 1e-9))
        self._frames: deque[tuple[frozenset[str], bool]] = deque()
        self._counts: Counter[str] = Counter()
        self._no_hand_frames = 0

    def push(self, gestures: Iterable[str], any_hand: bool) -> None:
        g = frozenset(gestures)
        self._frames.append((g, any_hand))
        self._counts.update(g)
        self._no_hand_frames += not any_hand
        if len(self._frames) > self.window:
            old, old_hand = self._frames.popleft()
            self._counts.subtract(old)
            self._no_hand_frames -= not old_hand

    def present(self, gesture: str) -> bool:
        return self._counts[gesture] >= self.needed

    def hands_gone(self) -> bool:
        return self._no_hand_frames >= self.needed

    def clear(self) -> None:
        self._frames.clear()
        self._counts.clear()
        self._no_hand_frames = 0


# --------------------------------------------------------------------------- engine


class Phase(enum.Enum):
    IDLE = "idle"
    HOLDING = "holding"
    CONFIRMING = "confirming"
    LATCHED = "latched"


@dataclass
class _Track:
    binding: Binding
    phase: Phase = Phase.IDLE
    start_ms: int = 0
    progress: float = 0.0
    last_trigger_ms: int | None = None

    def cooling(self, now_ms: int) -> bool:
        return (self.last_trigger_ms is not None
                and now_ms - self.last_trigger_ms < self.binding.cooldown_ms)


def hand_positions(hands: list[HandFrame]) -> dict[str, Point]:
    """Gesture → normalized wrist position (mean over the hands showing it)."""
    acc: dict[str, list[Point]] = {}
    for h in hands:
        if h.gesture != "none":
            acc.setdefault(h.gesture, []).append((float(h.landmarks[WRIST, 0]),
                                                  float(h.landmarks[WRIST, 1])))
    return {g: (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
            for g, pts in acc.items()}


class GestureEngine:
    def __init__(self, bindings: list[Binding], window: int = 8, ratio: float = 0.7) -> None:
        self.tracks: dict[str, _Track] = {b.gesture: _Track(b) for b in bindings}
        self.smoother = PresenceSmoother(window, ratio)
        self.paused = False
        self._countdown: _Track | None = None
        self._cd_elapsed = 0
        self._positions: dict[str, Point] = {}

    # ------------------------------------------------------------------ public API

    def update(self, hands: list[HandFrame], now_ms: int) -> list[Event]:
        current = hand_positions(hands)
        self._positions.update(current)
        self.smoother.push(current.keys(), bool(hands))

        events: list[Event] = []
        if self._countdown is not None:
            # Everything else is suspended while confirming; when the countdown ends
            # (triggered or cancelled), normal tracking resumes on the next frame.
            self._update_countdown(now_ms, events)
            return events

        for track in self.tracks.values():
            self._update_track(track, now_ms, events)
            if self._countdown is not None:
                self._preempt_others(self._countdown, events)
                break
        return events

    def toggle_pause(self, source: str = "key") -> list[Event]:
        """Flip the global pause (from a key or hotkey). Cancels holds and countdowns."""
        events: list[Event] = []
        self._set_paused(not self.paused, source, events)
        return events

    def state(self) -> EngineState:
        holds = tuple(
            HoldView(t.binding.gesture, t.progress, self._positions.get(t.binding.gesture))
            for t in self.tracks.values() if t.phase is Phase.HOLDING
        )
        cd = None
        if self._countdown is not None:
            t = self._countdown
            b = t.binding
            cd = CountdownView(
                gesture=b.gesture,
                label=b.action or b.effect or b.gesture,
                remaining_ms=max(0, b.confirm_ms - self._cd_elapsed),
                total_ms=b.confirm_ms,
                position=self._positions.get(b.gesture),
            )
        return EngineState(paused=self.paused, holds=holds, countdown=cd)

    # ------------------------------------------------------------------ internals

    def _update_track(self, track: _Track, now_ms: int, events: list[Event]) -> None:
        b = track.binding
        present = self.smoother.present(b.gesture)

        if self.paused and b.action != PAUSE_ACTION:
            if track.phase is Phase.HOLDING:
                events.append(Cancelled(b.gesture, CancelReason.PAUSED))
            if track.phase is not Phase.LATCHED or not present:
                track.phase = Phase.IDLE
            track.progress = 0.0
            return

        if track.phase is Phase.LATCHED:
            if not present:
                track.phase = Phase.IDLE
            return

        if track.phase is Phase.IDLE:
            if not present or track.cooling(now_ms):
                return
            track.phase = Phase.HOLDING
            track.start_ms = now_ms
            track.progress = 0.0
            events.append(GestureStarted(b.gesture, now_ms))

        # HOLDING
        if not present:
            track.phase = Phase.IDLE
            track.progress = 0.0
            events.append(Cancelled(b.gesture, CancelReason.RELEASED))
            return
        elapsed = now_ms - track.start_ms
        track.progress = 1.0 if b.hold_ms <= 0 else min(1.0, elapsed / b.hold_ms)
        if track.progress < 1.0:
            events.append(HoldProgress(b.gesture, track.progress, self._positions.get(b.gesture)))
            return

        events.append(HoldProgress(b.gesture, 1.0, self._positions.get(b.gesture)))
        track.progress = 0.0
        if b.confirm_ms > 0:
            track.phase = Phase.CONFIRMING
            track.start_ms = now_ms
            self._countdown = track
            self._cd_elapsed = 0
            events.append(CountdownStarted(b.gesture, b.confirm_ms))
            events.append(CountdownProgress(b.gesture, b.confirm_ms, b.confirm_ms))
        else:
            self._trigger(track, now_ms, events)

    def _update_countdown(self, now_ms: int, events: list[Event]) -> None:
        track = self._countdown
        assert track is not None
        b = track.binding
        self._cd_elapsed = now_ms - track.start_ms

        if b.gesture != CANCEL_GESTURE and self.smoother.present(CANCEL_GESTURE):
            self._end_countdown(CancelReason.FIST, events)
            fist = self.tracks.get(CANCEL_GESTURE)
            if fist is not None:
                fist.phase = Phase.LATCHED  # don't also fire the fist's own binding
            return
        if self.smoother.hands_gone():
            self._end_countdown(CancelReason.HANDS_LEFT, events)
            return
        if self._cd_elapsed >= b.confirm_ms:
            self._countdown = None
            self._trigger(track, now_ms, events)
            return
        events.append(CountdownProgress(b.gesture, b.confirm_ms - self._cd_elapsed, b.confirm_ms))

    def _end_countdown(self, reason: CancelReason, events: list[Event]) -> None:
        track = self._countdown
        assert track is not None
        self._countdown = None
        # Latch so the user must release the gesture before it can start over.
        track.phase = Phase.LATCHED
        track.progress = 0.0
        events.append(Cancelled(track.binding.gesture, reason, during_countdown=True))

    def _preempt_others(self, owner: _Track, events: list[Event]) -> None:
        for t in self.tracks.values():
            if t is owner:
                continue
            if t.phase is Phase.HOLDING:
                events.append(Cancelled(t.binding.gesture, CancelReason.PREEMPTED))
                t.phase = Phase.IDLE
                t.progress = 0.0

    def _trigger(self, track: _Track, now_ms: int, events: list[Event]) -> None:
        b = track.binding
        track.phase = Phase.LATCHED
        track.progress = 0.0
        track.last_trigger_ms = now_ms
        events.append(Triggered(b, self._positions.get(b.gesture), now_ms))
        if b.action == PAUSE_ACTION:
            self._set_paused(not self.paused, "gesture", events)

    def _set_paused(self, paused: bool, source: str, events: list[Event]) -> None:
        if paused == self.paused:
            return
        self.paused = paused
        if paused:
            if self._countdown is not None:
                self._end_countdown(CancelReason.PAUSED, events)
            for t in self.tracks.values():
                if t.phase is Phase.HOLDING and t.binding.action != PAUSE_ACTION:
                    events.append(Cancelled(t.binding.gesture, CancelReason.PAUSED))
                    t.phase = Phase.IDLE
                    t.progress = 0.0
        events.append(PauseToggled(paused, source))
