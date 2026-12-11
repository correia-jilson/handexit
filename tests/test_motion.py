"""Motion gestures: wave, swipes, fist burst, air circle (synthetic 30 fps sequences)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from handexit.config import Binding, load_config
from handexit.tracking.engine import (
    Cancelled,
    CountdownStarted,
    Event,
    GestureEngine,
    PauseToggled,
    Triggered,
)
from handexit.tracking.motion import MotionSettings, MotionTracker, SwingCounter, count_reversals, is_loop
from handexit.tracking.types import HandFrame
from handgen import make_pose

FRAME_MS = 33
ASPECT = 16 / 9


def frames(fn, ms: int, start: int = 0) -> list[tuple[int, list[HandFrame]]]:  # noqa: ANN001
    """[(t, hands)] for ``ms`` milliseconds; ``fn(t_seconds)`` returns the hands at t."""
    return [(start + i * FRAME_MS, fn(i * FRAME_MS / 1000)) for i in range(ms // FRAME_MS)]


def run(tracker: MotionTracker, seq: list[tuple[int, list[HandFrame]]]) -> list[str]:
    hits: list[str] = []
    for t, hands in seq:
        hits += [h.gesture for h in tracker.update(hands, t)]
    return hits


def palm(x: float, y: float = 0.6, label: str = "open_palm") -> list[HandFrame]:
    return [make_pose("open_palm", center=(x, y), gesture=label)]


# ------------------------------------------------------------------ swing counter


def test_swing_counter_ignores_jitter_and_counts_reversals() -> None:
    rng = np.random.default_rng(0)
    assert count_reversals(list(0.5 + rng.uniform(-0.01, 0.01, 60)), 0.04) == 0
    xs = [0.5 + 0.08 * math.sin(i / 30 * 2 * math.pi * 1.5) for i in range(45)]
    assert count_reversals(xs, 0.04) >= 3
    c = SwingCounter(0.04)
    for x in (0.5, 0.6, 0.55, 0.53):  # 0.6 → 0.53 is a 0.07 drop: one reversal
        c.push(x)
    assert c.reversals == 1


# ------------------------------------------------------------------ wave


@pytest.mark.parametrize("amp,hz", [(0.06, 1.5), (0.1, 2.0), (0.05, 2.5)])
def test_wave_detected(amp: float, hz: float) -> None:
    seq = frames(lambda t: palm(0.5 + amp * math.sin(2 * math.pi * hz * t)), 1500)
    hits = run(MotionTracker(aspect=ASPECT), seq)
    # Fast waving can complete two waves in 1.5 s; the binding's cooldown keeps it to one.
    assert hits and set(hits) == {"wave"}


@pytest.mark.parametrize("desc,fn", [
    ("still", lambda t: palm(0.5)),
    ("jitter", lambda t: palm(0.5 + 0.008 * math.sin(40 * t))),
    ("slow drift", lambda t: palm(0.3 + 0.2 * t)),
    ("one swing back", lambda t: palm(0.5 + 0.1 * math.sin(math.pi * t))),
    ("fist waving", lambda t: [make_pose("fist", center=(0.5 + 0.08 * math.sin(9 * t), 0.6))]),
])
def test_wave_rejected(desc: str, fn) -> None:  # noqa: ANN001
    assert "wave" not in run(MotionTracker(aspect=ASPECT), frames(fn, 1500)), desc


# ------------------------------------------------------------------ swipes


@pytest.mark.parametrize("direction,sign", [("swipe_right", 1), ("swipe_left", -1)])
def test_swipe_detected(direction: str, sign: int) -> None:
    # 40% of the width in 300 ms.
    seq = frames(lambda t: palm(0.5 + sign * (min(t, 0.3) / 0.3 * 0.4 - 0.2)), 500)
    assert run(MotionTracker(aspect=ASPECT), seq) == [direction]


@pytest.mark.parametrize("desc,fn", [
    ("too slow", lambda t: palm(0.3 + 0.4 * t)),           # 40% over 1 s
    ("too short", lambda t: palm(0.4 + min(t, 0.3) / 0.3 * 0.2)),
    ("vertical", lambda t: palm(0.5, 0.2 + min(t, 0.3) / 0.3 * 0.7)),
    ("pointing", lambda t: [make_pose("point_up", center=(0.3 + min(t, 0.3) / 0.3 * 0.4, 0.6))]),
])
def test_swipe_rejected(desc: str, fn) -> None:  # noqa: ANN001
    assert not {"swipe_left", "swipe_right"} & set(run(MotionTracker(aspect=ASPECT), frames(fn, 1000))), desc


# ------------------------------------------------------------------ fist burst


def _fist_then_open(fist_s: float, gap_s: float = 0.0):  # noqa: ANN202
    def at(t: float) -> list[HandFrame]:
        if t < fist_s:
            return [make_pose("fist", center=(0.5, 0.6))]
        if t < fist_s + gap_s:
            return [make_pose("point_up", center=(0.5, 0.6))]  # something else in between
        return palm(0.5)
    return at


def test_fist_burst_detected() -> None:
    hits = run(MotionTracker(aspect=ASPECT), frames(_fist_then_open(0.4), 900))
    assert hits == ["fist_burst"]


@pytest.mark.parametrize("desc,fn", [
    ("open only", lambda t: palm(0.5)),
    ("fist only", lambda t: [make_pose("fist", center=(0.5, 0.6))]),
    ("fist flicker", lambda t: [make_pose("fist" if 0.2 < t < 0.24 else "open_palm", center=(0.5, 0.6))]),
    ("slow opening", _fist_then_open(0.4, gap_s=0.7)),
])
def test_fist_burst_rejected(desc: str, fn) -> None:  # noqa: ANN001
    assert "fist_burst" not in run(MotionTracker(aspect=ASPECT), frames(fn, 1500)), desc


# ------------------------------------------------------------------ air circle


def _circle(radius: float, turns: float, dur: float, label: str = "point_up"):  # noqa: ANN202
    def at(t: float) -> list[HandFrame]:
        a = 2 * math.pi * turns * min(t, dur) / dur
        x = 0.5 + radius * math.cos(a)
        y = 0.55 + radius * math.sin(a) * ASPECT  # round in frame-width units
        return [make_pose("point_up", center=(x, y), gesture=label)]
    return at


@pytest.mark.parametrize("radius,dur", [(0.05, 1.0), (0.1, 1.3), (0.035, 0.8)])
def test_air_circle_detected(radius: float, dur: float) -> None:
    assert run(MotionTracker(aspect=ASPECT), frames(_circle(radius, 1.0, dur), 1500)) == ["air_circle"]


def test_air_circle_after_holding_still() -> None:
    still = frames(lambda t: [make_pose("point_up", center=(0.55, 0.55))], 600)
    loop = frames(_circle(0.05, 1.0, 1.0), 1200, start=600)
    assert run(MotionTracker(aspect=ASPECT), still + loop) == ["air_circle"]


@pytest.mark.parametrize("desc,fn", [
    ("half circle", _circle(0.06, 0.5, 1.0)),
    ("tiny circle", _circle(0.01, 1.0, 1.0)),
    ("open hand circle", _circle(0.06, 1.0, 1.0, label="open_palm")),
    ("too slow", _circle(0.06, 1.0, 3.0)),
    ("line back and forth", lambda t: [make_pose("point_up",
                                                 center=(0.5 + 0.08 * math.sin(6 * t), 0.55))]),
])
def test_air_circle_rejected(desc: str, fn) -> None:  # noqa: ANN001
    assert "air_circle" not in run(MotionTracker(aspect=ASPECT), frames(fn, 1500)), desc


def test_is_loop_rejects_ellipse_that_is_a_line() -> None:
    s = MotionSettings()
    t = np.linspace(0, 2 * np.pi, 30)
    assert is_loop(np.column_stack([0.05 * np.cos(t), 0.05 * np.sin(t)]), s)
    assert not is_loop(np.column_stack([0.1 * np.cos(t), 0.002 * np.sin(t)]), s)


# ------------------------------------------------------------------ tracker housekeeping


def test_movement_fires_once_then_history_clears() -> None:
    tr = MotionTracker(aspect=ASPECT)
    seq = frames(lambda t: palm(0.5 + 0.08 * math.sin(2 * math.pi * 2 * t)), 1500)
    hits = run(tr, seq)
    assert hits.count("wave") == 1  # the wave keeps going but needs a fresh 3 reversals


def test_lost_hand_forgets_history() -> None:
    tr = MotionTracker(aspect=ASPECT)
    run(tr, frames(lambda t: palm(0.5 + 0.08 * math.sin(2 * math.pi * 2 * t)), 500))
    tr.update([], 600)
    tr.update([], 1000)
    assert tr.history == {}


def test_two_hands_tracked_separately() -> None:
    def at(t: float) -> list[HandFrame]:
        return [make_pose("open_palm", center=(0.3 + 0.08 * math.sin(2 * math.pi * 2 * t), 0.6)),
                make_pose("fist", handedness="Left", center=(0.7, 0.6))]
    assert run(MotionTracker(aspect=ASPECT), frames(at, 1500)) == ["wave"]


# ------------------------------------------------------------------ engine integration


def engine_run(eng: GestureEngine, seq: list[tuple[int, list[HandFrame]]]) -> list[Event]:
    out: list[Event] = []
    for t, hands in seq:
        out += eng.update(hands, t)
    return out


def trig(events: list[Event]) -> list[str]:
    return [e.gesture for e in events if isinstance(e, Triggered)]


@pytest.fixture
def shipped() -> GestureEngine:
    cfg = load_config()
    return GestureEngine(cfg.bindings, aspect=ASPECT)


def test_wave_fires_and_never_pauses(shipped: GestureEngine) -> None:
    wave = frames(lambda t: palm(0.5 + 0.07 * math.sin(2 * math.pi * 2 * t)), 1500)
    # …then the hand stays up, open and still, for 2 s.
    hold = frames(lambda t: palm(0.5), 2000, start=1500)
    events = engine_run(shipped, wave + hold)
    assert trig(events) == ["wave"]
    assert not shipped.paused and not any(isinstance(e, PauseToggled) for e in events)
    # Lower the hand, raise it again and hold still: now the pause works.
    events = engine_run(shipped, frames(lambda t: [], 500, start=3500)
                        + frames(lambda t: palm(0.5), 1400, start=4000))
    assert shipped.paused


def test_small_wave_resets_pause_hold(shipped: GestureEngine) -> None:
    # Waving inside the 8% move limit (±4%) still isn't a hold: the swings reset it.
    seq = frames(lambda t: palm(0.5 + 0.04 * math.sin(2 * math.pi * 1.2 * t)), 3000)
    engine_run(shipped, seq)
    assert not shipped.paused


def test_fist_burst_no_pause_no_confetti(shipped: GestureEngine) -> None:
    seq = frames(_fist_then_open(0.5), 3000)  # quick fist, then the hand stays open 2.5 s
    events = engine_run(shipped, seq)
    assert trig(events) == ["fist_burst"]
    assert not shipped.paused
    t = next(e for e in events if isinstance(e, Triggered))
    assert t.position is not None


def test_long_fist_gives_confetti_then_burst(shipped: GestureEngine) -> None:
    # A fist held past its 0.8 s hold is confetti; opening it quickly still bursts.
    events = engine_run(shipped, frames(_fist_then_open(1.2), 2500))
    assert trig(events) == ["fist", "fist_burst"]


def test_air_circle_fires_without_doorbell(shipped: GestureEngine) -> None:
    seq = frames(_circle(0.06, 1.0, 1.0), 1200) + frames(lambda t: [make_pose("point_up", center=(0.56, 0.55))],
                                                         1500, start=1200)
    events = engine_run(shipped, seq)
    assert trig(events) == ["air_circle"]


def test_swipe_cycles_with_cooldown(shipped: GestureEngine) -> None:
    def swipe(start: int, sign: int) -> list[tuple[int, list[HandFrame]]]:
        return frames(lambda t: palm(0.5 + sign * (min(t, 0.3) / 0.3 * 0.4 - 0.2)), 400, start=start)
    events = engine_run(shipped, swipe(0, 1) + swipe(400, 1) + swipe(1600, -1))
    assert trig(events) == ["swipe_right", "swipe_left"]  # the second right is in cooldown


def test_swiping_back_and_forth_is_not_a_wave() -> None:
    def at(t: float) -> list[HandFrame]:
        return palm(0.5 + 0.22 * math.sin(2 * math.pi * 1.6 * t))  # ±22%: sweeping, not waving
    assert "wave" not in run(MotionTracker(aspect=ASPECT), frames(at, 1500))


def test_swipe_return_stroke_is_ignored() -> None:
    # Swipe right fast, then bring the hand straight back: one swipe, not two.
    out = frames(lambda t: palm(0.3 + min(t, 0.25) / 0.25 * 0.4), 300)
    back = frames(lambda t: palm(0.7 - min(t, 0.25) / 0.25 * 0.4), 300, start=300)
    assert run(MotionTracker(aspect=ASPECT), out + back) == ["swipe_right"]


def test_swipe_again_after_rest() -> None:
    tr = MotionTracker(aspect=ASPECT)
    first = frames(lambda t: palm(0.3 + min(t, 0.25) / 0.25 * 0.4), 300)
    later = frames(lambda t: palm(0.7 - min(t, 0.25) / 0.25 * 0.4), 300, start=1200)
    assert run(tr, first + later) == ["swipe_right", "swipe_left"]


def test_motion_ignored_while_paused(shipped: GestureEngine) -> None:
    shipped.toggle_pause("key")
    events = engine_run(shipped, frames(lambda t: palm(0.5 + 0.07 * math.sin(2 * math.pi * 2 * t)), 1500))
    assert trig(events) == []


def test_motion_ignored_during_countdown() -> None:
    exit_b = Binding(gesture="call_me", hold_ms=100, cooldown_ms=1000, confirm_ms=3000,
                     action="emergency_exit")
    wave_b = Binding(gesture="wave", cooldown_ms=1000, effect="wave_hello")
    eng = GestureEngine([exit_b, wave_b], aspect=ASPECT)
    events = engine_run(eng, frames(lambda t: [make_pose("call_me", center=(0.3, 0.6), gesture="call_me")], 600))
    assert any(isinstance(e, CountdownStarted) for e in events)

    def both(t: float) -> list[HandFrame]:
        return [make_pose("call_me", center=(0.3, 0.6), gesture="call_me"),
                make_pose("open_palm", handedness="Left", center=(0.7 + 0.07 * math.sin(12 * t), 0.6))]
    events = engine_run(eng, frames(both, 1500, start=600))
    assert "wave" not in trig(events)


def test_motion_binding_cooldown() -> None:
    eng = GestureEngine([Binding(gesture="wave", cooldown_ms=5000, effect="wave_hello")], aspect=ASPECT)
    seq = frames(lambda t: palm(0.5 + 0.08 * math.sin(2 * math.pi * 2 * t)), 4000)
    assert trig(engine_run(eng, seq)) == ["wave"]


def test_blocked_gesture_unblocks_if_never_seen() -> None:
    pause = Binding(gesture="open_palm", hold_ms=300, cooldown_ms=100, action="toggle_pause")
    eng = GestureEngine([pause], aspect=ASPECT)
    eng._block("open_palm", 0, [])
    engine_run(eng, frames(lambda t: [], 700))  # never showed up: block times out
    engine_run(eng, frames(lambda t: palm(0.5), 900, start=700))
    assert eng.paused


def test_block_cancels_hold_in_progress() -> None:
    pause = Binding(gesture="open_palm", hold_ms=2000, cooldown_ms=100, action="toggle_pause")
    eng = GestureEngine([pause], aspect=ASPECT)
    engine_run(eng, frames(lambda t: palm(0.5), 500))
    events: list[Event] = []
    eng._block("open_palm", 500, events)
    assert any(isinstance(e, Cancelled) for e in events) and not eng.state().holds


# ------------------------------------------------------------------ real-camera robustness
# A moving hand is often blurred: MediaPipe's label drops to "none" while the landmarks
# stay good. Shapes then come from the landmarks.


def _flaky(label: str, t: float) -> str:
    return "none" if int(t * 30) % 2 else label  # every other frame unlabelled


def test_shape_from_landmarks() -> None:
    from handexit.tracking.motion import hand_shape
    for pose, kind in (("open_palm", "open"), ("fist", "fist"), ("point_up", "point"),
                       ("victory", "other"), ("call_me", "other")):
        assert hand_shape(make_pose(pose).landmarks, ASPECT) == kind, pose
    # Pointing sideways is still pointing.
    assert hand_shape(make_pose("point_up", angle_deg=70).landmarks, ASPECT) == "point"


def test_wave_with_unlabelled_frames() -> None:
    seq = frames(lambda t: palm(0.5 + 0.07 * math.sin(2 * math.pi * 2 * t),
                                label=_flaky("open_palm", t)), 1500)
    assert run(MotionTracker(aspect=ASPECT), seq) == ["wave"]


def test_wave_pivoting_at_the_wrist() -> None:
    from handgen import _shift_to
    from handexit.tracking.types import WRIST

    def at(t: float) -> list[HandFrame]:
        h = make_pose("open_palm", angle_deg=25 * math.sin(2 * math.pi * 2 * t), gesture="none")
        return [_shift_to(h, WRIST, (0.5, 0.75))]  # the wrist stays put
    assert run(MotionTracker(aspect=ASPECT), frames(at, 1500)) == ["wave"]


def test_fist_burst_through_unlabelled_frames() -> None:
    def at(t: float) -> list[HandFrame]:
        if t < 0.4:
            return [make_pose("fist", center=(0.5, 0.6))]
        if t < 0.6:  # opening: blurred, half-open, no label
            return [make_pose("victory", center=(0.5, 0.6), gesture="none")]
        return [make_pose("open_palm", center=(0.5, 0.6), gesture=_flaky("open_palm", t))]
    assert run(MotionTracker(aspect=ASPECT), frames(at, 1200)) == ["fist_burst"]


def test_slow_unlabelled_circle() -> None:
    def at(t: float) -> list[HandFrame]:
        a = 2 * math.pi * min(t, 1.8) / 1.8
        x, y = 0.5 + 0.06 * math.cos(a), 0.55 + 0.06 * math.sin(a) * ASPECT
        return [make_pose("point_up", center=(x, y), angle_deg=30 * math.cos(a),
                          gesture=_flaky("point_up", t))]
    assert run(MotionTracker(aspect=ASPECT), frames(at, 2000)) == ["air_circle"]


def test_slow_circles_never_ring_the_doorbell(shipped: GestureEngine) -> None:
    # Circling for 3 s (longer than the 1 s doorbell hold) rings nothing but circles.
    seq = frames(_circle(0.06, 2.0, 2.6), 3000)
    events = engine_run(shipped, seq)
    assert "point_up" not in trig(events)
    assert "air_circle" in trig(events)
