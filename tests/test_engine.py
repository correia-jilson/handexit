"""Gesture engine tests with synthetic frame sequences (30 fps, ~33 ms per frame)."""

from __future__ import annotations

import math
import random

import pytest

from handexit.config import Binding, load_config
from handexit.tracking.engine import (
    CancelReason,
    Cancelled,
    CountdownProgress,
    CountdownStarted,
    Event,
    GestureEngine,
    GestureStarted,
    HoldProgress,
    PauseToggled,
    PresenceSmoother,
    Triggered,
    hand_positions,
)
from handexit.tracking.types import HandFrame
from handgen import make_hand

FRAME_MS = 33


def hands_for(spec: str | tuple[str, ...] | None) -> list[HandFrame]:
    """None → no hands; "none" → a hand with no gesture; "a" or ("a", "b") → hands."""
    if spec is None:
        return []
    names = (spec,) if isinstance(spec, str) else spec
    out = []
    for i, g in enumerate(names):
        if g == "heart_hands":
            out += [make_hand(gesture=g, center=(0.4, 0.6)), make_hand(gesture=g, center=(0.6, 0.6))]
        else:
            out.append(make_hand(gesture=g, center=(0.3 + 0.4 * i, 0.6)))
    return out


class Sim:
    def __init__(self, bindings: list[Binding], window: int = 8, ratio: float = 0.7) -> None:
        self.engine = GestureEngine(bindings, window, ratio)
        self.now = 0
        self.events: list[Event] = []

    def run(self, spec: str | tuple[str, ...] | None, ms: int) -> list[Event]:
        """Feed ``spec`` for ``ms`` milliseconds; return the events produced."""
        out: list[Event] = []
        end = self.now + ms
        while self.now < end:
            out += self.engine.update(hands_for(spec), self.now)
            self.now += FRAME_MS
        self.events += out
        return out

    def frames(self, specs: list[str | tuple[str, ...] | None]) -> list[Event]:
        out: list[Event] = []
        for spec in specs:
            out += self.engine.update(hands_for(spec), self.now)
            self.now += FRAME_MS
        self.events += out
        return out


def of(events: list[Event], cls: type) -> list:
    return [e for e in events if isinstance(e, cls)]


def B(gesture: str, hold: int = 400, cooldown: int = 2000, confirm: int = 0, **kw: object) -> Binding:
    if "effect" not in kw and "action" not in kw:
        kw["effect"] = "particles"
    return Binding(gesture=gesture, hold_ms=hold, cooldown_ms=cooldown, confirm_ms=confirm, **kw)  # type: ignore[arg-type]


THUMB = B("thumb_up", 400, 2000, effect="emoji_burst", params={"emoji": "👍"})
FIST = B("fist", 800, 4000, params={"kind": "confetti"})
PALM = B("open_palm", 2000, 30000, 3000, action="emergency_exit")
CALL = B("call_me", 1000, 1500, action="toggle_pause")


# ------------------------------------------------------------------ smoothing


def test_smoother_threshold() -> None:
    s = PresenceSmoother(8, 0.7)
    assert s.needed == 6
    for _ in range(5):
        s.push({"a"}, True)
    assert not s.present("a")
    s.push({"a"}, True)
    assert s.present("a")


def test_smoother_window_slides() -> None:
    s = PresenceSmoother(4, 0.75)
    for _ in range(4):
        s.push({"a"}, True)
    assert s.present("a")
    s.push(set(), True)
    s.push(set(), True)
    assert not s.present("a")


def test_smoother_hands_gone_and_clear() -> None:
    s = PresenceSmoother(8, 0.7)
    for _ in range(5):
        s.push(set(), False)
    assert not s.hands_gone()
    s.push(set(), False)
    assert s.hands_gone()
    s.clear()
    assert not s.hands_gone() and not s.present("a")


@pytest.mark.parametrize("window,ratio", [(0, 0.7), (8, 0.0), (8, 1.5)])
def test_smoother_rejects_bad_args(window: int, ratio: float) -> None:
    with pytest.raises(ValueError):
        PresenceSmoother(window, ratio)


# ------------------------------------------------------------------ flicker rejection


def test_flicker_rejected() -> None:
    sim = Sim([THUMB])
    sim.frames(["thumb_up", "none"] * 60)  # 50% presence for 4 s
    assert not of(sim.events, GestureStarted)
    assert not of(sim.events, Triggered)


def test_random_low_presence_rejected() -> None:
    rng = random.Random(3)
    sim = Sim([THUMB])
    sim.frames(["thumb_up" if rng.random() < 0.4 else "none" for _ in range(300)])
    assert not of(sim.events, Triggered)


def test_single_frame_dropouts_tolerated() -> None:
    sim = Sim([THUMB])
    sim.frames((["thumb_up"] * 7 + ["none"]) * 6)
    assert len(of(sim.events, Triggered)) == 1
    assert not of(sim.events, Cancelled)


def test_unbound_gesture_ignored() -> None:
    sim = Sim([THUMB])
    assert sim.run("thumb_down", 3000) == []


# ------------------------------------------------------------------ hold


def test_hold_completes_and_triggers_once() -> None:
    sim = Sim([THUMB])
    sim.run("thumb_up", 1500)
    started = of(sim.events, GestureStarted)
    trig = of(sim.events, Triggered)
    assert len(started) == 1 and len(trig) == 1
    assert trig[0].binding is THUMB and trig[0].gesture == "thumb_up"
    # Smoothing needs 6 frames before the hold starts; then 400 ms of hold.
    assert started[0].at_ms == 5 * FRAME_MS
    assert 400 <= trig[0].at_ms - started[0].at_ms < 400 + FRAME_MS
    progress = [e.progress for e in of(sim.events, HoldProgress)]
    assert progress == sorted(progress) and progress[0] == 0.0 and progress[-1] == 1.0
    assert trig[0].position == pytest.approx((0.3, 0.6), abs=1e-6)


def test_release_during_hold_cancels() -> None:
    sim = Sim([THUMB])
    sim.run("thumb_up", 300)
    ev = sim.run("none", 500)
    assert of(ev, Cancelled) == [Cancelled("thumb_up", CancelReason.RELEASED)]
    assert not of(sim.events, Triggered)
    assert sim.engine.state().holds == ()


def test_zero_hold_triggers_when_present() -> None:
    sim = Sim([B("victory", hold=0, effect="glitch")])
    ev = sim.frames(["victory"] * 6)
    assert len(of(ev, Triggered)) == 1


def test_held_gesture_latches() -> None:
    sim = Sim([THUMB])
    sim.run("thumb_up", 8000)  # 4× the cooldown, never released
    assert len(of(sim.events, Triggered)) == 1


# ------------------------------------------------------------------ cooldown


def test_cooldown_blocks_retrigger() -> None:
    sim = Sim([THUMB])
    sim.run("thumb_up", 700)
    sim.run("none", 300)
    ev = sim.run("thumb_up", 800)  # well inside the 2 s cooldown
    assert not of(ev, GestureStarted) and not of(ev, Triggered)


def test_cooldown_expires() -> None:
    sim = Sim([THUMB])
    sim.run("thumb_up", 700)
    sim.run("none", 300)
    sim.run("thumb_up", 800)    # blocked
    ev = sim.run("thumb_up", 1500)  # cooldown over while still holding
    assert len(of(ev, Triggered)) == 1
    t1, t2 = of(sim.events, Triggered)
    assert t2.at_ms - t1.at_ms >= THUMB.cooldown_ms


def test_cooldowns_are_per_binding() -> None:
    sim = Sim([THUMB, FIST])
    sim.run("thumb_up", 700)
    sim.run("none", 300)
    ev = sim.run("fist", 1200)
    assert [e.gesture for e in of(ev, Triggered)] == ["fist"]


def test_two_hands_two_bindings() -> None:
    sim = Sim([THUMB, FIST])
    ev = sim.run(("thumb_up", "fist"), 1500)
    assert sorted(e.gesture for e in of(ev, Triggered)) == ["fist", "thumb_up"]


# ------------------------------------------------------------------ confirm countdown


def _to_countdown(sim: Sim) -> None:
    ev = sim.run("open_palm", 2300)
    assert of(ev, CountdownStarted) == [CountdownStarted("open_palm", 3000)]
    assert not of(ev, Triggered)


def test_countdown_completes() -> None:
    sim = Sim([PALM, FIST])
    _to_countdown(sim)
    st = sim.engine.state()
    assert st.countdown is not None and st.countdown.label == "emergency_exit"
    assert st.countdown.seconds_left == 3
    ev = sim.run("none", 3200)  # palm relaxed, hand still in frame
    trig = of(ev, Triggered)
    assert len(trig) == 1 and trig[0].binding is PALM
    remaining = [e.remaining_ms for e in of(sim.events, CountdownProgress)]
    assert remaining == sorted(remaining, reverse=True) and remaining[0] == 3000
    assert sim.engine.state().countdown is None


def test_countdown_cancelled_by_fist() -> None:
    sim = Sim([PALM, FIST])
    _to_countdown(sim)
    ev = sim.run("fist", 6000)  # keep the fist up long past the fist's own hold
    assert of(ev, Cancelled) == [Cancelled("open_palm", CancelReason.FIST, during_countdown=True)]
    assert not of(ev, Triggered)  # no exit and no confetti
    assert sim.engine.state().countdown is None


def test_fist_rearms_after_release() -> None:
    sim = Sim([PALM, FIST])
    _to_countdown(sim)
    sim.run("fist", 1000)
    sim.run("none", 500)
    ev = sim.run("fist", 1500)
    assert [e.gesture for e in of(ev, Triggered)] == ["fist"]


def test_countdown_cancelled_by_hands_leaving() -> None:
    sim = Sim([PALM])
    _to_countdown(sim)
    ev = sim.run(None, 1000)
    assert of(ev, Cancelled) == [Cancelled("open_palm", CancelReason.HANDS_LEFT, during_countdown=True)]
    sim.run("none", 4000)
    assert not of(sim.events, Triggered)


def test_countdown_survives_one_frame_dropout() -> None:
    sim = Sim([PALM])
    _to_countdown(sim)
    sim.frames((["none"] * 7 + [None]) * 15)
    assert not of(sim.events, Cancelled)
    assert len(of(sim.events, Triggered)) == 1


def test_palm_must_be_released_after_cancel() -> None:
    sim = Sim([B("open_palm", 2000, 0, 3000, action="emergency_exit")])  # no cooldown
    _to_countdown(sim)
    sim.run(None, 500)          # cancelled, palm latched
    ev = sim.run("open_palm", 4000)
    # Still latched? No: the hand left, so the palm was released and may start over.
    assert of(ev, CountdownStarted)


def test_other_bindings_suspended_during_countdown() -> None:
    sim = Sim([PALM, THUMB])
    _to_countdown(sim)
    ev = sim.run("thumb_up", 2500)
    assert not of(ev, GestureStarted) and not of(ev, Triggered)


def test_countdown_preempts_other_holds() -> None:
    slow_thumb = B("thumb_up", 5000, 0, effect="emoji_burst", params={"emoji": "👍"})
    sim = Sim([PALM, slow_thumb])
    ev = sim.run(("open_palm", "thumb_up"), 2300)
    assert Cancelled("thumb_up", CancelReason.PREEMPTED) in ev
    assert sim.engine.state().holds == ()


def test_fist_cancel_without_fist_binding() -> None:
    sim = Sim([PALM])
    _to_countdown(sim)
    ev = sim.run("fist", 500)
    assert of(ev, Cancelled)[0].reason is CancelReason.FIST


# ------------------------------------------------------------------ pause


def test_call_me_toggles_pause() -> None:
    sim = Sim([CALL, THUMB])
    ev = sim.run("call_me", 1500)
    assert of(ev, PauseToggled) == [PauseToggled(True, "gesture")]
    assert sim.engine.paused and sim.engine.state().paused
    ev = sim.run("thumb_up", 3000)
    assert not of(ev, Triggered) and not of(ev, GestureStarted)


def test_holding_call_me_toggles_once() -> None:
    sim = Sim([CALL])
    sim.run("call_me", 6000)
    assert len(of(sim.events, PauseToggled)) == 1


def test_call_me_resumes() -> None:
    sim = Sim([CALL, THUMB])
    sim.run("call_me", 1500)
    sim.run("none", 1000)
    ev = sim.run("call_me", 1500)
    assert of(ev, PauseToggled) == [PauseToggled(False, "gesture")]
    sim.run("none", 300)
    assert of(sim.run("thumb_up", 1000), Triggered)


def test_pause_cancels_hold_in_progress() -> None:
    sim = Sim([CALL, THUMB])
    ev = sim.run(("call_me", "thumb_up"), 1500)
    # thumb_up triggers first (400 ms), then call_me pauses.
    assert [e.gesture for e in of(ev, Triggered)] == ["thumb_up", "call_me"]
    slow = Sim([CALL, B("thumb_up", 5000, 0, effect="emoji_burst", params={"emoji": "👍"})])
    ev = slow.run(("call_me", "thumb_up"), 1500)
    assert Cancelled("thumb_up", CancelReason.PAUSED) in ev


def test_toggle_pause_key() -> None:
    sim = Sim([THUMB])
    sim.run("thumb_up", 200)  # mid-hold
    ev = sim.engine.toggle_pause("key")
    assert ev == [Cancelled("thumb_up", CancelReason.PAUSED), PauseToggled(True, "key")]
    assert not of(sim.run("thumb_up", 2000), Triggered)
    assert sim.engine.toggle_pause("key") == [PauseToggled(False, "key")]
    sim.run("none", 300)
    assert of(sim.run("thumb_up", 1000), Triggered)


def test_toggle_pause_cancels_countdown() -> None:
    sim = Sim([PALM])
    _to_countdown(sim)
    ev = sim.engine.toggle_pause("hotkey")
    assert ev == [Cancelled("open_palm", CancelReason.PAUSED, during_countdown=True),
                  PauseToggled(True, "hotkey")]
    sim.run("open_palm", 6000)
    assert not of(sim.events, Triggered) and sim.engine.state().countdown is None


def test_pause_keeps_latch_while_held() -> None:
    sim = Sim([THUMB])
    sim.run("thumb_up", 800)        # triggered, latched
    sim.engine.toggle_pause()
    sim.run("thumb_up", 500)
    sim.engine.toggle_pause()
    ev = sim.run("thumb_up", 3000)  # still the same hold: must not retrigger
    assert not of(ev, Triggered)


def test_pause_cancels_mid_hold_via_update() -> None:
    # Pausing through the engine flag directly (as if set elsewhere) idles holds on the next frame.
    sim = Sim([THUMB])
    sim.run("thumb_up", 200)
    sim.engine.paused = True
    ev = sim.run("thumb_up", 100)
    assert Cancelled("thumb_up", CancelReason.PAUSED) in ev


# ------------------------------------------------------------------ state + positions


def test_state_reports_hold_progress_and_position() -> None:
    sim = Sim([THUMB])
    sim.run("thumb_up", 365)
    (hold,) = sim.engine.state().holds
    assert hold.gesture == "thumb_up" and 0.3 < hold.progress < 0.8
    assert hold.position == pytest.approx((0.3, 0.6), abs=1e-6)


def test_heart_position_is_between_hands() -> None:
    pos = hand_positions(hands_for("heart_hands"))
    assert pos["heart_hands"] == pytest.approx((0.5, 0.6), abs=1e-6)
    assert hand_positions(hands_for("none")) == {}


def test_heart_hands_binding_triggers() -> None:
    sim = Sim([B("heart_hands", 500, 3000, params={"kind": "hearts"})])
    assert len(of(sim.run("heart_hands", 1000), Triggered)) == 1


# ------------------------------------------------------------------ shipped config


def test_default_bindings_end_to_end() -> None:
    cfg = load_config()
    s = cfg.settings.engine
    sim = Sim(cfg.bindings, s.smoothing_window, s.smoothing_ratio)
    sim.run("call_me", 2400)
    assert sim.engine.state().countdown is not None
    sim.run("fist", 600)
    assert not of(sim.events, Triggered)
    sim.run("none", 500)
    sim.run("victory", 2000)
    assert [e.binding.effect for e in of(sim.events, Triggered)] == ["glitch"]


# ------------------------------------------------------------------ still-hand holds


def _at(gesture: str, x: float, y: float = 0.6) -> list[HandFrame]:
    return [make_hand(gesture=gesture, center=(x, y))]


def test_hold_restarts_when_hand_moves() -> None:
    eng = GestureEngine([THUMB], move_limit=0.08)
    events: list[Event] = []
    t = 0
    # Hold for 300 ms (of 400), then slide 15% of the width: the hold starts over.
    for _ in range(9):
        events += eng.update(_at("thumb_up", 0.30), t)
        t += FRAME_MS
    events += eng.update(_at("thumb_up", 0.45), t)
    t += FRAME_MS
    moved = [e for e in of(events, Cancelled) if e.reason is CancelReason.MOVED]
    assert len(moved) == 1
    assert len(of(events, GestureStarted)) == 2
    assert eng.state().holds[0].progress < 0.1
    # Staying still at the new spot completes a full hold from there.
    for _ in range(14):
        events += eng.update(_at("thumb_up", 0.45), t)
        t += FRAME_MS
    assert len(of(events, Triggered)) == 1


def test_waving_never_triggers_a_hold() -> None:
    eng = GestureEngine([B("open_palm", 1000, 1500, action="toggle_pause")], move_limit=0.08)
    events: list[Event] = []
    for i in range(150):  # 5 s of waving ±12% of the width at ~1.5 Hz
        x = 0.5 + 0.12 * math.sin(i * FRAME_MS / 1000 * 2 * math.pi * 1.5)
        events += eng.update(_at("open_palm", x), i * FRAME_MS)
    assert not of(events, Triggered) and not eng.paused
    assert of(events, Cancelled)


def test_small_jitter_does_not_restart_hold() -> None:
    eng = GestureEngine([THUMB], move_limit=0.08)
    rng = random.Random(3)
    events: list[Event] = []
    for i in range(20):
        events += eng.update(_at("thumb_up", 0.5 + rng.uniform(-0.015, 0.015),
                                 0.6 + rng.uniform(-0.015, 0.015)), i * FRAME_MS)
    assert not of(events, Cancelled)
    assert len(of(events, Triggered)) == 1


def test_vertical_motion_uses_width_units() -> None:
    # 8% of the width is 14% of the height on 16:9; 10% of the height is within limits.
    eng = GestureEngine([B("thumb_up", 5000)], move_limit=0.08, aspect=16 / 9)
    events: list[Event] = []
    for i in range(8):  # past the smoothing window, so the hold has started at y=0.5
        events += eng.update(_at("thumb_up", 0.5, 0.5), i * FRAME_MS)
    assert eng.state().holds
    events += eng.update(_at("thumb_up", 0.5, 0.6), 8 * FRAME_MS)
    assert not [e for e in of(events, Cancelled) if e.reason is CancelReason.MOVED]
    events = eng.update(_at("thumb_up", 0.5, 0.8), 9 * FRAME_MS)
    assert [e for e in of(events, Cancelled) if e.reason is CancelReason.MOVED]


def test_move_limit_zero_disables() -> None:
    eng = GestureEngine([THUMB], move_limit=0)
    events: list[Event] = []
    for i in range(20):
        events += eng.update(_at("thumb_up", 0.1 + 0.04 * i), i * FRAME_MS)
    assert len(of(events, Triggered)) == 1


def test_flicker_frame_keeps_anchor() -> None:
    # A frame where the gesture isn't seen (smoothing keeps it present) doesn't reset.
    eng = GestureEngine([THUMB], move_limit=0.08)
    events: list[Event] = []
    for i in range(20):
        hands = _at("none" if i == 5 else "thumb_up", 0.5)
        events += eng.update(hands, i * FRAME_MS)
    assert not of(events, Cancelled) and len(of(events, Triggered)) == 1


# ------------------------------------------------------------------ effect anchors


def test_triggered_position_uses_anchor() -> None:
    gun = B("finger_gun", 100, 1000, effect="emoji_burst",
            params={"emoji": "💥", "anchor": "index_tip"})
    eng = GestureEngine([gun, THUMB])
    hand = make_hand(("thumb", "index"), gesture="finger_gun", center=(0.4, 0.7))
    events: list[Event] = []
    for i in range(10):
        events += eng.update([hand], i * FRAME_MS)
    trig = of(events, Triggered)[0]
    tip = (float(hand.landmarks[8, 0]), float(hand.landmarks[8, 1]))
    assert trig.position == pytest.approx(tip)
    assert trig.position != pytest.approx((0.4, 0.7))


def test_triggered_position_defaults_to_wrist() -> None:
    eng = GestureEngine([THUMB])
    events: list[Event] = []
    for i in range(20):
        events += eng.update(_at("thumb_up", 0.3, 0.5), i * FRAME_MS)
    assert of(events, Triggered)[0].position == pytest.approx((0.3, 0.5))


def test_effect_position_unknown_anchor_falls_back() -> None:
    b = B("thumb_up", params={"anchor": "elbow"})
    eng = GestureEngine([b])
    eng.update(_at("thumb_up", 0.2, 0.4), 0)
    assert eng.effect_position(b) == pytest.approx((0.2, 0.4))


# ------------------------------------------------------------------ pause gesture


def test_pause_follows_whichever_gesture_has_toggle_pause() -> None:
    cfg = load_config()
    pause = [b.gesture for b in cfg.bindings if b.action == "toggle_pause"]
    assert pause == ["open_palm"]
    sim = Sim(cfg.bindings)
    sim.run("open_palm", 1300)
    assert sim.engine.paused
    sim.run("none", 300)
    sim.run("call_me", 1300)  # the old pause gesture now does nothing while paused
    assert sim.engine.paused and not of(sim.events, CountdownStarted)
    sim.run("none", 2000)
    sim.run("open_palm", 1300)
    assert not sim.engine.paused
