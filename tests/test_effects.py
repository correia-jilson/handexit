"""Rendering tests: shape/dtype preserved, no errors at frame edges. (HUD for now; the
effects themselves arrive in Phase 4.)"""

from __future__ import annotations

import numpy as np
import pytest

from handexit.config import load_config
from handexit.effects import hud
from handexit.main import App
from handexit.tracking.engine import (
    CancelReason,
    Cancelled,
    CountdownView,
    EngineState,
    HoldView,
    PauseToggled,
    Triggered,
)

SIZES = [(720, 1280), (360, 640), (90, 160)]


def _frame(size: tuple[int, int]) -> np.ndarray:
    return np.full((*size, 3), 120, np.uint8)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("pos", [(0.5, 0.5), (0.0, 0.0), (1.0, 1.0), (-0.3, 1.4), None])
@pytest.mark.parametrize("progress", [-0.5, 0.0, 0.37, 1.0, 2.0])
def test_holds_safe_everywhere(size: tuple[int, int], pos, progress: float) -> None:
    f = _frame(size)
    hud.draw_holds(f, (HoldView("thumb_up", progress, pos),))
    assert f.shape == (*size, 3) and f.dtype == np.uint8


def test_progress_ring_fills() -> None:
    empty, full = _frame((200, 200)), _frame((200, 200))
    hud.draw_progress_ring(empty, (100, 100), 0.0, 50)
    hud.draw_progress_ring(full, (100, 100), 1.0, 50)
    green = np.array(hud.GREEN)
    assert not (empty == green).all(axis=2).any()
    assert (full == green).all(axis=2).sum() > 100


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("remaining", [3000, 1500, 1, 0])
def test_countdown_draws(size: tuple[int, int], remaining: int) -> None:
    f = _frame(size)
    cd = CountdownView("open_palm", "emergency_exit", remaining, 3000, (0.5, 0.5))
    hud.draw_countdown(f, cd)
    assert f.shape == (*size, 3) and f.dtype == np.uint8
    assert f.mean() < 120  # frame was dimmed


def test_countdown_seconds_left() -> None:
    cd = lambda ms: CountdownView("g", "x", ms, 3000, None).seconds_left  # noqa: E731
    assert (cd(3000), cd(2001), cd(2000), cd(1), cd(0)) == (3, 3, 2, 1, 1)


def test_draw_engine_state() -> None:
    f = _frame((360, 640))
    state = EngineState(paused=True, holds=(HoldView("fist", 0.5, (0.2, 0.8)),),
                        countdown=CountdownView("open_palm", "emergency_exit", 2000, 3000, None))
    hud.draw_engine(f, state)
    hud.draw_engine(f, EngineState(paused=False))
    assert f.dtype == np.uint8


def test_toasts_expire_and_draw() -> None:
    t = hud.Toasts(max_items=3)
    for i in range(5):
        t.add(f"toast {i}", now_ms=0, duration_ms=1000 + i)
    assert [x.text for x in t.active(500)] == ["toast 2", "toast 3", "toast 4"]
    for size in SIZES:
        f = _frame(size)
        t.draw(f, 500)
        assert f.shape == (*size, 3)
    assert t.active(5000) == []


def test_toast_with_long_text_on_tiny_frame() -> None:
    t = hud.Toasts()
    t.add("x" * 300, 0)
    t.draw(_frame((40, 60)), 10)


# ------------------------------------------------------------------ app dispatch


def test_app_dispatch_toasts_and_history() -> None:
    cfg = load_config()
    app = App(cfg)
    thumb = cfg.binding_for("thumb_up")
    call = cfg.binding_for("call_me")
    assert thumb is not None and call is not None
    app.dispatch([
        Triggered(thumb, (0.5, 0.5), 0),
        Triggered(call, None, 0),
        PauseToggled(True, "gesture"),
        Cancelled("open_palm", CancelReason.FIST, during_countdown=True),
        Cancelled("fist", CancelReason.RELEASED),
    ])
    texts = [x.text for x in app.toasts.active(0)]
    assert texts == ["THUMB UP: emoji_burst", "Gestures paused", "Cancelled (fist)"]
    assert [e.binding.gesture for e in app.triggered] == ["thumb_up", "call_me"]


def test_app_p_key_pauses_engine() -> None:
    app = App(load_config())
    app.handle_key("p")
    assert app.engine.paused
    assert "Gestures paused" in [x.text for x in app.toasts.active(0)]
    app.handle_key("p")
    assert not app.engine.paused
