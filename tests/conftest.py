"""Safety net: tests must never send real keystrokes, run real AppleScript or play sounds."""

from __future__ import annotations

import pytest


class _Forbidden:
    def __init__(self, what: str) -> None:
        self.what = what

    def __call__(self, *args: object, **kwargs: object) -> None:
        raise AssertionError(f"test tried to {self.what}; use a fake")


@pytest.fixture(autouse=True)
def _no_real_side_effects(monkeypatch: pytest.MonkeyPatch) -> None:
    import pynput.keyboard

    from handexit.actions import applescript, sounds

    monkeypatch.setattr(pynput.keyboard, "Controller", _Forbidden("create a real pynput Controller"))
    monkeypatch.setattr(applescript, "osascript", _Forbidden("run real AppleScript"))
    monkeypatch.setattr(applescript.AppleScript.__init__, "__defaults__",
                        (_Forbidden("run real AppleScript"),))
    monkeypatch.setattr(sounds.subprocess, "Popen", _Forbidden("play a real sound"))
