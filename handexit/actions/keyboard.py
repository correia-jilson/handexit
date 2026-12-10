"""Keystrokes via pynput. Needs the macOS Accessibility permission.

Without that permission macOS silently drops synthetic key events, so
:meth:`Keyboard.check` asks ``AXIsProcessTrusted()`` first and raises
:class:`AccessibilityError` with instructions instead of pretending to work.
"""

from __future__ import annotations

import ctypes
import logging
from typing import Any

from handexit.actions.apps import Shortcut

log = logging.getLogger(__name__)

ACCESSIBILITY_HELP = (
    "macOS hasn't given HandExit permission to send keystrokes. Open System Settings → "
    "Privacy & Security → Accessibility and turn on your terminal or IDE (Terminal, iTerm, "
    "VS Code, …), then restart HandExit. Video effects keep working meanwhile."
)


class AccessibilityError(PermissionError):
    pass


def accessibility_trusted() -> bool:
    try:
        ax = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
        ax.AXIsProcessTrusted.restype = ctypes.c_bool
        return bool(ax.AXIsProcessTrusted())
    except OSError:  # pragma: no cover - not macOS
        return False


class Keyboard:
    def __init__(self, controller: Any = None) -> None:
        self._controller = controller

    def check(self) -> None:
        if not accessibility_trusted():
            raise AccessibilityError(ACCESSIBILITY_HELP)

    def _ctl(self) -> Any:
        if self._controller is None:
            from pynput.keyboard import Controller

            self._controller = Controller()
        return self._controller

    @staticmethod
    def _key(name: str) -> Any:
        from pynput.keyboard import Key, KeyCode

        special = {
            "cmd": Key.cmd, "ctrl": Key.ctrl, "alt": Key.alt, "shift": Key.shift,
            "return": Key.enter, "escape": Key.esc, "tab": Key.tab, "space": Key.space,
            "delete": Key.backspace,
        }
        if name in special:
            return special[name]
        if name.startswith("f") and name[1:].isdigit():
            return getattr(Key, name)
        return KeyCode.from_char(name)

    def press(self, shortcut: Shortcut) -> None:
        self.check()
        ctl = self._ctl()
        mods = [self._key(m) for m in shortcut.modifiers]
        key = self._key(shortcut.key)
        for m in mods:
            ctl.press(m)
        try:
            ctl.press(key)
            ctl.release(key)
        finally:
            for m in reversed(mods):
                ctl.release(m)

    def type_text(self, text: str) -> None:
        self.check()
        self._ctl().type(text)
