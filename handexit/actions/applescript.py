"""AppleScript helpers: is an app running, bring it to the front, find a browser tab,
click a menu item. Everything goes through :class:`AppleScript.run`, so tests can swap in
a fake runner and never execute real AppleScript.

Apps are only ever *told* to do something after ``is running`` returns true, because
``tell application "X"`` launches X if it isn't running.
"""

from __future__ import annotations

import logging
import subprocess
from typing import Callable

log = logging.getLogger(__name__)

Runner = Callable[[str, float], str]


class AppleScriptError(RuntimeError):
    """osascript failed (permission denied, app missing, timeout, …)."""


AUTOMATION_HINT = (
    "If macOS asked for permission to control an app, allow it. Otherwise check System "
    "Settings → Privacy & Security → Automation (and Accessibility, for menu clicks) for "
    "your terminal or IDE."
)


def osascript(script: str, timeout: float = 5.0) -> str:
    try:
        proc = subprocess.run(["osascript", "-e", script], capture_output=True, text=True,
                              timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise AppleScriptError(f"AppleScript timed out after {timeout:.0f}s") from exc
    except FileNotFoundError as exc:  # pragma: no cover - osascript is part of macOS
        raise AppleScriptError("osascript not found") from exc
    if proc.returncode != 0:
        raise AppleScriptError(proc.stderr.strip() or f"osascript exited {proc.returncode}")
    return proc.stdout.strip()


def quote(text: str) -> str:
    """An AppleScript string literal."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


class AppleScript:
    def __init__(self, runner: Runner = osascript) -> None:
        self._run = runner

    def run(self, script: str, timeout: float = 5.0) -> str:
        log.debug("AppleScript: %s", script.replace("\n", " ⏎ "))
        return self._run(script, timeout)

    # ------------------------------------------------------------------ apps

    def is_running(self, app: str) -> bool:
        return self.run(f"application {quote(app)} is running") == "true"

    def activate(self, app: str) -> None:
        self.run(f"tell application {quote(app)} to activate")

    def frontmost_process(self) -> str:
        return self.run('tell application "System Events" to get name of first application '
                        "process whose frontmost is true")

    # ------------------------------------------------------------------ browser tabs (Chromium family)

    def browser_tabs(self, browser: str) -> list[tuple[int, int, str]]:
        """(window index, tab index, URL) for every tab, front window first."""
        script = f"""
tell application {quote(browser)}
  set out to ""
  set wi to 0
  repeat with w in windows
    set wi to wi + 1
    set ti to 0
    repeat with t in tabs of w
      set ti to ti + 1
      set out to out & wi & (ASCII character 9) & ti & (ASCII character 9) & (URL of t) & linefeed
    end repeat
  end repeat
  return out
end tell"""
        tabs: list[tuple[int, int, str]] = []
        for line in self.run(script).splitlines():
            parts = line.split("\t", 2)
            if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
                tabs.append((int(parts[0]), int(parts[1]), parts[2]))
        return tabs

    def focus_tab(self, browser: str, window: int, tab: int) -> None:
        self.run(f"""
tell application {quote(browser)}
  set w to window {int(window)}
  set active tab index of w to {int(tab)}
  set index of w to 1
  activate
end tell""")

    def active_tab_url(self, browser: str) -> str:
        return self.run(f"tell application {quote(browser)} to get URL of active tab of front window")

    # ------------------------------------------------------------------ menus

    @staticmethod
    def menu_reference(items: tuple[str, ...]) -> str:
        """('Video', 'Mute') → 'menu item "Mute" of menu "Video" of menu bar item "Video" of menu bar 1'."""
        if len(items) < 2:
            raise ValueError("a menu path needs a menu and an item")
        ref = f"menu bar item {quote(items[0])} of menu bar 1"
        ref = f"menu {quote(items[0])} of {ref}"
        for sub in items[1:-1]:
            ref = f"menu {quote(sub)} of menu item {quote(sub)} of {ref}"
        return f"menu item {quote(items[-1])} of {ref}"

    def click_menu(self, process: str, items: tuple[str, ...]) -> None:
        self.run(f'tell application "System Events" to tell process {quote(process)} to '
                 f"click {self.menu_reference(items)}")
