#!/usr/bin/env python3
"""List a running app's menu-bar items and their keyboard shortcuts.

Use it to fill in ``app_profiles`` in config/settings.yaml with the real values for your
app version and language. Run it *during a test call*: some apps (FaceTime, WhatsApp)
only show call items like Mute or End while a call is active.

    python scripts/probe_app.py "FaceTime"
    python scripts/probe_app.py "WhatsApp" --grep mute end leave hang

It only reads menus (via System Events); it never clicks anything or sends keys. Needs
the Accessibility permission for your terminal or IDE.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from handexit.actions.applescript import AppleScript, AppleScriptError, quote  # noqa: E402

# AXMenuItemCmdModifiers bits: 1 shift, 2 option, 4 control, 8 = no command key.
_SEP = "(ASCII character 9)"


def menu_script(process: str) -> str:
    return f"""
tell application "System Events" to tell process {quote(process)}
  set out to ""
  repeat with mb in menu bar items of menu bar 1
    set mbn to name of mb
    try
      repeat with mi in menu items of menu 1 of mb
        set n to name of mi
        if n is not missing value then
          set c to ""
          set m to ""
          try
            set c to value of attribute "AXMenuItemCmdChar" of mi
          end try
          try
            set m to value of attribute "AXMenuItemCmdModifiers" of mi
          end try
          set en to enabled of mi
          set out to out & mbn & {_SEP} & n & {_SEP} & c & {_SEP} & m & {_SEP} & en & linefeed
        end if
      end repeat
    end try
  end repeat
  return out
end tell"""


def shortcut_text(char: str, mods: str) -> str:
    """Return a config-style shortcut (e.g. 'cmd+shift+m'), or '' if there is none."""
    if not char or char == "missing value":
        return ""
    try:
        bits = int(mods) if mods and mods != "missing value" else 0
    except ValueError:
        bits = 0
    parts = []
    if bits & 4:
        parts.append("ctrl")
    if bits & 2:
        parts.append("alt")
    if bits & 1:
        parts.append("shift")
    if not bits & 8:
        parts.append("cmd")
    key = {"\r": "return", "\x1b": "escape", "\t": "tab", " ": "space"}.get(char, char.lower())
    return "+".join(parts + [key])


def parse(output: str) -> list[tuple[str, str, str, bool]]:
    rows = []
    for line in output.splitlines():
        parts = line.split("\t")
        if len(parts) >= 5:
            menu, item, char, mods, enabled = parts[:5]
            rows.append((menu, item, shortcut_text(char, mods), enabled == "true"))
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="List an app's menu items and shortcuts.")
    ap.add_argument("process", help='process name, e.g. "FaceTime", "WhatsApp", "Google Chrome"')
    ap.add_argument("--grep", nargs="*", default=[], help="only show items containing these words")
    args = ap.parse_args(argv)

    script = AppleScript()
    try:
        if not script.is_running(args.process):
            print(f"{args.process} isn't running. Open it (ideally in a test call) and retry.")
            return 1
        rows = parse(script.run(menu_script(args.process), timeout=20))
    except AppleScriptError as exc:
        print(f"Couldn't read menus: {exc}\nGive your terminal Accessibility permission: System "
              "Settings → Privacy & Security → Accessibility.")
        return 1

    words = [w.lower() for w in args.grep]
    print(f"{'menu item':<45} {'shortcut':<18} settings.yaml value")
    print("-" * 95)
    for menu, item, shortcut, enabled in rows:
        if words and not any(w in f"{menu} {item}".lower() for w in words):
            continue
        value = shortcut or f"menu:{menu} > {item}"
        flag = "" if enabled else "  (disabled now)"
        print(f"{menu + ' > ' + item:<45} {shortcut or '-':<18} \"{value}\"{flag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
