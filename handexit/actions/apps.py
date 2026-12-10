"""Per-app shortcut profiles and step parsing.

A profile entry is either a key shortcut (``"cmd+shift+a"``), a menu-bar item to click
(``"menu:Video > Mute"``) or ``""`` (not available). The shipped ``settings.yaml`` holds
the real values; :data:`DEFAULT_PROFILES` is only used if an app has no entry there.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from handexit.config import AppProfile, Settings

MODIFIER_ORDER = ("ctrl", "alt", "shift", "cmd")
MODIFIER_SYMBOLS = {"ctrl": "⌃", "alt": "⌥", "shift": "⇧", "cmd": "⌘"}
KEY_ALIASES = {"esc": "escape"}

APP_LABELS = {"meet": "Google Meet", "facetime": "FaceTime", "whatsapp": "WhatsApp",
              "zoom": "Zoom", "teams": "Teams"}

# Google Meet call URLs look like meet.google.com/abc-defg-hij (not the landing page).
MEET_CALL_RE = re.compile(r"meet\.google\.com/[a-z]{3}-[a-z]{4}-[a-z]{3}(?:[/?#]|$)")


@dataclass(frozen=True)
class Shortcut:
    modifiers: tuple[str, ...]
    key: str

    def __str__(self) -> str:
        mods = "".join(MODIFIER_SYMBOLS[m] for m in self.modifiers)
        return f"{mods}{self.key.upper() if len(self.key) == 1 else self.key.capitalize()}"


@dataclass(frozen=True)
class MenuPath:
    items: tuple[str, ...]

    def __str__(self) -> str:
        return "menu " + " > ".join(self.items)


Step = Shortcut | MenuPath


def parse_step(value: str) -> Step | None:
    """Parse a profile entry; ``""`` → None. Values were validated by config.py."""
    value = value.strip()
    if not value:
        return None
    if value.lower().startswith("menu:"):
        items = tuple(part.strip() for part in value[5:].split(">"))
        return MenuPath(items)
    parts = value.lower().split("+")
    key = KEY_ALIASES.get(parts[-1], parts[-1])
    mods = set(parts[:-1])
    return Shortcut(tuple(m for m in MODIFIER_ORDER if m in mods), key)


DEFAULT_PROFILES: dict[str, AppProfile] = {
    "meet": AppProfile(process_name="Google Chrome", url_match="meet.google.com",
                       toggle_mic="cmd+d", toggle_camera="cmd+e", open_chat="cmd+ctrl+c",
                       leave="cmd+w", raise_hand="cmd+ctrl+h"),
    "facetime": AppProfile(process_name="FaceTime"),
    "whatsapp": AppProfile(process_name="WhatsApp", toggle_mic="cmd+shift+m", leave="escape"),
    "zoom": AppProfile(process_name="zoom.us", toggle_mic="cmd+shift+a", toggle_camera="cmd+shift+v",
                       open_chat="cmd+shift+h", leave="cmd+w", leave_confirm="return",
                       raise_hand="alt+y"),
    "teams": AppProfile(process_name="Microsoft Teams", toggle_mic="cmd+shift+m",
                        toggle_camera="cmd+shift+o", leave="cmd+shift+h",
                        raise_hand="cmd+shift+k"),
}


def resolve_profile(settings: Settings) -> AppProfile:
    """The target app's profile: from settings.yaml if present, else the built-in default."""
    return settings.app_profiles.get(settings.target_app) or DEFAULT_PROFILES[settings.target_app]


def app_label(app: str) -> str:
    return APP_LABELS.get(app, app)


def url_matches(url: str, url_match: str) -> bool:
    """Does a browser tab URL belong to the meeting? Meet needs an actual call URL."""
    if url_match == "meet.google.com":
        return bool(MEET_CALL_RE.search(url))
    return url_match in url
