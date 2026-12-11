"""Load and validate HandExit's YAML config into dataclasses.

Errors fail fast with a :class:`ConfigError` whose message names the offending YAML key,
e.g. ``settings.yaml: camera.fps: expected a positive integer, got 'fast'``.
"""

from __future__ import annotations

import dataclasses
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, get_args, get_origin, get_type_hints

import yaml

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_DIR = PROJECT_ROOT / "config"

AppName = Literal["meet", "facetime", "whatsapp", "zoom", "teams"]

BUILTIN_GESTURES: frozenset[str] = frozenset(
    {"fist", "open_palm", "point_up", "thumb_down", "thumb_up", "victory", "love_you"}
)
CUSTOM_GESTURES: frozenset[str] = frozenset({
    "call_me", "heart_hands", "ok_sign", "rock_on", "finger_heart", "finger_gun", "pinch",
    "crossed_fingers",
    # two hands
    "x_cross", "both_palms", "time_out", "pray", "finger_frame",
})
# Movements, not poses: no hold, they fire as soon as the movement is recognised.
MOTION_GESTURES: frozenset[str] = frozenset(
    {"wave", "swipe_left", "swipe_right", "fist_burst", "air_circle"})
KNOWN_GESTURES: frozenset[str] = BUILTIN_GESTURES | CUSTOM_GESTURES | MOTION_GESTURES

KNOWN_EFFECTS: frozenset[str] = frozenset(
    {"emoji_burst", "particles", "glitch", "checkmark", "flames", "face_zoom", "brb_screen",
     "thank_you", "wave_hello", "emoji_ring", "explosion"}
)
KNOWN_ACTIONS: frozenset[str] = frozenset(
    {"fake_bad_connection", "emergency_exit", "play_sound", "toggle_pause", "toggle_mic",
     "raise_hand", "snapshot", "cycle_theme"}
)
# Actions that leave a meeting or send a message: they must have a confirm countdown.
DESTRUCTIVE_ACTIONS: frozenset[str] = frozenset({"emergency_exit"})

PARTICLE_KINDS: frozenset[str] = frozenset({"confetti", "hearts", "fireworks", "mini_hearts"})
# Where on the hand an effect spawns (params.anchor); see tracking/types.ANCHOR_LANDMARKS.
ANCHORS: frozenset[str] = frozenset({"wrist", "index_tip", "thumb_tip", "palm", "fingertips"})

_SHORTCUT_RE = re.compile(r"^((cmd|ctrl|alt|shift)\+)*([a-z0-9]|return|escape|esc|tab|space|delete|f[0-9]{1,2})$")
# "menu:Video > Mute": click a menu-bar item by name instead of sending keys.
_MENU_RE = re.compile(r"^menu:\s*[^>\s][^>]*(>\s*[^>\s][^>]*)+$")
_PROFILE_SHORTCUT_KEYS = ("toggle_mic", "toggle_camera", "open_chat", "leave", "leave_confirm",
                          "raise_hand")


class ConfigError(ValueError):
    """A config file is missing, malformed or has an invalid value."""


# --------------------------------------------------------------------------- dataclasses


@dataclass
class CameraSettings:
    index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    mirror: bool = True


@dataclass
class RecognitionSettings:
    model_path: str = "models/gesture_recognizer.task"
    input_width: int = 640
    num_hands: int = 2
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    min_gesture_score: float = 0.6

    def resolved_model_path(self) -> Path:
        p = Path(self.model_path).expanduser()
        return p if p.is_absolute() else PROJECT_ROOT / p


@dataclass
class EngineSettings:
    smoothing_window: int = 8
    smoothing_ratio: float = 0.7
    heart_hands_threshold: float = 0.35
    # A hold restarts if the wrist moves more than this fraction of the frame width.
    hold_move_limit: float = 0.08


@dataclass
class OutputSettings:
    vcam: bool = True
    preview: bool = True
    hud_in_vcam: bool = False
    vcam_mirror: bool = False
    max_particles: int = 400


@dataclass
class AppProfile:
    process_name: str = ""
    toggle_mic: str = ""
    toggle_camera: str = ""
    open_chat: str = ""
    leave: str = ""
    leave_confirm: str = ""
    raise_hand: str = ""
    url_match: str = ""


@dataclass
class Settings:
    dry_run: bool = True
    target_app: AppName = "zoom"
    camera: CameraSettings = field(default_factory=CameraSettings)
    recognition: RecognitionSettings = field(default_factory=RecognitionSettings)
    engine: EngineSettings = field(default_factory=EngineSettings)
    output: OutputSettings = field(default_factory=OutputSettings)
    mute_on_glitch: bool = True
    pause_hotkey: str = "<ctrl>+<alt>+p"
    snapshot_dir: str = "~/Pictures/HandExit"
    app_profiles: dict[str, AppProfile] = field(default_factory=dict)


@dataclass
class Binding:
    gesture: str
    cooldown_ms: int
    hold_ms: int = 0  # required for poses; motion gestures have none
    confirm_ms: int = 0
    effect: str | None = None
    action: str | None = None
    duration_ms: int | None = None
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def destructive(self) -> bool:
        return self.action in DESTRUCTIVE_ACTIONS


@dataclass
class Config:
    settings: Settings
    bindings: list[Binding]

    def binding_for(self, gesture: str) -> Binding | None:
        return next((b for b in self.bindings if b.gesture == gesture), None)


# --------------------------------------------------------------------------- parsing


def _coerce(value: Any, tp: Any, key: str) -> Any:
    """Check ``value`` against type hint ``tp``; return the (possibly converted) value."""
    origin = get_origin(tp)

    if origin is Literal:
        choices = get_args(tp)
        if value not in choices:
            raise ConfigError(f"{key}: expected one of {list(choices)}, got {value!r}")
        return value

    if origin is not None and type(None) in get_args(tp):  # Optional[X] / X | None
        if value is None:
            return None
        inner = [a for a in get_args(tp) if a is not type(None)]
        return _coerce(value, inner[0], key)

    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{key}: expected a mapping, got {type(value).__name__}")
        _, val_tp = get_args(tp)
        return {str(k): _coerce(v, val_tp, f"{key}.{k}") for k, v in value.items()}

    if dataclasses.is_dataclass(tp):
        return _build(tp, value, key)

    if tp is Any:
        return value
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{key}: expected true/false, got {value!r}")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{key}: expected an integer, got {value!r}")
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{key}: expected a number, got {value!r}")
        return float(value)
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{key}: expected a string, got {value!r}")
        return value
    raise ConfigError(f"{key}: unsupported type {tp!r}")  # pragma: no cover


def _build(cls: type, data: Any, prefix: str = "") -> Any:
    """Build dataclass ``cls`` from a mapping, rejecting unknown and missing keys."""
    where = prefix or "top level"
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(data).__name__}")

    hints = get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(map(str, data)) - set(fields))
    if unknown:
        dotted = ", ".join(f"{prefix}.{k}" if prefix else k for k in unknown)
        raise ConfigError(f"unknown key(s): {dotted} (valid: {', '.join(fields)})")

    kwargs: dict[str, Any] = {}
    for name, f in fields.items():
        key = f"{prefix}.{name}" if prefix else name
        if name in data:
            kwargs[name] = _coerce(data[name], hints[name], key)
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            raise ConfigError(f"{key}: required key is missing")
    return cls(**kwargs)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def _validate_settings(s: Settings) -> None:
    c = s.camera
    _check(c.index >= 0, "camera.index: must be ≥ 0")
    _check(c.width > 0, "camera.width: must be a positive integer")
    _check(c.height > 0, "camera.height: must be a positive integer")
    _check(1 <= c.fps <= 120, "camera.fps: must be between 1 and 120")

    r = s.recognition
    _check(160 <= r.input_width <= 1920, "recognition.input_width: must be between 160 and 1920")
    _check(1 <= r.num_hands <= 4, "recognition.num_hands: must be between 1 and 4")
    for name in ("min_detection_confidence", "min_tracking_confidence", "min_gesture_score"):
        v = getattr(r, name)
        _check(0.0 <= v <= 1.0, f"recognition.{name}: must be between 0 and 1, got {v}")

    e = s.engine
    _check(e.smoothing_window >= 1, "engine.smoothing_window: must be ≥ 1")
    _check(0.0 < e.smoothing_ratio <= 1.0, "engine.smoothing_ratio: must be in (0, 1]")
    _check(e.heart_hands_threshold > 0, "engine.heart_hands_threshold: must be > 0")
    _check(0.0 <= e.hold_move_limit <= 1.0, "engine.hold_move_limit: must be between 0 and 1")

    _check(s.output.max_particles >= 0, "output.max_particles: must be ≥ 0")
    _check(bool(s.pause_hotkey.strip()), "pause_hotkey: must not be empty")
    _check(bool(s.snapshot_dir.strip()), "snapshot_dir: must not be empty")

    for app, prof in s.app_profiles.items():
        _check(app in get_args(AppName),
               f"app_profiles.{app}: unknown app (valid: {', '.join(get_args(AppName))})")
        for k in _PROFILE_SHORTCUT_KEYS:
            raw = getattr(prof, k).strip()
            if raw.lower().startswith("menu:"):
                _check(bool(_MENU_RE.match(raw)),
                       f"app_profiles.{app}.{k}: invalid menu path {raw!r} "
                       "(use e.g. 'menu:Video > Mute')")
                setattr(prof, k, raw)
                continue
            v = raw.lower()
            _check(v == "" or bool(_SHORTCUT_RE.match(v)),
                   f"app_profiles.{app}.{k}: invalid shortcut {raw!r} "
                   "(use e.g. 'cmd+shift+a' or 'menu:Video > Mute')")
            setattr(prof, k, v)


def _validate_binding(b: Binding, key: str, raw: dict[str, Any]) -> None:
    _check(b.gesture in KNOWN_GESTURES,
           f"{key}.gesture: unknown gesture {b.gesture!r} (valid: {', '.join(sorted(KNOWN_GESTURES))})")
    if b.gesture in MOTION_GESTURES:
        _check(b.hold_ms == 0 and b.confirm_ms == 0,
               f"{key}: {b.gesture!r} is a motion gesture: it has no hold_ms/confirm_ms, only cooldown_ms")
        _check(not b.destructive,
               f"{key}.action: destructive action {b.action!r} needs a held gesture with a countdown, "
               f"not the motion gesture {b.gesture!r}")
    else:
        _check("hold_ms" in raw, f"{key}.hold_ms: required key is missing")
    _check(b.hold_ms >= 0, f"{key}.hold_ms: must be ≥ 0")
    _check(b.cooldown_ms >= 0, f"{key}.cooldown_ms: must be ≥ 0")
    _check(b.confirm_ms >= 0, f"{key}.confirm_ms: must be ≥ 0")
    _check(b.effect is not None or b.action is not None,
           f"{key}: needs an 'effect' and/or an 'action'")
    if b.effect is not None:
        _check(b.effect in KNOWN_EFFECTS,
               f"{key}.effect: unknown effect {b.effect!r} (valid: {', '.join(sorted(KNOWN_EFFECTS))})")
    if b.action is not None:
        _check(b.action in KNOWN_ACTIONS,
               f"{key}.action: unknown action {b.action!r} (valid: {', '.join(sorted(KNOWN_ACTIONS))})")
    if b.duration_ms is not None:
        _check(b.duration_ms > 0, f"{key}.duration_ms: must be > 0")

    # Safety rule: destructive actions need a hold, a confirm countdown and a cancel path.
    if b.destructive:
        _check(b.hold_ms > 0, f"{key}.hold_ms: destructive action {b.action!r} needs hold_ms > 0")
        _check(b.confirm_ms > 0,
               f"{key}.confirm_ms: destructive action {b.action!r} needs a confirm countdown (confirm_ms > 0)")
        _check(b.gesture != "fist",
               f"{key}.gesture: 'fist' cancels countdowns, so it can't trigger destructive action {b.action!r}")

    if b.effect == "particles":
        kind = b.params.get("kind")
        _check(kind in PARTICLE_KINDS,
               f"{key}.params.kind: expected one of {sorted(PARTICLE_KINDS)}, got {kind!r}")
    if b.effect == "emoji_burst":
        _check(isinstance(b.params.get("emoji"), str) and b.params["emoji"] != "",
               f"{key}.params.emoji: emoji_burst needs an emoji string")
        count = b.params.get("count", 12)
        _check(isinstance(count, int) and not isinstance(count, bool) and 1 <= count <= 50,
               f"{key}.params.count: must be an integer between 1 and 50")
        _check(isinstance(b.params.get("sparkle", False), bool),
               f"{key}.params.sparkle: expected true/false")
    if "anchor" in b.params:
        _check(b.params["anchor"] in ANCHORS,
               f"{key}.params.anchor: expected one of {sorted(ANCHORS)}, got {b.params['anchor']!r}")
    if b.effect == "face_zoom" and "zoom" in b.params:
        z = b.params["zoom"]
        _check(isinstance(z, (int, float)) and not isinstance(z, bool) and 1.0 <= z <= 4.0,
               f"{key}.params.zoom: must be a number between 1 and 4")
    if b.action == "cycle_theme":
        step = b.params.get("step", 1)
        _check(step in (1, -1) and not isinstance(step, bool),
               f"{key}.params.step: cycle_theme step must be 1 or -1, got {step!r}")
    if b.action == "play_sound":
        _check(isinstance(b.params.get("sound"), str) and b.params["sound"] != "",
               f"{key}.params.sound: play_sound needs a sound name")
    if b.action == "emergency_exit":
        msg = b.params.get("message", "")
        _check(isinstance(msg, str), f"{key}.params.message: must be a string")


def _read_yaml(path: Path) -> Any:
    if not path.is_file():
        raise ConfigError(f"{path}: file not found")
    try:
        with path.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path.name}: invalid YAML: {exc}") from exc


def parse_settings(data: Any, source: str = "settings.yaml") -> Settings:
    try:
        settings = _build(Settings, data)
        _validate_settings(settings)
    except ConfigError as exc:
        raise ConfigError(f"{source}: {exc}") from None
    return settings


def parse_bindings(data: Any, source: str = "gestures.yaml") -> list[Binding]:
    try:
        if not isinstance(data, dict) or "bindings" not in data:
            raise ConfigError("bindings: required top-level key is missing")
        extra = sorted(set(map(str, data)) - {"bindings"})
        if extra:
            raise ConfigError(f"unknown key(s): {', '.join(extra)} (valid: bindings)")
        raw = data["bindings"]
        if not isinstance(raw, list):
            raise ConfigError("bindings: expected a list")
        bindings: list[Binding] = []
        seen: set[str] = set()
        for i, item in enumerate(raw):
            key = f"bindings[{i}]"
            b = _build(Binding, item, key)
            _validate_binding(b, key, item)
            if b.gesture in seen:
                raise ConfigError(f"{key}.gesture: {b.gesture!r} is bound more than once")
            seen.add(b.gesture)
            bindings.append(b)
    except ConfigError as exc:
        raise ConfigError(f"{source}: {exc}") from None
    return bindings


def load_config(config_dir: Path | str | None = None) -> Config:
    """Load ``settings.yaml`` and ``gestures.yaml`` from ``config_dir``."""
    d = Path(config_dir) if config_dir is not None else DEFAULT_CONFIG_DIR
    settings = parse_settings(_read_yaml(d / "settings.yaml"))
    bindings = parse_bindings(_read_yaml(d / "gestures.yaml"))
    if settings.target_app not in settings.app_profiles:
        log.warning("settings.yaml: no app_profiles.%s entry; built-in defaults will be used",
                    settings.target_app)
    log.debug("Loaded %d bindings from %s", len(bindings), d)
    return Config(settings=settings, bindings=bindings)
