from __future__ import annotations

import copy
import re
from pathlib import Path

import pytest
import yaml

from handexit.config import (
    DEFAULT_CONFIG_DIR,
    Binding,
    ConfigError,
    load_config,
    parse_bindings,
    parse_settings,
)
from handexit.main import apply_overrides, build_parser


@pytest.fixture
def settings_data() -> dict:
    return yaml.safe_load((DEFAULT_CONFIG_DIR / "settings.yaml").read_text())


@pytest.fixture
def gestures_data() -> dict:
    return yaml.safe_load((DEFAULT_CONFIG_DIR / "gestures.yaml").read_text())


# ----------------------------------------------------------------- shipped config


def test_shipped_config_loads() -> None:
    cfg = load_config()
    assert cfg.settings.dry_run is True, "must ship with dry-run on"
    assert cfg.settings.output.hud_in_vcam is False
    assert cfg.settings.camera.width == 1280 and cfg.settings.camera.fps == 30
    assert {b.gesture for b in cfg.bindings} == {
        "victory", "open_palm", "point_up", "thumb_up", "thumb_down", "heart_hands", "fist",
        "love_you", "call_me",
        "ok_sign", "rock_on", "finger_heart", "finger_gun", "pinch", "crossed_fingers",
        "x_cross", "both_palms", "time_out", "pray", "finger_frame",
        "wave", "swipe_left", "swipe_right", "fist_burst", "air_circle",
    }
    assert set(cfg.settings.app_profiles) == {"zoom", "meet", "teams", "facetime", "whatsapp"}


def test_shipped_bindings_values() -> None:
    cfg = load_config()
    def b(gesture: str) -> Binding:
        found = cfg.binding_for(gesture)
        assert found is not None, gesture
        return found

    exit_b = b("call_me")
    assert exit_b.destructive and exit_b.action == "emergency_exit"
    assert (exit_b.hold_ms, exit_b.confirm_ms, exit_b.cooldown_ms) == (2000, 3000, 30000)
    assert "urgent" in exit_b.params["message"]
    pause = b("open_palm")
    assert (pause.action, pause.hold_ms, pause.cooldown_ms) == ("toggle_pause", 1000, 1500)
    glitch = b("victory")
    assert glitch.effect == "glitch" and glitch.action == "fake_bad_connection"
    assert (glitch.hold_ms, glitch.cooldown_ms, glitch.duration_ms) == (1500, 10000, 8000)
    assert (b("point_up").params["sound"], b("point_up").hold_ms, b("point_up").cooldown_ms) == \
        ("doorbell", 1000, 8000)
    assert (b("thumb_up").params["emoji"], b("thumb_up").hold_ms, b("thumb_up").cooldown_ms) == \
        ("👍", 400, 2000)
    assert (b("thumb_down").params["emoji"], b("thumb_down").hold_ms, b("thumb_down").cooldown_ms) == \
        ("👎", 500, 2000)
    assert (b("fist").params["kind"], b("fist").hold_ms, b("fist").cooldown_ms) == ("confetti", 800, 4000)
    assert (b("love_you").params["kind"], b("love_you").hold_ms) == ("fireworks", 600)
    assert (b("heart_hands").params["kind"], b("heart_hands").hold_ms) == ("hearts", 500)


@pytest.mark.parametrize("gesture,hold,cooldown,effect,action", [
    ("ok_sign", 500, 2000, "checkmark", None),
    ("rock_on", 600, 3000, "flames", None),
    ("finger_heart", 500, 2000, "particles", None),
    ("finger_gun", 400, 1500, "emoji_burst", "play_sound"),
    ("pinch", 700, 5000, "face_zoom", None),
    ("crossed_fingers", 600, 3000, "emoji_burst", None),
])
def test_shipped_gesture_pack(gesture: str, hold: int, cooldown: int, effect: str,
                              action: str | None) -> None:
    b = load_config().binding_for(gesture)
    assert b is not None
    assert (b.hold_ms, b.cooldown_ms, b.effect, b.action, b.confirm_ms) == \
        (hold, cooldown, effect, action, 0)


def test_shipped_gesture_pack_params() -> None:
    cfg = load_config()
    gun = cfg.binding_for("finger_gun")
    assert gun is not None and gun.params == {"emoji": "💥", "count": 8, "sound": "pew",
                                              "anchor": "index_tip"}
    fh = cfg.binding_for("finger_heart")
    assert fh is not None and fh.params["kind"] == "mini_hearts"
    cf = cfg.binding_for("crossed_fingers")
    assert cf is not None and cf.params["emoji"] == "🍀" and cf.params["sparkle"] is True
    pinch = cfg.binding_for("pinch")
    assert pinch is not None and pinch.duration_ms == 3000 and pinch.params["zoom"] == 1.6


def test_zoom_profile_shortcuts() -> None:
    zoom = load_config().settings.app_profiles["zoom"]
    assert zoom.process_name == "zoom.us"
    assert zoom.toggle_mic == "cmd+shift+a"
    assert zoom.leave_confirm == "return"


def test_model_path_resolves_relative_to_project() -> None:
    p = load_config().settings.recognition.resolved_model_path()
    assert p.is_absolute() and p.name == "gesture_recognizer.task"


# ----------------------------------------------------------------- settings errors


def test_empty_settings_use_defaults() -> None:
    s = parse_settings({})
    assert s.dry_run is True and s.camera.fps == 30 and s.app_profiles == {}


@pytest.mark.parametrize(
    ("mutate", "key"),
    [
        (lambda d: d["camera"].update(fps="fast"), "camera.fps"),
        (lambda d: d["camera"].update(fps=0), "camera.fps"),
        (lambda d: d["camera"].update(width=-1), "camera.width"),
        (lambda d: d.update(dry_run="yes please"), "dry_run"),
        (lambda d: d.update(target_app="skype"), "target_app"),
        (lambda d: d["recognition"].update(min_gesture_score=1.5), "recognition.min_gesture_score"),
        (lambda d: d["engine"].update(smoothing_ratio=0), "engine.smoothing_ratio"),
        (lambda d: d["camera"].update(fsp=30), "camera.fsp"),
        (lambda d: d.update(colour="red"), "colour"),
        (lambda d: d["app_profiles"]["zoom"].update(toggle_mic="command shift A"), "app_profiles.zoom.toggle_mic"),
        (lambda d: d["app_profiles"].update(skype={"leave": "cmd+w"}), "app_profiles.skype"),
        (lambda d: d.update(camera=[1, 2]), "camera"),
    ],
)
def test_bad_settings_name_the_key(settings_data: dict, mutate, key: str) -> None:
    data = copy.deepcopy(settings_data)
    mutate(data)
    with pytest.raises(ConfigError, match=r"settings\.yaml: .*" + key.replace(".", r"\.")):
        parse_settings(data)


def test_int_accepted_for_float(settings_data: dict) -> None:
    settings_data["engine"]["smoothing_ratio"] = 1
    assert parse_settings(settings_data).engine.smoothing_ratio == 1.0


def test_shortcuts_are_normalized(settings_data: dict) -> None:
    settings_data["app_profiles"]["zoom"]["toggle_mic"] = "Cmd+Shift+A"
    assert parse_settings(settings_data).app_profiles["zoom"].toggle_mic == "cmd+shift+a"


# ----------------------------------------------------------------- binding errors


def _bad_binding(gestures_data: dict, index: int, **changes) -> dict:
    data = copy.deepcopy(gestures_data)
    data["bindings"][index].update(changes)
    return data


@pytest.mark.parametrize(
    ("index", "changes", "key"),
    [
        (0, {"gesture": "moonwalk"}, r"bindings\[0\]\.gesture"),
        (0, {"hold_ms": "long"}, r"bindings\[0\]\.hold_ms"),
        (0, {"hold_ms": -5}, r"bindings\[0\]\.hold_ms"),
        (0, {"effect": "sparkles"}, r"bindings\[0\]\.effect"),
        (0, {"action": "explode"}, r"bindings\[0\]\.action"),
        (0, {"holdms": 100}, r"bindings\[0\]\.holdms"),
        (0, {"duration_ms": 0}, r"bindings\[0\]\.duration_ms"),
        (1, {"confirm_ms": 0}, r"bindings\[1\]\.confirm_ms"),    # destructive without countdown
        (1, {"hold_ms": 0}, r"bindings\[1\]\.hold_ms"),          # destructive without hold
        (3, {"params": {"count": 12}}, r"bindings\[3\]\.params\.emoji"),
        (3, {"params": {"emoji": "x", "count": 500}}, r"bindings\[3\]\.params\.count"),
        (5, {"params": {"kind": "snow"}}, r"bindings\[5\]\.params\.kind"),
        (2, {"params": {}}, r"bindings\[2\]\.params\.sound"),
    ],
)
def test_bad_bindings_name_the_key(gestures_data: dict, index: int, changes: dict, key: str) -> None:
    with pytest.raises(ConfigError, match=r"gestures\.yaml: .*" + key):
        parse_bindings(_bad_binding(gestures_data, index, **changes))


def test_binding_needs_effect_or_action(gestures_data: dict) -> None:
    data = copy.deepcopy(gestures_data)
    del data["bindings"][8]["action"]
    with pytest.raises(ConfigError, match=r"bindings\[8\]: needs an 'effect' and/or an 'action'"):
        parse_bindings(data)


def test_missing_required_binding_key(gestures_data: dict) -> None:
    data = copy.deepcopy(gestures_data)
    del data["bindings"][0]["cooldown_ms"]
    with pytest.raises(ConfigError, match=r"bindings\[0\]\.cooldown_ms: required key is missing"):
        parse_bindings(data)


def test_duplicate_gesture_rejected(gestures_data: dict) -> None:
    data = copy.deepcopy(gestures_data)
    data["bindings"].append(copy.deepcopy(data["bindings"][3]))
    with pytest.raises(ConfigError, match=r"bound more than once"):
        parse_bindings(data)


def test_fist_cannot_trigger_destructive_action(gestures_data: dict) -> None:
    data = copy.deepcopy(gestures_data)
    data["bindings"] = [b for b in data["bindings"] if b["gesture"] != "fist"]
    data["bindings"][1]["gesture"] = "fist"
    with pytest.raises(ConfigError, match=r"'fist' cancels countdowns"):
        parse_bindings(data)


@pytest.mark.parametrize("data", [None, {}, {"bindings": "nope"}, {"bindings": [], "extra": 1}])
def test_bad_gestures_top_level(data) -> None:
    with pytest.raises(ConfigError, match=r"gestures\.yaml"):
        parse_bindings(data)


# ----------------------------------------------------------------- files


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="file not found"):
        load_config(tmp_path)


def test_invalid_yaml(tmp_path: Path) -> None:
    (tmp_path / "settings.yaml").write_text("camera: [unclosed\n")
    (tmp_path / "gestures.yaml").write_text("bindings: []\n")
    with pytest.raises(ConfigError, match=r"settings\.yaml: invalid YAML"):
        load_config(tmp_path)


def test_load_from_custom_dir(tmp_path: Path) -> None:
    (tmp_path / "settings.yaml").write_text("dry_run: false\ntarget_app: meet\n")
    (tmp_path / "gestures.yaml").write_text(
        "bindings:\n  - {gesture: thumb_up, hold_ms: 100, cooldown_ms: 100, effect: emoji_burst,"
        " params: {emoji: '👍'}}\n"
    )
    cfg = load_config(tmp_path)
    assert cfg.settings.dry_run is False and cfg.settings.target_app == "meet"
    assert len(cfg.bindings) == 1


# ----------------------------------------------------------------- CLI overrides


def test_cli_overrides() -> None:
    args = build_parser().parse_args(
        ["--app", "teams", "--camera", "1", "--live", "--no-vcam", "--width", "640", "--fps", "15"]
    )
    s = apply_overrides(load_config(), args).settings
    assert s.target_app == "teams" and s.camera.index == 1 and s.dry_run is False
    assert s.output.vcam is False and s.output.preview is True
    assert s.camera.width == 640 and s.camera.height == 720 and s.camera.fps == 15


def test_cli_defaults_keep_settings() -> None:
    s = apply_overrides(load_config(), build_parser().parse_args([])).settings
    assert s.dry_run is True and s.target_app == "meet" and s.output.vcam is True


def test_cli_dry_run_and_live_are_exclusive() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--dry-run", "--live"])


def test_cli_rejects_bad_numbers() -> None:
    with pytest.raises(ConfigError, match="--fps"):
        apply_overrides(load_config(), build_parser().parse_args(["--fps", "0"]))


def test_menu_paths_accepted(settings_data: dict) -> None:
    settings_data["app_profiles"]["facetime"]["leave"] = "menu:Video > End Call"
    s = parse_settings(settings_data)
    assert s.app_profiles["facetime"].leave == "menu:Video > End Call"  # case kept


@pytest.mark.parametrize("value", ["menu:", "menu:Video", "menu: > Mute", "cmd+shift+", "hyper+a"])
def test_bad_profile_values_rejected(settings_data: dict, value: str) -> None:
    settings_data["app_profiles"]["whatsapp"]["leave"] = value
    with pytest.raises(ConfigError, match="app_profiles.whatsapp.leave"):
        parse_settings(settings_data)


@pytest.mark.parametrize("app", ["meet", "facetime", "whatsapp", "zoom", "teams"])
def test_cli_accepts_all_apps(app: str) -> None:
    assert build_parser().parse_args(["--app", app]).app == app


@pytest.mark.parametrize("item,needle", [
    ({"gesture": "thumb_up", "hold_ms": 1, "cooldown_ms": 1, "effect": "emoji_burst",
      "params": {"emoji": "x", "anchor": "elbow"}}, "bindings[0].params.anchor"),
    ({"gesture": "thumb_up", "hold_ms": 1, "cooldown_ms": 1, "effect": "emoji_burst",
      "params": {"emoji": "x", "sparkle": "yes"}}, "bindings[0].params.sparkle"),
    ({"gesture": "pinch", "hold_ms": 1, "cooldown_ms": 1, "effect": "face_zoom",
      "params": {"zoom": 9}}, "bindings[0].params.zoom"),
    ({"gesture": "pinch", "hold_ms": 1, "cooldown_ms": 1, "effect": "warp"}, "bindings[0].effect"),
    ({"gesture": "finger_heart", "hold_ms": 1, "cooldown_ms": 1, "effect": "particles",
      "params": {"kind": "snow"}}, "bindings[0].params.kind"),
])
def test_gesture_pack_param_errors(item: dict, needle: str) -> None:
    with pytest.raises(ConfigError, match=re.escape(needle)):
        parse_bindings({"bindings": [item]})


def test_hold_move_limit_validated() -> None:
    assert parse_settings({"engine": {"hold_move_limit": 0.1}}).engine.hold_move_limit == 0.1
    with pytest.raises(ConfigError, match="engine.hold_move_limit"):
        parse_settings({"engine": {"hold_move_limit": 2}})


@pytest.mark.parametrize("gesture,hold,cooldown,effect,action", [
    ("x_cross", 800, 3000, None, "toggle_mic"),
    ("both_palms", 800, 5000, None, "raise_hand"),
    ("time_out", 1000, 3000, "brb_screen", None),
    ("pray", 600, 3000, "thank_you", None),
    ("finger_frame", 800, 5000, None, "snapshot"),
])
def test_shipped_two_hand_pack(gesture: str, hold: int, cooldown: int, effect: str | None,
                               action: str | None) -> None:
    b = load_config().binding_for(gesture)
    assert b is not None
    assert (b.hold_ms, b.cooldown_ms, b.effect, b.action) == (hold, cooldown, effect, action)


def test_shipped_raise_hand_shortcuts() -> None:
    p = load_config().settings.app_profiles
    assert p["meet"].raise_hand == "cmd+ctrl+h"
    assert p["meet"].toggle_mic == "cmd+d"
    assert p["facetime"].raise_hand == "" and p["whatsapp"].raise_hand == ""


def test_raise_hand_shortcut_validated(settings_data: dict) -> None:
    data = copy.deepcopy(settings_data)
    data["app_profiles"]["meet"]["raise_hand"] = "cmd+hyper+h"
    with pytest.raises(ConfigError, match=r"app_profiles\.meet\.raise_hand"):
        parse_settings(data)


def test_snapshot_dir_setting() -> None:
    assert load_config().settings.snapshot_dir == "~/Pictures/HandExit"
    with pytest.raises(ConfigError, match="snapshot_dir"):
        parse_settings({"snapshot_dir": "  "})


# ----------------------------------------------------------------- motion gestures


def test_shipped_motion_bindings() -> None:
    cfg = load_config()
    expect = {"wave": (3000, "wave_hello", None), "swipe_left": (1000, None, "cycle_theme"),
              "swipe_right": (1000, None, "cycle_theme"), "fist_burst": (3000, "explosion", None),
              "air_circle": (3000, "emoji_ring", None)}
    for g, (cooldown, effect, action) in expect.items():
        b = cfg.binding_for(g)
        assert b is not None, g
        assert (b.cooldown_ms, b.effect, b.action, b.hold_ms, b.confirm_ms) == (cooldown, effect, action, 0, 0)
    assert cfg.binding_for("swipe_left").params["step"] == -1  # type: ignore[union-attr]
    assert cfg.binding_for("swipe_right").params["step"] == 1  # type: ignore[union-attr]


def test_motion_gesture_lists_agree() -> None:
    from handexit.config import MOTION_GESTURES
    from handexit.tracking import motion

    assert MOTION_GESTURES == motion.MOTION_GESTURES == set(motion.SUPPRESSES)


@pytest.mark.parametrize("item,needle", [
    ({"gesture": "wave", "hold_ms": 500, "cooldown_ms": 1, "effect": "wave_hello"},
     "bindings[0]: 'wave' is a motion gesture"),
    ({"gesture": "wave", "cooldown_ms": 1, "confirm_ms": 3000, "action": "emergency_exit"},
     "bindings[0]"),
    ({"gesture": "thumb_up", "cooldown_ms": 1, "effect": "emoji_burst", "params": {"emoji": "x"}},
     "bindings[0].hold_ms: required key is missing"),
    ({"gesture": "swipe_left", "cooldown_ms": 1, "action": "cycle_theme", "params": {"step": 2}},
     "bindings[0].params.step"),
    ({"gesture": "air_circle", "cooldown_ms": 1, "effect": "spin"}, "bindings[0].effect"),
])
def test_motion_binding_errors(item: dict, needle: str) -> None:
    with pytest.raises(ConfigError, match=re.escape(needle)):
        parse_bindings({"bindings": [item]})


def test_motion_gesture_cannot_be_destructive() -> None:
    with pytest.raises(ConfigError, match="destructive action 'emergency_exit'"):
        parse_bindings({"bindings": [{"gesture": "fist_burst", "cooldown_ms": 1,
                                      "action": "emergency_exit"}]})
