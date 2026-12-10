"""Action tests. Keyboard and AppleScript are always fakes (see conftest.py)."""

from __future__ import annotations

import threading
import wave
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from handexit.actions import applescript as applescript_mod
from handexit.actions import keyboard as keyboard_mod
from handexit.actions.applescript import AppleScript, AppleScriptError, quote
from handexit.actions.apps import (
    DEFAULT_PROFILES,
    MenuPath,
    Shortcut,
    parse_step,
    resolve_profile,
    url_matches,
)
from handexit.actions.base import ActionContext, Notice
from handexit.actions.keyboard import AccessibilityError, Keyboard
from handexit.actions.sequences import ActionRunner
from handexit.actions.sounds import SoundError, SoundPlayer, find_sound
from handexit.config import Binding, load_config

MEET_URL = "https://meet.google.com/abc-defg-hij?authuser=0"


# ============================================================ fakes


class FakeScript:
    """Pretend macOS: which apps run, which is in front, Chrome tabs, menu clicks."""

    def __init__(self, running: set[str] | None = None, front: str = "Finder",
                 tabs: list[tuple[int, int, str]] | None = None) -> None:
        self.running = running if running is not None else {"Google Chrome", "FaceTime", "WhatsApp", "zoom.us"}
        self.front = front
        self.tabs = tabs if tabs is not None else [(1, 1, "https://mail.google.com/"), (1, 2, MEET_URL)]
        self.active_tab = (1, 1)
        self.calls: list[tuple] = []
        self.fail: set[str] = set()
        self.steal_focus_after: int | None = None  # make another app grab focus later

    def _call(self, name: str, *args: object) -> None:
        self.calls.append((name, *args))
        if name in self.fail:
            raise AppleScriptError(f"{name} failed")

    def is_running(self, app: str) -> bool:
        self._call("is_running", app)
        return app in self.running

    def activate(self, app: str) -> None:
        self._call("activate", app)
        self.front = app

    def frontmost_process(self) -> str:
        self._call("frontmost_process")
        if self.steal_focus_after is not None:
            self.steal_focus_after -= 1
            if self.steal_focus_after < 0:
                self.front = "Slack"
        return self.front

    def browser_tabs(self, browser: str) -> list[tuple[int, int, str]]:
        self._call("browser_tabs", browser)
        return list(self.tabs)

    def focus_tab(self, browser: str, window: int, tab: int) -> None:
        self._call("focus_tab", browser, window, tab)
        self.front = browser
        self.active_tab = (window, tab)

    def active_tab_url(self, browser: str) -> str:
        self._call("active_tab_url", browser)
        return next((u for w, t, u in self.tabs if (w, t) == self.active_tab), "")

    def click_menu(self, process: str, items: tuple[str, ...]) -> None:
        self._call("click_menu", process, items)

    def mutating(self) -> list[tuple]:
        return [c for c in self.calls if c[0] in ("activate", "focus_tab", "click_menu")]


class FakeKeyboard:
    def __init__(self, script: FakeScript | None = None, trusted: bool = True) -> None:
        self.trusted = trusted
        self.script = script
        self.sent: list[tuple[str, object, str]] = []  # (kind, value, front app at the time)

    def check(self) -> None:
        if not self.trusted:
            raise AccessibilityError(keyboard_mod.ACCESSIBILITY_HELP)

    def _front(self) -> str:
        return self.script.front if self.script else "?"

    def press(self, shortcut: Shortcut) -> None:
        self.check()
        self.sent.append(("press", str(shortcut), self._front()))

    def type_text(self, text: str) -> None:
        self.check()
        self.sent.append(("type", text, self._front()))


class FakeSounds(SoundPlayer):
    def __init__(self, tmp: Path) -> None:
        super().__init__(tmp)
        for name in ("doorbell", "pew"):
            (tmp / f"{name}.wav").write_bytes(b"RIFF")
        self.played: list[str] = []

    def play(self, name: str) -> Path:
        path = self.resolve(name)
        self.played.append(name)
        return path


class InlineExecutor:
    """Runs submitted work immediately (deterministic tests)."""

    def submit(self, fn, *args):  # noqa: ANN001, ANN201
        from concurrent.futures import Future

        fut: Future = Future()
        try:
            fut.set_result(fn(*args))
        except BaseException as exc:  # noqa: BLE001
            fut.set_exception(exc)
        return fut

    def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
        pass


@pytest.fixture
def world(tmp_path: Path):  # noqa: ANN201
    cfg = load_config()
    script = FakeScript()
    kb = FakeKeyboard(script)
    notices: list[Notice] = []
    runner = ActionRunner(cfg.settings, notices.append, script=script, keyboard=kb,  # type: ignore[arg-type]
                          sounds=FakeSounds(tmp_path), executor=InlineExecutor(),  # type: ignore[arg-type]
                          sleep=lambda s: None, waiter=lambda ev, s: ev.is_set())
    return SimpleNamespace(cfg=cfg, s=cfg.settings, script=script, kb=kb, notices=notices, runner=runner)


def binding(cfg, gesture: str) -> Binding:  # noqa: ANN001
    b = cfg.binding_for(gesture)
    assert b is not None
    return b


EXIT = "call_me"
GLITCH = "victory"
SOUND = "point_up"
PAUSE = "open_palm"


# ============================================================ apps / parsing


@pytest.mark.parametrize("value,expected", [
    ("cmd+shift+a", Shortcut(("shift", "cmd"), "a")),
    ("shift+cmd+a", Shortcut(("shift", "cmd"), "a")),
    ("cmd+ctrl+c", Shortcut(("ctrl", "cmd"), "c")),
    ("escape", Shortcut((), "escape")),
    ("esc", Shortcut((), "escape")),
    ("menu:Video > Mute", MenuPath(("Video", "Mute"))),
    ("menu: Call >  End Call ", MenuPath(("Call", "End Call"))),
    ("", None),
])
def test_parse_step(value: str, expected: object) -> None:
    assert parse_step(value) == expected


def test_step_descriptions() -> None:
    assert str(Shortcut(("ctrl", "shift", "cmd"), "c")) == "⌃⇧⌘C"
    assert str(Shortcut((), "return")) == "Return"
    assert str(MenuPath(("Video", "Mute"))) == "menu Video > Mute"


@pytest.mark.parametrize("url,ok", [
    (MEET_URL, True),
    ("https://meet.google.com/abc-defg-hij", True),
    ("https://meet.google.com/", False),
    ("https://meet.google.com/landing?authuser=1", False),
    ("https://example.com/?u=meet.google.com/abc-defg-hij", True),  # still a call-shaped URL
    ("https://calendar.google.com/", False),
])
def test_meet_url_matching(url: str, ok: bool) -> None:
    assert url_matches(url, "meet.google.com") is ok


def test_generic_url_matching() -> None:
    assert url_matches("https://teams.live.com/x", "teams.live.com")


def test_resolve_profile_falls_back_to_defaults() -> None:
    s = load_config().settings
    s.target_app = "facetime"
    assert resolve_profile(s).process_name == "FaceTime"
    del s.app_profiles["facetime"]
    assert resolve_profile(s) is DEFAULT_PROFILES["facetime"]


def test_shipped_profiles_for_users_apps() -> None:
    s = load_config().settings
    assert s.target_app == "meet"
    meet = s.app_profiles["meet"]
    assert (meet.process_name, meet.url_match, meet.toggle_mic, meet.leave) == \
        ("Google Chrome", "meet.google.com", "cmd+d", "cmd+w")
    assert s.app_profiles["whatsapp"].open_chat == ""  # never type into a random chat
    assert s.app_profiles["facetime"].open_chat == ""


# ============================================================ dry-run (default)


def test_dry_run_is_default(world) -> None:  # noqa: ANN001
    assert world.s.dry_run is True


def test_dry_run_emergency_exit_meet(world) -> None:  # noqa: ANN001
    res = world.runner.run_sync(binding(world.cfg, EXIT))
    assert res.ok
    assert res.steps == [
        "would bring Google Chrome (Google Meet tab) to the front",
        "would open the chat: ⌃⌘C",
        "would type 'So sorry — something urgent came up, I have to jump! 🙏'",
        "would press Return",
        "would wait 3s",
        "would bring Google Chrome (Google Meet tab) to the front",
        "would leave the meeting: ⌘W",
    ]
    assert world.kb.sent == [] and world.script.mutating() == []
    assert any("would leave Google Meet" in n.text for n in world.notices)


def test_dry_run_logs_steps(world, caplog: pytest.LogCaptureFixture) -> None:  # noqa: ANN001
    caplog.set_level("INFO")
    world.runner.run_sync(binding(world.cfg, GLITCH))
    assert "[fake_bad_connection] DRY RUN: would mute the mic: ⌘D" in caplog.text


@pytest.mark.parametrize("app", ["meet", "facetime", "whatsapp", "zoom", "teams"])
@pytest.mark.parametrize("gesture", [EXIT, GLITCH, SOUND, "finger_gun", "x_cross", "both_palms"])
def test_every_action_dry_runs_without_side_effects(world, app: str, gesture: str) -> None:  # noqa: ANN001
    world.s.target_app = app
    world.script.running |= {"Microsoft Teams"}
    res = world.runner.run_sync(binding(world.cfg, gesture))
    assert res is not None and res.steps
    assert all(step.startswith("would ") for step in res.steps)
    assert world.kb.sent == [] and world.script.mutating() == []
    assert world.runner.sounds.played == []


def test_dry_run_reports_missing_meet_tab(world) -> None:  # noqa: ANN001
    world.script.tabs = [(1, 1, "https://meet.google.com/")]  # landing page, not a call
    res = world.runner.run_sync(binding(world.cfg, EXIT))
    assert not res.ok and "no Google Meet call tab" in res.error
    assert res.steps[-1] == "would leave the meeting: ⌘W"  # the full plan is still shown
    assert any("live would fail" in n.text for n in world.notices)


def test_dry_run_reports_app_not_running(world) -> None:  # noqa: ANN001
    world.s.target_app = "whatsapp"
    world.script.running = set()
    res = world.runner.run_sync(binding(world.cfg, GLITCH))
    assert not res.ok and "WhatsApp isn't running" in res.error


def test_dry_run_sound_checks_file(world) -> None:  # noqa: ANN001
    res = world.runner.run_sync(binding(world.cfg, SOUND))
    assert res.ok and res.steps == ["would play doorbell.wav through the speakers"]
    b = replace(binding(world.cfg, SOUND), params={"sound": "trumpet"})
    res = world.runner.run_sync(b)
    assert not res.ok and "make_sounds.py" in res.error


# ============================================================ live: Google Meet


@pytest.fixture
def live(world):  # noqa: ANN001, ANN201
    world.s.dry_run = False
    return world


def test_live_meet_emergency_exit(live) -> None:  # noqa: ANN001
    res = live.runner.run_sync(binding(live.cfg, EXIT))
    assert res.ok, res.error
    assert ("focus_tab", "Google Chrome", 1, 2) in live.script.calls
    assert live.kb.sent == [
        ("press", "⌃⌘C", "Google Chrome"),
        ("type", "So sorry — something urgent came up, I have to jump! 🙏", "Google Chrome"),
        ("press", "Return", "Google Chrome"),
        ("press", "⌘W", "Google Chrome"),
    ]
    assert any(n.text == "Left Google Meet" for n in live.notices)


def test_live_meet_mute(live) -> None:  # noqa: ANN001
    res = live.runner.run_sync(binding(live.cfg, GLITCH))
    assert res.ok
    assert live.kb.sent == [("press", "⌘D", "Google Chrome")]
    assert any(n.kind == "muted" for n in live.notices)


def test_live_meet_without_call_tab_sends_nothing(live) -> None:  # noqa: ANN001
    live.script.tabs = [(1, 1, "https://docs.google.com/")]
    res = live.runner.run_sync(binding(live.cfg, EXIT))
    assert not res.ok and "no Google Meet call tab" in res.error
    assert live.kb.sent == []


def test_live_chrome_not_running(live) -> None:  # noqa: ANN001
    live.script.running = set()
    res = live.runner.run_sync(binding(live.cfg, GLITCH))
    assert not res.ok and "isn't running" in res.error
    assert live.kb.sent == [] and not any(c[0] == "browser_tabs" for c in live.script.calls)


def test_live_never_types_if_focus_is_stolen(live) -> None:  # noqa: ANN001
    # Chrome comes to the front, then Slack grabs focus before the message is typed.
    live.script.steal_focus_after = 3
    res = live.runner.run_sync(binding(live.cfg, EXIT))
    assert not res.ok and "stopped before sending keys" in res.error
    assert all(front == "Google Chrome" for _, _, front in live.kb.sent)
    assert ("type", "So sorry — something urgent came up, I have to jump! 🙏", "Slack") not in live.kb.sent
    assert not any(v == "⌘W" for _, v, _ in live.kb.sent)


def test_live_wrong_tab_active_stops(live) -> None:  # noqa: ANN001
    class NoTabSwitch(FakeScript):
        def focus_tab(self, browser: str, window: int, tab: int) -> None:
            self._call("focus_tab", browser, window, tab)
            self.front = browser  # Chrome in front, but the tab didn't change

    script = NoTabSwitch()
    live.runner.script = script
    live.kb.script = script
    res = live.runner.run_sync(binding(live.cfg, GLITCH))
    assert not res.ok and "isn't a Google Meet call" in res.error
    assert live.kb.sent == []


def test_live_activation_timeout(live) -> None:  # noqa: ANN001
    class Stubborn(FakeScript):
        def activate(self, app: str) -> None:
            self._call("activate", app)  # never actually comes to the front

    script = Stubborn()
    live.runner.script = script
    live.s.target_app = "zoom"
    from handexit.actions.base import MeetingTarget

    MeetingTarget.ACTIVATE_TIMEOUT_S = 0.05
    try:
        res = live.runner.run_sync(binding(live.cfg, GLITCH))
    finally:
        MeetingTarget.ACTIVATE_TIMEOUT_S = 2.0
    assert not res.ok and "Finder is in front, not zoom.us" in res.error
    assert live.kb.sent == []


def test_live_applescript_failure(live) -> None:  # noqa: ANN001
    live.script.fail.add("browser_tabs")
    res = live.runner.run_sync(binding(live.cfg, GLITCH))
    assert not res.ok and "Automation" in res.error


def test_live_frontmost_check_failure(live) -> None:  # noqa: ANN001
    live.s.target_app = "zoom"
    live.script.fail.add("frontmost_process")
    from handexit.actions.base import MeetingTarget

    MeetingTarget.ACTIVATE_TIMEOUT_S = 0.05
    try:
        res = live.runner.run_sync(binding(live.cfg, GLITCH))
    finally:
        MeetingTarget.ACTIVATE_TIMEOUT_S = 2.0
    assert not res.ok and "couldn't check the front app" in res.error


# ============================================================ live: FaceTime / WhatsApp / Zoom


def test_facetime_unconfigured_mute_warns(live) -> None:  # noqa: ANN001
    live.s.target_app = "facetime"
    res = live.runner.run_sync(binding(live.cfg, GLITCH))
    assert res.ok and "isn't set" in res.steps[0]
    assert live.kb.sent == [] and live.script.mutating() == []
    assert any("Can't mute in FaceTime" in n.text for n in live.notices)


def test_facetime_menu_steps(live) -> None:  # noqa: ANN001
    live.s.target_app = "facetime"
    ft = live.s.app_profiles["facetime"]
    ft.toggle_mic, ft.leave = "menu:Video > Mute", "menu:Video > End Call"
    res = live.runner.run_sync(binding(live.cfg, EXIT))
    assert res.ok, res.error
    assert "would" not in " ".join(res.steps)
    assert "skip the chat message: FaceTime has no open_chat step" in res.steps
    assert ("click_menu", "FaceTime", ("Video", "End Call")) in live.script.calls
    assert live.kb.sent == []  # menus only: no keystrokes at all


def test_facetime_exit_without_leave_fails(live) -> None:  # noqa: ANN001
    live.s.target_app = "facetime"
    res = live.runner.run_sync(binding(live.cfg, EXIT))
    assert not res.ok and "set app_profiles.facetime.leave" in res.error


def test_menu_click_failure(live) -> None:  # noqa: ANN001
    live.s.target_app = "facetime"
    live.s.app_profiles["facetime"].toggle_mic = "menu:Video > Mute"
    live.script.fail.add("click_menu")
    res = live.runner.run_sync(binding(live.cfg, GLITCH))
    assert not res.ok and "menu click" in res.error


def test_whatsapp_exit_skips_chat_and_ends_call(live) -> None:  # noqa: ANN001
    live.s.target_app = "whatsapp"
    res = live.runner.run_sync(binding(live.cfg, EXIT))
    assert res.ok, res.error
    assert [v for _, v, _ in live.kb.sent] == ["Escape"]
    assert all(front == "WhatsApp" for _, _, front in live.kb.sent)


def test_zoom_leave_confirm(live) -> None:  # noqa: ANN001
    live.s.target_app = "zoom"
    res = live.runner.run_sync(binding(live.cfg, EXIT))
    assert res.ok, res.error
    assert [v for k, v, _ in live.kb.sent if k == "press"] == ["⇧⌘H", "Return", "⌘W", "Return"]


def test_mute_on_glitch_off(live) -> None:  # noqa: ANN001
    live.s.mute_on_glitch = False
    res = live.runner.run_sync(binding(live.cfg, GLITCH))
    assert res.ok and live.kb.sent == [] and live.script.calls == []


def test_live_sound_plays(live) -> None:  # noqa: ANN001
    res = live.runner.run_sync(binding(live.cfg, SOUND))
    assert res.ok and live.runner.sounds.played == ["doorbell"]


def test_finger_gun_plays_pew_without_keys(live) -> None:  # noqa: ANN001
    res = live.runner.run_sync(binding(live.cfg, "finger_gun"))
    assert res.ok and live.runner.sounds.played == ["pew"]
    assert live.kb.sent == [] and live.script.mutating() == []


def test_make_sounds_synthesizes_pew(tmp_path: Path) -> None:
    import importlib.util
    import wave

    spec = importlib.util.spec_from_file_location(
        "make_sounds", Path(__file__).parent.parent / "scripts" / "make_sounds.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    assert mod.main(["--out", str(tmp_path)]) == 0
    with wave.open(str(tmp_path / "pew.wav")) as w:
        assert w.getframerate() == 44100 and 0.2 < w.getnframes() / 44100 < 0.6


# ============================================================ permissions + cancellation


def test_missing_accessibility_fails_before_touching_apps(live) -> None:  # noqa: ANN001
    live.kb.trusted = False
    res = live.runner.run_sync(binding(live.cfg, EXIT))
    assert not res.ok and "Accessibility" in res.error
    assert live.script.calls == []  # didn't even look for Chrome
    assert any("Accessibility" in n.text for n in live.notices)


def test_cancel_during_wait_stops_before_leaving(live) -> None:  # noqa: ANN001
    from concurrent.futures import ThreadPoolExecutor

    live.runner.executor = ThreadPoolExecutor(1)
    live.runner._waiter = None  # really wait, so there's time to cancel
    b = replace(binding(live.cfg, EXIT), params={"message": "bye", "wait_ms": 5000})
    fut = live.runner.run(b)
    for _ in range(200):  # wait until the message is posted
        if any(k == "type" for k, _, _ in live.kb.sent):
            break
        threading.Event().wait(0.01)
    assert live.runner.busy
    assert live.runner.cancel_all("test") == 1
    res = fut.result(timeout=2)
    assert res.cancelled and not any(v == "⌘W" for _, v, _ in live.kb.sent)
    assert any("cancelled" in n.text for n in live.notices)
    assert not live.runner.busy
    live.runner.shutdown()


def test_cancel_checked_before_every_step() -> None:
    ctx = ActionContext("x", dry_run=True, notify=lambda n: None)
    ctx.step("one")
    ctx.cancel.set()
    from handexit.actions.base import ActionCancelled

    with pytest.raises(ActionCancelled):
        ctx.step("two")
    with pytest.raises(ActionCancelled):
        ActionContext("y", dry_run=False, notify=lambda n: None, cancel=ctx.cancel).wait(10)
    ActionContext("z", dry_run=True, notify=lambda n: None, cancel=ctx.cancel).wait(10)  # dry: no wait
    assert ctx.steps == ["would one"]


def test_unexpected_error_is_reported(live) -> None:  # noqa: ANN001
    def boom(app: str) -> bool:
        raise ValueError("kaboom")

    live.script.is_running = boom  # type: ignore[method-assign]
    res = live.runner.run_sync(binding(live.cfg, GLITCH))
    assert not res.ok and res.error == "kaboom"


def test_runner_ignores_non_actions(world) -> None:  # noqa: ANN001
    assert world.runner.run(binding(world.cfg, PAUSE)) is None  # toggle_pause
    assert world.runner.run(binding(world.cfg, "thumb_up")) is None  # effect only
    assert world.runner.run(replace(binding(world.cfg, SOUND), action="teleport")) is None


def test_runner_reads_dry_run_live(world) -> None:  # noqa: ANN001
    world.s.dry_run = False  # e.g. the 'd' key
    world.runner.run_sync(binding(world.cfg, GLITCH))
    assert world.kb.sent == [("press", "⌘D", "Google Chrome")]


# ============================================================ AppleScript (fake runner)


class Recorder:
    def __init__(self, replies: dict[str, str] | None = None) -> None:
        self.scripts: list[str] = []
        self.replies = replies or {}

    def __call__(self, script: str, timeout: float) -> str:
        self.scripts.append(script)
        return next((v for k, v in self.replies.items() if k in script), "")


def test_applescript_quote() -> None:
    assert quote('say "hi" \\ bye') == '"say \\"hi\\" \\\\ bye"'


def test_applescript_is_running_never_launches() -> None:
    rec = Recorder({"is running": "true"})
    assert AppleScript(rec).is_running("Google Chrome")
    assert rec.scripts == ['application "Google Chrome" is running']


def test_applescript_tabs_parsing() -> None:
    rec = Recorder({"repeat with w in windows": f"1\t1\thttps://a/\n1\t2\t{MEET_URL}\nbad line\n"})
    assert AppleScript(rec).browser_tabs("Google Chrome") == [(1, 1, "https://a/"), (1, 2, MEET_URL)]


def test_applescript_commands() -> None:
    rec = Recorder()
    a = AppleScript(rec)
    a.activate("zoom.us")
    a.focus_tab("Google Chrome", 2, 5)
    a.frontmost_process()
    a.active_tab_url("Google Chrome")
    a.click_menu("FaceTime", ("Video", "Mute"))
    joined = "\n".join(rec.scripts)
    assert 'tell application "zoom.us" to activate' in joined
    assert "set active tab index of w to 5" in joined and "window 2" in joined
    assert "frontmost is true" in joined
    assert 'click menu item "Mute" of menu "Video" of menu bar item "Video" of menu bar 1' in joined


def test_menu_reference_nested() -> None:
    ref = AppleScript.menu_reference(("Call", "Audio", "Mute"))
    assert ref == ('menu item "Mute" of menu "Audio" of menu item "Audio" of menu "Call" of '
                   'menu bar item "Call" of menu bar 1')
    with pytest.raises(ValueError):
        AppleScript.menu_reference(("Call",))


def test_osascript_wrapper(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib
    import subprocess

    real = importlib.reload(applescript_mod)  # undo the conftest stub for this module
    try:
        def fake_run(cmd, **kw):  # noqa: ANN001, ANN202
            if "boom" in cmd[-1]:
                return SimpleNamespace(returncode=1, stdout="", stderr="execution error")
            if "slow" in cmd[-1]:
                raise subprocess.TimeoutExpired(cmd, 1)
            return SimpleNamespace(returncode=0, stdout=" ok \n", stderr="")

        monkeypatch.setattr(real.subprocess, "run", fake_run)
        assert real.osascript("fine") == "ok"
        with pytest.raises(real.AppleScriptError, match="execution error"):
            real.osascript("boom")
        with pytest.raises(real.AppleScriptError, match="timed out"):
            real.osascript("slow")
    finally:
        importlib.reload(applescript_mod)


# ============================================================ keyboard (fake controller)


class FakeController:
    def __init__(self) -> None:
        self.log: list[tuple[str, object]] = []

    def press(self, k: object) -> None:
        self.log.append(("down", k))

    def release(self, k: object) -> None:
        self.log.append(("up", k))

    def type(self, text: str) -> None:
        self.log.append(("type", text))


def test_keyboard_press_order(monkeypatch: pytest.MonkeyPatch) -> None:
    from pynput.keyboard import Key, KeyCode

    monkeypatch.setattr(keyboard_mod, "accessibility_trusted", lambda: True)
    ctl = FakeController()
    kb = Keyboard(ctl)
    kb.press(Shortcut(("ctrl", "cmd"), "c"))
    kb.press(Shortcut((), "escape"))
    kb.press(Shortcut(("cmd",), "f5"))
    kb.type_text("hi 🙏")
    assert ctl.log == [
        ("down", Key.ctrl), ("down", Key.cmd), ("down", KeyCode.from_char("c")),
        ("up", KeyCode.from_char("c")), ("up", Key.cmd), ("up", Key.ctrl),
        ("down", Key.esc), ("up", Key.esc),
        ("down", Key.cmd), ("down", Key.f5), ("up", Key.f5), ("up", Key.cmd),
        ("type", "hi 🙏"),
    ]


def test_keyboard_releases_modifiers_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(keyboard_mod, "accessibility_trusted", lambda: True)

    class Flaky(FakeController):
        def press(self, k: object) -> None:
            super().press(k)
            if getattr(k, "char", None) == "w":
                raise RuntimeError("event tap died")

    ctl = Flaky()
    with pytest.raises(RuntimeError):
        Keyboard(ctl).press(Shortcut(("cmd",), "w"))
    assert ctl.log[-1][0] == "up"  # cmd released


def test_keyboard_without_accessibility(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(keyboard_mod, "accessibility_trusted", lambda: False)
    ctl = FakeController()
    with pytest.raises(AccessibilityError, match="Privacy & Security → Accessibility"):
        Keyboard(ctl).press(Shortcut(("cmd",), "d"))
    with pytest.raises(AccessibilityError):
        Keyboard(ctl).type_text("x")
    assert ctl.log == []


# ============================================================ sounds


def test_find_sound(tmp_path: Path) -> None:
    (tmp_path / "ring.mp3").write_bytes(b"x")
    assert find_sound("ring", tmp_path) == tmp_path / "ring.mp3"
    assert find_sound("nope", tmp_path) is None


def test_sound_player_uses_afplay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from handexit.actions import sounds as sounds_mod

    procs: list[SimpleNamespace] = []

    def fake_popen(cmd, **kw):  # noqa: ANN001, ANN202
        p = SimpleNamespace(cmd=cmd, poll=lambda: None, terminated=False)
        p.terminate = lambda: setattr(p, "terminated", True)
        procs.append(p)
        return p

    monkeypatch.setattr(sounds_mod.subprocess, "Popen", fake_popen)
    (tmp_path / "doorbell.wav").write_bytes(b"x")
    player = SoundPlayer(tmp_path)
    assert player.play("doorbell") == tmp_path / "doorbell.wav"
    assert procs[0].cmd == ["afplay", str(tmp_path / "doorbell.wav")]
    player.stop_all()
    assert procs[0].terminated
    with pytest.raises(SoundError):
        player.play("missing")


def test_make_sounds(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "make_sounds", Path(__file__).parent.parent / "scripts" / "make_sounds.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    assert mod.main(["--out", str(tmp_path)]) == 0
    for name in ("doorbell", "phone_ring"):
        with wave.open(str(tmp_path / f"{name}.wav")) as w:
            assert w.getframerate() == 44100 and w.getnchannels() == 1
            assert 1.5 < w.getnframes() / 44100 < 5
    assert mod.main(["--out", str(tmp_path)]) == 0  # existing files kept


# ============================================================ probe script


def test_probe_shortcut_text() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "probe_app", Path(__file__).parent.parent / "scripts" / "probe_app.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    assert mod.shortcut_text("M", "1") == "shift+cmd+m"
    assert mod.shortcut_text("C", "4") == "ctrl+cmd+c"
    assert mod.shortcut_text("\x1b", "8") == "escape"
    assert mod.shortcut_text("missing value", "0") == ""
    rows = mod.parse("Video\tMute\tM\t1\ttrue\nVideo\tEnd Call\tmissing value\tmissing value\tfalse\n")
    assert rows == [("Video", "Mute", "shift+cmd+m", True), ("Video", "End Call", "", False)]


# ============================================================ app wiring


class SpyRunner:
    def __init__(self) -> None:
        self.ran: list[str] = []
        self.cancelled: list[str] = []
        self.running = 1

    def run(self, b: Binding) -> None:
        self.ran.append(str(b.action))

    def cancel_all(self, reason: str = "") -> int:
        self.cancelled.append(reason)
        return self.running

    def shutdown(self) -> None: ...


@pytest.fixture
def app():  # noqa: ANN201
    from handexit.main import App

    a = App(load_config())
    a.actions = SpyRunner()  # type: ignore[assignment]
    return a


def test_app_runs_actions_and_effects(app) -> None:  # noqa: ANN001
    from handexit.effects.glitch import Glitch
    from handexit.tracking.engine import Triggered

    app.dispatch([Triggered(binding(app.cfg, GLITCH), None, 0),
                  Triggered(binding(app.cfg, EXIT), (0.5, 0.5), 0),
                  Triggered(binding(app.cfg, PAUSE), None, 0)])
    assert app.actions.ran == ["fake_bad_connection", "emergency_exit"]
    assert app.effects.has(Glitch)


def test_app_fist_cancels_running_action(app) -> None:  # noqa: ANN001
    from handexit.tracking.engine import Triggered

    app.dispatch([Triggered(binding(app.cfg, "fist"), (0.5, 0.5), 0)])
    assert app.actions.cancelled == ["fist"]
    assert "Cancelling running action" in [t.text for t in app.toasts.active(0)]


def test_app_pause_cancels_running_action(app) -> None:  # noqa: ANN001
    app.handle_key("p")
    assert app.actions.cancelled == ["paused"]
    app.handle_key("p")  # resuming doesn't cancel anything
    assert app.actions.cancelled == ["paused"]


def test_app_notices_become_toasts_and_mute_reminder(app) -> None:  # noqa: ANN001
    app.notices.put(Notice("Muted in Google Meet", "ok", kind="muted"))
    app.notices.put(Notice("Something broke", "error"))
    app.drain_notices()
    texts = [t.text for t in app.toasts.active(0)]
    assert texts == ["Muted in Google Meet", "Something broke"]
    assert app.ui.muted_by_glitch
    app.on_glitch_ended()
    assert "You're still muted in Google Meet: unmute when ready" in [t.text for t in app.toasts.active(0)]
    assert not app.ui.muted_by_glitch
    app.on_glitch_ended()  # no second reminder
    assert sum("still muted" in t.text for t in app.toasts.active(0)) == 1


def test_app_live_warning_without_accessibility(app, monkeypatch: pytest.MonkeyPatch,  # noqa: ANN001
                                                caplog: pytest.LogCaptureFixture) -> None:
    from handexit import main as main_mod

    monkeypatch.setattr(main_mod, "accessibility_trusted", lambda: False)
    app.handle_key("d")  # dry-run → LIVE
    assert app.cfg.settings.dry_run is False
    assert "LIVE mode" in caplog.text and "Accessibility" in caplog.text
    assert any("no Accessibility" in t.text for t in app.toasts.active(0))


# ============================================================ two-hand pack actions


def test_live_meet_toggle_mic(live) -> None:  # noqa: ANN001
    res = live.runner.run_sync(binding(live.cfg, "x_cross"))
    assert res.ok, res.error
    assert ("focus_tab", "Google Chrome", 1, 2) in live.script.calls
    assert live.kb.sent == [("press", "⌘D", "Google Chrome")]
    # Unlike the fake bad connection, a deliberate toggle isn't a "still muted" reminder.
    assert not any(n.kind == "muted" for n in live.notices)


def test_live_meet_raise_hand(live) -> None:  # noqa: ANN001
    res = live.runner.run_sync(binding(live.cfg, "both_palms"))
    assert res.ok, res.error
    assert live.kb.sent == [("press", "⌃⌘H", "Google Chrome")]
    assert any("Hand raised" in n.text for n in live.notices)


@pytest.mark.parametrize("gesture", ["x_cross", "both_palms"])
def test_live_profile_steps_never_go_to_wrong_app(live, gesture: str) -> None:  # noqa: ANN001
    live.script.steal_focus_after = 1  # Slack grabs focus right before the key press
    res = live.runner.run_sync(binding(live.cfg, gesture))
    assert not res.ok and "stopped before sending keys" in res.error
    assert live.kb.sent == []


@pytest.mark.parametrize("gesture", ["x_cross", "both_palms"])
def test_live_profile_steps_need_meet_tab(live, gesture: str) -> None:  # noqa: ANN001
    live.script.tabs = [(1, 1, "https://docs.google.com/")]
    res = live.runner.run_sync(binding(live.cfg, gesture))
    assert not res.ok and "no Google Meet call tab" in res.error
    assert live.kb.sent == []


def test_raise_hand_unavailable_warns(live) -> None:  # noqa: ANN001
    live.s.target_app = "facetime"
    res = live.runner.run_sync(binding(live.cfg, "both_palms"))
    assert res.ok and live.kb.sent == [] and live.script.mutating() == []
    assert any("app_profiles.facetime.raise_hand" in n.text for n in live.notices)


def test_dry_run_raise_hand_logs_plan(world) -> None:  # noqa: ANN001
    res = world.runner.run_sync(binding(world.cfg, "both_palms"))
    assert res.ok and res.steps == ["would bring Google Chrome (Google Meet tab) to the front",
                                    "would raise/lower your hand: ⌃⌘H"]
    assert world.kb.sent == []


def test_snapshot_is_not_run_as_keyboard_action(world) -> None:  # noqa: ANN001
    assert world.runner.run(binding(world.cfg, "finger_frame")) is None


@pytest.mark.parametrize("dry_run", [True, False])
def test_save_snapshot_writes_png(world, tmp_path: Path, dry_run: bool) -> None:  # noqa: ANN001
    import cv2

    world.s.dry_run = dry_run
    world.s.snapshot_dir = str(tmp_path / "shots")
    frame = np.zeros((36, 64, 3), np.uint8)
    frame[:, :32] = (0, 0, 255)
    res = world.runner.save_snapshot(frame, now=0).result()
    res2 = world.runner.save_snapshot(frame, now=0).result()  # same second: no overwrite
    files = sorted((tmp_path / "shots").glob("handexit-*.png"))
    assert res.ok and res2.ok and len(files) == 2
    img = cv2.imread(str(files[0]))
    assert img.shape == (36, 64, 3) and tuple(img[0, 0]) == (0, 0, 255)
    assert world.kb.sent == [] and world.script.calls == []
    assert any("Snapshot saved" in n.text for n in world.notices)


def test_save_snapshot_failure_is_reported(world, tmp_path: Path) -> None:  # noqa: ANN001
    blocker = tmp_path / "file"
    blocker.write_text("x")
    world.s.snapshot_dir = str(blocker / "sub")  # parent is a file: can't mkdir
    res = world.runner.save_snapshot(np.zeros((4, 4, 3), np.uint8)).result()
    assert not res.ok and any(n.level == "error" for n in world.notices)


def test_app_snapshot_saves_clean_unmirrored_frame_then_flashes(app, tmp_path: Path) -> None:  # noqa: ANN001
    from handexit.effects.cards import Flash
    from handexit.tracking.engine import Triggered

    saved: list[np.ndarray] = []
    app.actions.save_snapshot = lambda f: saved.append(f)  # type: ignore[attr-defined]
    app.dispatch([Triggered(binding(app.cfg, "finger_frame"), (0.5, 0.5), 0)])
    assert app.ui.snapshot_pending and app.actions.ran == []
    frame = np.zeros((72, 128, 3), np.uint8)
    frame[:, :64] = 255  # mirrored view: left half white
    app.take_snapshot(frame)
    assert not app.ui.snapshot_pending and len(saved) == 1
    assert saved[0][:, 64:].mean() == 255 and saved[0][:, :64].mean() == 0  # true orientation
    assert frame[:, :64].mean() == 255  # live frame untouched
    assert app.effects.has(Flash)


def test_app_time_out_toggles_brb(app) -> None:  # noqa: ANN001
    from handexit.tracking.engine import Triggered

    t = binding(app.cfg, "time_out")
    app.dispatch([Triggered(t, None, 0)])
    assert app.effects.brb_on()
    app.dispatch([Triggered(t, None, 0)])
    assert not app.effects.brb_on()
    texts = [x.text for x in app.toasts.active(0)]
    assert texts[0].startswith("BRB screen on") and texts[1] == "BRB screen off"
