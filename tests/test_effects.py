"""Rendering tests: shape/dtype preserved, no errors at frame edges, particle cap."""

from __future__ import annotations

import numpy as np
import pytest

from handexit.config import load_config
from handexit.effects import hud
from handexit.effects.emoji_burst import EmojiBurst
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
    pause = cfg.binding_for("open_palm")
    assert thumb is not None and pause is not None and pause.action == "toggle_pause"
    app.dispatch([
        Triggered(thumb, (0.5, 0.5), 0),
        Triggered(pause, None, 0),
        PauseToggled(True, "gesture"),
        Cancelled("call_me", CancelReason.FIST, during_countdown=True),
        Cancelled("fist", CancelReason.RELEASED),
    ])
    texts = [x.text for x in app.toasts.active(0)]
    assert texts == ["Gestures paused", "Cancelled (fist)"]
    assert [e.binding.gesture for e in app.triggered] == ["thumb_up", "open_palm"]
    assert app.effects.has(EmojiBurst)


def test_app_p_key_pauses_engine() -> None:
    app = App(load_config())
    app.handle_key("p")
    assert app.engine.paused
    assert "Gestures paused" in [x.text for x in app.toasts.active(0)]
    app.handle_key("p")
    assert not app.engine.paused


# ================================================================== Phase 4 effects

from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from handexit.effects.base import Effect, blit_rgba, rotate_sprite, to_pixels  # noqa: E402
from handexit.effects.emoji_burst import FloatingSprites  # noqa: E402
from handexit.effects.glitch import Glitch, pixelate, render_banner, rgb_split, slice_jitter  # noqa: E402
from handexit.effects.manager import EffectManager  # noqa: E402
from handexit.effects.particles import Confetti, Fireworks  # noqa: E402
from handexit.emoji import EmojiRenderer, codepoints, resize_sprite, trim_alpha  # noqa: E402
from handexit.output.vcam import VirtualCam  # noqa: E402

FONT = Path("/System/Library/Fonts/Apple Color Emoji.ttc")
needs_font = pytest.mark.skipif(not FONT.is_file(), reason="Apple Color Emoji not available")
DT = 1 / 30


@pytest.fixture
def emoji(tmp_path: Path) -> EmojiRenderer:
    return EmojiRenderer(cache_dir=tmp_path / "cache")


@pytest.fixture
def sprite() -> np.ndarray:
    s = np.zeros((40, 40, 4), np.uint8)
    cv2_circle = __import__("cv2").circle
    cv2_circle(s, (20, 20), 18, (0, 0, 255, 255), -1)
    return s


def run_effect(effect: Effect, frame: np.ndarray, max_frames: int = 1000) -> int:
    """Update+draw until done; check shape/dtype every frame; return frames run."""
    shape = frame.shape
    for i in range(max_frames):
        effect.update(DT)
        effect.draw(frame)
        assert frame.shape == shape and frame.dtype == np.uint8
        if effect.done:
            return i + 1
    raise AssertionError("effect never finished")


# ------------------------------------------------------------------ emoji


def test_codepoints() -> None:
    assert codepoints("👍") == "1f44d"
    assert codepoints("❤️") == "2764-fe0f"


@needs_font
def test_emoji_renders_trims_and_caches(emoji: EmojiRenderer, tmp_path: Path) -> None:
    img = emoji.get("👍")
    assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 4
    assert 100 < max(img.shape[:2]) <= 200
    # Trimmed: every border row/column has some opaque pixel.
    a = img[:, :, 3]
    assert a[0].any() and a[-1].any() and a[:, 0].any() and a[:, -1].any()
    assert (tmp_path / "cache" / "1f44d.png").is_file()
    assert emoji.get("👍") is img  # memory cache
    fresh = EmojiRenderer(cache_dir=tmp_path / "cache", font_path=tmp_path / "nofont.ttc")
    assert np.array_equal(fresh.get("👍"), img)  # disk cache, font never needed


def test_emoji_fallback_without_font(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    r = EmojiRenderer(font_path=tmp_path / "missing.ttc", cache_dir=None)
    img = r.get("👍")
    assert img.shape == (160, 160, 4) and img[80, 80, 3] == 255
    assert "Couldn't load emoji font" in caplog.text
    r.get("❤️")
    assert caplog.text.count("Couldn't load emoji font") == 1  # warn once


def test_emoji_bad_cache_file_is_ignored(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "1f44d.png").write_bytes(b"junk")
    r = EmojiRenderer(font_path=tmp_path / "missing.ttc", cache_dir=cache)
    assert r.get("👍").shape[2] == 4


def test_trim_and_resize() -> None:
    img = np.zeros((50, 80, 4), np.uint8)
    img[10:20, 30:60, 3] = 255
    assert trim_alpha(img).shape == (10, 30, 4)
    assert trim_alpha(np.zeros((5, 5, 4), np.uint8)).shape == (5, 5, 4)
    assert resize_sprite(img, 40).shape == (25, 40, 4)
    assert resize_sprite(img, 0).shape[1] == 1


# ------------------------------------------------------------------ helpers


@pytest.mark.parametrize("cx,cy", [(0, 0), (-19, -19), (-100, 50), (159, 89), (200, 200), (80, 45)])
def test_blit_clips_at_edges(sprite: np.ndarray, cx: float, cy: float) -> None:
    f = np.zeros((90, 160, 3), np.uint8)
    blit_rgba(f, sprite, cx, cy)
    assert f.shape == (90, 160, 3)


def test_blit_blends() -> None:
    f = np.full((10, 10, 3), 100, np.uint8)
    s = np.zeros((4, 4, 4), np.uint8)
    s[..., 2] = 255
    s[..., 3] = 255
    blit_rgba(f, s, 5, 5, opacity=0.5)
    assert tuple(f[5, 5]) == (50, 50, 177)
    g = f.copy()
    blit_rgba(f, s, 5, 5, opacity=0)
    assert np.array_equal(f, g)


def test_rotate_sprite_grows_canvas(sprite: np.ndarray) -> None:
    assert rotate_sprite(sprite, 0.1) is sprite
    r = rotate_sprite(sprite, 45)
    assert r.shape[0] > 40 and r.shape[2] == 4


def test_to_pixels() -> None:
    assert to_pixels((0.5, 0.5), (1280, 720)) == (640, 360)
    assert to_pixels((-1, 2), (100, 100)) == (0, 100)
    assert to_pixels(None, (100, 100)) == (50, 60)


# ------------------------------------------------------------------ effects


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("center", [(0.5, 0.5), (0.0, 0.0), (1.0, 1.0)])
def test_emoji_burst(sprite: np.ndarray, size: tuple[int, int], center) -> None:
    h, w = size
    e = EmojiBurst(sprite, (center[0] * w, center[1] * h), (w, h), count=12,
                   rng=np.random.default_rng(1))
    assert e.particle_count == 12 and isinstance(e, Effect)
    frames = run_effect(e, _frame(size))
    assert frames <= int(1.6 / DT) + 2  # ~1.5 s


def test_emoji_burst_count_clamped(sprite: np.ndarray) -> None:
    assert EmojiBurst(sprite, (10, 10), (160, 90), count=999).particle_count == 50
    assert EmojiBurst(sprite, (10, 10), (160, 90), count=0).particle_count == 1


def test_emoji_burst_moves_up_first(sprite: np.ndarray) -> None:
    e = EmojiBurst(sprite, (640, 600), (1280, 720), rng=np.random.default_rng(2))
    for _ in range(10):
        e.update(DT)
    assert np.mean([p.y for p in e.particles]) < 600


@pytest.mark.parametrize("size", SIZES)
def test_hearts(sprite: np.ndarray, size: tuple[int, int]) -> None:
    h, w = size
    e = FloatingSprites(sprite, (w / 2, h * 0.7), (w, h), rng=np.random.default_rng(3))
    run_effect(e, _frame(size))


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("center", [(0.5, 0.5), (0.0, 0.0), (1.0, 1.0)])
def test_confetti(size: tuple[int, int], center) -> None:
    h, w = size
    e = Confetti((center[0] * w, center[1] * h), (w, h), rng=np.random.default_rng(4))
    f = _frame(size)
    frames = run_effect(e, f)
    assert frames <= int(3.1 / DT) + 2


def test_confetti_draws_colour() -> None:
    f = _frame((720, 1280))
    e = Confetti((640, 500), (1280, 720), rng=np.random.default_rng(5))
    for _ in range(8):
        e.update(DT)
    e.draw(f)
    assert (f != 120).any()


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("bursts", [None, 1, 3])
def test_fireworks(size: tuple[int, int], bursts) -> None:
    h, w = size
    e = Fireworks((w, h), bursts=bursts, rng=np.random.default_rng(6))
    run_effect(e, np.zeros((*size, 3), np.uint8))


def test_fireworks_zero_bursts() -> None:
    assert Fireworks((160, 90), bursts=0).done


@pytest.mark.parametrize("size", SIZES)
def test_glitch_runs_for_duration_and_fades(size: tuple[int, int], emoji: EmojiRenderer) -> None:
    h, w = size
    g = Glitch((w, h), duration_ms=2000, emoji=emoji, rng=np.random.default_rng(7))
    live = np.random.default_rng(8).integers(0, 255, (*size, 3), dtype=np.uint8)
    frames = 0
    modes = set()
    while not g.done:
        f = live.copy()
        g.update(DT)
        g.draw(f)
        modes.add(g.mode)
        assert f.shape == (*size, 3) and f.dtype == np.uint8
        frames += 1
    assert abs(frames * DT - 2.0) < 0.1
    assert len(modes) >= 3
    f = live.copy()
    g.draw(f)  # done: draws nothing
    assert np.array_equal(f, live)


def test_glitch_freezes_frame(emoji: EmojiRenderer) -> None:
    g = Glitch((160, 90), duration_ms=5000, emoji=emoji, rng=np.random.default_rng(9))
    g._mode, g._mode_left = "frozen", 10.0
    first = np.full((90, 160, 3), 50, np.uint8)
    g.update(DT)
    g.draw(first)
    later = np.full((90, 160, 3), 200, np.uint8)
    g.update(DT)
    g.draw(later)
    # Bottom-right corner (away from the banner) still shows the frozen frame.
    assert (later[-5:, -5:] == 50).all()


def test_glitch_banner(emoji: EmojiRenderer) -> None:
    b = render_banner(1280, emoji)
    assert b.ndim == 3 and b.shape[2] == 4 and b.shape[1] > b.shape[0] * 5
    assert render_banner(160, None).shape[2] == 4


def test_glitch_primitives() -> None:
    rng = np.random.default_rng(10)
    img = rng.integers(0, 255, (72, 128, 3), dtype=np.uint8)
    p = pixelate(img, 16)
    assert p.shape == img.shape and len(np.unique(p.reshape(-1, 3), axis=0)) <= 8 * 4 * 2
    assert slice_jitter(img, rng).shape == img.shape
    r = rgb_split(img, 3)
    assert np.array_equal(r[:, :, 1], img[:, :, 1]) and not np.array_equal(r, img)
    assert np.array_equal(rgb_split(img, 0), img)
    tiny = np.zeros((4, 4, 3), np.uint8)
    assert pixelate(tiny, 16).shape == tiny.shape


# ------------------------------------------------------------------ manager


@pytest.fixture
def manager(emoji: EmojiRenderer) -> EffectManager:
    return EffectManager((640, 360), max_particles=400, emoji=emoji, rng=np.random.default_rng(11))


@pytest.mark.parametrize("name,params", [
    ("emoji_burst", {"emoji": "👍", "count": 12}),
    ("particles", {"kind": "confetti"}),
    ("particles", {"kind": "hearts"}),
    ("particles", {"kind": "fireworks"}),
    ("glitch", {}),
    ("emoji_burst", {"emoji": "🍀", "count": 10, "sparkle": True}),
    ("particles", {"kind": "mini_hearts"}),
    ("checkmark", {}),
    ("flames", {}),
    ("face_zoom", {"zoom": 1.6}),
    ("thank_you", {}),
    ("flash", {}),
    ("wave_hello", {}),
    ("emoji_ring", {"emoji": "⭐", "count": 10}),
    ("explosion", {}),
])
def test_manager_spawns_and_finishes(manager: EffectManager, name: str, params: dict) -> None:
    assert manager.spawn(name, params, (0.5, 0.5), duration_ms=1000) is not None
    f = _frame((360, 640))
    for _ in range(200):
        manager.update(DT)
        manager.draw(f)
    assert manager.effects == [] and f.dtype == np.uint8


def test_manager_unknown(manager: EffectManager) -> None:
    assert manager.spawn("lasers") is None
    assert manager.spawn("particles", {"kind": "bubbles"}) is None
    assert manager.effects == []


def test_manager_caps_particles_dropping_oldest(emoji: EmojiRenderer) -> None:
    m = EffectManager((640, 360), max_particles=400, emoji=emoji, rng=np.random.default_rng(12))
    first = m.spawn("particles", {"kind": "confetti"})
    for _ in range(5):
        m.update(DT)
    for _ in range(4):
        m.spawn("particles", {"kind": "confetti"})  # 5 × 140 = 700 requested
    assert m.particle_count <= 400
    assert first not in m.effects  # the oldest burst went first
    assert m.effects[-1].particle_count == 140  # the newest is intact


def test_manager_zero_cap(emoji: EmojiRenderer) -> None:
    m = EffectManager((160, 90), max_particles=0, emoji=emoji)
    m.spawn("emoji_burst", {"emoji": "👍"})
    assert m.particle_count == 0


def test_manager_single_glitch_and_z_order(manager: EffectManager) -> None:
    manager.spawn("particles", {"kind": "confetti"}, (0.5, 0.5))
    manager.spawn("glitch", {}, duration_ms=3000)
    manager.spawn("glitch", {}, duration_ms=3000)
    assert sum(isinstance(e, Glitch) for e in manager.effects) == 1
    order = []
    for e in manager.effects:
        e.draw = (lambda name: (lambda frame: order.append(name)))(type(e).__name__)  # type: ignore[method-assign]
    manager.draw(_frame((360, 640)))
    assert order == ["Glitch", "Confetti"]  # glitch underneath particles


def test_manager_dt_clamped(manager: EffectManager) -> None:
    g = manager.spawn("glitch", {}, duration_ms=1000)
    manager.update(5.0)  # a stalled frame
    assert g in manager.effects and g.age == pytest.approx(0.1)  # type: ignore[union-attr]
    manager.clear()
    assert manager.effects == []


# ------------------------------------------------------------------ virtual camera


class FakeCam:
    def __init__(self, **kw: object) -> None:
        self.kw = kw
        self.device = "OBS Virtual Camera"
        self.frames: list[np.ndarray] = []
        self.closed = False
        self.slept = 0

    def send(self, frame: np.ndarray) -> None:
        self.frames.append(frame)

    def sleep_until_next_frame(self) -> None:
        self.slept += 1

    def close(self) -> None:
        self.closed = True


def _fake_pyvirtualcam(monkeypatch: pytest.MonkeyPatch, factory) -> None:
    import sys

    mod = SimpleNamespace(Camera=factory, PixelFormat=SimpleNamespace(RGB="RGB"))
    monkeypatch.setitem(sys.modules, "pyvirtualcam", mod)


def test_vcam_sends_rgb_at_fixed_size(monkeypatch: pytest.MonkeyPatch) -> None:
    cams: list[FakeCam] = []
    _fake_pyvirtualcam(monkeypatch, lambda **kw: cams.append(FakeCam(**kw)) or cams[-1])
    with VirtualCam(320, 180, 30) as v:
        assert v.active and v.device == "OBS Virtual Camera"
        bgr = np.zeros((90, 160, 3), np.uint8)
        bgr[..., 0] = 255  # blue
        v.send(bgr)
        v.sleep_until_next_frame()
    (cam,) = cams
    assert cam.kw["backend"] == "obs" and cam.kw["fmt"] == "RGB"
    out = cam.frames[0]
    assert out.shape == (180, 320, 3) and tuple(out[0, 0]) == (0, 0, 255)  # RGB order
    assert cam.slept == 1 and cam.closed and not v.active


def test_vcam_missing_obs_is_graceful(monkeypatch: pytest.MonkeyPatch,
                                      caplog: pytest.LogCaptureFixture) -> None:
    def boom(**kw: object) -> None:
        raise RuntimeError("no OBS virtual camera found")

    _fake_pyvirtualcam(monkeypatch, boom)
    v = VirtualCam(320, 180, 30)
    assert v.open() is False and not v.active
    assert "brew install --cask obs" in caplog.text
    v.send(np.zeros((180, 320, 3), np.uint8))  # no-op, no error
    v.sleep_until_next_frame()
    v.close()


def test_vcam_send_failure_disables(monkeypatch: pytest.MonkeyPatch) -> None:
    class Broken(FakeCam):
        def send(self, frame: np.ndarray) -> None:
            raise RuntimeError("pipe closed")

        def close(self) -> None:
            raise RuntimeError("already closed")

    _fake_pyvirtualcam(monkeypatch, lambda **kw: Broken(**kw))
    v = VirtualCam(160, 90, 30)
    assert v.open()
    v.send(np.zeros((90, 160, 3), np.uint8))
    assert not v.active


# ------------------------------------------------------------------ app pipeline


def test_app_keeps_hud_out_of_vcam(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """With hud_in_vcam false, the vcam frame has effects but no HUD (and vice versa)."""
    import cv2

    from handexit import main as main_mod

    video = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 180))
    for _ in range(4):
        w.write(np.full((180, 320, 3), 90, np.uint8))
    w.release()

    class FakeRecognizer:
        def __init__(self, *a: object, **k: object) -> None: ...
        def process(self, frame: np.ndarray, ts: int) -> list: return []
        def close(self) -> None: ...

    class FakePreview:
        shown: list[np.ndarray] = []
        def show(self, frame: np.ndarray, wait_ms: int = 1) -> None:
            FakePreview.shown.append(frame.copy())
        def close(self) -> None: ...

    cams: list[FakeCam] = []
    _fake_pyvirtualcam(monkeypatch, lambda **kw: cams.append(FakeCam(**kw)) or cams[-1])
    monkeypatch.setattr(main_mod, "Recognizer", FakeRecognizer)
    monkeypatch.setattr(main_mod, "Preview", FakePreview)

    for hud_in_vcam in (False, True):
        FakePreview.shown.clear()
        cams.clear()
        cfg = load_config()
        cfg.settings.camera.width, cfg.settings.camera.height = 320, 180
        cfg.settings.output.hud_in_vcam = hud_in_vcam
        app = App(cfg, video=video, max_frames=3)
        assert app.run() == 0
        sent = cams[0].frames[-1]
        plain = bool((np.abs(sent.astype(int) - 90) <= 2).all())
        assert plain is (not hud_in_vcam)  # status pill only reaches the vcam when asked
        assert not (np.abs(FakePreview.shown[-1].astype(int) - 90) <= 2).all()


# ------------------------------------------------------------------ orientation


def test_glitch_banner_only_in_overlay(emoji: EmojiRenderer) -> None:
    g = Glitch((320, 180), duration_ms=3000, emoji=emoji, rng=np.random.default_rng(13))
    g._mode, g._mode_left = "frozen", 10.0
    f = np.full((180, 320, 3), 200, np.uint8)
    g.update(DT)
    g.draw(f)
    assert (f == 200).all()  # video effect only: no banner yet
    g.draw_overlay(f)
    assert f[8:20, 8:40].mean() < 120  # dark banner box, top-left
    g.update(10.0)
    f2 = np.full((180, 320, 3), 200, np.uint8)
    g.draw_overlay(f2)  # done: nothing
    assert (f2 == 200).all()


def _run_orientation_app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, vcam_mirror: bool,
                         glitch: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Run the app on a clip whose RIGHT half is bright; return (vcam RGB, preview BGR)."""
    import cv2

    from handexit import main as main_mod

    video = tmp_path / "half.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 180))
    img = np.full((180, 320, 3), 30, np.uint8)
    img[:, 160:] = 230
    for _ in range(4):
        w.write(img)
    w.release()

    class FakeRecognizer:
        def __init__(self, *a: object, **k: object) -> None: ...
        def process(self, frame: np.ndarray, ts: int) -> list: return []
        def close(self) -> None: ...

    shown: list[np.ndarray] = []

    class FakePreview:
        def show(self, frame: np.ndarray, wait_ms: int = 1) -> None:
            shown.append(frame.copy())
        def close(self) -> None: ...

    cams: list[FakeCam] = []
    _fake_pyvirtualcam(monkeypatch, lambda **kw: cams.append(FakeCam(**kw)) or cams[-1])
    monkeypatch.setattr(main_mod, "Recognizer", FakeRecognizer)
    monkeypatch.setattr(main_mod, "Preview", FakePreview)
    cfg = load_config()
    cfg.settings.camera.width, cfg.settings.camera.height = 320, 180
    cfg.settings.output.vcam_mirror = vcam_mirror
    app = App(cfg, video=video, max_frames=3)
    app.ui.show_hud = False
    if glitch:
        app.effects.spawn("glitch", {}, duration_ms=5000)
        for e in app.effects.effects:
            e._mode, e._mode_left = "frozen", 10.0  # type: ignore[attr-defined]
    assert app.run() == 0
    return cams[0].frames[-1], shown[-1]


def test_vcam_gets_true_orientation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sent, preview = _run_orientation_app(monkeypatch, tmp_path, vcam_mirror=False)
    assert sent[:, 250].mean() > 200 and sent[:, 60].mean() < 60       # like the real camera
    assert preview[:, 60].mean() > 200 and preview[:, 250].mean() < 60  # selfie view


def test_vcam_mirror_option(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sent, _ = _run_orientation_app(monkeypatch, tmp_path, vcam_mirror=True)
    assert sent[:, 60].mean() > 200 and sent[:, 250].mean() < 60


def test_banner_top_left_in_both_outputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sent, preview = _run_orientation_app(monkeypatch, tmp_path, vcam_mirror=False, glitch=True)
    banner = render_banner(320, None)
    bh, bw = banner.shape[:2]
    for img, left_bg in ((sent, 30), (preview, 230)):
        # The banner box sits top-left and is not mirrored to the top-right.
        assert abs(int(img[bh // 2 + 8, 12].mean()) - left_bg) > 40
        assert abs(int(img[bh // 2 + 8, 320 - 12].mean()) - (230 if left_bg == 30 else 30)) < 10


# ------------------------------------------------------------------ gesture-pack effects

from handexit.effects.emoji_burst import Flames, mini_hearts  # noqa: E402
from handexit.effects.particles import Sparkles  # noqa: E402
from handexit.effects.stickers import Checkmark, make_glow  # noqa: E402
from handexit.effects.zoom import FaceZoom  # noqa: E402


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("center", [(0.5, 0.5), (0.0, 0.0), (1.0, 1.0), (-0.2, 1.3)])
def test_checkmark_safe_and_timed(sprite: np.ndarray, size: tuple[int, int], center) -> None:
    h, w = size
    c = Checkmark(sprite, (center[0] * w, center[1] * h), (w, h))
    frames = run_effect(c, _frame(size))
    assert abs(frames * DT - 1.2) < 0.1  # ~1.2 s


def test_checkmark_pops_glows_and_fades(sprite: np.ndarray) -> None:
    c = Checkmark(sprite, (320, 180), (640, 360))
    scales = []
    for _ in range(int(0.5 / DT)):
        c.update(DT)
        scales.append(c.scale())
    assert max(scales) > 1.02 and abs(scales[-1] - 1.0) < 0.02  # overshoots, then settles
    f = _frame((360, 640))
    c.draw(f)
    assert (f != 120).any()
    assert c.opacity() == 1.0
    c.age = 1.15
    assert 0 < c.opacity() < 0.2


def test_checkmark_stays_on_screen(sprite: np.ndarray) -> None:
    c = Checkmark(sprite, (0, 0), (640, 360))
    assert c.cx - c.side / 2 >= 0 and c.cy - c.side / 2 >= 0


def test_glow_is_bigger_and_soft(sprite: np.ndarray) -> None:
    g = make_glow(sprite, (0, 255, 0))
    assert g.shape[0] > sprite.shape[0] and g.dtype == np.uint8
    assert 0 < int(g[:, :, 3].max()) <= 255 and g[0, 0, 3] == 0


@pytest.mark.parametrize("size", SIZES)
def test_flames_rise_along_bottom(sprite: np.ndarray, size: tuple[int, int]) -> None:
    h, w = size
    fl = Flames(sprite, (w, h), rng=np.random.default_rng(1))
    xs = sorted(p.x for p in fl.particles)
    assert xs[0] < w * 0.1 and xs[-1] > w * 0.9  # spans the width
    assert all(p.y >= h - 30 * w / 1280 for p in fl.particles)  # starts at the bottom edge
    frames = run_effect(fl, _frame(size))
    assert 1.5 < frames * DT < 2.6  # ~2 s


def test_flames_draw_near_bottom_only(sprite: np.ndarray) -> None:
    f = _frame((360, 640))
    fl = Flames(sprite, (640, 360), rng=np.random.default_rng(2))
    for _ in range(int(0.8 / DT)):
        fl.update(DT)
    fl.draw(f)
    changed = (f != 120).any(axis=2)
    assert changed[200:].any() and not changed[:60].any()


def test_mini_hearts_are_small(sprite: np.ndarray) -> None:
    mh = mini_hearts(sprite, (320, 180), (1280, 720), rng=np.random.default_rng(3))
    assert mh.particle_count == 22
    assert max(p.size for p in mh.particles) <= 42
    run_effect(mh, _frame((720, 1280)))


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("center", [(0.5, 0.5), (0.0, 0.0), (1.0, 1.0)])
def test_sparkles(size: tuple[int, int], center) -> None:
    h, w = size
    sp = Sparkles((center[0] * w, center[1] * h), (w, h), rng=np.random.default_rng(4))
    f = _frame(size)
    for _ in range(int(0.5 / DT)):
        sp.update(DT)
    sp.draw(f)
    assert (f >= 120).all()  # additive light: never darkens
    run_effect(sp, f)
    assert sp.drop_oldest(5) == 0


def test_face_zoom_curve() -> None:
    z = FaceZoom((640, 360), zoom=1.6, hold_s=3.0)
    assert z.factor() == 1.0
    z.age = z.ease_in_s / 2
    assert 1.0 < z.factor() < 1.6
    z.age = z.ease_in_s + 1.0
    assert z.factor() == pytest.approx(1.6)
    z.age = z.ease_in_s + z.hold_s + z.ease_out_s / 2
    assert 1.0 < z.factor() < 1.6
    z.update(z.total_s)
    assert z.done and z.factor() == pytest.approx(1.0)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("focus", [(0.5, 0.38), (0.0, 0.0), (1.0, 1.0)])
def test_face_zoom_magnifies_inside_frame(size: tuple[int, int], focus) -> None:
    h, w = size
    z = FaceZoom((w, h), zoom=2.0, focus=focus)
    z.age = z.ease_in_s + 0.5
    x0, y0, x1, y1 = z.crop_box(w, h)
    assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
    assert abs((x1 - x0) - w / 2) <= 1
    f = np.zeros((h, w, 3), np.uint8)
    f[:, : w // 2] = 255  # left half white
    z2 = FaceZoom((w, h), zoom=2.0, focus=(0.25, 0.5))
    z2.age = z2.ease_in_s + 0.5
    z2.draw(f)
    assert f.shape == (h, w, 3) and f.dtype == np.uint8
    assert f[:, : w - 2].mean() > 250  # zoomed into the white half


def test_face_zoom_restarts_instead_of_stacking(manager: EffectManager) -> None:
    manager.spawn("face_zoom", {}, None, 3000)
    manager.update(0.05)
    manager.spawn("face_zoom", {}, None, 3000)
    zooms = [e for e in manager.effects if isinstance(e, FaceZoom)]
    assert len(zooms) == 1 and zooms[0].age == 0


def test_sparkle_param_adds_sparkles(manager: EffectManager) -> None:
    manager.spawn("emoji_burst", {"emoji": "🍀", "sparkle": True}, (0.5, 0.5))
    assert manager.has(Sparkles) and manager.has(EmojiBurst)
    manager.clear()
    manager.spawn("emoji_burst", {"emoji": "👍"}, (0.5, 0.5))
    assert not manager.has(Sparkles)


# ------------------------------------------------------------------ cards (stage 2)

from handexit.effects.cards import BrbScreen, Flash, ThankYou, text_sprite  # noqa: E402


def test_text_sprite_is_trimmed_bgra() -> None:
    sp = text_sprite("Thank you!", 80)
    assert sp.ndim == 3 and sp.shape[2] == 4 and sp.dtype == np.uint8
    assert sp[:, :, 3].any() and sp.shape[1] > sp.shape[0]
    assert sp[:, 0, 3].any() and sp[0, :, 3].any()  # no empty border
    assert text_sprite("Thank you!", 80) is sp  # cached


@pytest.mark.parametrize("size", SIZES)
def test_brb_fades_in_freezes_and_toggles_off(size: tuple[int, int]) -> None:
    h, w = size
    brb = BrbScreen((w, h), fade_s=0.3)
    live = np.full((h, w, 3), 200, np.uint8)
    live[:, : w // 2] = 20
    f = live.copy()
    brb.update(DT)
    brb.draw(f)
    brb.draw_overlay(f)
    assert 0 < brb.level < 1 and f.shape == (h, w, 3) and f.dtype == np.uint8
    for _ in range(20):
        brb.update(DT)
    assert brb.level == 1 and brb.on and not brb.done
    # Fully shown: the frame is the frozen card, whatever the live video does now.
    moving = np.full((h, w, 3), 90, np.uint8)
    brb.draw(moving)
    assert brb.card is not None and np.array_equal(moving, brb.card)
    brb.turn_off()
    for _ in range(20):
        brb.update(DT)
    assert brb.done and not brb.on


def test_brb_card_is_blurred_and_darkened() -> None:
    f = np.zeros((90, 160, 3), np.uint8)
    f[:, ::2] = 255  # sharp stripes
    card = BrbScreen.make_card(f)
    assert card.std() < f.std() / 4 and card.mean() < f.mean()


def test_brb_text_only_in_overlay() -> None:
    brb = BrbScreen((320, 180), fade_s=0.01)
    brb.update(1.0)
    f = np.zeros((180, 320, 3), np.uint8)
    brb.draw(f)
    plain = f.copy()
    brb.draw_overlay(f)
    assert (f != plain).any()


def test_manager_brb_toggle(manager: EffectManager) -> None:
    first = manager.spawn("brb_screen")
    assert isinstance(first, BrbScreen) and manager.brb_on()
    again = manager.spawn("brb_screen")
    assert again is first and not manager.brb_on()
    for _ in range(30):
        manager.update(DT)
    assert not manager.has(BrbScreen)
    manager.spawn("brb_screen")
    assert manager.brb_on()


@pytest.mark.parametrize("size", SIZES)
def test_thank_you_pops_sparkles_and_finishes(size: tuple[int, int]) -> None:
    h, w = size
    ty = ThankYou((w, h), rng=np.random.default_rng(5))
    f = _frame(size)
    peak = 0
    for i in range(400):
        ty.update(DT)
        ty.draw(f)
        ty.draw_overlay(f)
        peak = max(peak, ty.particle_count)
        assert f.shape == (h, w, 3) and f.dtype == np.uint8
        if ty.done:
            break
    assert ty.done and 1.9 <= (i + 1) * DT <= 3.5
    assert peak > 0


def test_thank_you_drops_particles_for_cap() -> None:
    ty = ThankYou((640, 360), rng=np.random.default_rng(6))
    ty.update(1.0)
    n = ty.particle_count
    assert n > 0 and ty.drop_oldest(n + 10) == n and ty.particle_count == 0


def test_flash_whitens_then_fades() -> None:
    fl = Flash(life=0.3)
    f = np.zeros((20, 20, 3), np.uint8)
    fl.draw(f)
    assert f.mean() > 200
    fl.update(0.2)
    g = np.zeros((20, 20, 3), np.uint8)
    fl.draw(g)
    assert 0 < g.mean() < f.mean()
    fl.update(0.2)
    assert fl.done


def test_s_key_saves_hand_capture(tmp_path: Path) -> None:
    import json

    from handgen import load_fixture, make_pose

    app = App(load_config())
    assert app.save_hand_capture(tmp_path) is None  # no hands yet
    app.ui.raw_hands = [make_pose("open_palm"), make_pose("fist", handedness="Left")]
    path = app.save_hand_capture(tmp_path)
    assert path is not None and path.parent == tmp_path
    data = json.loads(path.read_text())
    assert data["aspect"] == pytest.approx(16 / 9) and len(data["hands"]) == 2
    import handgen
    old = handgen.FIXTURES
    handgen.FIXTURES = tmp_path.parent
    try:
        hands = load_fixture(f"{tmp_path.name}/{path.stem}")
    finally:
        handgen.FIXTURES = old
    assert [h.gesture for h in hands] == ["open_palm", "fist"]
    assert np.allclose(hands[0].landmarks, app.ui.raw_hands[0].landmarks, atol=1e-4)


def test_s_key_captures_after_a_delay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from handgen import make_two

    app = App(load_config())
    monkeypatch.setattr(App, "CAPTURE_DIR", tmp_path)
    app.ui.raw_hands = list(make_two("pray"))
    app.handle_key("s")
    app.run_due_captures()
    assert list(tmp_path.glob("*.json")) == []  # not yet: hands are still busy
    app.now_ms = 3000
    app.run_due_captures()
    app.now_ms = 3700
    app.run_due_captures()
    assert len(list(tmp_path.glob("*.json"))) == 3 and app.ui.capture_at_ms == []


# ------------------------------------------------------------------ motion effects + themes (stage 3)

from handexit.effects.motion_fx import EmojiRing, WaveHello  # noqa: E402
from handexit.effects.particles import Confetti, Fireworks  # noqa: E402
from handexit.effects.stickers import PopSticker  # noqa: E402
from handexit.effects.themes import THEME_NAMES, THEMES, next_theme, theme_named  # noqa: E402


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("center", [(0.5, 0.5), (0.0, 0.0), (1.0, 1.0)])
def test_wave_hello_safe(sprite: np.ndarray, size: tuple[int, int], center) -> None:
    h, w = size
    wh = WaveHello(sprite, (center[0] * w, center[1] * h), (w, h))
    f = _frame(size)
    for _ in range(200):
        wh.update(DT)
        wh.draw(f)
        wh.draw_overlay(f)
        wh.draw_overlay(f, flipped=True)
        assert f.shape == (h, w, 3) and f.dtype == np.uint8
        if wh.done:
            break
    assert wh.done


def test_wave_hello_text_follows_hand_when_flipped(sprite: np.ndarray) -> None:
    wh = WaveHello(sprite, (500, 250), (640, 360))
    wh.update(0.6)
    plain = np.zeros((360, 640, 3), np.uint8)
    wh.draw_overlay(plain)
    flipped = np.zeros((360, 640, 3), np.uint8)
    wh.draw_overlay(flipped, flipped=True)
    cols = lambda f: np.nonzero(f.any(axis=(0, 2)))[0].mean()  # noqa: E731
    assert cols(plain) > 400 and cols(flipped) < 240  # right side vs mirrored to the left


@pytest.mark.parametrize("size", SIZES)
def test_emoji_ring_orbits_and_finishes(sprite: np.ndarray, size: tuple[int, int]) -> None:
    h, w = size
    ring = EmojiRing(sprite, (w, h), count=8)
    p0 = ring.positions()
    assert len(p0) == 8 and all(-1 <= d <= 1 for _, _, d in p0)
    ring.update(0.3)
    assert ring.positions()[0][:2] != p0[0][:2]  # it spins
    frames = run_effect(ring, _frame(size))
    assert abs(frames * DT + 0.3 - 2.0) < 0.1  # 2 s in all (0.3 s already run)


def test_explosion_is_sticker_plus_sparks(manager: EffectManager) -> None:
    e = manager.spawn("explosion", {}, (0.3, 0.4))
    assert isinstance(e, PopSticker) and manager.has(Fireworks)
    sparks = next(x for x in manager.effects if isinstance(x, Fireworks))
    assert np.allclose(sparks.pos.mean(axis=0), (0.3 * 640, 0.4 * 360), atol=1)


def test_themes_cycle_both_ways() -> None:
    assert THEME_NAMES == ("default", "party", "spooky", "winter")
    t = THEMES[0]
    seen = []
    for _ in range(4):
        t = next_theme(t, 1)
        seen.append(t.name)
    assert seen == ["party", "spooky", "winter", "default"]
    assert next_theme(THEMES[0], -1).name == "winter"
    assert theme_named("nope").name == "default"


def test_theme_restyles_particles_not_burst_emoji(manager: EffectManager) -> None:
    rendered: list[str] = []
    real_get = manager.emoji.get
    manager.emoji.get = lambda e: (rendered.append(e), real_get(e))[1]  # type: ignore[method-assign]
    assert manager.cycle_theme(1).name == "party"
    manager.spawn("particles", {"kind": "hearts"}, (0.5, 0.5))
    manager.spawn("emoji_burst", {"emoji": "👍"}, (0.5, 0.5))
    manager.spawn("emoji_ring", {"emoji": "⭐"})
    assert rendered == ["🎈", "👍", "🥳"]
    conf = manager.spawn("particles", {"kind": "confetti"}, (0.5, 0.5))
    assert isinstance(conf, Confetti)
    party = {tuple(c) for c in theme_named("party").confetti}
    assert {tuple(c) for c in conf.color} <= party


def test_app_swipe_changes_theme_with_toast() -> None:
    app = App(load_config())
    right = app.cfg.binding_for("swipe_right")
    left = app.cfg.binding_for("swipe_left")
    assert right is not None and left is not None
    app.dispatch([Triggered(right, None, 0)])
    assert app.effects.theme.name == "party"
    app.dispatch([Triggered(left, None, 0), Triggered(left, None, 0)])
    assert app.effects.theme.name == "winter"
    assert [t.text for t in app.toasts.active(0)][-1] == "Theme: Winter"


def test_app_fist_burst_spawns_explosion_without_cancelling() -> None:
    app = App(load_config())
    burst = app.cfg.binding_for("fist_burst")
    assert burst is not None
    app.dispatch([Triggered(burst, (0.5, 0.5), 0)])
    assert app.effects.has(PopSticker) and app.effects.has(Fireworks)
