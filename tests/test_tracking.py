"""Tests for the camera, recognizer wrapper, HUD drawing, timing and the frame loop."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from handexit.camera import Camera, CameraError, downscale
from handexit.config import load_config
from handexit.effects import hud
from handexit.main import App, cli
from handexit.timing import FpsMeter, StageTimer
from handexit.tracking.recognizer import (
    Recognizer,
    RecognizerError,
    canonical_gesture,
    hand_frames_from_result,
)
from handgen import make_hand

MODEL = load_config().settings.recognition.resolved_model_path()
needs_model = pytest.mark.skipif(not MODEL.is_file(), reason="gesture model not downloaded")


# ------------------------------------------------------------ helpers


def _lm(n: int = 21) -> list[SimpleNamespace]:
    return [SimpleNamespace(x=i / 30, y=i / 40, z=-i / 100) for i in range(n)]


def _cat(name: str, score: float = 1.0) -> SimpleNamespace:
    return SimpleNamespace(category_name=name, score=score)


def _result(*hands: tuple[str, str, float]) -> SimpleNamespace:
    return SimpleNamespace(
        hand_landmarks=[_lm() for _ in hands],
        handedness=[[_cat(side)] for side, _, _ in hands],
        gestures=[[_cat(g, s)] for _, g, s in hands],
    )


@pytest.fixture
def video_file(tmp_path: Path) -> Path:
    """A 6-frame 320×240 video; frame i is filled with grey level 40·i."""
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    assert writer.isOpened()
    for i in range(6):
        writer.write(np.full((240, 320, 3), 40 * i, np.uint8))
    writer.release()
    return path


# ------------------------------------------------------------ recognizer conversion


@pytest.mark.parametrize(
    "label,name",
    [("Closed_Fist", "fist"), ("Open_Palm", "open_palm"), ("Pointing_Up", "point_up"),
     ("Thumb_Down", "thumb_down"), ("Thumb_Up", "thumb_up"), ("Victory", "victory"),
     ("ILoveYou", "love_you"), ("None", "none"), ("SomethingNew", "none")],
)
def test_canonical_gesture(label: str, name: str) -> None:
    assert canonical_gesture(label) == name


def test_hand_frames_from_result_maps_fields() -> None:
    hands = hand_frames_from_result(_result(("Right", "Victory", 0.9), ("Left", "Thumb_Up", 0.8)))
    assert [(h.handedness, h.gesture) for h in hands] == [("Right", "victory"), ("Left", "thumb_up")]
    assert hands[0].landmarks.shape == (21, 3) and hands[0].landmarks.dtype == np.float32
    assert hands[0].landmarks[3, 0] == pytest.approx(0.1)
    assert hands[0].score == pytest.approx(0.9)


def test_hand_frames_low_score_becomes_none() -> None:
    hands = hand_frames_from_result(_result(("Right", "Victory", 0.4)), min_gesture_score=0.6)
    assert hands[0].gesture == "none" and hands[0].score == pytest.approx(0.4)


def test_hand_frames_flip_handedness() -> None:
    hands = hand_frames_from_result(_result(("Right", "None", 0.9), ("Left", "None", 0.9)),
                                    flip_handedness=True)
    assert [h.handedness for h in hands] == ["Left", "Right"]


def test_hand_frames_tolerates_missing_parts() -> None:
    res = SimpleNamespace(hand_landmarks=[_lm(), _lm(5)], handedness=[], gestures=[])
    hands = hand_frames_from_result(res)
    assert len(hands) == 1  # the 5-landmark hand is skipped
    assert hands[0].handedness == "Right" and hands[0].gesture == "none"
    assert hand_frames_from_result(SimpleNamespace()) == []


def test_recognizer_missing_model(tmp_path: Path) -> None:
    with pytest.raises(RecognizerError, match="download_model"):
        Recognizer(tmp_path / "nope.task")


def test_recognizer_bad_model(tmp_path: Path) -> None:
    bad = tmp_path / "bad.task"
    bad.write_bytes(b"not a model")
    with pytest.raises(RecognizerError, match="couldn't load"):
        Recognizer(bad)


@needs_model
def test_recognizer_blank_frames() -> None:
    with Recognizer(MODEL) as rec:
        frame = np.zeros((360, 640, 3), np.uint8)
        assert rec.process(frame, 0) == []
        # Repeated / decreasing timestamps must not crash MediaPipe's VIDEO mode.
        assert rec.process(frame, 0) == []
        assert rec.process(frame, -5) == []
    rec.close()  # idempotent


# ------------------------------------------------------------ camera


def test_camera_video_loops_and_resizes(video_file: Path) -> None:
    with Camera(width=640, height=360, video=video_file) as cam:
        assert cam.is_video
        assert cam.source_fps == pytest.approx(10, abs=0.5)
        means = []
        for _ in range(14):
            f = cam.read()
            assert f is not None and f.shape == (360, 640, 3) and f.dtype == np.uint8
            means.append(float(f.mean()))
    # Grey levels rise over the 6 frames, then the clip starts over.
    assert means[6] < means[5] and means[12] < means[11]


def test_camera_missing_video(tmp_path: Path) -> None:
    with pytest.raises(CameraError, match="not found"):
        Camera(video=tmp_path / "missing.mp4").open()


def test_camera_unreadable_video(tmp_path: Path) -> None:
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"garbage")
    with pytest.raises(CameraError):
        Camera(video=bad).open()


def test_camera_read_before_open() -> None:
    with pytest.raises(CameraError):
        Camera().read()


def test_downscale() -> None:
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert downscale(frame, 640).shape == (360, 640, 3)
    assert downscale(frame, 2000) is frame  # never upscales


# ------------------------------------------------------------ HUD


@pytest.mark.parametrize("center", [(0.5, 0.6), (0.0, 0.0), (1.0, 1.0), (-0.2, 1.3)])
def test_draw_hands_safe_at_edges(center: tuple[float, float]) -> None:
    frame = np.zeros((720, 1280, 3), np.uint8)
    hands = [make_hand(("thumb", "pinky"), center=center, gesture="call_me", score=1.0),
             make_hand(handedness="Left", center=center, gesture="none")]
    hud.draw_hands(frame, hands)
    assert frame.shape == (720, 1280, 3) and frame.dtype == np.uint8


def test_draw_hands_draws_something() -> None:
    frame = np.zeros((720, 1280, 3), np.uint8)
    hud.draw_hands(frame, [make_hand(gesture="victory", score=0.9)])
    assert frame.any()


@pytest.mark.parametrize("size", [(720, 1280), (240, 320), (60, 80)])
def test_draw_status(size: tuple[int, int]) -> None:
    frame = np.full((*size, 3), 200, np.uint8)
    hud.draw_status(frame, dry_run=True, paused=True, fps=29.7)
    hud.draw_status(frame, dry_run=False, paused=False, fps=None)
    assert frame.shape == (*size, 3) and frame.dtype == np.uint8


# ------------------------------------------------------------ timing


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_stage_timer_reports_every_interval() -> None:
    clock = FakeClock()
    timer = StageTimer(5.0, clock=clock)
    report = None
    for _ in range(160):
        with timer.stage("recognize"):
            clock.t += 0.02
        clock.t += 1 / 30 - 0.02
        report = timer.frame_done() or report
    assert report is not None and "recognize=20.0ms" in report
    assert timer.last_fps == pytest.approx(30, rel=0.02)


def test_fps_meter() -> None:
    clock = FakeClock()
    meter = FpsMeter(clock=clock)
    for _ in range(50):
        meter.tick()
        clock.t += 0.04
    assert meter.fps == pytest.approx(25)


# ------------------------------------------------------------ app


def test_app_keys() -> None:
    cfg = load_config()
    app = App(cfg)
    app.handle_key("p")
    app.handle_key("h")
    app.handle_key("d")
    app.handle_key(None)
    assert app.engine.paused and not app.ui.show_hud and cfg.settings.dry_run is False
    app.handle_key("q")
    assert app.ui.quit


def test_app_close_window_quits() -> None:
    app = App(load_config())
    app.handle_key("close")
    assert app.ui.quit


@needs_model
def test_app_runs_headless_on_video(video_file: Path) -> None:
    cfg = load_config()
    cfg.settings.output.preview = False
    cfg.settings.output.vcam = False
    app = App(cfg, video=video_file, debug=True, max_frames=15)
    assert app.run() == 0
    assert app.frames == 15


def test_cli_missing_video(tmp_path: Path) -> None:
    assert cli(["--no-vcam", "--no-preview", "--video", str(tmp_path / "nope.mp4")]) == 2


def test_cli_missing_model(tmp_path: Path, video_file: Path) -> None:
    import shutil

    from handexit.config import DEFAULT_CONFIG_DIR

    for name in ("settings.yaml", "gestures.yaml"):
        shutil.copy(DEFAULT_CONFIG_DIR / name, tmp_path / name)
    settings = (tmp_path / "settings.yaml").read_text()
    (tmp_path / "settings.yaml").write_text(
        settings.replace("models/gesture_recognizer.task", str(tmp_path / "missing.task")))
    rc = cli(["--config-dir", str(tmp_path), "--no-vcam", "--no-preview", "--video", str(video_file)])
    assert rc == 1


@pytest.mark.parametrize("mirror", [True, False])
def test_app_corrects_handedness_when_mirrored(
    mirror: bool, video_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # MediaPipe swaps Left/Right on mirrored frames (verified on a Mac webcam).
    import handexit.main as main_mod

    seen: dict[str, object] = {}

    class FakeRecognizer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            seen.update(kwargs)

        def process(self, frame: np.ndarray, ts: int) -> list:
            return []

        def close(self) -> None:
            pass

    monkeypatch.setattr(main_mod, "Recognizer", FakeRecognizer)
    cfg = load_config()
    cfg.settings.camera.mirror = mirror
    cfg.settings.output.preview = cfg.settings.output.vcam = False
    assert App(cfg, video=video_file, max_frames=2).run() == 0
    assert seen["flip_handedness"] is mirror
