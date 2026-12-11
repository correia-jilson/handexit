"""HandExit command-line entry point.

Pipeline (main thread): camera → mirror → downscale → MediaPipe → custom gestures
→ gesture engine → dispatch events → effects → virtual camera → HUD → preview.
Recognition, effects and the preview work on the mirrored (selfie) view. The frame
sent to the virtual camera is flipped back to the true orientation, like a real webcam
(unless ``output.vcam_mirror``); text overlays such as the glitch banner are drawn after
that flip so they read correctly. The HUD is drawn after the frame goes to the virtual
camera (unless ``output.hud_in_vcam``), so meeting participants never see it. Actions
(keystrokes, AppleScript, sounds) run on a small thread pool so they never block the
frame loop.
"""

from __future__ import annotations

import argparse
import json
import logging
import queue
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import get_args

import cv2
import numpy as np

from handexit import __version__
from handexit.actions.apps import app_label
from handexit.actions.base import Notice
from handexit.actions.keyboard import ACCESSIBILITY_HELP, accessibility_trusted
from handexit.actions.sequences import ActionRunner
from handexit.camera import Camera, CameraError, downscale
from handexit.config import AppName, Config, ConfigError, load_config
from handexit.effects import hud
from handexit.effects.glitch import Glitch
from handexit.effects.manager import EffectManager
from handexit.output.preview import Preview
from handexit.output.vcam import VirtualCam
from handexit.timing import FpsMeter, StageTimer
from handexit.tracking.custom_gestures import CustomGestures
from handexit.tracking.engine import (
    Cancelled,
    CountdownStarted,
    Event,
    GestureEngine,
    GestureStarted,
    PauseToggled,
    Triggered,
)
from handexit.tracking.recognizer import Recognizer, RecognizerError
from handexit.tracking.types import HandFrame

log = logging.getLogger("handexit")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="handexit",
        description="Hand-gesture meeting exits and fun effects for Zoom, Meet and Teams.",
    )
    p.add_argument("--app", choices=list(get_args(AppName)), help="target meeting app")
    p.add_argument("--camera", type=int, metavar="N", help="camera index (default from settings)")
    p.add_argument("--video", type=Path, metavar="PATH", help="play a video file (looped) instead of the webcam")
    p.add_argument("--no-vcam", action="store_true", help="don't send output to the OBS virtual camera")
    p.add_argument("--no-preview", action="store_true", help="don't open the local preview window")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", dest="dry_run", action="store_true", default=None,
                      help="log actions instead of sending keystrokes")
    mode.add_argument("--live", dest="dry_run", action="store_false",
                      help="really send keystrokes to the meeting app")
    p.add_argument("--width", type=int, help="output width")
    p.add_argument("--height", type=int, help="output height")
    p.add_argument("--fps", type=int, help="output frame rate")
    p.add_argument("--config-dir", type=Path, help="directory containing settings.yaml and gestures.yaml")
    p.add_argument("--debug", action="store_true", help="verbose logging + per-stage timing")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def apply_overrides(cfg: Config, args: argparse.Namespace) -> Config:
    """Apply CLI flags on top of the loaded settings (mutates and returns ``cfg``)."""
    s = cfg.settings
    if args.app is not None:
        s.target_app = args.app
    if args.camera is not None:
        if args.camera < 0:
            raise ConfigError("--camera: must be ≥ 0")
        s.camera.index = args.camera
    for name in ("width", "height", "fps"):
        value = getattr(args, name)
        if value is not None:
            if value <= 0:
                raise ConfigError(f"--{name}: must be a positive integer")
            setattr(s.camera, name, value)
    if args.dry_run is not None:
        s.dry_run = args.dry_run
    if args.no_vcam:
        s.output.vcam = False
    if args.no_preview:
        s.output.preview = False
    return cfg


def setup_logging(debug: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def cli(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.debug)
    try:
        cfg = apply_overrides(load_config(args.config_dir), args)
    except ConfigError as exc:
        log.error("Config error: %s", exc)
        return 2

    if args.video is not None and not args.video.is_file():
        log.error("--video: file not found: %s", args.video)
        return 2

    s = cfg.settings
    log.info(
        "HandExit %s | app=%s | %s | %dx%d@%dfps | vcam=%s preview=%s | %d bindings",
        __version__, s.target_app, "DRY RUN" if s.dry_run else "LIVE",
        s.camera.width, s.camera.height, s.camera.fps,
        s.output.vcam, s.output.preview, len(cfg.bindings),
    )
    try:
        return App(cfg, video=args.video, debug=args.debug).run()
    except (CameraError, RecognizerError) as exc:
        log.error("%s", exc)
        return 1


# --------------------------------------------------------------------------- frame loop

CAMERA_TIMEOUT_S = 3.0


@dataclass
class UiState:
    """Toggles driven by preview keys."""

    show_hud: bool = True
    quit: bool = False
    glitching: bool = False
    muted_by_glitch: bool = False
    snapshot_pending: bool = False
    raw_hands: list[HandFrame] = field(default_factory=list)  # last frame, before custom rules
    capture_at_ms: list[int] = field(default_factory=list)    # pending delayed captures
    last_labels: dict[str, str] = field(default_factory=dict)


class App:
    def __init__(
        self, cfg: Config, video: Path | None = None, debug: bool = False,
        max_frames: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.video = video
        self.debug = debug
        self.max_frames = max_frames  # stop after this many frames (tests, benchmarks)
        self.frames = 0
        self.ui = UiState()
        e = cfg.settings.engine
        c = cfg.settings.camera
        self.engine = GestureEngine(cfg.bindings, e.smoothing_window, e.smoothing_ratio,
                                    move_limit=e.hold_move_limit, aspect=c.width / c.height)
        self.toasts = hud.Toasts()
        c = cfg.settings.camera
        self.effects = EffectManager((c.width, c.height), cfg.settings.output.max_particles)
        self.now_ms = 0
        self.triggered: list[Triggered] = []  # history, for tests and debugging
        self.vcam_active = False
        self.notices: queue.SimpleQueue[Notice] = queue.SimpleQueue()
        self.actions = ActionRunner(cfg.settings, notify=self.notices.put)

    # -- keys ------------------------------------------------------------------------
    def handle_key(self, key: str | None) -> None:
        s = self.cfg.settings
        if key in ("q", "close"):
            self.ui.quit = True
        elif key == "p":
            self.dispatch(self.engine.toggle_pause("key"))
        elif key == "d":
            s.dry_run = not s.dry_run
            log.info("Dry-run %s", "ON" if s.dry_run else "OFF (LIVE)")
            if not s.dry_run:
                self._warn_live()
            self.toasts.add("Dry-run ON" if s.dry_run else "LIVE: actions will send keystrokes",
                            self.now_ms, color=hud.AMBER if s.dry_run else hud.RED)
        elif key == "h":
            self.ui.show_hud = not self.ui.show_hud
            log.info("HUD %s", "shown" if self.ui.show_hud else "hidden")
        elif key == "s":
            self.schedule_capture()

    CAPTURE_DELAY_MS = 3000
    CAPTURE_SHOTS = (0, 300, 600)  # three frames, so one blink of the tracker doesn't spoil it

    def schedule_capture(self) -> None:
        """Capture in 3 s, so both hands are free to make the gesture."""
        start = self.now_ms + self.CAPTURE_DELAY_MS
        self.ui.capture_at_ms = [start + d for d in self.CAPTURE_SHOTS]
        log.info("Capturing hands in %d s: make the gesture now", self.CAPTURE_DELAY_MS // 1000)
        self.toasts.add("Capturing in 3 s: make the gesture", self.now_ms,
                        duration_ms=self.CAPTURE_DELAY_MS, color=hud.AMBER)

    def run_due_captures(self) -> None:
        while self.ui.capture_at_ms and self.now_ms >= self.ui.capture_at_ms[0]:
            self.ui.capture_at_ms.pop(0)
            self.save_hand_capture()

    CAPTURE_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "captures"

    def save_hand_capture(self, folder: Path | None = None) -> Path | None:
        """Save the hands in view (MediaPipe's output, before custom rules) as a JSON fixture,
        for tuning gesture rules on real hands."""
        hands = self.ui.raw_hands
        if not hands:
            self.toasts.add("No hands to capture", self.now_ms, color=hud.AMBER)
            return None
        folder = folder or self.CAPTURE_DIR
        c = self.cfg.settings.camera
        data = {
            "aspect": c.width / c.height,
            "hands": [{"handedness": h.handedness, "gesture": h.gesture, "score": round(h.score, 3),
                       "landmarks": np.round(h.landmarks, 5).tolist()} for h in hands],
        }
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"capture-{time.strftime('%Y%m%d-%H%M%S')}"
        path, n = folder / f"{stem}.json", 1
        while path.exists():
            n += 1
            path = folder / f"{stem}-{n}.json"
        path.write_text(json.dumps(data))
        log.info("Saved hand capture: %s (%d hand%s, labels: %s)", path, len(hands),
                 "" if len(hands) == 1 else "s", ", ".join(h.gesture for h in hands))
        self.toasts.add(f"Captured {len(hands)} hand(s)", self.now_ms, color=hud.GREEN)
        return path

    # -- events ----------------------------------------------------------------------
    def dispatch(self, events: list[Event]) -> None:
        """React to engine events: spawn effects (actions hook in during Phase 5)."""
        now = self.now_ms
        for ev in events:
            if isinstance(ev, GestureStarted):
                log.debug("Holding %s", ev.gesture)
            elif isinstance(ev, CountdownStarted):
                log.info("Countdown started for %s (%d ms): make a fist or drop your hands to cancel",
                         ev.gesture, ev.total_ms)
            elif isinstance(ev, Cancelled):
                if ev.during_countdown:
                    log.info("Countdown for %s cancelled (%s)", ev.gesture, ev.reason.value)
                    self.toasts.add(f"Cancelled ({ev.reason.value.replace('_', ' ')})", now,
                                    color=hud.AMBER)
                else:
                    log.debug("Hold of %s cancelled (%s)", ev.gesture, ev.reason.value)
            elif isinstance(ev, PauseToggled):
                log.info("Gestures %s (%s)", "PAUSED" if ev.paused else "resumed", ev.source)
                if ev.paused:
                    self.actions.cancel_all("paused")
                self.toasts.add("Gestures paused" if ev.paused else "Gestures resumed", now,
                                color=hud.AMBER if ev.paused else hud.GREEN)
            elif isinstance(ev, Triggered):
                self._on_triggered(ev)

    def _on_triggered(self, ev: Triggered) -> None:
        b = ev.binding
        self.triggered.append(ev)
        if b.action == "toggle_pause":
            return  # handled by the engine; PauseToggled shows the toast
        parts = [p for p in (b.effect, b.action) if p]
        log.info("Triggered %s → %s%s", b.gesture, " + ".join(parts),
                 " (dry run)" if self.cfg.settings.dry_run else "")
        if b.gesture == "fist" and self.actions.cancel_all("fist"):
            self.toasts.add("Cancelling running action", self.now_ms, color=hud.AMBER)
        if b.effect == "brb_screen":
            self.effects.spawn(b.effect, b.params, ev.position, b.duration_ms)
            on = self.effects.brb_on()
            log.info("Be-right-back screen %s", "ON" if on else "OFF")
            self.toasts.add("BRB screen on: repeat the gesture to come back" if on
                            else "BRB screen off", self.now_ms, color=hud.AMBER if on else hud.GREEN)
        elif b.effect is not None:
            self.effects.spawn(b.effect, b.params, ev.position, b.duration_ms)
        if b.action == "snapshot":
            self.ui.snapshot_pending = True  # taken by the frame loop, which owns the frame
        elif b.action == "cycle_theme":
            theme = self.effects.cycle_theme(int(b.params.get("step", 1)))
            self.toasts.add(f"Theme: {theme.label}", self.now_ms, color=hud.GREEN)
        elif b.action is not None:
            self.actions.run(b)

    def take_snapshot(self, frame: np.ndarray) -> None:
        """Save what the virtual camera sends (effects, no HUD, true orientation), then flash."""
        s = self.cfg.settings
        unmirror = s.camera.mirror and not s.output.vcam_mirror
        snap = cv2.flip(frame, 1) if unmirror else frame.copy()
        self.effects.draw_overlays(snap, flipped=unmirror)
        self.actions.save_snapshot(snap)
        self.effects.spawn("flash")
        self.ui.snapshot_pending = False

    NOTICE_COLORS = {"info": hud.WHITE, "ok": hud.GREEN, "warn": hud.AMBER, "error": hud.RED}

    def drain_notices(self) -> None:
        """Move messages from action threads onto the HUD (main thread only)."""
        while True:
            try:
                n = self.notices.get_nowait()
            except queue.Empty:
                return
            if n.kind == "muted":
                self.ui.muted_by_glitch = True
            self.toasts.add(n.text, self.now_ms, duration_ms=4000 if n.level == "error" else 2500,
                            color=self.NOTICE_COLORS.get(n.level, hud.WHITE))

    def on_glitch_ended(self) -> None:
        log.info("Fake bad connection ended")
        if self.ui.muted_by_glitch:
            # Never unmute automatically: remind the user instead.
            app = app_label(self.cfg.settings.target_app)
            log.info("Reminder: you're still muted in %s", app)
            self.toasts.add(f"You're still muted in {app}: unmute when ready", self.now_ms,
                            duration_ms=8000, color=hud.AMBER)
            self.ui.muted_by_glitch = False

    def _warn_live(self) -> None:
        s = self.cfg.settings
        pause = next((b.gesture for b in self.cfg.bindings if b.action == "toggle_pause"), None)
        log.warning("LIVE mode: gestures will send keystrokes to %s. Make a fist%s to stop "
                    "a running action.", app_label(s.target_app),
                    f" or the pause gesture ({pause})" if pause else "")
        if not accessibility_trusted():
            log.warning("%s", ACCESSIBILITY_HELP)
            self.toasts.add("LIVE, but no Accessibility permission: see the terminal",
                            self.now_ms, duration_ms=6000, color=hud.RED)

    def draw_hud(self, frame: np.ndarray, hands: list[HandFrame], fps: float) -> None:
        state = self.engine.state()
        if self.ui.show_hud:
            hud.draw_hands(frame, hands)
            hud.draw_engine(frame, state)
            hud.draw_status(frame, dry_run=self.cfg.settings.dry_run, paused=state.paused, fps=fps,
                            vcam=self.vcam_active)
            self.toasts.draw(frame, self.now_ms)
        elif state.countdown is not None:
            # Safety: the countdown is always shown, even with the HUD hidden.
            hud.draw_countdown(frame, state.countdown)

    def _log_label_changes(self, hands: list[HandFrame]) -> None:
        labels = {h.handedness: h.gesture for h in hands}
        if labels != self.ui.last_labels:
            if labels:
                log.debug("Gestures: %s", ", ".join(f"{k}={v}" for k, v in sorted(labels.items())))
            else:
                log.debug("Gestures: no hands")
            self.ui.last_labels = labels

    # -- main loop -------------------------------------------------------------------
    def run(self) -> int:
        s = self.cfg.settings
        c = s.camera
        r = s.recognition

        if not s.dry_run:
            self._warn_live()
        if not s.output.preview:
            log.info("Running headless (--no-preview). Press Ctrl+C to stop.")

        camera = Camera(c.index, c.width, c.height, c.fps, video=self.video)
        recognizer = Recognizer(
            r.resolved_model_path(),
            num_hands=r.num_hands,
            min_detection_confidence=r.min_detection_confidence,
            min_tracking_confidence=r.min_tracking_confidence,
            min_gesture_score=r.min_gesture_score,
            # On mirrored frames MediaPipe's Left/Right comes out swapped (verified on a
            # Mac webcam), so flip it back to name the user's real hand.
            flip_handedness=c.mirror,
            quiet_native_logs=not self.debug,
        )
        custom = CustomGestures(s.engine.heart_hands_threshold)
        preview = Preview() if s.output.preview else None
        vcam = VirtualCam(c.width, c.height, c.fps) if s.output.vcam else None
        timer = StageTimer(5.0)
        fps_meter = FpsMeter()
        aspect = c.width / c.height
        # Pace video files to their native rate (via waitKey, never time.sleep).
        frame_period_ms = 0.0
        t0 = time.monotonic()
        last_good = t0

        try:
            camera.open()
            if vcam is not None and not vcam.open():
                vcam = None
            self.vcam_active = vcam is not None
            if vcam is None and preview is None:
                log.warning("No virtual camera and no preview: effects won't be visible anywhere.")
            last_frame_t = time.monotonic()
            if self.video:
                frame_period_ms = 1000.0 / camera.source_fps
            while not self.ui.quit:
                loop_start = time.monotonic()

                with timer.stage("capture"):
                    frame = camera.read()
                if frame is None:
                    if loop_start - last_good > CAMERA_TIMEOUT_S:
                        log.error("No frames from the camera for %.0fs. %s", CAMERA_TIMEOUT_S,
                                  "Is another app using it?" if not self.video else "")
                        return 1
                    if preview is not None:
                        self.handle_key(preview.show(np.zeros((c.height, c.width, 3), np.uint8)))
                    continue
                last_good = loop_start

                if c.mirror:
                    frame = cv2.flip(frame, 1)

                with timer.stage("recognize"):
                    small = downscale(frame, r.input_width)
                    self.now_ms = int((loop_start - t0) * 1000)
                    hands = recognizer.process(small, self.now_ms)
                self.ui.raw_hands = hands
                self.run_due_captures()
                with timer.stage("classify"):
                    hands = custom.classify(hands, aspect)
                if self.debug:
                    self._log_label_changes(hands)
                with timer.stage("engine"):
                    self.dispatch(self.engine.update(hands, self.now_ms))

                fps = fps_meter.tick()
                with timer.stage("effects"):
                    self.effects.update(loop_start - last_frame_t)
                    self.effects.draw(frame)
                if self.ui.snapshot_pending:
                    self.take_snapshot(frame)
                last_frame_t = loop_start
                glitching = self.effects.has(Glitch)
                if glitching != self.ui.glitching:
                    self.ui.glitching = glitching
                    if not glitching:
                        self.on_glitch_ended()
                self.drain_notices()

                overlays_on_frame = False
                if vcam is not None:
                    with timer.stage("vcam"):
                        if s.output.hud_in_vcam:
                            self.draw_hud(frame, hands, fps)
                        # Real webcams send the true image; meeting apps mirror the self-view.
                        unmirror = c.mirror and not s.output.vcam_mirror
                        out = cv2.flip(frame, 1) if unmirror else frame
                        self.effects.draw_overlays(out, flipped=unmirror)
                        overlays_on_frame = out is frame
                        vcam.send(out)  # converts to RGB into a new buffer
                        if not vcam.active:
                            vcam = None
                            self.vcam_active = False
                        elif self.video and preview is None:
                            vcam.sleep_until_next_frame()  # pace video files when headless

                if preview is not None:
                    with timer.stage("draw"):
                        if not overlays_on_frame:
                            self.effects.draw_overlays(frame)
                        if not (vcam is not None and s.output.hud_in_vcam):
                            self.draw_hud(frame, hands, fps)
                    with timer.stage("preview"):
                        wait_ms = 1
                        if frame_period_ms:
                            spent = (time.monotonic() - loop_start) * 1000
                            wait_ms = max(1, int(frame_period_ms - spent))
                        self.handle_key(preview.show(frame, wait_ms))

                report = timer.frame_done()
                if report and self.debug:
                    log.debug("%s", report)
                self.frames += 1
                if self.max_frames is not None and self.frames >= self.max_frames:
                    break
        except KeyboardInterrupt:
            log.info("Interrupted")
        finally:
            camera.release()
            recognizer.close()
            self.actions.shutdown()
            if vcam is not None:
                vcam.close()
            if preview is not None:
                preview.close()
            log.info("Bye 👋")
        return 0


if __name__ == "__main__":
    sys.exit(cli())
