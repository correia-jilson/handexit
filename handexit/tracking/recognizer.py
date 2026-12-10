"""MediaPipe GestureRecognizer wrapper → :class:`HandFrame` objects.

Runs in VIDEO mode (``recognize_for_video``) so the frame loop stays synchronous.

Handedness: tested on a Mac webcam, MediaPipe's label is swapped relative to the
user's real hand when the frame has been mirrored (HandExit's default), and correct when
it hasn't. The caller passes ``flip_handedness=mirror`` so ``HandFrame.handedness``
always names the user's real hand.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import TracebackType
from typing import Any

import cv2
import numpy as np

from handexit.native import quiet_native_stderr
from handexit.tracking.types import MEDIAPIPE_LABELS, HandFrame, Handedness

log = logging.getLogger(__name__)


class RecognizerError(RuntimeError):
    """The gesture model is missing or couldn't be loaded."""


def canonical_gesture(label: str) -> str:
    """Map a MediaPipe label (``"Victory"``) to HandExit's name (``"victory"``)."""
    return MEDIAPIPE_LABELS.get(label, "none")


def hand_frames_from_result(
    result: Any, min_gesture_score: float = 0.0, flip_handedness: bool = False
) -> list[HandFrame]:
    """Convert a ``GestureRecognizerResult`` into a list of :class:`HandFrame`.

    Gestures scoring below ``min_gesture_score`` are reported as ``"none"`` (the hand is
    still returned, so its landmarks can be drawn and used by custom rules).
    """
    hands: list[HandFrame] = []
    landmarks_list = getattr(result, "hand_landmarks", None) or []
    handedness_list = getattr(result, "handedness", None) or []
    gestures_list = getattr(result, "gestures", None) or []

    for i, lms in enumerate(landmarks_list):
        if len(lms) != 21:
            log.debug("Skipping hand %d with %d landmarks", i, len(lms))
            continue
        arr = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)

        side = "Right"
        if i < len(handedness_list) and handedness_list[i]:
            side = handedness_list[i][0].category_name
        if side not in ("Left", "Right"):
            side = "Right"
        if flip_handedness:
            side = "Left" if side == "Right" else "Right"
        handedness: Handedness = side  # type: ignore[assignment]

        gesture, score = "none", 0.0
        if i < len(gestures_list) and gestures_list[i]:
            top = gestures_list[i][0]
            score = float(top.score)
            gesture = canonical_gesture(top.category_name)
            if score < min_gesture_score:
                gesture = "none"

        hands.append(HandFrame(handedness=handedness, landmarks=arr, gesture=gesture, score=score))
    return hands


class Recognizer:
    """Synchronous MediaPipe gesture recognizer for a stream of frames."""

    def __init__(
        self,
        model_path: Path,
        num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        min_gesture_score: float = 0.6,
        flip_handedness: bool = False,
        quiet_native_logs: bool = True,
    ) -> None:
        if not model_path.is_file():
            raise RecognizerError(
                f"gesture model not found at {model_path}. Run: python scripts/download_model.py"
            )
        self._quiet = quiet_native_logs
        self.min_gesture_score = min_gesture_score
        self.flip_handedness = flip_handedness
        self._last_ts = -1
        self._first = True

        with quiet_native_stderr(self._quiet):
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        self._mp = mp

        options = vision.GestureRecognizerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        try:
            with quiet_native_stderr(self._quiet):
                self._rec = vision.GestureRecognizer.create_from_options(options)
        except Exception as exc:  # noqa: BLE001 - MediaPipe raises bare RuntimeErrors
            raise RecognizerError(
                f"couldn't load gesture model {model_path}: {exc}. "
                "Re-download it with: python scripts/download_model.py"
            ) from exc
        log.info("Gesture recognizer loaded (%s, up to %d hands)", model_path.name, num_hands)

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[HandFrame]:
        """Recognize hands in a BGR frame. Timestamps are made strictly increasing."""
        ts = int(timestamp_ms)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if self._first:  # the first inference sets up delegates and logs a lot
            with quiet_native_stderr(self._quiet):
                result = self._rec.recognize_for_video(image, ts)
            self._first = False
        else:
            result = self._rec.recognize_for_video(image, ts)
        return hand_frames_from_result(result, self.min_gesture_score, self.flip_handedness)

    def close(self) -> None:
        rec, self._rec = getattr(self, "_rec", None), None
        if rec is not None:
            with quiet_native_stderr(getattr(self, "_quiet", False)):
                rec.close()

    def __enter__(self) -> Recognizer:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
