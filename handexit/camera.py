"""Frame sources: the built-in webcam (AVFoundation) or a looped video file."""

from __future__ import annotations

import logging
from pathlib import Path
from types import TracebackType

import cv2
import numpy as np

log = logging.getLogger(__name__)

CAMERA_PERMISSION_HINT = (
    "If this is the first run, macOS may need Camera access for your terminal or IDE: "
    "System Settings → Privacy & Security → Camera. Also check that no other app holds "
    "the camera and that --camera N points at the right device."
)


class CameraError(RuntimeError):
    """The camera or video file couldn't be opened."""


class Camera:
    """Reads BGR uint8 frames at a fixed ``width``×``height``.

    With ``video`` set, frames come from that file and loop forever; otherwise from
    camera ``index``. Frames whose size differs from the requested one are resized, so
    everything downstream (and the virtual camera) sees a constant size.
    """

    def __init__(
        self,
        index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        video: Path | None = None,
    ) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps
        self.video = video
        self._cap: cv2.VideoCapture | None = None
        self._warned_resize = False

    @property
    def is_video(self) -> bool:
        return self.video is not None

    @property
    def source_fps(self) -> float:
        """Native fps of the source (the video's own rate, or the requested camera fps)."""
        if self._cap is not None:
            v = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if 1.0 <= v <= 240.0:
                return v
        return float(self.fps)

    def open(self) -> Camera:
        if self.video is not None:
            if not self.video.is_file():
                raise CameraError(f"video file not found: {self.video}")
            cap = cv2.VideoCapture(str(self.video))
            if not cap.isOpened():
                raise CameraError(f"couldn't open video file {self.video} (unsupported format?)")
            log.info("Playing %s (looped, %.0f fps)", self.video, cap.get(cv2.CAP_PROP_FPS))
        else:
            cap = cv2.VideoCapture(self.index, cv2.CAP_AVFOUNDATION)
            if not cap.isOpened():
                raise CameraError(f"couldn't open camera {self.index}. {CAMERA_PERMISSION_HINT}")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            log.info(
                "Camera %d opened: requested %dx%d@%d, got %dx%d@%.0f",
                self.index, self.width, self.height, self.fps,
                int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                cap.get(cv2.CAP_PROP_FPS),
            )
        self._cap = cap
        return self

    def read(self) -> np.ndarray | None:
        """Return the next frame (BGR uint8, H×W×3), or ``None`` if none is available."""
        if self._cap is None:
            raise CameraError("camera is not open")
        ok, frame = self._cap.read()
        if (not ok or frame is None) and self.video is not None:
            # End of file: loop.
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        h, w = frame.shape[:2]
        if (w, h) != (self.width, self.height):
            if not self._warned_resize:
                log.info("Source delivers %dx%d; resizing to %dx%d", w, h, self.width, self.height)
                self._warned_resize = True
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        return frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> Camera:
        return self.open()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()


def downscale(frame: np.ndarray, target_width: int) -> np.ndarray:
    """Return a copy of ``frame`` scaled to ``target_width`` (aspect kept); never upscales."""
    h, w = frame.shape[:2]
    if w <= target_width:
        return frame
    new_h = max(1, round(h * target_width / w))
    return cv2.resize(frame, (target_width, new_h), interpolation=cv2.INTER_AREA)
