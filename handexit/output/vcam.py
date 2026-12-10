"""OBS virtual camera output via pyvirtualcam. Degrades gracefully if OBS is missing.

Frames are BGR uint8 inside the pipeline; this is the one place they're converted to
RGB for pyvirtualcam.
"""

from __future__ import annotations

import logging
from types import TracebackType

import cv2
import numpy as np

log = logging.getLogger(__name__)

FIX_HINT = (
    "Virtual camera unavailable, so HandExit will run with the local preview only. To fix: "
    "install OBS Studio 30+ (brew install --cask obs), open it once, click 'Start Virtual "
    "Camera' (approve the system extension if macOS asks), then quit OBS and restart HandExit. "
    "Pass --no-vcam to hide this message."
)


class VirtualCam:
    def __init__(self, width: int, height: int, fps: int, backend: str = "obs") -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.backend = backend
        self._cam = None  # pyvirtualcam.Camera
        self._failed_send = False

    @property
    def active(self) -> bool:
        return self._cam is not None

    @property
    def device(self) -> str | None:
        return getattr(self._cam, "device", None)

    def open(self) -> bool:
        """Try to open the virtual camera. Logs one clear message and returns False on failure."""
        try:
            import pyvirtualcam

            self._cam = pyvirtualcam.Camera(
                width=self.width, height=self.height, fps=self.fps,
                fmt=pyvirtualcam.PixelFormat.RGB, backend=self.backend,
            )
        except Exception as exc:  # noqa: BLE001 - pyvirtualcam raises RuntimeError/ImportError/etc.
            log.warning("%s (%s)", FIX_HINT, exc)
            self._cam = None
            return False
        log.info("Virtual camera started: %s (%dx%d@%d). Choose it as the camera in your "
                 "meeting app.", self.device, self.width, self.height, self.fps)
        return True

    def send(self, frame_bgr: np.ndarray) -> None:
        if self._cam is None:
            return
        h, w = frame_bgr.shape[:2]
        if (w, h) != (self.width, self.height):
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        try:
            self._cam.send(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        except Exception as exc:  # noqa: BLE001
            if not self._failed_send:
                log.error("Virtual camera send failed (%s); continuing with the preview only.", exc)
                self._failed_send = True
            self.close()

    def sleep_until_next_frame(self) -> None:
        """Pace output to the camera's fps (used only for video-file sources)."""
        if self._cam is not None:
            self._cam.sleep_until_next_frame()

    def close(self) -> None:
        cam, self._cam = self._cam, None
        if cam is not None:
            try:
                cam.close()
            except Exception:  # noqa: BLE001
                log.debug("Error closing virtual camera", exc_info=True)

    def __enter__(self) -> VirtualCam:
        self.open()
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 tb: TracebackType | None) -> None:
        self.close()
