"""Local preview window (``cv2.imshow``). Must be used from the main thread on macOS."""

from __future__ import annotations

import logging

import cv2
import numpy as np

log = logging.getLogger(__name__)

WINDOW_NAME = "HandExit (q quit · p pause · d dry-run · h HUD)"


class Preview:
    """Shows frames and returns key presses.

    :meth:`show` pumps the GUI event loop with ``cv2.waitKey``; ``wait_ms`` lets the
    caller pace playback (e.g. a video file) without sleeping in the frame loop.
    """

    def __init__(self, window_name: str = WINDOW_NAME) -> None:
        self.window_name = window_name
        self._opened = False

    def show(self, frame: np.ndarray, wait_ms: int = 1) -> str | None:
        """Display ``frame``. Returns the key pressed (lower-case char), ``"close"`` if the
        window was closed, or ``None``."""
        if not self._opened:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            h, w = frame.shape[:2]
            cv2.resizeWindow(self.window_name, w, h)
            self._opened = True
        cv2.imshow(self.window_name, frame)
        key = cv2.waitKey(max(1, int(wait_ms)))
        if self._window_closed():
            return "close"
        if key < 0:
            return None
        key &= 0xFF
        if key == 27:  # Esc
            return "q"
        return chr(key).lower() if 32 <= key < 127 else None

    def _window_closed(self) -> bool:
        try:
            return cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True

    def close(self) -> None:
        if self._opened:
            cv2.destroyWindow(self.window_name)
            cv2.waitKey(1)  # let the window actually close on macOS
            self._opened = False
