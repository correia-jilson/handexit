"""FPS and per-stage timing for ``--debug`` logging."""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Callable, Iterator

log = logging.getLogger(__name__)


class StageTimer:
    """Accumulates frame count and per-stage durations; reports every ``interval_s``."""

    def __init__(self, interval_s: float = 5.0, clock: Callable[[], float] = time.perf_counter) -> None:
        self.interval_s = interval_s
        self._clock = clock
        self._start = clock()
        self._frames = 0
        self._totals: dict[str, float] = defaultdict(float)
        self.last_fps = 0.0

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t0 = self._clock()
        try:
            yield
        finally:
            self._totals[name] += self._clock() - t0

    def frame_done(self) -> str | None:
        """Count a frame. Returns a report line when an interval has elapsed, else None."""
        self._frames += 1
        elapsed = self._clock() - self._start
        if elapsed < self.interval_s:
            return None
        self.last_fps = self._frames / elapsed
        stages = " ".join(
            f"{k}={1000 * v / self._frames:.1f}ms" for k, v in self._totals.items()
        )
        report = f"{self.last_fps:.1f} fps | {stages}"
        self._start = self._clock()
        self._frames = 0
        self._totals.clear()
        return report


class FpsMeter:
    """Exponentially smoothed fps, cheap enough to update every frame."""

    def __init__(self, alpha: float = 0.1, clock: Callable[[], float] = time.perf_counter) -> None:
        self.alpha = alpha
        self._clock = clock
        self._last: float | None = None
        self.fps = 0.0

    def tick(self) -> float:
        now = self._clock()
        if self._last is not None:
            dt = now - self._last
            if dt > 0:
                inst = 1.0 / dt
                self.fps = inst if self.fps == 0.0 else (1 - self.alpha) * self.fps + self.alpha * inst
        self._last = now
        return self.fps
