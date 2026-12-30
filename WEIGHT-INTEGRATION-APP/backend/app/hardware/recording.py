"""Record full-resolution camera frames to a ready-to-play AVI."""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import cv2

logger = logging.getLogger(__name__)
IDLE_RECORDING_SECONDS = 3.0


class CaptureRecording:
    def __init__(self, fps: int = 10) -> None:
        self.fps = fps
        self._lock = threading.RLock()
        self._path = None
        self._writer = None
        self._frames = 0
        self._next = 0.0
        self._paused = False
        self._omit_idle = False
        self._idle = False
        self._motion_reference = None
        self._last_motion = 0.0
        self._error = ""

    def start(self, path: Path, frame, stamp: float, *, omit_idle: bool = False) -> bool:
        with self._lock:
            if self._writer is not None:
                return True
            try:
                height, width = frame.shape[:2]
                self._size = width - width % 2, height - height % 2
                self._path = path
                self._paused = False
                self._omit_idle = omit_idle
                self._writer = cv2.VideoWriter(
                    str(path), cv2.VideoWriter_fourcc(*"MJPG"), self.fps, self._size,
                )
                if not self._writer.isOpened():
                    raise RuntimeError("Could not open the AVI writer")
                self.append(frame, stamp)
                return self._writer is not None
            except (RuntimeError, cv2.error, OSError) as exc:
                self._fail(exc)
                return False

    def clear_error(self) -> None:
        with self._lock:
            self._error = ""

    def status(self) -> tuple[bool, str]:
        with self._lock:
            return self._writer is not None and not self._paused and not self._idle, self._error

    def is_open(self) -> bool:
        with self._lock:
            return self._writer is not None

    def pause(self) -> bool:
        with self._lock:
            if self._writer is None:
                return False
            self._paused = True
            return True

    def resume(self, frame, stamp: float) -> bool:
        with self._lock:
            if self._writer is None:
                return False
            if self._paused or self._omit_idle:
                self._paused = False
                # Continue the same movie without encoding the wall-clock gap.
                self._next = 0.0
                self._motion_reference = None
                self.append(frame, stamp)
            return self._writer is not None

    def append(self, frame, stamp: float) -> None:
        with self._lock:
            if self._writer is None or self._paused or stamp < self._next:
                return
            try:
                # Sample at recording cadence even while the writer is idle.
                self._next = max(self._next + 1 / self.fps, stamp + 0.001) if self._next else stamp + 1 / self.fps
                if self._omit_idle and not self._scene_active(frame, stamp):
                    return
                width, height = self._size
                if frame.shape[:2] != (height, width):
                    frame = cv2.resize(frame, self._size)
                self._writer.write(frame)
                self._frames += 1
            except (cv2.error, OSError) as exc:
                self._fail(exc)

    def _scene_active(self, frame, stamp: float) -> bool:
        small = cv2.resize(frame, (160, 160), interpolation=cv2.INTER_AREA)
        grey = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        if self._motion_reference is None or cv2.countNonZero(
            cv2.compare(cv2.absdiff(grey, self._motion_reference), 12, cv2.CMP_GT)
        ) >= 128:
            # Compare against the last significant change so slow movement
            # can accumulate while small fluctuations in a static view do not.
            self._motion_reference = grey
            self._last_motion = stamp
        self._idle = stamp - self._last_motion >= IDLE_RECORDING_SECONDS
        return not self._idle

    def stop(self, *, save: bool = True) -> Path | None:
        with self._lock:
            path, frames = self._path, self._frames
            try:
                if self._writer is not None:
                    self._writer.release()
            except (cv2.error, OSError) as exc:
                logger.warning("Could not finalize AVI: %s", exc)
                self._error = "The video could not be finalized."
                save = False
            finally:
                self._writer = self._path = None
                self._frames = 0
                self._next = 0.0
                self._paused = False
                self._idle = False
                self._motion_reference = None
            if path is not None:
                if save and frames and path.is_file() and path.stat().st_size > 0:
                    return path
                path.unlink(missing_ok=True)
            return None

    def _fail(self, error: Exception) -> None:
        logger.warning("Could not record AVI: %s", error)
        self._error = "The camera video could not be recorded."
        self.stop(save=False)
