"""Record full-resolution camera frames to a ready-to-play AVI."""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import cv2

logger = logging.getLogger(__name__)


class CaptureRecording:
    def __init__(self, fps: int = 10) -> None:
        self.fps = fps
        self._lock = threading.RLock()
        self._path = None
        self._writer = None
        self._frames = 0
        self._next = 0.0
        self._paused = False
        self._error = ""

    def start(self, path: Path, frame, stamp: float) -> bool:
        with self._lock:
            if self._writer is not None:
                return True
            try:
                height, width = frame.shape[:2]
                self._size = width - width % 2, height - height % 2
                self._path = path
                self._paused = False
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
            return self._writer is not None and not self._paused, self._error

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
            if self._paused:
                self._paused = False
                # Continue the same movie without encoding the wall-clock gap.
                self._next = 0.0
                self.append(frame, stamp)
            return self._writer is not None

    def append(self, frame, stamp: float) -> None:
        with self._lock:
            if self._writer is None or self._paused or stamp < self._next:
                return
            try:
                width, height = self._size
                if frame.shape[:2] != (height, width):
                    frame = cv2.resize(frame, self._size)
                self._writer.write(frame)
                self._frames += 1
                # Advance on camera time while avoiding a burst after a stall.
                self._next = max(self._next + 1 / self.fps, stamp + 0.001) if self._next else stamp + 1 / self.fps
            except (cv2.error, OSError) as exc:
                self._fail(exc)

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
            if path is not None:
                if save and frames and path.is_file() and path.stat().st_size > 0:
                    return path
                path.unlink(missing_ok=True)
            return None

    def _fail(self, error: Exception) -> None:
        logger.warning("Could not record AVI: %s", error)
        self._error = "The camera video could not be recorded."
        self.stop(save=False)
