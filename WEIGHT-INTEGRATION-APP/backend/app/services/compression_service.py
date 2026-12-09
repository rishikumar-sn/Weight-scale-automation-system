from __future__ import annotations

import os
import json
import logging
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from functools import wraps
from pathlib import Path
from typing import Any

from PIL import Image


def prioritize_capture(operation):
    """Stop optional packing before entering capture or inference work."""
    @wraps(operation)
    def wrapped(self, *args, **kwargs):
        service = self.artifact_finalizer
        with service.activity() if service is not None else nullcontext():
            return operation(self, *args, **kwargs)
    return wrapped


class ArtifactCompressionService:
    """Losslessly compact the stored images belonging to a completed capture."""

    def __init__(self, repository, *, idle_seconds: float = 5.0, max_pending: int = 16) -> None:
        self.repository = repository
        self._idle_seconds = idle_seconds
        self._max_pending = max_pending
        self._condition = threading.Condition()
        self._pending = OrderedDict()
        self._active = 0
        self._last_activity = time.monotonic()
        self._generation = 0
        self._stopping = False
        self._process = None
        self._worker = None

    def _stop_process(self):
        # Called under the condition: no replacement process can start while
        # foreground work is claiming priority. A child only touches a temp PNG
        # until its pixel verification has passed and os.replace is atomic.
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()

    @contextmanager
    def activity(self):
        with self._condition:
            self._active += 1
            self._generation += 1
            self._stop_process()
            self._condition.notify_all()
        try:
            yield
        finally:
            with self._condition:
                self._active -= 1
                self._last_activity = time.monotonic()
                self._condition.notify_all()

    def schedule(self, state: dict[str, Any]) -> None:
        """Queue optional packing only after a completed result is persisted."""
        with self._condition:
            if self._stopping or len(self._pending) >= self._max_pending:
                self.repository.update_storage(state['id'], state['updated_at'], {
                    'status': 'deferred', 'lossless': True,
                    'reason': 'idle_queue_unavailable',
                })
                return
            self._pending[state['id']] = (state['id'], state['updated_at'])
            self._last_activity = time.monotonic()
            if self._worker is None:
                self._worker = threading.Thread(target=self._work, name='idle-png-compression', daemon=True)
                self._worker.start()
            self._condition.notify_all()

    def shutdown(self) -> None:
        with self._condition:
            self._stopping = True
            self._stop_process()
            self._condition.notify_all()
        if self._worker is not None:
            self._worker.join()
        with self._condition:
            for capture_id, version in self._pending.values():
                self.repository.update_storage(capture_id, version, {
                    'status': 'deferred', 'lossless': True, 'reason': 'backend_shutdown',
                })
            self._pending.clear()

    def _wait_for_idle(self) -> bool:
        with self._condition:
            while not self._stopping:
                delay = self._idle_seconds - (time.monotonic() - self._last_activity)
                if not self._active and delay <= 0:
                    return True
                self._condition.wait(timeout=max(0.05, delay) if not self._active else None)
            return False

    def _compress_when_idle(self, path: Path):
        while self._wait_for_idle():
            with self._condition:
                # Recheck after claiming the lock: activity may have arrived.
                if (self._active or self._stopping
                        or time.monotonic() - self._last_activity < self._idle_seconds):
                    continue
                generation = self._generation
                process = subprocess.Popen(
                    [sys.executable, '-m', 'backend.app.services.compression_service', str(path)],
                    cwd=Path(__file__).resolve().parents[3],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
                )
                self._process = process
            output, error = process.communicate()
            with self._condition:
                self._process = None
                interrupted = self._stopping or generation != self._generation
            path.with_name(f'{path.name}.compressed.tmp').unlink(missing_ok=True)
            if interrupted:
                continue
            if process.returncode:
                raise RuntimeError(error.decode(errors='replace')[-1000:])
            return json.loads(output)
        return None

    def _work(self):
        while True:
            with self._condition:
                while not self._pending and not self._stopping:
                    self._condition.wait()
                if self._stopping:
                    return
                capture_id, version = next(iter(self._pending.values()))
            try:
                state = self.repository.get(capture_id)
                if state and state.get('status') == 'complete' and state.get('updated_at') == version:
                    storage = self.finalize(state, compress=self._compress_when_idle)
                    if storage is not None:
                        self.repository.update_storage(capture_id, version, storage)
            except Exception as exc:
                logging.getLogger(__name__).exception('Idle compression failed for %s', capture_id)
                self.repository.update_storage(capture_id, version, {
                    'status': 'partial', 'lossless': True,
                    'errors': [{'path': capture_id, 'message': str(exc)}],
                })
            with self._condition:
                if self._stopping:
                    return
                self._pending.pop(capture_id, None)

    @staticmethod
    def compress_png_losslessly(path: Path) -> dict[str, Any]:
        """Repack a PNG at maximum DEFLATE compression without changing pixels."""
        before = path.stat().st_size
        temporary = path.with_name(f"{path.name}.compressed.tmp")
        try:
            with Image.open(path) as source:
                source.load()
                original_mode = source.mode
                original_size = source.size
                original_pixels = source.tobytes()
                save_options: dict[str, Any] = {
                    "format": "PNG",
                    "optimize": True,
                    "compress_level": 9,
                }
                for key in ("icc_profile", "exif", "dpi", "transparency"):
                    if key in source.info:
                        save_options[key] = source.info[key]
                source.save(temporary, **save_options)

            with Image.open(temporary) as candidate:
                candidate.load()
                pixels_match = (
                    candidate.mode == original_mode
                    and candidate.size == original_size
                    and candidate.tobytes() == original_pixels
                )
            if not pixels_match:
                raise RuntimeError("PNG verification failed: decoded pixels changed")

            candidate_size = temporary.stat().st_size
            if candidate_size < before:
                os.replace(temporary, path)
                after = candidate_size
            else:
                temporary.unlink(missing_ok=True)
                after = before
            return {
                "path": str(path),
                "before_bytes": before,
                "after_bytes": after,
                "saved_bytes": before - after,
            }
        finally:
            temporary.unlink(missing_ok=True)

    def finalize(self, state: dict[str, Any], *, compress=None) -> dict[str, Any] | None:
        """Run only after inference, then create compact files used by the UI."""
        capture_id = str(state["id"])
        session_dir = self.repository.session_dir(capture_id).resolve()
        errors: list[dict[str, str]] = []
        files: list[dict[str, Any]] = []

        # JPEG is already compressed. Re-encoding it with Pillow would be lossy,
        # so only PNG containers are repacked after every model has finished.
        for path in sorted(session_dir.rglob("*.png")):
            try:
                result = (compress or self.compress_png_losslessly)(path)
                if result is None:
                    return None  # Shutdown: leave valid original files in place.
                files.append(result)
            except Exception as exc:  # A compression miss must not hide results.
                errors.append({"path": str(path), "message": str(exc)})

        before_bytes = sum(int(item["before_bytes"]) for item in files)
        after_bytes = sum(int(item["after_bytes"]) for item in files)
        return {
            "status": "complete" if not errors else "partial",
            "algorithm": "PNG DEFLATE level 9 (pixel-verified); PDF compressed streams",
            "lossless": True,
            "processed_after_results": True,
            "processed_after_analysis": state.get("capture_type") != "tare",
            "files_processed": len(files),
            "before_bytes": before_bytes,
            "after_bytes": after_bytes,
            "saved_bytes": before_bytes - after_bytes,
            # These large presentation artifacts stay out of persistent storage.
            # Their existing endpoints generate optimized streams on demand.
            "presentation_artifacts": "compressed_on_demand",
            "errors": errors,
        }


if __name__ == '__main__':
    if os.name == 'posix':
        os.nice(19)
    print(json.dumps(ArtifactCompressionService.compress_png_losslessly(Path(sys.argv[1]))))
