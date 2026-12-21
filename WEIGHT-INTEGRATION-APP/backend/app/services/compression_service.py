from __future__ import annotations

import os
import shutil
import json
import logging
import subprocess
import signal
import sys
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from functools import wraps
from pathlib import Path
from typing import Any

from PIL import Image

from ..hardware.video_compression import clear_passlogs, compressed_path, encode_video, merge_videos, merge_workspace, temporary_path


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
        self._videos = {}
        self._merges = {}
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
            process = self._process
            # Video encoding uses a child FFmpeg process. Stop the entire process
            # tree so foreground capture never competes with an interrupted encode.
            if os.name == "posix":
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            else:
                subtree = subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                         creationflags=subprocess.CREATE_NO_WINDOW)
                if subtree.returncode and process.poll() is None:
                    process.terminate()
            try:
                process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    process.kill()
                process.wait()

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
            self._wake_worker()

    def schedule_video(self, raw: Path) -> None:
        with self._condition:
            if not self._stopping and raw not in self._videos:
                self._videos[raw] = 0.0
                self._last_activity = time.monotonic()
                self._wake_worker()

    def schedule_loan_video(self, output: Path, sources: list[Path]) -> None:
        """Queue an immutable loan video once the component recordings are ready."""
        with self._condition:
            if not self._stopping and not output.is_file() and output not in self._merges:
                self._merges[output] = (tuple(sources), 0.0)
                self._wake_worker()

    def recover_videos(self) -> None:
        for raw in self.repository.sessions_dir.glob("*/capture/video.raw.avi"):
            if self.repository.manifest_path(raw.parent.parent.name).is_file():
                self.schedule_video(raw)

    def _wake_worker(self) -> None:
        if self._worker is None:
            self._worker = threading.Thread(target=self._work, name="artifact-compression", daemon=True)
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
            self._videos.clear()
            self._merges.clear()

    def _wait_for_idle(self, idle_seconds: float) -> bool:
        with self._condition:
            while not self._stopping:
                delay = idle_seconds - (time.monotonic() - self._last_activity)
                if not self._active and delay <= 0:
                    return True
                self._condition.wait(timeout=max(0.05, delay) if not self._active else None)
            return False

    def _compress_when_idle(self, path: Path, *, video: bool = False, merge_sources=None):
        idle_seconds = 10.0 if video or merge_sources is not None else self._idle_seconds
        if merge_sources is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.stem}.tmp.webm")
            source_list = path.with_name(f".{path.stem}.sources.json")
            source_list.write_text(json.dumps([str(source) for source in merge_sources]), encoding="utf-8")
            args = [str(temporary), "--merge", str(source_list)]
        else:
            temporary = temporary_path(path) if video else path.with_name(f"{path.name}.compressed.tmp")
            args = [str(path), "--video"] if video else [str(path)]
        while self._wait_for_idle(idle_seconds):
            with self._condition:
                if (self._active or self._stopping
                        or time.monotonic() - self._last_activity < idle_seconds):
                    continue
                generation = self._generation
                process = subprocess.Popen(
                    [sys.executable, "-m", "backend.app.services.compression_service", *args],
                    cwd=Path(__file__).resolve().parents[3],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    creationflags=(subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else 0,
                    start_new_session=os.name == "posix",
                )
                self._process = process
            output, error = process.communicate()
            try:
                with self._condition:
                    self._process = None
                    if self._stopping or generation != self._generation:
                        continue
                    if process.returncode:
                        raise RuntimeError(error.decode(errors="replace")[-1000:])
                    if merge_sources is not None:
                        temporary.replace(path)
                        source_list.unlink(missing_ok=True)
                        return None
                    if video:
                        temporary.replace(compressed_path(path))
                        path.unlink()
                        return None
                    return json.loads(output)
            finally:
                temporary.unlink(missing_ok=True)
                if video:
                    clear_passlogs(path)
                if merge_sources is not None:
                    shutil.rmtree(merge_workspace(temporary), ignore_errors=True)
        if merge_sources is not None:
            source_list.unlink(missing_ok=True)
        return None

    def _work(self):
        while True:
            with self._condition:
                while not self._stopping:
                    image_job = next(iter(self._pending.values()), None)
                    now = time.monotonic()
                    raw_video = next((path for path, retry in self._videos.items() if retry <= now), None)
                    merge_job = next(((output, sources) for output, (sources, retry) in self._merges.items()
                                      if retry <= now and all(source.is_file() for source in sources)), None)
                    if image_job is not None or raw_video is not None or merge_job is not None:
                        break
                    merge_retries = (retry for sources, retry in self._merges.values()
                                     if all(source.is_file() for source in sources))
                    retry_at = min([*self._videos.values(), *merge_retries], default=None)
                    self._condition.wait(timeout=max(0.05, retry_at - now) if retry_at is not None else None)
                if self._stopping:
                    return
            if image_job is None and raw_video is not None:
                retry = False
                try:
                    if compressed_path(raw_video).is_file():
                        raw_video.unlink(missing_ok=True)
                    elif raw_video.is_file():
                        self._compress_when_idle(raw_video, video=True)
                except Exception:
                    logging.getLogger(__name__).exception("Video compression failed for %s; will retry", raw_video)
                    retry = True
                finally:
                    with self._condition:
                        if retry and not self._stopping:
                            self._videos[raw_video] = time.monotonic() + 60
                        else:
                            self._videos.pop(raw_video, None)
                continue
            if image_job is None and merge_job is not None:
                output, sources = merge_job
                retry = False
                try:
                    if not output.is_file():
                        self._compress_when_idle(output, merge_sources=sources)
                except Exception:
                    logging.getLogger(__name__).exception("Loan video merge failed for %s; will retry", output)
                    retry = True
                finally:
                    with self._condition:
                        if retry and not self._stopping:
                            self._merges[output] = (sources, time.monotonic() + 60)
                        else:
                            self._merges.pop(output, None)
                continue
            capture_id, version = image_job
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
    path = Path(sys.argv[1])
    if sys.argv[2:] == ["--video"]:
        encode_video(path, temporary_path(path))
    elif len(sys.argv) == 4 and sys.argv[2] == "--merge":
        merge_videos([Path(source) for source in json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))], path)
    else:
        print(json.dumps(ArtifactCompressionService.compress_png_losslessly(path)))
