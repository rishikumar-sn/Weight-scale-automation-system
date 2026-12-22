"""Receive EMBSYS LOS assignments, deliver evidence and report station health."""
from __future__ import annotations

import json
import logging
import re
import shutil
import tempfile
from collections.abc import Iterator
from datetime import datetime, timezone
from http.client import HTTPException as TransportError
from io import BytesIO
from pathlib import Path
from threading import Event, RLock, Thread
from time import monotonic
from uuid import UUID, uuid4

from PIL import Image

from ..hardware.video_compression import LEGACY_VIDEO_BYTES, MAX_VIDEO_BYTES
from .los_station import INSPECTION_SAMPLES_ROUTE, LOSResponseError, load_station_connection

logger = logging.getLogger(__name__)
MAX_PHOTO_BYTES = 190 * 1024
MAX_PDF_BYTES = 32 * 1024 * 1024
MAX_REQUEST_BYTES = 256 * 1024 * 1024
INSPECTION_INTERVAL_SECONDS = 15


def inspection_checks(camera, scale):
    if scale["reading_at"]:
        scale_check = "ok"
    elif scale["capture_trigger"] == "scale_button" and scale["connected"]:
        scale_check = "waiting"
    elif scale["age_ms"] is not None:
        scale_check = "stale"
    else:
        scale_check = "fault"

    if not camera["connected"]:
        camera_check = "fault"
    else:
        camera_check = "ok" if camera["capture_ready"] else "warning"
    return {"application": "ok", "camera": camera_check, "scale": scale_check}


class LOSBridge:
    def __init__(self, outbox, open_session, prepare_result, cancel_capture, *, sample_checks, prepare_video_update=None, operation_guard=None):
        self.connection = load_station_connection()
        self.url = self.connection.url
        self.station_id = self.connection.station_id
        self.outbox = outbox
        self.open_session = open_session
        self.prepare_result = prepare_result
        self.cancel_capture = cancel_capture
        self.sample_checks = sample_checks
        self.prepare_video_update = prepare_video_update
        self.operation_guard = operation_guard
        self._inspection_worker = None
        self._lock = RLock()
        self._upload_ready = Event()
        self._upload_worker = None
        self._result_source = None
        self._stop = Event()
        self._wake = Event()
        self._worker = None
        self._state = {
            "enabled": bool(self.url),
            "station_id": self.station_id if self.url else None,
            "branch_code": self.connection.branch_code or None,
            "phase": "connecting" if self.url else "standalone",
            "session_ref": None,
            "loan_id": None,
            "los_loan_id": None,
            "job_id": None,
            "operation": None,
            "expected_packet_number": None,
            "inspection_reported_at": None,
            "message": "Connecting to EMBSYS LOS." if self.url else "",
        }

    @property
    def enabled(self):
        return bool(self.url)

    def status(self):
        with self._lock:
            state = self._state.copy()
        state["pending_video_updates"] = sum(1 for _ in self.outbox.glob(".video-pending-*.json"))
        return state

    def update(self, **changes):
        with self._lock:
            self._state.update(changes)

    def start(self):
        if self.enabled:
            self._stop.clear()
            self._wake.clear()
            self._worker = Thread(target=self._run, name="embsys-los", daemon=True)
            self._upload_ready.clear()
            self._upload_worker = Thread(target=self._run_uploads, name="embsys-los-upload", daemon=True)
            self._inspection_worker = Thread(target=self._run_inspection, name="embsys-los-inspection", daemon=True)
            self._upload_worker.start()
            self._worker.start()
            self._inspection_worker.start()

    def stop(self):
        self._stop.set()
        self._wake.set()
        self._upload_ready.set()
        if self._worker is not None:
            self._worker.join(timeout=2)
        if self._upload_worker is not None:
            self._upload_worker.join(timeout=2)
        if self._inspection_worker is not None:
            self._inspection_worker.join(timeout=2)

    def notify_finished(self, job_id):
        with self._lock:
            if self._state["job_id"] == job_id and self._state["phase"] == "capturing":
                self.update(phase="uploading", message="Sending confirmed evidence to EMBSYS LOS.")
        self._wake.set()

    def _request(self, route, *, body=None, headers=None):
        return self.connection.request(route, body=body, headers=headers)

    def _send_inspection_sample(self):
        sample = {
            "sampled_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "checks": self.sample_checks(),
        }
        self._request(INSPECTION_SAMPLES_ROUTE, body=json.dumps({"samples": [sample]}).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
        self.update(inspection_reported_at=sample["sampled_at"])

    def _run_inspection(self):
        previous_error = None
        while not self._stop.is_set():
            next_sample = monotonic() + INSPECTION_INTERVAL_SECONDS
            error = None
            try:
                self._send_inspection_sample()
            except LOSResponseError as exc:
                error = f"HTTP {exc.status}"
            except (OSError, TransportError):
                error = "LOS is unreachable"
            except Exception as exc:
                error = type(exc).__name__
            if error and error != previous_error:
                logger.warning("LOS station inspection could not be reported (%s).", error)
            previous_error = error
            self._stop.wait(max(0, next_sample - monotonic()))

    def _job(self, job):
        loan_id = job.get("loan_id")
        if (
            job["station_id"] != self.station_id or job["operation"] not in ("capture_jewellery", "pledge", "release")
            or not isinstance(loan_id, str) or len(loan_id) > 100
            or not loan_id.strip() or not loan_id.isprintable()
            or type(job["declared_piece_count"]) is not int or not 1 <= job["declared_piece_count"] <= 999
            or str(UUID(job["job_id"])) != job["job_id"]
        ):
            raise ValueError("EMBSYS LOS returned an invalid or unsupported assignment.")
        return job

    @staticmethod
    def _los_loan_id(job):
        value = job.get("los_loan_id")
        if isinstance(value, str) and len(value) <= 100 and value.strip() and value.isprintable():
            return value
        return None

    def _run(self):
        while not self._stop.is_set():
            next_poll = monotonic() + 3
            self._wake.clear()
            try:
                self._poll()
            except LOSResponseError as exc:
                message = (
                    "EMBSYS LOS rejected the station credential."
                    if exc.status == 401 else f"EMBSYS LOS rejected the request (HTTP {exc.status})."
                )
                self.update(message=message)
            except (OSError, TransportError):
                self.update(message="EMBSYS LOS is unreachable. The station will retry.")
            except ValueError as exc:
                self.update(message=str(exc) if type(exc) is ValueError else "Invalid response from EMBSYS LOS.")
            except Exception:
                logger.exception("EMBSYS LOS bridge could not process the assignment")
                self.update(message="The station could not process the LOS assignment. Check the station log.")
            self._wake.wait(max(0, next_poll - monotonic()))

    def _idle(self, message, **changes):
        self.update(phase="idle", session_ref=None, loan_id=None, los_loan_id=None, job_id=None, operation=None,
                    expected_packet_number=None, message=message, **changes)

    def _marker(self, state, job_id):
        return self.outbox / f".{state}-{job_id}"

    def _terminal(self, job_id):
        return any(self._marker(state, job_id).exists() for state in ("cancelled", "reset", "accepted"))

    def cancellation_confirmed(self, job_id):
        return self._marker("reset", job_id).is_dir() and not self._marker("accepted", job_id).exists()

    def _mark_cancelled(self, job_id):
        with self._lock:
            if self._marker("accepted", job_id).exists():
                return False
            if not self._marker("reset", job_id).exists():
                self.outbox.mkdir(mode=0o700, parents=True, exist_ok=True)
                self._marker("cancelled", job_id).mkdir(exist_ok=True)
            if self._state["job_id"] == job_id:
                self.update(phase="cancelling", message="Resetting the cancelled LOS assignment.")
            return True

    def _cleanup_cancelled(self, job_id):
        # The cancelled marker survives crashes before cleanup or before LOS receives the acknowledgement.
        self.cancel_capture(job_id)
        (self.outbox / f".video-pending-{job_id}.json").unlink(missing_ok=True)
        shutil.rmtree(self.outbox / f".video-ready-{job_id}", ignore_errors=True)
        folder = self.outbox / job_id
        if folder.exists():
            shutil.rmtree(folder)
        with self._lock:
            if self._state["job_id"] in (None, job_id):
                self._idle("LOS assignment cancelled. Waiting for an assignment.")

    def _reset_cancelled(self, job_id):
        self._cleanup_cancelled(job_id)
        self._request(f"jobs/{job_id}/acknowledge-cancellation")
        pending = self._marker("cancelled", job_id)
        if pending.exists():
            pending.rename(self._marker("reset", job_id))

    def _poll(self):
        prefix = ".cancelled-"
        pending = {path.name[len(prefix):] for path in self.outbox.glob(f"{prefix}*")}
        try:
            check_in = self._request("check-in")
            self.connection.validate_check_in(check_in, require_identity=bool(self.connection.branch_code))
        except (OSError, TransportError, LOSResponseError):
            for job_id in sorted(pending):
                self._cleanup_cancelled(job_id)
            raise
        cancellation = check_in.get("cancellation")
        if cancellation is not None:
            raw_id = cancellation["job_id"]
            job_id = str(UUID(raw_id))
            if job_id != raw_id or cancellation.get("station_id", self.station_id) != self.station_id:
                raise ValueError("EMBSYS LOS returned an invalid cancellation.")
            if self._mark_cancelled(job_id):
                pending.add(job_id)
        for job_id in sorted(pending):
            try:
                self._reset_cancelled(job_id)
            except Exception:
                if cancellation is not None and job_id == cancellation["job_id"]:
                    raise
                logger.exception("Could not finish resetting cancelled LOS job %s", job_id)

        job = check_in["job"]
        if job is None:
            with self._lock:
                self._result_source = None
                if self._state["phase"] != "cancelling":
                    self._idle("Waiting for an assignment from EMBSYS LOS.")
            self._upload_ready.set()
            if self.operation_guard and not any(self.outbox.glob(".cancelled-*")):
                self.operation_guard.clear_capture()
            return
        job = self._job(job)
        job_id = job["job_id"]
        los_loan_id = self._los_loan_id(job)
        if self._terminal(job_id):
            self._upload_ready.set()
            return
        if self.operation_guard and not self.operation_guard.reserve_capture(job_id):
            # Keep the LOS assignment intact. Poll again after the call releases the station.
            return
        if job["status"] == "queued":
            acknowledged = self._job(self._request(f"jobs/{job_id}/acknowledge")["job"])
            if any(acknowledged[key] != job[key] for key in ("job_id", "loan_id", "operation", "declared_piece_count")):
                raise ValueError("The station could not confirm the LOS assignment.")
            if acknowledged["status"] == "cancelled":
                if self._mark_cancelled(job_id):
                    self._reset_cancelled(job_id)
                return
            if acknowledged["status"] == "completed":
                self._upload_ready.set()
                return
            if acknowledged["status"] != "acknowledged":
                raise ValueError("The station could not confirm the LOS assignment.")
            expected = job.get("expected_packet_number")
            if acknowledged.get("expected_packet_number", expected) != expected:
                raise ValueError("The station could not confirm the LOS packet number.")
            los_loan_id = self._los_loan_id(acknowledged) or los_loan_id
            job = dict(acknowledged, expected_packet_number=expected)
        elif job["status"] != "acknowledged":
            raise ValueError("EMBSYS LOS returned an inactive assignment.")

        expected_packet = job.get("expected_packet_number") if job["operation"] == "release" else None
        if job["operation"] == "release" and (
            not isinstance(expected_packet, str) or not expected_packet.strip() or len(expected_packet) > 160
        ):
            raise ValueError("EMBSYS LOS did not provide a valid pledge packet number for release.")
        job = dict(job, los_loan_id=los_loan_id)
        session = self.open_session(job)
        los_loan_id = los_loan_id or session.get("los_loan_id")
        assignment = {"session_ref": session["id"], "loan_id": job["loan_id"],
                      "los_loan_id": los_loan_id, "job_id": job_id, "operation": job["operation"],
                      "expected_packet_number": expected_packet}
        ready_for_upload = (
            session["jewellery_completed_at"] if job["operation"] == "capture_jewellery"
            else session.get("confirmed_tare_capture")
        )
        with self._lock:
            if self._terminal(job_id):
                return
            if ready_for_upload:
                self._result_source = (job, session)
                self.update(phase="uploading", message="Sending evidence to EMBSYS LOS.", **assignment)
            elif self._state["job_id"] != job_id or self._state["phase"] != "uploading":
                self._result_source = None
                display_id = los_loan_id or job["loan_id"]
                self.update(phase="capturing", message=f"Loan {display_id} assigned by EMBSYS LOS.", **assignment)
        self._upload_ready.set()

    def _run_uploads(self):
        failures = {}
        video_failures = {}
        while not self._stop.is_set():
            self._upload_ready.wait(timeout=3)
            self._upload_ready.clear()
            with self._lock:
                source = self._result_source
            job_ids = {path.parent.name for path in self.outbox.glob("*/manifest.json")
                       if not path.parent.name.startswith(".")}
            if source:
                job_ids.add(source[0]["job_id"])
            failures = {job_id: retry for job_id, retry in failures.items() if job_id in job_ids}
            for job_id in sorted(job_ids):
                if self._stop.is_set():
                    return
                delay, retry_at = failures.get(job_id, (3, 0))
                if self._terminal(job_id):
                    failures.pop(job_id, None)
                    if self._marker("accepted", job_id).exists():
                        shutil.rmtree(self.outbox / job_id, ignore_errors=True)
                    continue
                if monotonic() < retry_at:
                    continue
                try:
                    folder = self.outbox / job_id
                    if not folder.exists() and source and source[0]["job_id"] == job_id:
                        folder = self.prepare_result(*source)
                    self._upload(folder)
                    failures.pop(job_id, None)
                except LOSResponseError as exc:
                    if exc.status == 410:
                        self._mark_cancelled(job_id)
                        self._wake.set()
                        continue
                    logger.warning("LOS upload for %s returned HTTP %s", job_id, exc.status)
                    delay = min(delay * 2, 30)
                    failures[job_id] = (delay, monotonic() + delay)
                except Exception:
                    if not self._terminal(job_id):
                        logger.exception("Could not send LOS evidence for job %s", job_id)
                        delay = min(delay * 2, 30)
                        failures[job_id] = (delay, monotonic() + delay)

            if self.prepare_video_update is not None:
                self._upload_ready_videos(video_failures)

    def _upload_ready_videos(self, failures):
        prefix = ".video-pending-"
        for pending in self.outbox.glob(f"{prefix}*.json"):
            job_id = pending.stem[len(prefix):]
            if self._stop.is_set():
                return
            if self._marker("video-accepted", job_id).exists():
                pending.unlink(missing_ok=True)
                shutil.rmtree(self.outbox / f".video-ready-{job_id}", ignore_errors=True)
                failures.pop(job_id, None)
                continue
            if not self._marker("accepted", job_id).exists():
                continue
            delay, retry_at = failures.get(job_id, (3, 0))
            if monotonic() < retry_at:
                continue
            try:
                job_id = str(UUID(job_id))
                queued = json.loads(pending.read_text())
                folder = self.outbox / f".video-ready-{job_id}"
                if folder.is_dir():
                    staged = json.loads((folder / "manifest.json").read_text())
                    if staged["report_revision"] <= queued.get("report_revision", 1):
                        shutil.rmtree(folder)
                expected = {entry["video"] for entry in queued["videos"]}
                delivered = set(queued.get("delivered", []))
                if delivered == expected:
                    self._marker("video-accepted", job_id).mkdir(exist_ok=True)
                    pending.unlink(missing_ok=True)
                    failures.pop(job_id, None)
                    continue
                if not folder.is_dir():
                    folder = self.prepare_video_update(job_id, queued)
                if folder is None:
                    continue  # Compression is still pending; ordinary evidence is already delivered.
                staged = json.loads((folder / "manifest.json").read_text())
                revision = staged["report_revision"]
                reply = self._send_multipart(folder, f"jobs/{job_id}/video-result", video_update=True)
                if (reply.get("job_id") != job_id or reply.get("accepted") is not True
                        or reply.get("report_revision") != revision):
                    raise ValueError("LOS did not acknowledge the video report update.")
                if staged.get("video_scope") == "loan":
                    receipt = self.outbox / f".loan-video-accepted-{job_id}.json"
                    temporary_receipt = receipt.with_suffix(".tmp")
                    temporary_receipt.write_text(json.dumps({
                        "job_id": job_id, "report_revision": revision,
                        "report_stage": staged["report_stage"],
                        "capture_ids": staged["videos"][0]["capture_ids"],
                    }), encoding="utf-8")
                    temporary_receipt.replace(receipt)
                delivered.update(entry["video"] for entry in staged["videos"])
                queued.update(delivered=sorted(delivered), report_revision=revision)
                temporary = pending.with_suffix(".tmp")
                temporary.write_text(json.dumps(queued), encoding="utf-8")
                temporary.replace(pending)
                shutil.rmtree(folder, ignore_errors=True)
                failures.pop(job_id, None)
                logger.info("LOS accepted video report revision %s for %s", revision, job_id)
            except Exception:
                logger.exception("Could not deliver the LOS video report update for %s", job_id)
                delay = min(delay * 2, 60)
                failures[job_id] = (delay, monotonic() + delay)

    def _upload(self, folder):
        job_id = str(UUID(folder.name))
        if self._terminal(job_id):
            return
        video_job = folder / "video-job.json"
        if video_job.is_file():
            pending = self.outbox / f".video-pending-{job_id}.json"
            if not pending.exists():
                temporary = pending.with_suffix(".tmp")
                shutil.copyfile(video_job, temporary)
                temporary.replace(pending)
        reply = self._send_multipart(folder, f"jobs/{job_id}/result")
        job = self._job(reply["job"])
        if job["job_id"] != job_id or job["status"] != "completed":
            raise ValueError("EMBSYS LOS did not confirm receipt of this upload.")
        with self._lock:
            if self._terminal(job_id):
                return
            # Record receipt before removing the immutable replay files.
            self._marker("accepted", job_id).mkdir(exist_ok=True)
            active = self._state["job_id"] == job_id
            los_loan_id = self._los_loan_id(job) or (self._state["los_loan_id"] if active else None)
            uploaded = {"last_uploaded": job["loan_id"], "last_uploaded_los_loan_id": los_loan_id}
            if active:
                self._idle(f"Loan {los_loan_id or job['loan_id']} evidence received by EMBSYS LOS.", **uploaded)
            else:
                self.update(**uploaded)
        shutil.rmtree(folder, ignore_errors=True)


    def _send_multipart(self, folder, route, *, video_update=False):
        job_id = route.split("/")[1]
        manifest_bytes = (folder / "manifest.json").read_bytes()
        manifest = json.loads(manifest_bytes)
        if video_update:
            photo_fields = []
        elif "photo" in manifest:
            photo_fields = [manifest["photo"]]
        else:
            photo_fields = [capture["photo"] for capture in manifest["items"] + manifest["group_photos"]]
        file_fields = [(field, "jpg", "image/jpeg") for field in photo_fields]
        if video_update:
            mime_types = {"avi": "video/x-msvideo", "webm": "video/webm"}
            file_fields.extend((entry["video"], entry.get("format", "avi"),
                                mime_types[entry.get("format", "avi")]) for entry in manifest["videos"])
        if "station_pdf" in manifest:
            file_fields.append((manifest["station_pdf"], "pdf", "application/pdf"))
        boundary = f"embsys-{uuid4().hex}"
        sections = [
            f'--{boundary}\r\nContent-Disposition: form-data; name="manifest"\r\n\r\n'.encode(),
            manifest_bytes, b"\r\n",
        ]
        for field, extension, mime in file_fields:
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", field):
                raise ValueError("The local LOS upload manifest contains an invalid file reference.")
            filename = f"{field}.{extension}"
            sections.extend((
                f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
                f'Content-Type: {mime}\r\n\r\n'.encode(),
                folder / filename, b"\r\n",
            ))
        sections.append(f"--{boundary}--\r\n".encode())
        size = sum(section.stat().st_size if isinstance(section, Path) else len(section) for section in sections)
        if size > MAX_REQUEST_BYTES:
            raise ValueError("The saved jewellery evidence exceeds the LOS upload limit.")

        def stream() -> Iterator[bytes]:
            for section in sections:
                if self._stop.is_set() or (not video_update and self._terminal(job_id)):
                    raise OSError("LOS upload stopped.")
                if isinstance(section, Path):
                    with section.open("rb") as media:
                        while chunk := media.read(256 * 1024):
                            if self._stop.is_set() or (not video_update and self._terminal(job_id)):
                                raise OSError("LOS upload stopped.")
                            yield chunk
                else:
                    yield section

        return self._request(route, body=stream(), headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}", "Content-Length": str(size),
        })

def stage_result(outbox, job_id, manifest, photos, pdf=None, *, video_job=None):
    """Publish an immutable upload only after all its parts have been written."""
    destination = outbox / job_id

    def cancelled():
        return any((outbox / f".{status}-{job_id}").exists() for status in ("cancelled", "reset"))

    if cancelled():
        raise OSError("LOS assignment cancelled.")
    if destination.exists():
        return destination
    if pdf is not None and len(pdf) > MAX_PDF_BYTES:
        raise ValueError("The station PDF exceeds the 32 MiB LOS limit.")
    outbox.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=outbox, prefix=".staging-") as temporary:
        folder = Path(temporary)
        for field, source in photos.items():
            with Image.open(source) as original:
                image = original.convert("RGB")
            image.thumbnail((1600, 1600))
            for limit, quality in ((1600, 88), (1280, 80), (960, 75), (640, 65), (480, 60)):
                image.thumbnail((limit, limit))
                encoded = BytesIO()
                image.save(encoded, format="JPEG", quality=quality, optimize=True)
                if encoded.tell() <= MAX_PHOTO_BYTES:
                    (folder / f"{field}.jpg").write_bytes(encoded.getvalue())
                    break
            else:
                raise ValueError("A jewellery photo could not be prepared within the LOS upload limit.")
        if pdf is not None:
            (folder / f"{manifest['station_pdf']}.pdf").write_bytes(pdf)
        if video_job:
            (folder / "video-job.json").write_text(json.dumps(video_job, allow_nan=False), encoding="utf-8")
        (folder / "manifest.json").write_text(json.dumps(manifest, allow_nan=False), encoding="utf-8")
        folder.rename(destination)
        if cancelled():
            shutil.rmtree(destination, ignore_errors=True)
            raise OSError("LOS assignment cancelled.")
    return destination


def stage_video_result(outbox, job_id, manifest, videos, pdf):
    """Persist the compressed clips and their replacement PDF for identical retries."""
    destination = outbox / f".video-ready-{job_id}"
    if destination.is_dir():
        return destination
    if len(pdf) > MAX_PDF_BYTES:
        raise ValueError("The updated station report exceeds the LOS PDF limit.")
    with tempfile.TemporaryDirectory(dir=outbox, prefix=".video-staging-") as temporary:
        folder = Path(temporary)
        for field, source in videos.items():
            extension = source.suffix
            limit = LEGACY_VIDEO_BYTES if extension == ".avi" else MAX_VIDEO_BYTES
            if extension not in (".avi", ".webm") or not 0 < source.stat().st_size < limit:
                raise ValueError("A compressed capture video exceeds its file-size limit.")
            shutil.copyfile(source, folder / f"{field}{extension}")
        (folder / f"{manifest['station_pdf']}.pdf").write_bytes(pdf)
        (folder / "manifest.json").write_text(json.dumps(manifest, allow_nan=False), encoding="utf-8")
        folder.rename(destination)
    return destination
