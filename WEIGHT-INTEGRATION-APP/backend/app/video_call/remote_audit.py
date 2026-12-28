"""Station-side remote auditing over the authenticated LOS call API."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
from collections import OrderedDict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from http.client import HTTPException
from time import monotonic, sleep
from urllib.parse import urlencode
from uuid import UUID, uuid4

from ..hardware.scale import ACCET_WEIGHT_LINE, ESSAE_WEIGHT_LINE, WEIGHT_LINE
from ..services.los_station import LOSResponseError
from .audit_outbox import AuditOutbox, MAX_IMAGE
from .camera_publisher import bounded_setting

logger = logging.getLogger(__name__)
COMMANDS = {
    "CAPTURE_EVIDENCE": "Capturing evidence",
    "SCAN_PACKET": "Scanning packet barcode and printed number",
    "CAPTURE_WEIGHT": "Capturing the selected scale reading",
    "CAPTURE_JEWELLERY_IMAGE": "Capturing jewellery image",
    "CHECK_SCALE_STATUS": "Checking scale status",
}
NETWORK = (OSError, HTTPException, ValueError)
LANGUAGES = {"en", "ta", "hi"}


def utc():
    return datetime.now(timezone.utc)


def audit_time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def normalize_reading(sample):
    if not sample.get("connected") or not sample.get("capture_allowed") or sample.get("unit") != "g":
        return {"connected": False}
    try:
        raw = sample.get("raw", "").encode("ascii")
        model = sample.get("model")
        if model == "accet_cg1003l":
            match = ACCET_WEIGHT_LINE.fullmatch(raw)
            native = match.group(3) + match.group(4)
        else:
            match = ESSAE_WEIGHT_LINE.search(raw) if model == "essae_jx500" else WEIGHT_LINE.fullmatch(raw)
            native = match.group(1)
        weight = Decimal(native.decode("ascii"))
        measured = Decimal(str(sample["weight_g"]))
        precision = max(0, -weight.as_tuple().exponent)
        timestamp = audit_time(sample["reading_at"])
        if (not weight.is_finite() or weight != measured or abs(weight) > 1_000_000
                or precision > 6 or timestamp.utcoffset() is None):
            return {"connected": False}
    except (AttributeError, InvalidOperation, KeyError, TypeError, ValueError):
        return {"connected": False}
    stable = sample.get("stable")
    mode = str(sample.get("weight_mode") or "").upper()
    return {"connected": True, "weight_g": str(weight), "precision": precision,
            "reading_at": sample["reading_at"], "stable": stable if isinstance(stable, bool) else None,
            "mode": mode if mode in {"GROSS", "NET"} else None}


def recognize(scan):
    barcode, qr = scan.get("barcode"), scan.get("qr_code")
    if (scan.get("barcode_format") or "").upper().replace("_", "") in {"QR", "QRCODE"}:
        qr, barcode = qr or barcode, None
    printed = scan.get("printed_packet_number")
    blur = "BLUR" in (str(scan.get("status")) + " " + str(scan.get("message"))).upper()
    return {"barcode": barcode, "qr_code": qr, "printed_packet_number": printed,
            "packet_count": max(len(scan.get("detections", [])), int(bool(barcode or qr or printed))),
            "image_quality": "BLURRED" if blur else "CLEAR"}


class LeaseUnavailable(RuntimeError):
    pass


class RemoteAudit:
    def __init__(self, connection, camera, scale, scanner, settings, directory):
        self.connection = connection
        self.camera = camera
        self.scale = scale
        self.scanner = scanner
        self.settings = settings
        self.outbox = AuditOutbox(directory,
                                  bounded_setting("REMOTE_AUDIT_STORAGE_MIB", 256, 12, 2048) * 1024**2,
                                  bounded_setting("REMOTE_AUDIT_RETENTION_DAYS", 7, 1, 90) * 86400)
        self.capture_window = bounded_setting("REMOTE_AUDIT_CAPTURE_WINDOW_SECONDS", 3, 1, 30)
        self.enabled = os.getenv("REMOTE_AUDIT_ENABLED", "1").lower() in {"1", "true", "yes"}
        self.ready = False
        self.server_enabled = False
        self.weight_hz = 5
        self.stopping = False
        self.wake = asyncio.Event()
        self.lease = lambda: None
        self.context = lambda: self.lease()
        self.capturing = False
        self.tasks = []
        self.view_key = None
        self.messages = []
        self.activity = ""
        self.network_error = False
        self.weight = {"connected": False}
        self.sample_key = None
        self.submitted_key = None
        self.candidate = None
        self.readings = OrderedDict()
        self.language = "en"
        self.next_prune = 0.0

    async def start(self):
        if not self.enabled:
            return
        try:
            await asyncio.to_thread(self.outbox.initialize)
            language = (await asyncio.to_thread(self.settings.get))["remote_audit"]["language"]
            self.language = language if language in LANGUAGES else "en"
        except (OSError, sqlite3.Error):
            logger.exception("The remote audit evidence journal could not be opened.")
            return
        self.stopping = False
        self.ready = True
        self.tasks = [asyncio.create_task(self.publish_loop()), asyncio.create_task(self.command_loop())]

    async def stop(self):
        self.stopping = True
        self.ready = False
        self.wake.set()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    def config(self, result):
        self.server_enabled = result.get("remote_audit_enabled") is True
        rate = result.get("weight_hz")
        if isinstance(rate, int) and 1 <= rate <= 10:
            self.weight_hz = rate

    def require_lease(self, key):
        if self.stopping or self.lease() != key:
            raise LeaseUnavailable("The active call reservation is unavailable.")

    def public(self, key):
        same = key is not None and self.view_key == key
        return {"language": self.language, "weight": self.weight if same else {"connected": False},
                "messages": self.messages if same else [], "activity": self.activity if same else "",
                "network_error": self.network_error if same else False}

    async def set_language(self, language):
        await asyncio.to_thread(self.settings.update, {"remote_audit": {"language": language}})
        self.language = language
        return {"language": language}

    async def message_state(self, key, message_id, status):
        self.require_lease(key)
        result = await asyncio.to_thread(self.connection.call_request, "POST", f"/{key[0]}/messages/{message_id}/ack",
                                         {"reservation_generation": key[1], "status": status})
        self.wake.set()
        return {"status": result["status"]}

    async def publish_loop(self):
        while not self.stopping:
            start = monotonic()
            key = self.context()
            if key != self.view_key:
                self.view_key = key
                self.messages = []
                self.activity = ""
                self.network_error = False
                self.weight = {"connected": False}
                self.sample_key = self.submitted_key = self.candidate = None
                self.readings.clear()
            if key and self.lease() == key:
                try:
                    await self.publish(key)
                except (LeaseUnavailable, LOSResponseError, *NETWORK):
                    pass
                except Exception:
                    logger.exception("Scale telemetry failed.")
            await asyncio.sleep(max(0.01, 1 / self.weight_hz - (monotonic() - start)))

    async def publish(self, key):
        sample = self.scale.snapshot()
        reading = normalize_reading(sample)
        self.weight = {**reading, "status": sample.get("status"), "capture_allowed": reading["connected"]}
        sample_key = (sample.get("connection_id"), sample.get("reading_id")) if reading["connected"] else None
        identity = (key, sample_key)
        if identity == self.submitted_key:
            return
        if identity != self.sample_key:
            self.sample_key = identity
            self.candidate = {**reading, "reading_id": str(uuid4()), "reservation_generation": key[1]}
            if not reading["connected"]:
                self.candidate["reading_at"] = utc().isoformat(timespec="milliseconds")
        payload = self.candidate
        if not reading["connected"] and (utc() - datetime.fromisoformat(payload["reading_at"])).total_seconds() > 1:
            self.sample_key = None
            return
        self.require_lease(key)
        if reading["connected"]:
            # Record the exact mapping before sending. LOS may issue a command before
            # the telemetry response reaches this process.
            self.readings[payload["reading_id"]] = (key, reading, sample.get("connection_id"))
            while len(self.readings) > 64:
                self.readings.popitem(last=False)
        await asyncio.to_thread(self.connection.call_request, "POST", f"/{key[0]}/telemetry", payload)
        self.submitted_key = identity

    async def command_loop(self):
        while not self.stopping:
            self.wake.clear()
            key = self.lease()
            if key:
                try:
                    await asyncio.to_thread(self.process, key)
                    self.network_error = False
                except LeaseUnavailable:
                    pass
                except (LOSResponseError, *NETWORK):
                    self.network_error = True
                except Exception:
                    logger.exception("Remote audit reconciliation failed.")
                    self.activity = "The station could not process the audit request"
            if monotonic() >= self.next_prune:
                try:
                    await asyncio.to_thread(self.outbox.prune)
                except sqlite3.Error:
                    logger.exception("Remote audit retention cleanup failed.")
                self.next_prune = monotonic() + 60
            try:
                await asyncio.wait_for(self.wake.wait(), timeout=1)
            except asyncio.TimeoutError:
                pass

    def process(self, key):
        self.require_lease(key)
        call_id, generation = key
        query = urlencode({"reservation_generation": generation})
        messages = self.connection.call_request("GET", f"/{call_id}/messages")
        self.require_lease(key)
        self.messages = [self.message_view(row) for row in messages if row.get("call_id") == call_id]
        actions = self.connection.call_request("GET", f"/{call_id}/pending-actions?{query}")
        retry = self.outbox.retry_ready(key, utc().timestamp())
        if retry:
            self.deliver(key, retry)
        for action in actions:
            if self.valid_action(key, action):
                row = self.outbox.get(action["action_id"])
                if row and (row["settled"] or row["retry_at"] > utc().timestamp()):
                    continue
                self.execute(key, action)
                return

    @staticmethod
    def message_view(row):
        return {field: row.get(field) for field in
                ("id", "sender_name", "template_id", "language", "content", "status", "sent_at")}

    def valid_action(self, key, action):
        if (action.get("schema_version") != 1 or action.get("station_id") != self.connection.station_id
                or (action.get("call_id"), action.get("reservation_generation")) != key
                or action.get("action_type") not in COMMANDS
                or action.get("status") not in {"REQUESTED", "RECEIVED", "PROCESSING"}):
            return False
        try:
            for field in ("action_id", "audit_id"):
                UUID(action[field])
            if action.get("audit_loan_id") is not None:
                UUID(action["audit_loan_id"])
            if action["action_type"] in {"CAPTURE_WEIGHT", "CAPTURE_JEWELLERY_IMAGE"} and not action.get("audit_loan_id"):
                return False
            requested, expiry = (audit_time(action[field]) for field in ("requested_at", "expires_at"))
            return requested < expiry and expiry > utc() and isinstance(action["parameters"], dict)
        except (AttributeError, KeyError, TypeError, ValueError):
            return False

    def change(self, key, action_id, status, **fields):
        self.require_lease(key)
        self.connection.call_request("POST", f"/{key[0]}/audit-actions/{action_id}/status",
                                     {"reservation_generation": key[1], "status": status, **fields})

    def execute(self, key, action):
        action_id = action["action_id"]
        row = self.outbox.get(action_id)
        if row and (row["settled"] or row["retry_at"] > utc().timestamp()):
            return
        if row and (row["metadata"] is not None or row["failure"]):
            self.deliver(key, row)
            return
        self.require_lease(key)
        if action["status"] == "REQUESTED":
            self.change(key, action_id, "RECEIVED")
        if row or action["status"] == "PROCESSING":
            self.change(key, action_id, "FAILED", error="The station restarted before saving the capture.")
            if row:
                self.outbox.settle(action_id)
            return
        try:
            claimed = self.outbox.claim(action, image_expected=action["action_type"] != "CHECK_SCALE_STATUS")
        except RuntimeError as exc:
            self.change(key, action_id, "FAILED", error=str(exc))
            self.activity = str(exc)
            return
        if not claimed:
            return
        self.change(key, action_id, "PROCESSING")
        self.capturing = True
        try:
            self.activity = COMMANDS[action["action_type"]]
            metadata, image = self.capture(key, action)
        except LeaseUnavailable:
            raise
        except Exception as exc:
            logger.warning("Remote audit acquisition failed (%s).", type(exc).__name__)
            self.outbox.save(action_id, None, None, str(exc)[:500] or "Audit acquisition failed.")
        else:
            self.outbox.save(action_id, metadata, image)
        finally:
            self.capturing = False
        self.deliver(key, self.outbox.get(action_id))

    def deliver(self, key, row):
        action_id = row["id"]
        self.require_lease(key)
        try:
            if row["failure"]:
                self.change(key, action_id, "FAILED", error=row["failure"])
            else:
                self.activity = "Uploading evidence" if row["image"] else "Sending scale status"
                metadata = json.loads(row["metadata"])
                metadata.pop("_station", None)
                self.connection.call_result(f"/{key[0]}/audit-actions/{action_id}/result",
                                            metadata, row["image"])
        except LOSResponseError as exc:
            code = exc.detail.get("code") if isinstance(exc.detail, dict) else None
            if exc.status == 410 or code in {"action_not_processing", "action_reservation_conflict"}:
                self.outbox.settle(action_id, retain_image=True)
                self.activity = "The audit command closed; any saved evidence was retained"
                return
            if exc.status in {400, 413, 422}:
                self.change(key, action_id, "FAILED", error="LOS rejected the evidence. Review station settings.")
                self.outbox.settle(action_id, retain_image=True)
                self.activity = "LOS rejected the evidence; the local copy was retained"
                return
            self.outbox.defer(row, utc().timestamp())
            self.activity = "Waiting to upload saved evidence"
            raise
        except NETWORK:
            self.outbox.defer(row, utc().timestamp())
            self.activity = "Waiting to upload saved evidence"
            raise
        self.outbox.settle(action_id)
        self.activity = "Audit action failed" if row["failure"] else "Audit action completed"

    def capture(self, key, action):
        started = monotonic()
        requested = audit_time(action["requested_at"])
        expires = audit_time(action["expires_at"])

        def check_active():
            self.require_lease(key)
            if utc() >= expires:
                raise LeaseUnavailable("The audit command expired.")

        check_active()
        metadata = {"reservation_generation": key[1]}
        kind = action["action_type"]
        if kind == "CHECK_SCALE_STATUS":
            return metadata, None
        deadline = monotonic() + 1
        while True:
            check_active()
            if self.camera.latest_call_frame(-1) is None:
                raise RuntimeError("A current camera image is unavailable.")
            frame, camera = self.camera.snapshot_frame()
            captured = audit_time(camera["captured_at"])
            if captured >= requested:
                break
            if monotonic() >= deadline:
                raise RuntimeError("A new camera frame is unavailable.")
            sleep(0.04)
        height, width = frame.shape[:2]
        if width * height > 24_000_000:
            raise RuntimeError("The camera exceeds the LOS evidence resolution limit.")
        metadata.update(captured_at=camera["captured_at"], width=width, height=height,
                        frame_sequence=camera.get("sequence"))
        station_record = {"audit_id": action["audit_id"], "station_id": action["station_id"],
                          "action_type": kind}
        metadata["_station"] = station_record
        if kind == "CAPTURE_WEIGHT":
            reading_id = action["parameters"].get("reading_id")
            reference = self.readings.get(reading_id)
            sample = self.scale.snapshot()
            current = normalize_reading(sample)
            if not reference or reference[0] != key or not current["connected"] or current["stable"] is False:
                raise RuntimeError("The selected scale reading is unavailable or unstable.")
            _, selected, connection_id = reference
            if (sample.get("connection_id") != connection_id or selected["mode"] != current["mode"]
                    or selected["precision"] != current["precision"]
                    or Decimal(selected["weight_g"]) != Decimal(current["weight_g"])):
                raise RuntimeError("The scale changed before the evidence image was captured.")
            if not 0 <= (captured - audit_time(selected["reading_at"])).total_seconds() <= self.capture_window:
                raise RuntimeError("The camera frame and the selected reading are too far apart.")
            metadata["reading_id"] = reading_id
            station_record.update(selected_reading=selected, scale_connection_id=connection_id,
                                  verification_target=action["parameters"].get("target"),
                                  camera_weight_difference_ms=round(
                                      (captured - audit_time(selected["reading_at"])).total_seconds() * 1000))
        if kind == "SCAN_PACKET":
            scan = self.scanner.scan(frame, check_active=check_active)
            metadata["recognition"] = recognize(scan)
            station_record["scanner"] = {name: scan.get(name) for name in (
                "status", "model", "barcode_format", "ocr_confidence", "detection_confidence", "blur_score")}
        check_active()
        import cv2

        encoded, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not encoded or jpeg.nbytes > MAX_IMAGE:
            raise RuntimeError("The original-resolution image could not be encoded within the LOS evidence limit.")
        station_record["processing_ms"] = round((monotonic() - started) * 1000)
        return metadata, jpeg.tobytes()
