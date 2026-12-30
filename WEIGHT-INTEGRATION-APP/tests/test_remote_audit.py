from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from datetime import timedelta
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.services.los_station import LOSResponseError, StationConnection
from backend.app.video_call.controller import CallController
from backend.app.video_call.remote_audit_agent import LeaseUnavailable, RemoteAudit, normalize_reading, recognize, utc
from backend.app.video_call.routes import routes


def reading(**changes):
    return {"model": "accet_cg1003l", "stable": True, "weight_mode": "gross", "connected": True,
            "weight_g": 42.55, "unit": "g", "raw": "ST, GS, +42.550g", "reading_at": utc().isoformat(),
            "connection_id": 1, "reading_id": 2, "capture_allowed": True, **changes}


class RemoteAuditTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.key = (str(uuid4()), str(uuid4()))
        self.active = self.key
        self.connection = Mock(station_id="station-test", branch_code="TEST", url="", call_urls=())
        self.camera = Mock()
        self.frame = np.zeros((130, 260, 3), dtype=np.uint8)
        self.camera.snapshot_frame.side_effect = self.frame_snapshot
        self.scale = Mock()
        self.scale.snapshot.return_value = reading()
        self.scanner = Mock()
        self.scanner.scan.return_value = {"status": "MATCH", "barcode": "000061", "printed_packet_number": "000061",
                                          "detections": [{}]}
        self.settings = Mock()
        self.settings.get.return_value = {"remote_audit": {"language": "ta"}}
        self.audit = self.worker()

    def worker(self):
        audit = RemoteAudit(self.connection, self.camera, self.scale, self.scanner, self.settings, self.directory)
        audit.outbox.initialize()
        audit.lease = lambda: self.active
        return audit

    def frame_snapshot(self):
        return self.frame, {"captured_at": utc().isoformat(), "sequence": 67}

    def action(self, kind="CAPTURE_EVIDENCE", **changes):
        return {"schema_version": 1, "call_id": self.key[0], "reservation_generation": self.key[1],
                "station_id": self.connection.station_id, "action_id": str(uuid4()), "audit_id": str(uuid4()),
                "requested_at": (utc() - timedelta(seconds=0.1)).isoformat(),
                "expires_at": (utc() + timedelta(seconds=30)).isoformat(), "action_type": kind,
                "parameters": {}, "status": "REQUESTED", **changes}

    def test_native_precision_and_invalid_readings(self):
        self.assertEqual(normalize_reading(reading())["weight_g"], "42.550")
        essae = reading(model="essae_jx500", raw="DEVICE WEIGHT=42.550 g", stable=None, weight_mode=None)
        self.assertEqual(normalize_reading(essae)["precision"], 3)
        self.assertIsNone(normalize_reading(essae)["stable"])
        for sample in (reading(connected=False), reading(capture_allowed=False),
                       reading(weight_g=float("nan")), reading(unit="ct"), reading(reading_at=None)):
            with self.subTest(sample=sample):
                self.assertEqual(normalize_reading(sample), {"connected": False})

    def test_telemetry_coalesces_repeated_reads_and_invalidates(self):
        async def run():
            await self.audit.publish(self.key)
            await self.audit.publish(self.key)
            self.scale.snapshot.return_value = reading(capture_allowed=False)
            await self.audit.publish(self.key)
            await self.audit.publish(self.key)
            self.scale.snapshot.return_value = reading(connection_id=2, reading_id=3)
            await self.audit.publish(self.key)
        asyncio.run(run())
        sent = [args.args[2] for args in self.connection.call_request.call_args_list]
        self.assertEqual([entry["connected"] for entry in sent], [True, False, True])
        self.assertEqual(len({entry["reading_id"] for entry in sent}), 3)
        self.assertNotIn("weight_g", sent[1])
        self.assertEqual(sent[0]["reservation_generation"], self.key[1])

    def test_lost_telemetry_response_reuses_reading_id(self):
        self.connection.call_request.side_effect = [OSError("response lost"), None]
        async def run():
            with self.assertRaises(OSError):
                await self.audit.publish(self.key)
            await self.audit.publish(self.key)
        asyncio.run(run())
        requests = self.connection.call_request.call_args_list
        self.assertEqual(requests[0].args, requests[1].args)

    def test_station_generation_schema_expiry_and_allowlist(self):
        self.assertTrue(self.audit.valid_action(self.key, self.action()))
        for changes in ({"station_id": "other"}, {"schema_version": 2}, {"call_id": str(uuid4())},
                        {"reservation_generation": str(uuid4())}, {"action_type": "VERIFY_COUNT"},
                        {"expires_at": utc().isoformat()}, {"parameters": None}):
            with self.subTest(changes=changes):
                self.assertFalse(self.audit.valid_action(self.key, self.action(**changes)))

    def test_original_image_and_duplicate_command(self):
        action = self.action()
        self.audit.execute(self.key, action)
        self.audit.execute(self.key, action)
        self.camera.snapshot_frame.assert_called_once()
        self.connection.call_result.assert_called_once()
        _, metadata, image = self.connection.call_result.call_args.args
        self.assertEqual((metadata["height"], metadata["width"], metadata["frame_sequence"]), (130, 260, 67))
        self.assertEqual(cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR).shape, self.frame.shape)
        row = self.audit.outbox.get(action["action_id"])
        self.assertTrue(row["settled"])
        self.assertEqual(row["sha256"], sha256(image).hexdigest())
        self.assertIsNone(row["image"])

    def test_retry_after_restart_uploads_identical_evidence_once(self):
        action = self.action("SCAN_PACKET")
        self.connection.call_result.side_effect = [OSError("response lost"), {}]
        with self.assertRaises(OSError):
            self.audit.execute(self.key, action)
        row = self.audit.outbox.get(action["action_id"])
        self.assertTrue(row["image"])
        self.assertGreater(row["retry_at"], 0)
        self.assertEqual(json.loads(row["metadata"])["recognition"]["barcode"], "000061")
        restarted = self.worker()
        with restarted.outbox.database() as db:
            db.execute("UPDATE commands SET retry_at=0")
        self.connection.call_request.return_value = []
        restarted.process(self.key)
        first, second = self.connection.call_result.call_args_list
        self.assertEqual(first.args, second.args)
        self.camera.snapshot_frame.assert_called_once()
        self.scanner.scan.assert_called_once()

    def test_command_is_cancelled_between_scanner_stages(self):
        def cancel_during_scan(frame, *, check_active):
            self.active = None
            check_active()
        self.scanner.scan.side_effect = cancel_during_scan
        with self.assertRaises(LeaseUnavailable):
            self.audit.execute(self.key, self.action("SCAN_PACKET"))
        self.connection.call_result.assert_not_called()
        self.assertFalse(self.audit.capturing)

    def test_saved_evidence_survives_call_termination(self):
        action = self.action()
        original_save = self.audit.outbox.save
        def save_and_end(*args):
            original_save(*args)
            self.active = None
        self.audit.outbox.save = save_and_end
        with self.assertRaises(LeaseUnavailable):
            self.audit.execute(self.key, action)
        self.assertIsNotNone(self.audit.outbox.get(action["action_id"])["image"])
        self.connection.call_result.assert_not_called()

    def test_disconnected_camera_fails_without_image(self):
        self.camera.latest_call_frame.return_value = None
        self.audit.execute(self.key, self.action())
        self.connection.call_result.assert_not_called()
        self.assertEqual(self.connection.call_request.call_args.args[2]["status"], "FAILED")

    def test_weight_capture_uses_selected_reading_and_checks_time_and_connection(self):
        asyncio.run(self.audit.publish(self.key))
        reading_id = self.audit.candidate["reading_id"]
        action = self.action("CAPTURE_WEIGHT", parameters={"reading_id": reading_id}, audit_loan_id=str(uuid4()))
        metadata, image = self.audit.capture(self.key, action)
        self.assertEqual(metadata["reading_id"], reading_id)
        self.assertTrue(image)
        self.scale.snapshot.return_value = reading(connection_id=2)
        with self.assertRaisesRegex(RuntimeError, "scale changed"):
            self.audit.capture(self.key, action)
        self.scale.snapshot.return_value = reading()
        key, selected, connection_id = self.audit.readings[reading_id]
        selected["reading_at"] = (utc() - timedelta(seconds=10)).isoformat()
        self.audit.readings[reading_id] = (key, selected, connection_id)
        with self.assertRaisesRegex(RuntimeError, "too far apart"):
            self.audit.capture(self.key, action)

    def test_packet_results_preserve_channels_quality_and_multiple_packets(self):
        barcode = {"barcode": "000061"}
        self.assertEqual(recognize(barcode)["barcode"], "000061")
        qr = recognize({**barcode, "barcode_format": "QR_CODE"})
        self.assertIsNone(qr["barcode"])
        self.assertEqual(qr["qr_code"], "000061")
        self.assertEqual(recognize({"printed_packet_number": "000062"})["printed_packet_number"], "000062")
        mixed = recognize({**barcode, "printed_packet_number": "000062", "detections": [{}, {}], "message": "Blurred"})
        self.assertEqual((mixed["barcode"], mixed["printed_packet_number"], mixed["packet_count"],
                          mixed["image_quality"]), ("000061", "000062", 2, "BLURRED"))

    def test_owner_only_lists_guidance_for_active_reservation(self):
        self.audit.config({"remote_audit_enabled": True, "weight_hz": 5})
        self.audit.ready = True
        guard = SimpleNamespace(recovered=False, call_key=self.key)
        controller = CallController(self.connection, guard, self.camera, self.audit)
        controller.configured = controller.authorized = controller.local_ready = controller.online = True
        controller.browser_until = controller.camera_until = monotonic() + 10
        controller.call = {"call_id": self.key[0], "status": "ACTIVE", "reservation_generation": self.key[1],
                           "remote_audit_version": 1}
        controller.owner = str(uuid4())
        self.audit.view_key = self.key
        message = str(uuid4())
        self.connection.call_request.return_value = [
            {"id": message, "call_id": self.key[0], "status": "SENT", "content": "Show the barcode."},
            {"id": str(uuid4()), "call_id": str(uuid4()), "content": "Other call."},
        ]
        app = FastAPI()
        app.include_router(routes(controller))
        client = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 5000))
        other = {"X-Call-Tab": str(uuid4())}
        owner = {"X-Call-Tab": controller.owner}
        self.assertNotIn("audit", client.get("/api/calls/status", headers=other).json())
        self.assertNotIn("messages", client.get("/api/calls/status", headers=owner).json()["audit"])

        path = f"/api/calls/{self.key[0]}/messages"
        self.assertEqual(client.get(path, headers=other).status_code, 409)
        response = client.get(path, headers=owner)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.assertEqual([row["id"] for row in response.json()], [message])
        self.assertEqual(response.json()[0]["status"], "SENT")
        self.assertEqual(client.post(f"{path}/{message}/ack", headers=owner, json={"status": "DELIVERED"}).status_code, 404)
        guard.call_key = (self.key[0], str(uuid4()))
        self.assertEqual(client.get(path, headers=owner).status_code, 409)
        self.connection.call_request.assert_called_once_with("GET", f"/{self.key[0]}/messages")

    def test_capability_negotiation_and_legacy_los_fallback(self):
        self.audit.ready = True
        guard = Mock(recovered=False, call_key=None, capture_job=None)
        guard.idle.return_value = True
        controller = CallController(self.connection, guard, self.camera, self.audit)
        controller.configured = controller.sdk_available = True
        controller.identity_at = monotonic()
        posts = []

        def request(method, path, payload):
            if path != "/capabilities":
                return None
            posts.append(payload.copy())
            if len(posts) == 3:
                raise LOSResponseError(422, {"code": "validation_error"})
            result = {"enabled": True, "heartbeat_seconds": 5}
            if len(posts) < 3:
                result.update(remote_audit_enabled=True, weight_hz=4)
            return result

        self.connection.call_request.side_effect = request

        async def run():
            await controller.tick()
            await controller.tick()
            controller.capability_at = 0
            await controller.tick()

        asyncio.run(run())
        self.assertEqual([post.get("remote_audit_version") for post in posts], [None, 1, 1, None])
        self.assertEqual(self.audit.weight_hz, 4)
        self.assertFalse(self.audit.server_enabled)
        self.assertTrue(controller.enabled)


class AuditTransportTest(unittest.TestCase):
    def test_enrolled_http_transport_sends_multipart_and_handles_204(self):
        requests = []
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append((self.path, dict(self.headers), self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(204 if self.path.endswith("/telemetry") else 200)
                self.end_headers()
                if self.path.endswith("/result"):
                    self.wfile.write(b'{"status":"COMPLETED"}')

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                connection = StationConnection(f"http://127.0.0.1:{server.server_port}", "station-test", token="token")
                self.assertIsNone(connection.call_request("POST", "/id/telemetry", {"connected": False}))
                self.assertEqual(connection.call_result("/id/audit-actions/id/result", {"width": 260}, b"image"),
                                 {"status": "COMPLETED"})
            finally:
                server.shutdown()
                thread.join()
        path, headers, body = requests[1]
        self.assertEqual(path, "/api/v1/calls/id/audit-actions/id/result")
        self.assertEqual(headers["X-Station-ID"], "station-test")
        self.assertEqual(headers["Authorization"], "Bearer token")
        self.assertIn("multipart/form-data; boundary=", headers["Content-Type"])
        self.assertIn(b'name="metadata"\r\n\r\n{"width": 260}', body)
        self.assertIn(b"Content-Type: image/jpeg\r\n\r\nimage\r\n", body)
