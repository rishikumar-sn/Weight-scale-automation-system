from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier, RLock
from time import monotonic
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.services.los_station import LOSResponseError, StationConnection
from backend.app.video_call.camera_publisher import format_frame
from backend.app.video_call.controller import CallController
from backend.app.video_call.operation import OperationGuard
from backend.app.video_call.routes import routes


class Camera:
    ready = True

    def latest_call_frame(self, after):
        return (np.zeros((4, 8, 3), np.uint8), 1, monotonic()) if self.ready and after < 1 else None


class LOS:
    url = "http://127.0.0.1:8080"
    call_urls = (url,)
    station_id = "EI-TEST"
    branch_code = "TEST"

    def __init__(self):
        self.requests = []
        self.call = None
        self.drop_create_response = False
        self.stale_end = False

    def ring(self, outgoing, target="branch_admin"):
        now = datetime.now(timezone.utc)
        self.call = {
            "call_id": str(uuid4()), "station_id": self.station_id, "branch_id": self.branch_code,
            "machine_name": "Scale Test", "branch_name": "Test branch", "caller_name": "Test administrator",
            "reservation_generation": str(uuid4()), "outgoing": outgoing, "target_type": target,
            "status": "RINGING", "state_version": 1, "can_cancel": outgoing, "can_answer": not outgoing,
            "can_end": False, "cleanup_required": False, "accepted_user_id": None,
            "expires_at": (now + timedelta(seconds=30)).isoformat(), "server_time": now.isoformat(),
            "heartbeat_seconds": 5,
        }
        return self.call.copy()

    def update(self, status, **changes):
        self.call.update(status=status, state_version=self.call["state_version"] + 1,
                         can_answer=False, can_cancel=False, **changes)
        return self.call.copy()

    def call_request(self, method, path, payload):
        self.requests.append((method, path, payload.copy() if payload else payload))
        if path == "/current":
            return self.call.copy() if self.call else None
        if path == "/capabilities":
            return {"enabled": True, "heartbeat_seconds": 5}
        if path == "/history?limit=1":
            return []
        if not path:
            snapshot = self.call.copy() if self.call else self.ring(True, payload["target_type"])
            if self.drop_create_response:
                self.drop_create_response = False
                raise OSError("test: response lost")
            return snapshot
        action = path.rsplit("/", 1)[-1]
        if action == "accept":
            return self.update("CONNECTING", accepted_user_id=7, can_end=True)
        if action == "reject":
            return self.update("DECLINED", cleanup_required=True)
        if action == "cancel":
            return self.update("CANCELLED", cleanup_required=True)
        if action == "end":
            if self.stale_end:
                self.stale_end = False
                self.update("RECONNECTING", can_end=True)
                raise LOSResponseError(409, {"code": "stale_version"})
            return self.update("ENDING", cleanup_required=True)
        if method == "GET" and action == self.call["call_id"]:
            return self.call.copy()
        if action == "cleanup-complete":
            assert payload["reservation_generation"] == self.call["reservation_generation"]
            result = self.call.copy()
            result.pop("reservation_generation")
            result["cleanup_required"] = False
            self.call = None
            return result
        if action == "media-token":
            return {"call_id": self.call["call_id"], "url": "ws://127.0.0.1:7880",
                    "participant_identity": "station:EI-TEST:ui", "token": "test-only"}
        if action in ("local-ready", "media-status", "heartbeat"):
            return self.call.copy()
        raise AssertionError(f"unexpected test path {path}")


class CallTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.journal = Path(folder.name) / "call.json"
        self.busy = False
        self.guard = OperationGuard(RLock(), lambda: self.busy, self.journal)
        self.los = LOS()
        self.camera = Camera()
        with patch.dict(os.environ, {"LIVE_CALLS_ENABLED": "true"}):
            self.controller = CallController(self.los, self.guard, self.camera)
        self.controller.sdk_available = True
        self.tab = str(uuid4())

    async def test_outgoing_targets_retry_after_lost_response_and_safe_cleanup(self):
        for target in ("branch_admin", "super_admin"):
            await self.controller.tick()
            self.los.drop_create_response = True
            request = str(uuid4())
            result = await self.controller.start_call(self.tab, target, request)
            snapshot = result["call"]
            self.assertEqual(snapshot["target_type"], target)
            creates = [body for method, path, body in self.los.requests if method == "POST" and not path]
            self.assertEqual(creates[-2:], [{"target_type": target, "client_request_id": request}] * 2)
            self.assertEqual(self.los.requests[-1][1], f"/{snapshot['call_id']}/local-ready")
            self.assertTrue(self.journal.is_file())
            self.assertFalse(self.guard.reserve_capture("new-loan"))
            await self.controller.action(self.tab, snapshot["call_id"], "cancel", str(uuid4()), None)
            self.camera.ready = False
            await self.controller.tick()
            self.assertTrue(self.journal.is_file())
            self.camera.ready = True
            await self.controller.tick()
            self.assertFalse(self.journal.exists())
            self.assertTrue(self.guard.reserve_capture("new-loan"))
            self.guard.clear_capture()
        self.assertNotEqual(creates[0]["client_request_id"], creates[-1]["client_request_id"])

    async def test_incoming_reservation_readiness_and_single_tab_media(self):
        incoming = self.los.ring(False, "station")
        await self.controller.tick()
        self.assertEqual(self.guard.call_key, (incoming["call_id"], incoming["reservation_generation"]))
        with self.assertRaises(LOSResponseError):
            await self.controller.ui_token(self.tab, incoming["call_id"])
        await self.controller.action(self.tab, incoming["call_id"], "accept", str(uuid4()), None)
        self.assertEqual([path.rsplit("/", 1)[-1] for _, path, _ in self.los.requests[-2:]], ["local-ready", "accept"])
        with self.assertRaises(LOSResponseError) as other:
            await self.controller.ui_token(str(uuid4()), incoming["call_id"])
        self.assertEqual(other.exception.detail["code"], "other_tab")
        with patch.object(self.controller, "start_camera") as publisher:
            grant = await self.controller.ui_token(self.tab, incoming["call_id"])
            self.assertEqual(grant["participant_identity"], "station:EI-TEST:ui")
            publisher.assert_called_once_with(incoming["call_id"])
        with self.assertRaises(LOSResponseError):
            await self.controller.ui_token(self.tab, incoming["call_id"])
        self.assertEqual(self.controller.call["status"], "CONNECTING")
        self.controller.apply(self.los.update("ENDING", cleanup_required=True))
        await self.controller.tick()
        self.assertTrue(self.journal.is_file())
        await self.controller.detached(self.tab, incoming["call_id"])
        await self.controller.tick()
        self.assertFalse(self.journal.exists())

    async def test_incoming_busy_is_declined_without_replacing_capture(self):
        self.guard.reserve_capture("existing-loan")
        incoming = self.los.ring(False, "station")
        await self.controller.tick()
        self.assertEqual(self.guard.capture_job, "existing-loan")
        resent = next(body for _, path, body in self.los.requests if path.endswith("/reject"))
        self.assertEqual(resent["reason"], "local_busy")
        self.assertEqual(self.controller.call["status"], "DECLINED")
        await self.controller.tick()
        self.assertFalse(any(path.endswith("/cleanup-complete") for _, path, _ in self.los.requests))
        self.guard.clear_capture()
        await self.controller.tick()
        self.assertIsNone(self.controller.call)
        self.controller.apply(incoming)
        self.assertIsNone(self.controller.call)
        self.assertEqual(self.controller.outcome["status"], "DECLINED")

    async def test_missed_call_uses_server_outcome_and_retry_creates_new_call(self):
        await self.controller.tick()
        first = (await self.controller.start_call(self.tab, "branch_admin", str(uuid4())))["call"]
        self.controller.ring_until = monotonic() - 1
        await self.controller.tick()
        self.assertEqual(self.controller.call["status"], "RINGING")
        self.controller.apply(self.los.update("MISSED", cleanup_required=True))
        self.controller.apply(first)
        self.assertEqual(self.controller.call["status"], "MISSED")
        await self.controller.tick()
        await self.controller.tick()
        second = (await self.controller.start_call(self.tab, "branch_admin", str(uuid4())))["call"]
        self.assertNotEqual(first["call_id"], second["call_id"])

    async def test_reboot_ends_call_instead_of_restarting_media(self):
        incoming = self.los.ring(False, "station")
        await self.controller.tick()
        await self.controller.action(self.tab, incoming["call_id"], "accept", str(uuid4()), None)
        self.los.update("ACTIVE")
        recovered = OperationGuard(RLock(), lambda: False, self.journal)
        with patch.dict(os.environ, {"LIVE_CALLS_ENABLED": "false"}):
            controller = CallController(self.los, recovered, self.camera)
        await controller.tick()
        self.assertEqual(controller.call["status"], "ENDING")
        self.assertIsNone(controller.camera_task)
        self.assertTrue(self.journal.is_file())
        controller.recovery_until = monotonic() - 1
        await controller.tick()
        self.assertFalse(self.journal.exists())

    async def test_end_retries_when_media_disconnect_changes_los_version(self):
        incoming = self.los.ring(False, "station")
        await self.controller.tick()
        await self.controller.action(self.tab, incoming["call_id"], "accept", str(uuid4()), None)
        self.controller.apply(self.los.update("ACTIVE", can_end=True))
        self.los.stale_end = True
        request = str(uuid4())
        await self.controller.action(self.tab, incoming["call_id"], "end", request, "user_ended")
        self.assertEqual(self.controller.call["status"], "ENDING")
        attempts = [body for _, path, body in self.los.requests if path.endswith("/end")]
        self.assertEqual([body["client_request_id"] for body in attempts], [request, request])
        self.assertEqual(attempts[1]["expected_version"], attempts[0]["expected_version"] + 1)

    async def test_expired_ui_lease_stops_camera_before_reconciling(self):
        incoming = self.los.ring(False, "station")
        await self.controller.tick()
        await self.controller.action(self.tab, incoming["call_id"], "accept", str(uuid4()), None)

        async def publisher():
            await asyncio.sleep(60)

        self.controller.publisher = object()
        self.controller.camera_task = asyncio.create_task(publisher())
        self.controller.browser_until = monotonic() - 1
        self.controller.camera_until = monotonic() + 5
        await self.controller.tick()
        self.assertIsNone(self.controller.camera_task)
        self.assertEqual(self.controller.call["status"], "ENDING")


class BoundaryTests(unittest.TestCase):
    def test_simultaneous_capture_and_call_reservations_have_one_winner(self):
        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(max_workers=2) as workers:
            guard = OperationGuard(RLock(), lambda: False, Path(folder) / "call.json")
            for _ in range(12):
                ready = Barrier(2)

                def claim_capture():
                    ready.wait()
                    return guard.reserve_capture("loan")

                def claim_call():
                    ready.wait()
                    return guard.reserve_call(("pending", None))

                capture = workers.submit(claim_capture)
                call = workers.submit(claim_call)
                self.assertNotEqual(capture.result(), call.result())
                if call.result():
                    recovery = OperationGuard(RLock(), lambda: False, guard.journal)
                    self.assertTrue(recovery.recovered)
                    self.assertFalse(recovery.reserve_capture("another-loan"))
                guard.clear_capture()
                guard.release_call()

    def test_frame_letterbox_preserves_aspect_ratio_and_rgb(self):
        bgr = np.full((2, 4, 3), (180, 90, 20), np.uint8)
        rgb = np.frombuffer(format_frame(bgr, 8, 8), np.uint8).reshape(8, 8, 3)
        self.assertTrue(np.all(rgb[:2] == 0))
        self.assertTrue(np.all(rgb[2:6] == [20, 90, 180]))
        self.assertTrue(np.all(rgb[6:] == 0))

    def test_los_call_transport_ignores_plaintext_network_fallback(self):
        connection = StationConnection("https://los.example/api/v1", "station", fallback_url="http://192.0.2.1")
        self.assertEqual(connection.call_urls, ("https://los.example/api/v1",))
        self.assertEqual(StationConnection("http://127.0.0.1:9000", "station").call_urls, ("http://127.0.0.1:9000",))

    def test_routes_reject_remote_origins_and_only_return_local_status(self):
        with tempfile.TemporaryDirectory() as folder:
            guard = OperationGuard(RLock(), lambda: False, Path(folder) / "call.json")
            with patch.dict(os.environ, {"LIVE_CALLS_ENABLED": "true"}):
                controller = CallController(LOS(), guard, Camera())
            app = FastAPI()
            app.include_router(routes(controller))
            headers = {"X-Call-Tab": str(uuid4())}
            with TestClient(app, base_url="http://127.0.0.1:5000", client=("127.0.0.1", 50000)) as client:
                self.assertEqual(client.get("/api/calls/status", headers=headers).status_code, 200)
                self.assertEqual(client.get("/api/calls/status", headers={**headers, "Origin": "https://outside.example"}).status_code, 403)
                self.assertEqual(client.get("/api/calls/status").status_code, 403)
                with client.websocket_connect("ws://127.0.0.1:5000/ws/calls", headers={"Origin": "http://127.0.0.1:5000"}) as websocket:
                    websocket.send_text(headers["X-Call-Tab"])
                    self.assertEqual(websocket.receive_json()["station_id"], "EI-TEST")
            with TestClient(app, base_url="http://127.0.0.1:5000", client=("192.0.2.10", 50000)) as client:
                self.assertEqual(client.get("/api/calls/status", headers=headers).status_code, 403)
