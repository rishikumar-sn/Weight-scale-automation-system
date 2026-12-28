"""Exercise the station worker against a real LOS HTTP server and disposable database.

Run with the LOS Python environment plus numpy, OpenCV and pyserial.
See README_REMOTE_AUDIT.md for migration and invocation.
"""
from __future__ import annotations

import asyncio
import os
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path
from threading import Thread
from unittest.mock import Mock
from uuid import uuid4

import numpy as np
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(os.environ["LOS_CHECKOUT"]).resolve() / "scripts"))

from verify_remote_audits import PREFIX, RemoteAuditTest
from verify_live_calls import app
from backend.app.services.los_station import StationConnection
from backend.app.video_call.remote_audit import RemoteAudit, utc


class StationLOSTest(RemoteAuditTest):
    def test_station_round_trip(self):
        loan = self.make_loan("000041")
        self.activate()
        self.start_audit()
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        self.addCleanup(listener.close)
        server = uvicorn.Server(uvicorn.Config(app, lifespan="off", log_level="error"))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()

        def stop_server():
            server.should_exit = True
            thread.join(timeout=5)

        self.addCleanup(stop_server)
        deadline = time.monotonic() + 5
        while not server.started and time.monotonic() < deadline:
            time.sleep(.02)
        self.assertTrue(server.started)
        token = self.machine.headers["authorization"].split(" ", 1)[1]
        connection = StationConnection(f"http://127.0.0.1:{listener.getsockname()[1]}", self.station_a, token=token)
        frame = np.full((120, 160, 3), 50, np.uint8)
        camera = Mock()
        camera.latest_call_frame.return_value = (frame, 8, time.monotonic())
        camera.snapshot_frame.side_effect = lambda: (frame, {"captured_at": utc().isoformat(), "sequence": 8})
        scanner = Mock()
        scanner.scan.return_value = {"barcode": "000041", "printed_packet_number": "000041", "detections": [{}]}
        scale = Mock()
        scale.snapshot.return_value = {
            "model": "accet_cg1003l", "connected": True, "unit": "g", "weight_g": 42.55,
            "reading_at": utc().isoformat(), "reading_id": 9, "connection_id": 1, "capture_allowed": True,
            "raw": "ST,GS,+42.550 g", "weight_mode": "gross", "stable": True,
        }
        key = self.call_id, self.generation

        with tempfile.TemporaryDirectory() as directory:
            def worker(transport):
                audit = RemoteAudit(transport, camera, scale, scanner, Mock(), Path(directory))
                audit.outbox.initialize()
                audit.lease = lambda: key
                return audit

            audit = worker(connection)
            asyncio.run(audit.publish(key))
            self.assertEqual(self.check(self.staff.get(self.base + "/weight/latest"))["reading"]["weight_g"], "42.550")

            message = self.check(self.staff.post(self.base + "/messages", json={
                "request_id": str(uuid4()), "language": "en", "content": "Show the packet number.",
            }), 201)
            audit.process(key)
            self.assertEqual(audit.messages[-1]["id"], message["id"])
            for status in ("DELIVERED", "ACKNOWLEDGED"):
                self.assertEqual(asyncio.run(audit.message_state(key, message["id"], status)), {"status": status})

            scan = self.execute("SCAN_PACKET")
            los = Mock(wraps=connection)
            los.station_id = connection.station_id

            def lose_result_response(*args):
                connection.call_result(*args)
                raise OSError("Simulated loss after LOS committed the result")

            los.call_result.side_effect = lose_result_response
            audit.connection = los
            with self.assertRaises(OSError):
                audit.process(key)

            # LOS has completed the action but the station has no confirmation.
            self.assertEqual(self.pending(), [])
            restarted = worker(connection)
            with restarted.outbox.database() as db:
                db.execute("UPDATE commands SET retry_at=0")
            restarted.process(key)
            self.assertEqual(camera.snapshot_frame.call_count, 1)
            self.assertEqual(scanner.scan.call_count, 1)
            self.assertTrue(restarted.outbox.get(scan["action_id"])["settled"])
            actions = self.check(self.staff.get(self.base + "/audit-actions"))
            self.assertEqual(actions[0]["result"]["matches"][0]["loan_id"], loan)
            evidence = self.report + "/evidence/" + actions[0]["result"]["evidence_id"]
            self.assertEqual(self.staff.get(evidence).headers["content-type"], "image/jpeg")

            link = self.check(self.staff.post(self.base + "/audit-loans", json={
                "loan_id": loan, "scan_action_id": scan["action_id"],
            }), 201)
            self.check(self.manager.put(PREFIX + "/audit-weight-policies/EMPTY_PACKET/3", json={
                "tolerance_g": "0.010", "fallback_samples": 0, "fallback_spread_g": "0.000",
            }))
            time.sleep(.2)
            scale.snapshot.return_value.update(reading_at=utc().isoformat(), reading_id=10)
            asyncio.run(restarted.publish(key))
            await_capture = self.execute("CAPTURE_WEIGHT", audit_loan_id=link["id"], target="EMPTY_PACKET")
            restarted.process(key)
            actions = self.check(self.staff.get(self.base + "/audit-actions"))
            weight = next(action for action in actions if action["action_id"] == await_capture["action_id"])
            self.assertEqual(weight["result"]["verification_result"], "MATCH")
            self.assertEqual(weight["result"]["reading"]["reading_id"], restarted.candidate["reading_id"])


if __name__ == "__main__":
    suite = unittest.TestSuite([StationLOSTest("test_station_round_trip")])
    sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
