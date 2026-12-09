"""Exercise the real station routes, outbox and SQLite store against a local test LOS."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from unittest.mock import patch
from urllib.request import urlopen
from uuid import uuid4

import cv2
import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.app.core import config
from backend.app.services.los_bridge import LOSBridge, stage_result

FICTIONAL_LOANS = ("90000101", "90000102")
PACKET = "90000101"
STAMP = "2026-12-08T12:00:00+05:30"
RELEASE_STAMP = "2026-12-08T12:00:31+05:30"


def wait_for(predicate, seconds=10):
    until = monotonic() + seconds
    while monotonic() < until:
        if predicate():
            return
        sleep(0.02)
    raise AssertionError("Timed out waiting for the expected station state")


def live_inputs(reading_id):
    with urlopen("http://127.0.0.1:5000/api/live", timeout=3) as response:
        live = json.load(response)
    with urlopen("http://127.0.0.1:5000/api/video", timeout=3) as response:
        frame = b""
        while b"\xff\xd9" not in frame:
            frame += response.read(8192)
        start = frame.index(b"\xff\xd8")
        end = frame.index(b"\xff\xd9", start) + 2
    image = cv2.imdecode(np.frombuffer(frame[start:end], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert image is not None and live["camera"]["connected"] and live["scale"]["connected"]
    return image, live["camera"], live["scale"]


class TestLOS:
    def __init__(self):
        self.job = None
        self.cancellation = None
        self.cancel_on_ack = False
        self.lose_reset_response = False
        self.reset_calls = []
        self.check_ins = 0
        self.attempts = []
        self.accepted = {}
        self.result_status = 200
        self.result_received = Event()
        self.release_result = Event()
        self.release_result.set()
        test_los = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                assert self.headers["X-Station-ID"] == "TEST-STATION"
                assert self.headers["Authorization"] == "Bearer fictional-station-token"
                route = self.path.removeprefix("/api/v1/station/")
                status, data = test_los.handle(route, self)
                self.send_response(status)
                self.end_headers()
                try:
                    self.wfile.write(json.dumps(data).encode())
                except BrokenPipeError:
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.release_result.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def assign(self, operation, loan=FICTIONAL_LOANS[0]):
        self.job = dict(job_id=str(uuid4()), loan_id=loan, station_id="TEST-STATION",
                        operation=operation, declared_piece_count=1, status="queued")
        if operation == "release":
            self.job["expected_packet_number"] = PACKET
        return self.job.copy()

    def revoke(self):
        self.cancellation = {"job_id": self.job["job_id"]}
        self.job = None

    def handle(self, route, request):
        if route == "check-in":
            self.check_ins += 1
            return 200, {"job": self.job, "cancellation": self.cancellation}
        _, job_id, action = route.split("/")
        if action == "acknowledge":
            assert self.job["job_id"] == job_id
            if self.cancel_on_ack:
                cancelled = dict(self.job, status="cancelled")
                self.revoke()
                self.cancel_on_ack = False
                return 200, {"job": cancelled}
            self.job["status"] = "acknowledged"
            return 200, {"job": self.job}
        if action == "acknowledge-cancellation":
            duplicate = job_id in self.reset_calls
            self.reset_calls.append(job_id)
            if self.cancellation and self.cancellation["job_id"] == job_id:
                self.cancellation = None
            if self.lose_reset_response:
                self.lose_reset_response = False
                return 503, {}
            return 200, {"duplicate": duplicate}
        assert action == "result"
        body = request.rfile.read(int(request.headers["Content-Length"]))
        multipart = BytesParser(policy=policy.default).parsebytes(
            f"Content-Type: {request.headers['Content-Type']}\r\n\r\n".encode() + body
        )
        fields = {part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
                  for part in multipart.iter_parts()}
        self.attempts.append((job_id, fields))
        self.result_received.set()
        assert self.release_result.wait(15), "Test did not release the result request"
        if job_id in self.accepted:
            job, original = self.accepted[job_id]
            assert original == fields
            return 200, {"job": job, "duplicate": True}
        if self.job is None or self.job["job_id"] != job_id:
            return 410, {}
        if self.result_status != 200:
            return self.result_status, {}
        job = dict(self.job, status="completed")
        self.accepted[job_id] = (job, fields)
        self.job = None
        return 200, {"job": job, "duplicate": False}


def verify(backend, los, root, physical):
    def bridge():
        return LOSBridge(root / "los-outbox", backend._open_los_session,
                         backend._prepare_los_result, backend._cancel_los_tare)

    backend.los_bridge = station = bridge()
    client = TestClient(backend.app)
    for loan_id in FICTIONAL_LOANS:
        loan = backend.repository.open_los_loan(loan_id, STAMP, 1, str(uuid4()))
        backend.repository.finish_loan(loan["id"], STAMP)

    def status():
        return client.get("/api/live").json()["los"]

    def capture(job):
        loan = backend.repository.find_loan(job["loan_id"])
        return client.post("/api/tare-captures", json={
            "mode": job["operation"], "session_ref": loan["id"], "job_id": job["job_id"],
        })

    def confirm(job, capture_id):
        return client.post(f"/api/los/{job['operation']}-capture/{capture_id}/confirm")

    def read_capture(job):
        response = capture(job)
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["packet_number"] == PACKET, data.get("packet_verification")
        return data

    def report(loan_id, evidence_count, *expected_text):
        loan = backend.repository.find_loan(loan_id)
        response = client.get(f"/api/sessions/{loan['id']}/report.pdf")
        assert response.status_code == 200 and response.content.startswith(b"%PDF-")
        assert response.content.count(b"/Subtype /Image") == logo_count + evidence_count
        if shutil.which("pdftotext"):
            text = subprocess.run(["pdftotext", "-", "-"], input=response.content, check=True,
                                  capture_output=True).stdout.decode()
            for value in expected_text:
                assert value in text, text
        return response

    if physical:
        station.start()
        try:
            pledge = los.assign("pledge")
            wait_for(lambda: status()["job_id"] == pledge["job_id"])
            result = read_capture(pledge)
            los.revoke()
            wait_for(lambda: pledge["job_id"] in los.reset_calls and status()["phase"] == "idle")
            assert confirm(pledge, result["id"]).status_code == 409
            assert backend.repository.get(result["id"])["status"] == "cancelled"
            retry = los.assign("pledge")
            wait_for(lambda: status()["job_id"] == retry["job_id"])
            result = read_capture(retry)
            assert confirm(retry, result["id"]).status_code == 200
            wait_for(lambda: retry["job_id"] in los.accepted and status()["phase"] == "idle")
            release = los.assign("release")
            wait_for(lambda: status()["job_id"] == release["job_id"])
            read_capture(release)
            los.revoke()
            wait_for(lambda: release["job_id"] in los.reset_calls and status()["phase"] == "idle")
            print(f"Physical camera, scanner and scale verified packet {PACKET} at {result['weight_g']} g. "
                  "Pledge revocation, same-loan retry, release revocation and idle passed.")
        finally:
            station.stop()
        return

    ref = backend.repository.find_loan(FICTIONAL_LOANS[0])["id"]
    logo_count = client.get(f"/api/sessions/{ref}/report.pdf").content.count(b"/Subtype /Image")

    queued = los.assign("pledge")
    los.cancel_on_ack = True
    with patch.object(station, "open_session", wraps=station.open_session) as opened:
        station._poll()
        opened.assert_not_called()
    assert los.reset_calls == [queued["job_id"]]
    assert status()["job_id"] is None

    # The cancellation field must win even when a stale queued job is present.
    queued = los.assign("release")
    los.cancellation = {"job_id": queued["job_id"]}
    station._poll()
    assert los.job["status"] == "queued" and status()["job_id"] is None

    scan_entered, finish_scan = Event(), Event()

    def blocked_scan(_frame, *, check_active):
        scan_entered.set()
        assert finish_scan.wait(5)
        check_active()
        return verified_packet()

    for mode in ("pledge", "release"):
        job = los.assign(mode)
        station._poll()
        scan_entered.clear()
        finish_scan.clear()
        with patch.object(backend.captures.packet_scanner, "scan", side_effect=blocked_scan):
            with ThreadPoolExecutor() as executor:
                scanning = executor.submit(capture, job)
                assert scan_entered.wait(5)
                try:
                    los.revoke()
                    station._poll()
                    assert status()["phase"] == "idle"
                    retry = los.assign(mode)
                    station._poll()
                    assert status()["job_id"] == retry["job_id"]
                finally:
                    finish_scan.set()
                assert scanning.result().status_code == 409
        assert capture(job).status_code == 409
        active = read_capture(retry)
        los.revoke()
        station._poll()
        assert status()["phase"] == "idle"
        assert confirm(retry, active["id"]).status_code == 409

    # Resume an already acknowledged job, confirm it, then cancel while an upload is blocked.
    job = los.assign("pledge")
    station._poll()
    provisional = read_capture(job)
    report(job["loan_id"], 1, f"Pledge tare | {PACKET} | 6.25 g", "Awaiting upload confirmation",
           "Pledge tare captured\n\n8 Dec 2026 · 12:00:00 PM")
    assert not backend.repository.get(provisional["id"])["loan_packet"]
    backend.los_bridge = station = bridge()
    station._poll()
    assert status()["job_id"] == job["job_id"]
    resumed = client.get("/api/los/pledge-capture").json()
    assert resumed["capture"]["id"] == provisional["id"]
    assert confirm(job, provisional["id"]).status_code == 200
    los.result_status = 503
    los.result_received.clear()
    station.start()
    try:
        assert los.result_received.wait(8)
        first_attempt = los.attempts[-1]
        los.release_result.clear()
        los.result_received.clear()
        assert los.result_received.wait(12), "The outbox did not retry"
        assert los.attempts[-1] == first_attempt, "Replay changed the staged bytes"
        los.result_status = 200
        checks = los.check_ins
        wait_for(lambda: los.check_ins > checks, 5)
        los.lose_reset_response = True
        los.revoke()
        wait_for(lambda: job["job_id"] in los.reset_calls and status()["phase"] == "idle")
        assert confirm(job, provisional["id"]).status_code == 409
        assert backend.repository.get(provisional["id"])["status"] == "cancelled"
        report(job["loan_id"], 0)
        retry = los.assign("pledge", FICTIONAL_LOANS[1])
        wait_for(lambda: status()["job_id"] == retry["job_id"])
        los.release_result.set()
        assert capture(job).status_code == 409
        result = read_capture(retry)
        assert confirm(retry, result["id"]).status_code == 200
        wait_for(lambda: retry["job_id"] in los.accepted and status()["phase"] == "idle")
        assert job["job_id"] not in los.accepted
        assert los.accepted[retry["job_id"]][0]["loan_id"] == FICTIONAL_LOANS[1]
        assert los.reset_calls.count(job["job_id"]) >= 2
    finally:
        los.release_result.set()
        station.stop()

    # Crash with a staged, confirmed result and a persisted cancellation awaiting cleanup.
    job = los.assign("pledge")
    station._poll()
    capture_to_cancel = read_capture(job)
    assert confirm(job, capture_to_cancel["id"]).status_code == 200
    station._poll()
    stage = backend._prepare_los_result(*station._result_source)
    los.revoke()
    station._mark_cancelled(job["job_id"])
    backend.los_bridge = station = bridge()
    with patch.object(station, "_request", side_effect=OSError("offline")):
        try:
            station._poll()
        except OSError:
            pass
    assert not stage.exists()
    assert backend.repository.get(capture_to_cancel["id"])["loan_packet"] is None
    station._poll()
    assert status()["phase"] == "idle" and station._terminal(job["job_id"])

    # HTTP 410 alone is terminal, including across the next restart.
    job = los.assign("pledge")
    station._poll()
    tare = read_capture(job)
    assert confirm(job, tare["id"]).status_code == 200
    los.result_status = 410
    station.start()
    try:
        wait_for(lambda: job["job_id"] in los.reset_calls and status()["phase"] == "idle")
    finally:
        station.stop()
        los.result_status = 200

    # Acceptance wins the server race. A duplicate reset cannot undo accepted evidence.
    backend.los_bridge = station = bridge()
    job = los.assign("pledge")
    station._poll()
    tare = read_capture(job)
    assert confirm(job, tare["id"]).status_code == 200
    station.start()
    try:
        wait_for(lambda: job["job_id"] in los.accepted and status()["phase"] == "idle")
        los.cancellation = {"job_id": job["job_id"]}
        checks = los.check_ins
        wait_for(lambda: los.check_ins > checks)
        assert backend.repository.get(tare["id"])["loan_packet"] == PACKET
        assert job["job_id"] not in los.reset_calls
        los.cancellation = None
    finally:
        station.stop()

    backend.los_bridge = station = bridge()
    release = los.assign("release")
    station._poll()
    with patch.object(backend.captures.packet_scanner, "scan", return_value={
        **verified_packet(), "packet_number": "90000999",
    }):
        assert not capture(release).json()["packet_number"]
    report(release["loan_id"], 1, "Release tare captured\n\nPending")
    release_capture = read_capture(release)
    report(release["loan_id"], 2, f"Pledge tare | {PACKET}", f"Release tare | {PACKET}",
           "Awaiting upload confirmation", "Release tare captured\n\n8 Dec 2026 · 12:00:31 PM",
           "Pledge tare to release tare\n\n00:00:31.000")
    assert not backend.repository.get(release_capture["id"])["loan_packet"]
    assert confirm(release, release_capture["id"]).status_code == 200
    station._poll()
    station._upload(backend._prepare_los_result(*station._result_source))
    report(release["loan_id"], 2, f"Pledge tare | {PACKET}", f"Release tare | {PACKET}")
    assert release["job_id"] in los.accepted

    # Verify multipart retains real group files, timestamps, weight and the station PDF.
    backend.los_bridge = station = bridge()
    job = los.assign("capture_jewellery", "90000103")
    station._poll()
    manifest = {"items": [{"photo": "item_1"}],
                "group_photos": [{"photo": "group_1", "captured_at": STAMP, "combined_weight_g": 6.25}],
                "station_pdf": "station_report"}
    photo = root / "group.png"
    assert cv2.imwrite(str(photo), np.full((100, 100, 3), 127, np.uint8))
    pdf = b"%PDF-test-fixture"
    folder = stage_result(station.outbox, job["job_id"], manifest, {"item_1": photo, "group_1": photo}, pdf)
    station._upload(folder)
    fields = los.accepted[job["job_id"]][1]
    assert fields["group_1"].startswith(b"\xff\xd8") and fields["station_report"] == pdf
    assert json.loads(fields["manifest"]) == manifest
    print("LOS cancellation, retries, multipart uploads and immediate pledge and release reports passed.")


def verified_packet():
    return {"status": "MATCH", "packet_number": PACKET, "barcode": PACKET,
            "printed_packet_number": PACKET, "message": "Verified fictional packet"}


def main():
    global PACKET
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-packet", help="Printed number of a fictional packet on the active station tray")
    args = parser.parse_args()
    if args.physical_packet:
        PACKET = args.physical_packet
    los = TestLOS()
    try:
        with tempfile.TemporaryDirectory(prefix="station-cancellation-") as tmp, ExitStack() as stack:
            root = Path(tmp)
            token = root / "station.token"
            token.write_text("fictional-station-token")
            stack.enter_context(patch.dict(os.environ, {
                "EMBSYS_LOS_TOKEN_FILE": str(token), "EMBSYS_LOS_STATION_ID": "TEST-STATION",
                "EMBSYS_LOS_URL": f"http://127.0.0.1:{los.server.server_port}",
            }))
            settings = config.SettingsStore(root / "settings.json")
            with patch.multiple(config, DATABASE_PATH=root / "app.db", SESSIONS_DIR=root / "sessions"), patch.object(
                config, "SettingsStore", return_value=settings
            ):
                from backend.app import main as backend
            if args.physical_packet:
                backend.captures._capture_inputs = live_inputs
            else:
                frame = np.full((360, 640, 3), 128, np.uint8)
                backend.captures._capture_inputs = lambda _: (frame, {}, {
                    "unit": "g", "weight_g": 6.25, "age_ms": 0, "connected": True,
                    "frame_captured_at": RELEASE_STAMP if los.job and los.job["operation"] == "release" else STAMP,
                })
                backend.captures.packet_scanner.scan = lambda frame, **kwargs: verified_packet()
            verify(backend, los, root, bool(args.physical_packet))
    finally:
        los.close()


if __name__ == "__main__":
    main()
