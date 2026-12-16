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
from datetime import datetime, timedelta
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
from backend.app.services.los_bridge import LOSBridge, inspection_checks, stage_result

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
        self.inspection_samples = []
        self.inspection_status = 204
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
                if status == 204:
                    return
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

    def assign(self, operation, loan=FICTIONAL_LOANS[0], *, los_loan_id=None):
        self.job = dict(job_id=str(uuid4()), loan_id=loan, station_id="TEST-STATION",
                        operation=operation, declared_piece_count=1, status="queued")
        if los_loan_id is not None:
            self.job["los_loan_id"] = los_loan_id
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
        if route == "inspection/samples":
            assert request.headers.get_content_type() == "application/json"
            report = json.loads(request.rfile.read(int(request.headers["Content-Length"])))
            assert set(report) == {"samples"} and len(report["samples"]) == 1
            sample = report["samples"][0]
            assert set(sample) == {"sampled_at", "checks"}
            assert datetime.fromisoformat(sample["sampled_at"]).utcoffset() == timedelta(0)
            self.inspection_samples.append(sample["checks"])
            return self.inspection_status, {}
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
    def default_inspection_checks():
        camera = {"connected": False, "capture_ready": False}
        scale = {"reading_at": None, "capture_trigger": "software", "connected": False, "age_ms": None}
        return inspection_checks(camera, scale)

    def bridge():
        return LOSBridge(root / "los-outbox", backend._open_los_session,
                         backend._prepare_los_result, backend._cancel_los_capture,
                         sample_checks=default_inspection_checks)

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

    def read_capture(job, expected_packet=PACKET):
        response = capture(job)
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["packet_number"] == expected_packet, data.get("packet_verification")
        return data

    def assert_report(content, evidence_count, *expected_text):
        assert content.startswith(b"%PDF-")
        assert content.count(b"/Subtype /Image") == logo_count + evidence_count
        if shutil.which("pdftotext"):
            text = subprocess.run(["pdftotext", "-", "-"], input=content, check=True,
                                  capture_output=True).stdout.decode()
            for value in expected_text:
                assert value in text, text

    def report(loan_id, evidence_count, *expected_text):
        loan = backend.repository.find_loan(loan_id)
        response = client.get(f"/api/sessions/{loan['id']}/report.pdf")
        assert response.status_code == 200
        assert_report(response.content, evidence_count, *expected_text)

    def uploaded_tare_report(job, *expected_text):
        fields = los.accepted[job["job_id"]][1]
        manifest = json.loads(fields["manifest"])
        assert manifest["photo"] == f"{job['operation']}_photo"
        assert fields[manifest["photo"]].startswith(b"\xff\xd8")
        assert manifest["station_pdf"] == "station_report"
        assert_report(fields["station_report"], len(expected_text), *expected_text)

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
        distinct_packet = "90000102"
        with patch.object(backend.captures.packet_scanner, "scan", return_value=verified_packet(distinct_packet)):
            result = read_capture(retry, distinct_packet)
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
    with patch.object(backend.captures.packet_scanner, "scan", return_value={
        **verified_packet(), "status": "BARCODE_ONLY", "printed_packet_number": None,
        "message": "Used the QR code. The printed packet number could not be read.",
    }):
        tare = read_capture(job)
    assert tare["result"]["packet"]["status"] == "BARCODE_ONLY"
    assert confirm(job, tare["id"]).status_code == 200
    station.start()
    try:
        wait_for(lambda: job["job_id"] in los.accepted and status()["phase"] == "idle")
        uploaded_tare_report(job, f"Pledge tare | {PACKET}")
        manifest = json.loads(los.accepted[job["job_id"]][1]["manifest"])
        assert manifest["packet_id"] == manifest["barcode"] == PACKET
        assert manifest["verification_result"] == "BARCODE_ONLY" and manifest["printed_packet_number"] is None
        los.cancellation = {"job_id": job["job_id"]}
        checks = los.check_ins
        wait_for(lambda: los.check_ins > checks)
        assert backend.repository.get(tare["id"])["loan_packet"] == PACKET
        assert job["job_id"] not in los.reset_calls
        los.cancellation = None
    finally:
        station.stop()

    backend.los_bridge = station = bridge()
    other_loan_id = "90000104"
    other_loan = backend.repository.open_los_loan(other_loan_id, STAMP, 1, str(uuid4()))
    backend.repository.finish_loan(other_loan["id"], STAMP)
    duplicate = los.assign("pledge", other_loan_id)
    station._poll()
    response = capture(duplicate)
    assert response.status_code == 409
    assert response.json()["detail"] == "This packet already assigned, use different packet."
    assert backend.repository.loan_captures(other_loan["id"]) == []
    los.revoke()
    station._poll()

    second_pledge = los.assign("pledge")
    station._poll()
    with patch.object(backend.captures.packet_scanner, "scan", return_value=verified_packet("90000105")):
        response = capture(second_pledge)
    assert response.status_code == 409
    assert response.json()["detail"] == "This loan already has a confirmed pledge tare."
    los.revoke()
    station._poll()

    release = los.assign("release")
    station._poll()
    with patch.object(backend.captures.packet_scanner, "scan", return_value={
        **verified_packet(), "packet_number": "90000999",
    }):
        assert not capture(release).json()["packet_number"]
    report(release["loan_id"], 1, "Release tare captured\n\nPending")
    with patch.object(backend.captures.packet_scanner, "scan", return_value={
        **verified_packet(), "status": "OCR_ONLY", "barcode": None,
        "message": "Used the printed packet number. The QR code could not be read.",
    }):
        release_capture = read_capture(release)
    assert release_capture["result"]["packet"]["status"] == "OCR_ONLY"
    report(release["loan_id"], 2, f"Pledge tare | {PACKET}", f"Release tare | {PACKET}",
           "Awaiting upload confirmation", "Release tare captured\n\n8 Dec 2026 · 12:00:31 PM",
           "Pledge tare to release tare\n\n00:00:31.000")
    assert not backend.repository.get(release_capture["id"])["loan_packet"]
    assert confirm(release, release_capture["id"]).status_code == 200
    station._poll()
    station._upload(backend._prepare_los_result(*station._result_source))
    report(release["loan_id"], 2, f"Pledge tare | {PACKET}", f"Release tare | {PACKET}")
    uploaded_tare_report(release, f"Pledge tare | {PACKET}", f"Release tare | {PACKET}")
    manifest = json.loads(los.accepted[release["job_id"]][1]["manifest"])
    assert manifest["packet_id"] == manifest["printed_packet_number"] == PACKET
    assert manifest["verification_result"] == "OCR_ONLY" and manifest["barcode"] is None

    # Verify multipart retains real group files, timestamps, weight and the station PDF.
    backend.los_bridge = station = bridge()
    job = los.assign("capture_jewellery", "90000103", los_loan_id="LOS-Branch/000103")
    station._poll()
    assignment = status()
    assert assignment["loan_id"] == job["loan_id"]
    assert assignment["los_loan_id"] == job["los_loan_id"]
    assert job["los_loan_id"] in assignment["message"]
    session = client.get(f"/api/sessions/{assignment['session_ref']}").json()
    assert session["session_id"] == job["loan_id"]
    assert session["los_loan_id"] == job["los_loan_id"]
    assert session["declared_piece_count"] == job["declared_piece_count"]
    for loan_id in (job["los_loan_id"], job["loan_id"], FICTIONAL_LOANS[0]):
        matches = client.get("/api/sessions", params={"loan_id": loan_id}).json()
        assert len(matches) == 1
        assert loan_id in (matches[0]["session_id"], matches[0]["los_loan_id"])
    assert client.get("/api/sessions", params={"loan_id": "000103"}).json() == []
    assert client.get("/api/sessions", params={"q": "000103"}).json()[0]["id"] == session["id"]
    report(job["loan_id"], 0, job["los_loan_id"])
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
    assert status()["last_uploaded"] == job["loan_id"]
    assert status()["last_uploaded_los_loan_id"] == job["los_loan_id"]
    assert status()["los_loan_id"] is None

    # A replacement job for the same loan gets its own capture session.
    revoked = los.assign("capture_jewellery", "Reassigned-001")
    station._poll()
    revoked_ref = status()["session_ref"]
    backend.repository.save({
        "id": "revoked-capture", "captured_at": STAMP, "status": "captured",
        "loan_id": revoked_ref, "loan_kind": "single",
    })
    assert client.get(f"/api/sessions/{revoked_ref}").json()["pending_capture"]["id"] == "revoked-capture"
    backend.repository.finish_loan(revoked_ref, STAMP)
    stage_result(station.outbox, revoked["job_id"], manifest, {"item_1": photo, "group_1": photo}, pdf)
    los.revoke()
    station._poll()
    assert revoked["job_id"] in los.reset_calls
    assert not (station.outbox / revoked["job_id"]).exists()
    assert client.get(f"/api/sessions/{revoked_ref}").status_code == 404
    assert backend.repository.get("revoked-capture") is not None
    replacement = los.assign("capture_jewellery", revoked["loan_id"])
    los.job["declared_piece_count"] = 2
    backend.los_bridge = station = bridge()
    station._poll()
    replacement_ref = status()["session_ref"]
    assert status()["job_id"] == replacement["job_id"] and replacement_ref != revoked_ref
    replacement_session = client.get(f"/api/sessions/{replacement_ref}").json()
    assert replacement_session["session_id"] == revoked["loan_id"]
    assert replacement_session["declared_piece_count"] == 2
    assert replacement_session["jewellery_completed_at"] is None
    assert replacement_session["pending_capture"] is None and not replacement_session["captures"]
    station._poll()
    assert status()["session_ref"] == replacement_ref

    # Recover a loan revoked before the station knew to retire jewellery sessions.
    previous_job = str(uuid4())
    previous = backend.repository.open_los_loan("Legacy-001", STAMP, 1, previous_job)
    station._marker("reset", previous_job).mkdir()
    legacy_retry = los.assign("capture_jewellery", previous["loan_id"])
    station._poll()
    assert status()["job_id"] == legacy_retry["job_id"] and status()["session_ref"] != previous["id"]
    assert client.get(f"/api/sessions/{previous['id']}").status_code == 404

    # An accepted jewellery session remains protected against a conflicting job.
    reference = backend.repository.open_los_loan("Accepted-001", STAMP, 1, str(uuid4()))
    station._marker("accepted", reference["los_job_id"]).mkdir()
    los.assign("capture_jewellery", reference["loan_id"])
    try:
        station._poll()
    except ValueError as error:
        assert "conflicts with an existing station session" in str(error)
    else:
        raise AssertionError("A completed LOS attempt was replaced without a cancellation")

    # Inspection failures retry without blocking the normal check-in and assignment loop.
    los.inspection_samples.clear()
    los.inspection_status = 503
    recovery_job = los.assign("capture_jewellery", "00001234")
    camera = {"connected": True, "capture_ready": False}
    scale = {"reading_at": None, "capture_trigger": "scale_button", "connected": True, "age_ms": None}
    station.sample_checks = lambda: inspection_checks(camera, scale)
    with patch("backend.app.services.los_bridge.INSPECTION_INTERVAL_SECONDS", 0.1):
        station.start()
        try:
            wait_for(lambda: los.inspection_samples and status()["job_id"] == recovery_job["job_id"])
            assert los.inspection_samples[0] == {"application": "ok", "camera": "warning", "scale": "waiting"}
            assert status()["loan_id"] == "00001234"
            assert status()["inspection_reported_at"] is None
            los.inspection_status = 204
            camera.update(connected=False)
            scale.update(capture_trigger="software", connected=False, age_ms=9000)
            wait_for(lambda: los.inspection_samples[-1] == {"application": "ok", "camera": "fault", "scale": "stale"})
            camera.update(connected=True, capture_ready=True)
            scale.update(reading_at=STAMP, connected=True, age_ms=0)
            wait_for(lambda: los.inspection_samples[-1] == {"application": "ok", "camera": "ok", "scale": "ok"})
            wait_for(lambda: status()["inspection_reported_at"] is not None)
        finally:
            station.stop()

    with patch.object(station, "url", ""):
        manual = backend.repository.open_loan("MANUAL-TARE", STAMP)
        tare_payload = {"session_ref": manual["id"], "mode": "pledge"}
        response = client.post("/api/tare-captures", json=tare_payload)
        assert response.status_code == 409
        assert response.json()["detail"] == "This packet already assigned, use different packet."
        with patch.object(backend.captures.packet_scanner, "scan", return_value=verified_packet("MANUAL-PACKET")):
            assert client.post("/api/tare-captures", json=tare_payload).json()["packet_number"] == "MANUAL-PACKET"
            assert client.post("/api/tare-captures", json=tare_payload).status_code == 409
            tare_payload["mode"] = "release"
            assert client.post("/api/tare-captures", json=tare_payload).json()["packet_number"] == "MANUAL-PACKET"
    print("LOS loan IDs, cancellation, retries, evidence uploads, reports and station inspection passed.")


def verified_packet(number=None):
    number = PACKET if number is None else number
    return {"status": "MATCH", "packet_number": number, "barcode": number,
            "printed_packet_number": number, "message": "Verified fictional packet"}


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
