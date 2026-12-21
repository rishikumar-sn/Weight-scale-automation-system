"""Exercise LOS capture, delayed video delivery and retry-safe PDF revisions."""
from __future__ import annotations

import json
from email import policy
from email.parser import BytesParser
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.app.core import config
from backend.app.hardware.video_compression import encode_video, merge_videos
from backend.app.services.los_station import LOSResponseError


class LOSVideoTests(TestCase):
    def test_video_after_initial_result_and_retry(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            settings = config.SettingsStore(root / "settings.json")
            with patch.multiple(config, DATABASE_PATH=root / "app.db", SESSIONS_DIR=root / "sessions"), patch.object(
                config, "SettingsStore", return_value=settings
            ), patch.dict("os.environ", {"EMBSYS_LOS_URL": ""}):
                from backend.app import main as backend

            self.addCleanup(backend.artifact_compression.shutdown)
            self.addCleanup(backend.analysis.shutdown)

            def merge_now(output, sources):
                if all(source.is_file() for source in sources):
                    output.parent.mkdir(parents=True, exist_ok=True)
                    merge_videos(sources, output)

            merge_patch = patch.object(backend.artifact_compression, "schedule_loan_video", side_effect=merge_now)
            merge_patch.start()
            self.addCleanup(merge_patch.stop)
            job_id = str(uuid4())
            stamp = "2026-12-16T12:00:00+05:30"
            job = dict(job_id=job_id, loan_id="VIDEO-DEMO", station_id="TEST", declared_piece_count=1,
                       operation="capture_jewellery", status="acknowledged")
            loan = backend.repository.open_los_loan(job["loan_id"], stamp, 1, job_id)
            bridge = backend.los_bridge
            bridge.url = "http://127.0.0.1:5000"
            bridge.station_id = "TEST"
            bridge.update(phase="capturing", enabled=True, session_ref=loan["id"], job_id=job_id,
                          operation="capture_jewellery")
            frame = np.full((240, 320, 3), 230, np.uint8)
            cv2.circle(frame, (160, 120), 35, (30, 130, 230), 10)
            reading = dict(model="embsys_wm", unit="g", connected=True, age_ms=0, reading_id=1,
                           connection_id=1, weight_g=0.0, frame_captured_at=stamp)
            camera = dict(rotation=0, resolution=[320, 240], captured_at=stamp)
            # An existing individual photo lets the normal LOS group-photo route
            # exercise recording, confirmation and report generation together.
            first = backend.repository.session_dir("first") / "capture" / "original.png"
            first.parent.mkdir(parents=True)
            cv2.imwrite(str(first), frame)
            first_raw = first.with_name("video.raw.avi")
            first_final = first.with_name("video.webm")
            writer = cv2.VideoWriter(str(first_raw), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
            self.assertTrue(writer.isOpened())
            for _ in range(5):
                writer.write(frame)
            writer.release()
            backend.repository.save(dict(id="first", loan_id=loan["id"], loan_kind="single",
                                         status="complete", captured_at=stamp, weight_g=2.5,
                                         classification={"count": 1, "confirmed_label": "Bangle"},
                                         piece_count=1, paths={"original": str(first), "evidence": str(first), "video": str(first_final)}))
            client = TestClient(backend.app)
            with patch.object(backend.camera, "snapshot_frame", return_value=(frame, camera)), patch.object(
                backend.scale, "snapshot", side_effect=lambda: reading.copy()
            ), patch.object(backend.captures, "_capture_inputs", side_effect=lambda _: (frame, camera, reading.copy())), patch.object(
                backend.captures, "prepare_for_analysis", side_effect=RuntimeError("Group marker covered")
            ), patch.object(backend.artifact_compression, "schedule_video"):
                # Assignment itself must capture the hidden baseline. The operator
                # only uses the ordinary capture button.
                backend._open_los_session(job)
                armed = backend.captures.session.status()
                self.assertEqual(armed["weight_g"], 0.0)
                self.assertEqual(armed["scope"], loan["id"])
                self.assertTrue(armed["automatic"])
                self.assertEqual(backend.artifact_compression._active, 0)
                reading.update(weight_g=0.010, reading_id=2)
                backend.captures.session.on_weight_reading(reading)
                self.assertFalse(backend.camera.recording.status()[0])
                reading.update(weight_g=0.011, reading_id=3)
                backend.captures.session.on_weight_reading(reading)
                self.assertTrue(backend.camera.recording.status()[0])
                reading.update(weight_g=2.5, reading_id=4)
                response = client.post("/api/captures", params={"session_ref": loan["id"]})
                self.assertEqual(response.status_code, 200, response.text)
                capture_id = response.json()["id"]
                self.assertFalse(backend.camera.recording.status()[0])
                backend.camera.recording.append(frame, monotonic() + 0.5)
                response = client.post(f"/api/captures/{capture_id}/confirm", json={})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertTrue(response.json()["media"]["video"])
                self.assertFalse(backend.camera.recording.status()[0])
                next_session = backend.captures.session.status()
                self.assertIsNotNone(next_session)
                self.assertIsNone(next_session["capture_id"])
                self.assertEqual(backend.artifact_compression._active, 0)
                raw = backend.repository.session_dir(capture_id) / "capture" / "video.raw.avi"
                final = raw.with_name("video.webm")
                self.assertTrue(raw.is_file())
                self.assertFalse(final.exists())
                response = client.post(f"/api/sessions/{loan['id']}/finish")
                self.assertEqual(response.status_code, 200, response.text)

            uploaded = []
            fail_video = True

            def request(route, *, body=None, headers=None):
                nonlocal fail_video
                message = BytesParser(policy=policy.default).parsebytes(
                    f"Content-Type: {headers['Content-Type']}\r\n\r\n".encode() + b"".join(body)
                )
                fields = {part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
                          for part in message.iter_parts()}
                manifest = json.loads(fields["manifest"])
                uploaded.append((route, fields))
                if route.endswith("/result"):
                    self.assertNotIn("videos", manifest)
                    self.assertEqual(set(fields), {"manifest", "station_report", "item_1", "group_1"})
                    return {"job": dict(job, status="completed")}
                self.assertEqual(route, f"jobs/{job_id}/video-result")
                revision = manifest["report_revision"]
                self.assertEqual(revision, 2)
                self.assertEqual(manifest["video_scope"], "loan")
                self.assertEqual(manifest["videos"], [{"video": "loan_video", "format": "webm", "scope": "loan",
                                                       "capture_ids": ["first", capture_id]}])
                self.assertLess(len(fields["loan_video"]), 200_000)
                self.assertEqual(set(fields), {"manifest", "station_report", "loan_video"})
                self.assertIn(f"/reports/station-jobs/{job_id}/videos/loan_video".encode(), fields["station_report"])
                self.assertNotIn(b"/videos/group_1_video", fields["station_report"])
                if fail_video:
                    fail_video = False
                    raise LOSResponseError(503)
                return {"job_id": job_id, "accepted": True, "report_revision": revision}

            with patch.object(bridge, "_request", side_effect=request):
                folder = backend._prepare_los_result(job, backend.repository.get_loan(loan["id"]))
                bridge._upload(folder)
                failures = {}
                bridge._upload_ready_videos(failures)
                self.assertEqual(len(uploaded), 1)
                # Publish the compressed video only after the initial report is accepted.
                encode_video(raw, final)
                self.assertIn("<video controls", client.get(f"/api/captures/{capture_id}/video").text)
                media = client.get(f"/api/captures/{capture_id}/video/media")
                self.assertEqual(media.headers["content-type"], "video/webm")
                self.assertEqual(media.content, final.read_bytes())
                download = client.get(f"/api/captures/{capture_id}/video/download")
                self.assertIn("capture.webm", download.headers["content-disposition"])
                bridge._upload_ready_videos(failures)
                self.assertEqual(len(uploaded), 1)  # another component clip is still pending
                encode_video(first_raw, first_final)
                bridge._upload_ready_videos(failures)
                self.assertEqual(len(uploaded), 2)
                self.assertNotEqual(uploaded[0][1]["station_report"], uploaded[1][1]["station_report"])
                failures.clear()
                bridge._upload_ready_videos(failures)
                self.assertEqual(uploaded[1], uploaded[2])
                bridge._upload_ready_videos(failures)
                self.assertTrue((bridge.outbox / f".video-accepted-{job_id}").is_dir())
                self.assertFalse((bridge.outbox / f".video-pending-{job_id}.json").exists())
                self.assertEqual(len(uploaded), 3)
                local_report = client.get(f"/api/sessions/{loan['id']}/report.pdf").content
                self.assertEqual(local_report.count(f"/api/sessions/{loan['id']}/video".encode()), 1)
                self.assertEqual(local_report.count(b"/Subtype /Image"), uploaded[0][1]["station_report"].count(b"/Subtype /Image"))
                self.assertIn("<video controls", client.get(f"/api/sessions/{loan['id']}/video").text)
                media = client.get(f"/api/sessions/{loan['id']}/video/media")
                self.assertEqual(media.content, uploaded[2][1]["loan_video"])

            capture_ids = ["first", capture_id]
            for mode in ("pledge", "release"):
                tare_job = dict(job, job_id=str(uuid4()), operation=mode)
                if mode == "release":
                    tare_job["expected_packet_number"] = "PKT-VIDEO"
                bridge.update(phase="capturing", operation=mode, job_id=tare_job["job_id"],
                              session_ref=loan["id"], expected_packet_number=tare_job.get("expected_packet_number"))
                reading.update(weight_g=0.0, reading_id=reading["reading_id"] + 1)
                with patch.object(backend.camera, "snapshot_frame", return_value=(frame, camera)), patch.object(
                    backend.scale, "snapshot", side_effect=lambda: reading.copy()
                ), patch.object(backend.captures, "_capture_inputs",
                                side_effect=lambda _: (frame, camera, reading.copy())), patch.object(
                    backend.captures.packet_scanner, "scan",
                    return_value={"status": "MATCH", "packet_number": "PKT-VIDEO", "message": "Verified",
                                  "barcode": "PKT-VIDEO", "printed_packet_number": "PKT-VIDEO"}
                ), patch.object(backend.artifact_compression, "schedule_video"):
                    backend._open_los_session(tare_job)
                    armed = backend.captures.session.status()
                    self.assertEqual(armed["operation"], mode)
                    self.assertEqual(armed["job_id"], tare_job["job_id"])
                    reading.update(weight_g=1.0, reading_id=reading["reading_id"] + 1)
                    backend.captures.session.on_weight_reading(reading)
                    response = client.post("/api/tare-captures", json={"mode": mode, "session_ref": loan["id"],
                                                                       "job_id": tare_job["job_id"]})
                    self.assertEqual(response.status_code, 200, response.text)
                    tare_id = response.json()["id"]
                    capture_ids.append(tare_id)
                    self.assertFalse(backend.camera.recording.status()[0])
                    backend.camera.recording.append(frame, monotonic() + .5)
                    response = client.post(f"/api/los/{mode}-capture/{tare_id}/confirm")
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertFalse(backend.camera.recording.status()[0])
                    self.assertIsNone(backend.captures.session.status())
                    local = client.get(f"/api/captures/{tare_id}").json()
                    self.assertTrue(local["media"]["video"])
                    tare_raw = backend.repository.session_dir(tare_id) / "capture" / "video.raw.avi"
                    tare_final = tare_raw.with_name("video.webm")
                    self.assertTrue(tare_raw.is_file())

                tare_uploaded = []

                def request_tare(route, *, body=None, headers=None):
                    message = BytesParser(policy=policy.default).parsebytes(
                        f"Content-Type: {headers['Content-Type']}\r\n\r\n".encode() + b"".join(body)
                    )
                    fields = {part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
                              for part in message.iter_parts()}
                    manifest = json.loads(fields["manifest"])
                    tare_uploaded.append((route, fields))
                    if route.endswith("/result"):
                        self.assertEqual(manifest["photo"], f"{mode}_photo")
                        self.assertNotIn("videos", manifest)
                        return {"job": dict(tare_job, status="completed")}
                    self.assertEqual(route, f"jobs/{tare_job['job_id']}/video-result")
                    self.assertEqual(manifest["report_stage"], mode)
                    self.assertEqual(manifest["video_scope"], "loan")
                    self.assertEqual(manifest["videos"], [{"video": "loan_video", "format": "webm",
                                                           "scope": "loan", "capture_ids": capture_ids}])
                    self.assertLess(len(fields["loan_video"]), 200_000)
                    self.assertEqual(manifest["report_video_refs"], [{"job_id": tare_job["job_id"], "video": "loan_video"}])
                    self.assertIn(f"/reports/station-jobs/{tare_job['job_id']}/videos/loan_video".encode(),
                                  fields["station_report"])
                    return {"job_id": tare_job["job_id"], "accepted": True, "report_revision": 2}

                with patch.object(bridge, "_request", side_effect=request_tare):
                    updated_session = backend._open_los_session(tare_job)
                    folder = backend._prepare_los_result(tare_job, updated_session)
                    bridge._upload(folder)
                    bridge._upload_ready_videos({})
                    self.assertEqual(len(tare_uploaded), 1)
                    encode_video(tare_raw, tare_final)
                    bridge._upload_ready_videos({})
                    bridge._upload_ready_videos({})
                    self.assertEqual(len(tare_uploaded), 2)
                    self.assertTrue((bridge.outbox / f".video-accepted-{tare_job['job_id']}").is_dir())
