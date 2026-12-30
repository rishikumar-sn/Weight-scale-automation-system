"""Exercise session evidence, capture sequencing and idle AVI publication."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from time import monotonic, sleep
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from backend.app.analysis.live_models import Detection
from backend.app.core.config import SettingsStore
from backend.app.hardware.live_detection import LiveDetection
from backend.app.hardware.recording import CaptureRecording
from backend.app.hardware.scale import ScaleService
from backend.app.hardware.video_compression import encode_video, _verify
from backend.app.services.analysis_service import AnalysisService
from backend.app.services.capture_service import CaptureService
from backend.app.services.capture_session import baseline_details, inspect_testbed
from backend.app.services.compression_service import ArtifactCompressionService
from backend.app.storage.repository import CaptureRepository


class SessionTests(TestCase):
    def setUp(self):
        directory = self.enter_temp_directory()
        self.repository = CaptureRepository(directory / "app.db", directory / "sessions")
        self.compression = ArtifactCompressionService(self.repository)
        self.addCleanup(self.compression.shutdown)

    def enter_temp_directory(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return Path(directory.name)

    def test_baseline_weight_and_tare_evidence(self):
        initial = dict(weight_g=1.268, model="accet_cg1003l", reading_id=10, connection_id=2,
                       captured_at="2026-12-16T12:00:00+05:30")
        final = dict(model="accet_cg1003l", connection_id=2, reading_id=14, zero_reading_id=11,
                     weight_mode="net", stable=True)
        checked = baseline_details(initial, final, True)
        self.assertEqual(checked["weight_g"], 1.268)
        self.assertTrue(checked["tare_verified"])
        self.assertTrue(checked["zero_reading_before_capture"])
        self.assertFalse(baseline_details(initial, {**final, "weight_mode": "gross"}, True)["tare_verified"])
        reconnected = baseline_details(initial, {**final, "connection_id": 3}, True)
        self.assertFalse(reconnected["tare_verified"])
        self.assertFalse(reconnected["zero_reading_before_capture"])
        self.assertTrue(baseline_details({**initial, "weight_g": 0.0}, final, True)["zero_at_start"])

    def test_continuous_scale_readings_are_published_without_button_events(self):
        packets = {
            "embsys_wm": b"1.234 g\n",
            "essae_jx500": b"123 ms WEIGHT = 1.234 g\n",
            "accet_cg1003l": b"ST,GS,+1.234 g\n",
        }
        for model, packet in packets.items():
            with self.subTest(model=model):
                scale = ScaleService(lambda: {"scale": {"model": model}})
                scale._model = model
                scale._port_open = True
                events = []

                def receive(reading):
                    events.append(reading)
                    scale._stop.set()

                scale.on_reading = receive
                scale._read_connection(SimpleNamespace(in_waiting=len(packet), read=lambda _: packet), "TEST")
                self.assertEqual(len(events), 1)
                self.assertEqual(events[0]["weight_g"], 1.234)
                self.assertEqual(scale._capture_event_id, 1 if model == "accet_cg1003l" else 0)

    def test_weight_recording_trigger_ignores_tolerance_and_aczet(self):
        frame = np.full((120, 160, 3), 230, dtype=np.uint8)
        camera = SimpleNamespace(snapshot_frame=lambda: (frame, {
            "rotation": 0, "resolution": [160, 120], "captured_at": "2026-12-18T12:00:00+05:30",
        }), live_detection=LiveDetection(), recording=CaptureRecording())
        reading = dict(unit="g", connected=True, weight_g=1.234, model="embsys_wm", reading_id=1, connection_id=1)
        scale = SimpleNamespace(snapshot=lambda: dict(reading))
        service = CaptureService(camera, scale, SimpleNamespace(get=lambda: {}), self.repository)
        self.addCleanup(service.session.cancel)

        for model, changed in (("embsys_wm", 1.245), ("essae_jx500", 1.223), ("accet_cg1003l", 1.245)):
            with self.subTest(model=model):
                reading.update(model=model)
                service.session.start()
                with patch.object(camera.recording, "start", wraps=camera.recording.start) as record:
                    for value in (1.233, 1.239, 1.224, 1.244):
                        scale.on_reading({**reading, "weight_g": value, "reading_id": 2})
                    scale.on_reading({**reading, "weight_g": changed})
                    scale.on_reading({**reading, "weight_g": changed, "reading_id": 2, "connection_id": 2})
                    scale.on_reading({**reading, "weight_g": changed, "reading_id": 2, "unit": "ct"})
                    self.assertFalse(camera.recording.status()[0])
                    scale.on_reading({**reading, "weight_g": changed, "reading_id": 3})
                    if model == "accet_cg1003l":
                        self.assertFalse(camera.recording.status()[0])
                        camera.live_detection.trigger_recording(frame, monotonic(), "hand")
                        self.assertEqual(service.session.status()["recording_trigger"], "hand")
                    else:
                        self.assertTrue(camera.recording.status()[0])
                        self.assertEqual(service.session.status()["recording_trigger"], "weight")
                        self.assertFalse(camera.live_detection.trigger_recording(frame, monotonic(), "hand"))
                    scale.on_reading({**reading, "weight_g": 5.0, "reading_id": 4})
                    service.session.ensure_recording(service.session._current, frame, reading)
                    self.assertEqual(record.call_count, 1)
                service.session.cancel()

    def test_simultaneous_hand_and_weight_triggers_share_one_recording(self):
        frame = np.full((120, 160, 3), 230, dtype=np.uint8)
        camera = SimpleNamespace(snapshot_frame=lambda: (frame, {
            "rotation": 0, "resolution": [160, 120], "captured_at": "2026-12-18T12:00:00+05:30",
        }), live_detection=LiveDetection(), recording=CaptureRecording())
        reading = dict(unit="g", connected=True, weight_g=0.0, model="embsys_wm", reading_id=1)
        scale = SimpleNamespace(snapshot=lambda: dict(reading))
        service = CaptureService(camera, scale, SimpleNamespace(get=lambda: {}), self.repository)
        self.addCleanup(service.session.cancel)
        service.session.start()
        barrier = Barrier(2)

        def hand():
            barrier.wait(timeout=2)
            camera.live_detection.trigger_recording(frame, monotonic(), "hand")

        def weight():
            barrier.wait(timeout=2)
            scale.on_reading({**reading, "weight_g": .011, "reading_id": 2})

        with patch.object(camera.recording, "start", wraps=camera.recording.start) as record, ThreadPoolExecutor(2) as executor:
            futures = [executor.submit(hand), executor.submit(weight)]
            for future in futures:
                future.result(timeout=3)
            self.assertEqual(record.call_count, 1)
            self.assertTrue(camera.recording.status()[0])
            self.assertIn(service.session.status()["recording_trigger"], {"hand", "weight"})

    def test_baseline_foreground_check(self):
        gradient = np.linspace(160, 210, 600, dtype=np.uint8)
        frame = np.broadcast_to(gradient[:, None, None], (600, 800, 3)).copy()
        bed = np.zeros(frame.shape[:2], dtype=np.uint8)
        bed[40:560, 60:740] = 1
        cv2.rectangle(frame, (60, 40), (739, 53), (65, 65, 65), -1)
        cv2.circle(bed, (130, 480), 33, 0, -1)
        cv2.circle(frame, (130, 480), 33, (15, 35, 80), -1)
        tag_roi = dict(x=130, y=120, w=50, h=50)
        cv2.rectangle(frame, (130, 120), (179, 169), (10, 10, 10), -1)
        with patch("backend.app.services.capture_session.ForeignObjectDetector") as model:
            detector = model.return_value
            detector.detect.return_value = {}
            self.assertTrue(inspect_testbed(frame, bed, tag_roi, {}, detector=detector)["testbed_clear"])
            usable = detector.detect.call_args.args[1]
            self.assertFalse(usable[480, 130])  # Circular hole
            self.assertFalse(usable[145, 155])  # AprilTag
            self.assertFalse(usable[48, 400])   # Rim shadow
            self.assertTrue(usable[300, 400])

            cv2.rectangle(frame, (310, 260), (375, 320), (18, 44, 80), -1)
            self.assertIsNone(inspect_testbed(frame, bed, tag_roi, {}, detector=detector)["testbed_clear"])
            detector.detect.return_value = {"jewellery_instances": [
                {"label": "jewellery", "testbed_pixels": 3000, "mask_pixels": 3000},
            ]}
            self.assertEqual(inspect_testbed(frame, bed, tag_roi, {}, detector=detector),
                             {"testbed_clear": False, "detected_objects": ["jewellery"]})

            detector.detect.return_value = {"detections": [
                {"label": "paper", "testbed_pixels": 2000, "mask_pixels": 2000},
                {"label": "foreign_obj", "testbed_pixels": 500, "mask_pixels": 3000},
            ]}
            self.assertEqual(inspect_testbed(frame, bed, tag_roi, {}, detector=detector),
                             {"testbed_clear": False, "detected_objects": ["paper"]})

    def test_foreign_object_requires_a_continuous_hand_free_detection(self):
        detector = LiveDetection()
        tray = (0, 0, 100, 100)
        box = (20, 20, 50, 50)
        contour = np.array([[20, 20], [50, 20], [50, 50], [20, 50]])
        foreign = Detection(box, "foreign_obj", .9, (contour,))
        unverified = Detection(box, "unverified object", .9, (contour,))
        coin = Detection(box, "coin", .9, (contour,))
        outside = Detection((110, 20, 140, 50), "foreign_obj", .9, (contour,))
        for step in range(6):
            detector._record_object_results([unverified, coin, outside], step * .5, tray)
        self.assertTrue(detector.counts()["foreign_check_available"])
        self.assertEqual(detector.counts()["foreign_objects"], 0)

        for stamp in (3, 3.5, 4, 4.5, 5):
            detector._record_object_results([foreign], stamp, tray)
        self.assertEqual(detector.counts()["foreign_objects"], 0)
        frame = np.zeros((100, 100, 3), np.uint8)
        with detector._ready:
            detector._check_hand_free_frame([[(.5, .5)] * 21], 0, 5.2, frame, 0)
            detector._check_hand_free_frame([], 0, 5.3, frame, 0)
            self.assertIsNone(detector._pending)
            detector._check_hand_free_frame([], 0, 5.8, frame, 0)
            self.assertIsNotNone(detector._pending)

        detector._record_object_results([foreign], 6, tray)
        detector._record_object_results([], 6.5, tray)
        for stamp in (7, 7.5, 8, 8.5, 9):
            detector._record_object_results([foreign], stamp, tray)
        self.assertEqual(detector.counts()["foreign_objects"], 0)
        detector._record_object_results([foreign], 9.5, tray)
        detector._record_object_results([foreign], 10, tray)
        self.assertEqual(detector.counts()["foreign_objects"], 1)

    def test_essae_platform_excludes_the_circle_but_keeps_an_adjacent_object(self):
        detector = LiveDetection()
        platform = np.ones((100, 100), dtype=np.uint8)
        cv2.circle(platform, (20, 75), 12, 0, -1)
        circle = np.array([[15, 70], [25, 70], [25, 80], [15, 80]], dtype=np.int32)
        neighbour = circle + np.array([15, 0], dtype=np.int32)
        detections = [
            Detection((15, 70, 25, 80), "foreign_obj", .9, (circle,)),
            Detection((30, 70, 40, 80), "foreign_obj", .9, (neighbour,)),
        ]
        for step in range(6):
            detector._record_object_results(detections, step * .5, (0, 0, 100, 100), platform)

        self.assertTrue(detector.counts()["foreign_check_available"])
        self.assertEqual(detector.counts()["foreign_objects"], 1)
        self.assertEqual(
            [track.box for track in detector._object_tracks["foreign_objects"] if track.counted],
            [detections[1].box],
        )

    def test_short_foreign_confirmation_requires_stable_high_confidence_on_bed(self):
        platform = np.ones((100, 100), dtype=np.uint8)
        cv2.circle(platform, (20, 75), 12, 0, -1)
        box = (40, 30, 65, 45)
        contour = np.array([[40, 30], [65, 30], [65, 45], [40, 45]], dtype=np.int32)
        strong = Detection(box, "foreign_obj", .8, (contour,))
        regular = Detection(box, "foreign_obj", .5, (contour,))
        hole = Detection((10, 65, 30, 85), "foreign_obj", .95,
                         (contour - [30, -35],))
        moved = Detection((70, 10, 95, 25), "foreign_obj", .85,
                          (contour + [30, -20],))
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        def review(windows, *, already_confirmed=False):
            detector = LiveDetection()
            predictions = {}
            detector._model = SimpleNamespace(predict=lambda image, stamp, rotation: predictions[stamp])
            detector.observe_testbed(platform_mask=lambda _: platform)
            with detector._ready:
                for index, window in enumerate(windows):
                    start = index * 3
                    detector._check_hand_free_frame([], 0, start, frame, 0)
                    for step, item in enumerate(window, 1):
                        stamp = start + step * .5
                        predictions[stamp] = [item]
                        detector._check_hand_free_frame([], 0, stamp, frame, 0)
                    detector._check_hand_free_frame([[(.5, .5)] * 21], 0, start + 2, frame, 0)
                if already_confirmed:
                    for stamp in range(6):
                        detector._record_object_results([regular], stamp * .5, (0, 0, 100, 100), platform)
            return detector.finish()

        negatives = [[strong, moved, strong], [hole] * 3, [regular] * 3, [strong] * 2]
        self.assertEqual(review(negatives)["foreign_objects"], 0)
        result = review([[strong] * 3, [strong] * 3])
        self.assertEqual(result["foreign_objects"], 1)
        self.assertTrue(result["foreign_check_available"])
        self.assertEqual(review([[strong] * 3], already_confirmed=True)["foreign_objects"], 1)

    def test_direct_recapture_records_until_confirmation_is_accepted(self):
        frame = np.full((120, 160, 3), 230, dtype=np.uint8)
        camera_info = dict(rotation=0, resolution=[160, 120], captured_at="2026-12-16T12:00:00+05:30")
        camera = SimpleNamespace(snapshot_frame=lambda: (frame, camera_info),
                                 live_detection=LiveDetection(), recording=CaptureRecording())
        reading = dict(unit="g", connected=True, age_ms=0, model="embsys_wm", weight_g=0.0, reading_id=1)
        scale = SimpleNamespace(snapshot=lambda: dict(reading))
        service = CaptureService(camera, scale, SimpleNamespace(get=lambda: {}),
                                 self.repository, self.compression)
        analysis = AnalysisService(self.repository, self.compression)
        self.addCleanup(service.session.cancel)
        self.addCleanup(analysis.shutdown)

        def review_state(capture_id, captured_at):
            (self.repository.session_dir(capture_id) / "capture").mkdir(parents=True)
            return self.repository.save({
                "id": capture_id, "captured_at": captured_at, "status": "awaiting_confirmation",
                "paths": {}, "settings_snapshot": {"models": {"bangle_placement": False}},
                "classification": {"items": [{"index": 1, "predicted_label": "Chain / Necklace"}]},
            })

        confirm = {"finalize_recording": service.finish_review_recording}
        session_id = service.session.start()["id"]
        self.assertFalse(camera.recording.status()[0])
        reading.update(weight_g=5.0, reading_id=2)
        with patch.object(service, "capture", side_effect=lambda **kwargs: review_state("first", "2026-12-16T12:00:01")):
            service.capture_in_session(session_id)
        self.assertTrue(service.session.status()["recording_paused"])
        self.assertFalse(camera.recording.status()[0])
        camera.recording.append(frame, monotonic() + 600)
        analysis.confirm_and_start("first", "Chain / Necklace", False, save_only=True, **confirm)
        self.assertFalse(camera.recording.status()[0])
        for reading_id, weight in ((3, 5.010), (4, 4.990)):
            reading.update(weight_g=weight, reading_id=reading_id)
            service.session.on_weight_reading(reading)
            self.assertFalse(camera.recording.status()[0])
        reading.update(weight_g=4.989, reading_id=5)
        service.session.on_weight_reading(reading)
        self.assertTrue(camera.recording.status()[0])

        with patch.object(service, "capture", side_effect=RuntimeError("Tag missing")):
            with self.assertRaisesRegex(RuntimeError, "Tag missing"):
                service.recapture_for_review("first")
            self.assertEqual(service.session.status()["capture_id"], "first")
            self.assertTrue(service.session.status()["recording_paused"])

        with patch.object(service, "capture", side_effect=lambda **kwargs: review_state("second", "2026-12-16T12:00:02")):
            service.recapture_for_review("first")
        self.assertEqual(service.session.status()["id"], session_id)
        self.assertEqual(service.session.status()["capture_id"], "second")
        self.assertFalse(camera.recording.status()[0])
        self.assertTrue(camera.live_detection.trigger_review_recording(frame, monotonic(), "hand"))

        with self.assertRaisesRegex(RuntimeError, "Confirm one item type"):
            analysis.confirm_and_start("second", None, False, [{"index": 2}], **confirm)
        self.assertTrue(camera.recording.status()[0])
        camera.recording.append(frame, monotonic() + .6)

        with (patch.object(analysis, "_save_classified_evidence", return_value="evidence.jpg"),
              patch.object(analysis._executor, "submit")):
            result = analysis.confirm_and_start("second", "Chain / Necklace", False, **confirm)
        self.assertEqual(result["status"], "processing")
        self.assertFalse(camera.recording.status()[0])
        self.assertIsNone(service.session.status())
        self.assertNotIn("video", self.repository.get("first")["paths"])
        video = Path(self.repository.get("second")["paths"]["video"])
        clip = cv2.VideoCapture(str(video.with_name("video.raw.avi")))
        try:
            self.assertEqual(int(clip.get(cv2.CAP_PROP_FRAME_COUNT)), 5)
            self.assertEqual(result["live_detections"]["review_resumes"], ["weight", "hand"])
        finally:
            clip.release()

    def test_loan_video_skips_idle_frames_before_capture_and_during_review(self):
        empty = np.full((120, 160, 3), 220, dtype=np.uint8)
        occupied = empty.copy()
        occupied[40:80, 60:100] = 30
        camera_info = dict(rotation=0, resolution=[160, 120], captured_at="2026-12-16T12:00:00+05:30")
        camera = SimpleNamespace(snapshot_frame=lambda: (empty, camera_info),
                                 live_detection=LiveDetection(), recording=CaptureRecording())
        reading = dict(unit="g", connected=True, model="embsys_wm", weight_g=0, reading_id=1)
        service = CaptureService(camera, SimpleNamespace(snapshot=lambda: reading),
                                 SimpleNamespace(get=lambda: {}), self.repository, self.compression)
        self.addCleanup(service.session.cancel)
        armed = service.arm_for_loan(42)
        session = service.session.claim(armed["id"], camera_info, reading)
        stamp = monotonic()
        self.assertTrue(camera.live_detection.trigger_recording(empty, stamp, "hand"))
        camera.recording.append(empty, stamp + 4)
        self.assertFalse(camera.recording.status()[0])
        camera.recording.append(occupied, stamp + 20)
        self.assertTrue(camera.recording.status()[0])
        camera.recording.append(occupied, stamp + 24)
        self.assertFalse(camera.recording.status()[0])

        with patch("backend.app.services.capture_session.monotonic", return_value=stamp + 25):
            service.session.ensure_recording(session, occupied, reading)
        service.session.pause_for_review(session, camera_info, reading)
        camera.recording.append(empty, stamp + 26)
        self.assertFalse(camera.recording.status()[0])
        self.assertTrue(camera.live_detection.trigger_review_recording(empty, stamp + 27, "hand"))
        camera.recording.append(empty, stamp + 31)
        camera.recording.append(empty, stamp + 60)
        self.assertFalse(camera.recording.status()[0])
        service.session.finish_recording(session)
        clip = cv2.VideoCapture(str(session["raw_video"]))
        try:
            self.assertEqual(int(clip.get(cv2.CAP_PROP_FRAME_COUNT)), 4)
        finally:
            clip.release()

    def test_automatic_weight_trigger_uses_increase_and_new_aczet_reading(self):
        settings = SettingsStore(self.enter_temp_directory() / "settings.json")
        settings.select_scale("accet_cg1003l")
        frame = np.full((120, 160, 3), 230, dtype=np.uint8)
        camera_info = dict(rotation=0, resolution=[160, 120], captured_at="2026-12-16T12:00:00+05:30")
        camera = SimpleNamespace(snapshot_frame=lambda: (frame, camera_info),
                                 live_detection=LiveDetection(), recording=CaptureRecording())
        reading = dict(unit="g", connected=True, age_ms=0, model="accet_cg1003l",
                       weight_g=3.0, reading_id=1, connection_id=1, stable=True)
        scale = SimpleNamespace(snapshot=lambda: dict(reading))
        service = CaptureService(camera, scale, settings, self.repository, self.compression)
        self.addCleanup(service.session.cancel)
        service.arm_for_loan(8)
        for reading_id, weight in ((2, 0.0), (3, 0.010)):
            reading.update(reading_id=reading_id, weight_g=weight)
            service.record_scale_reading(dict(reading))
            self.assertFalse(camera.recording.status()[0])
        reading.update(reading_id=4, weight_g=0.011)
        service.record_scale_reading(dict(reading))
        self.assertTrue(camera.recording.status()[0])
        self.assertEqual(service.session.status()["recording_trigger"], "weight")
        # The transmitted reading's pixels are still frozen for the normal capture.
        self.assertEqual(service._capture_inputs(4)[2]["weight_g"], 0.011)

    def test_automatic_tare_arms_without_fresh_aczet_weight(self):
        directory = self.enter_temp_directory()
        settings = SettingsStore(directory / "settings.json")
        settings.select_scale("accet_cg1003l")
        frame = np.full((120, 160, 3), 230, dtype=np.uint8)
        camera_info = dict(rotation=0, resolution=[160, 120], captured_at="2026-12-16T12:00:00+05:30")
        camera = SimpleNamespace(snapshot_frame=lambda: (frame, camera_info),
                                 live_detection=LiveDetection(), recording=CaptureRecording())
        reading = dict(unit=None, connected=True, age_ms=None, model="accet_cg1003l",
                       weight_g=None, reading_id=1, connection_id=1)
        scale = SimpleNamespace(snapshot=lambda: dict(reading))
        service = CaptureService(camera, scale, settings, self.repository, self.compression)
        self.addCleanup(service.session.cancel)
        status = service.arm_for_loan(None, operation="pledge")
        self.assertIsNotNone(status)
        self.assertIsNone(status["weight_g"])
        self.assertEqual(status["operation"], "pledge")
        self.assertFalse(camera.recording.status()[0])
        self.assertEqual(self.compression._active, 0)
        self.assertTrue(camera.live_detection.trigger_recording(frame, monotonic(), "hand"))
        reading.update(unit="g", weight_g=2.5, reading_id=2, age_ms=0, stable=True)
        service.record_scale_reading(reading)
        packet = {"status": "MATCH", "packet_number": "TARE-001", "message": "Verified"}
        with patch.object(service.packet_scanner, "scan", return_value=packet), patch.object(
            self.repository, "check_tare_packet"
        ):
            saved = service.capture_tare("pledge", 2)
        self.assertTrue(Path(saved["paths"]["before_placement"]).is_file())
        self.assertIsNone(saved["pre_placement_check"]["weight_g"])
        self.assertTrue(saved["paths"]["video"].endswith(".webm"))
        self.assertFalse(camera.recording.status()[0])
        self.assertIsNone(service.session.status())

    def test_recording_setting_cancels_armed_session_and_skips_review_recording(self):
        path = self.enter_temp_directory() / "settings.json"
        settings = SettingsStore(path)
        frame = np.full((120, 160, 3), 230, dtype=np.uint8)
        camera_info = dict(rotation=0, resolution=[160, 120], captured_at="2026-12-16T12:00:00+05:30")
        camera = SimpleNamespace(snapshot_frame=lambda: (frame, camera_info),
                                 live_detection=LiveDetection(), recording=CaptureRecording())
        reading = dict(unit="g", connected=True, age_ms=0, model="embsys_wm", weight_g=0.0, reading_id=1)
        scale = SimpleNamespace(snapshot=lambda: dict(reading))
        service = CaptureService(camera, scale, settings, self.repository, self.compression)
        self.addCleanup(service.session.cancel)

        self.assertTrue(service.recording_enabled())
        service.session.start()
        self.assertTrue(camera.live_detection.accepting())
        service.apply_recording(False)
        self.assertFalse(SettingsStore(path).get()["capture"]["record_video"])
        self.assertIsNone(service.session.status())
        self.assertFalse(camera.live_detection.accepting())
        self.assertFalse(camera.recording.status()[0])

        previous = self.repository.save({
            "id": "previous", "captured_at": "2026-12-16T12:00:00", "status": "awaiting_confirmation",
            "paths": {},
        })
        reading.update(weight_g=5.0, reading_id=2)
        with (patch.object(service, "capture", return_value=previous) as capture,
              patch.object(camera.recording, "start") as record):
            service.recapture_for_review(previous["id"])
            self.assertNotIn("session", capture.call_args.kwargs)
            record.assert_not_called()
        self.assertFalse(service.finish_review_recording(previous))
        self.assertIsNone(service.session.status())

        service.apply_recording(True)
        self.assertTrue(SettingsStore(path).get()["capture"]["record_video"])
        service.session.start()
        self.assertTrue(camera.live_detection.accepting())

    def test_capture_freezes_evidence_and_publishes_avi_after_idle(self):
        guide = dict(x=.1, y=.1, width=.8, height=.8)
        settings = {
            "scale": {"model": "embsys_wm"}, "rois": {"testbed_guide": guide},
            "apriltag": {"id": 1, "width_mm": 10, "height_mm": 10},
        }
        baseline = np.full((480, 640, 3), 245, dtype=np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        marker = cv2.aruco.generateImageMarker(dictionary, 1, 70)
        baseline[85:155, 88:158] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
        placement = baseline.copy()
        cv2.rectangle(placement, (230, 180), (420, 340), (12, 95, 182), -1)
        current = baseline
        camera = SimpleNamespace(
            snapshot_frame=lambda: (current.copy(), {
                "rotation": 0, "resolution": [640, 480], "captured_at": "2026-12-16T12:00:00+05:30",
            }),
            live_detection=LiveDetection(lambda: settings),
            recording=CaptureRecording(),
        )
        reading = dict(unit="g", connected=True, age_ms=0, model="embsys_wm",
                       weight_g=0.0, reading_id=1, connection_id=1)
        scale = SimpleNamespace(snapshot=lambda: dict(reading))
        service = CaptureService(camera, scale, SimpleNamespace(get=lambda: settings),
                                 self.repository, self.compression)
        self.addCleanup(service.session.cancel)

        mask = np.ones(baseline.shape[:2], dtype=np.uint8)
        tray = SimpleNamespace(image=placement, mask=mask, source_mask=mask,
                               processing_roi=dict(x=0, y=0, w=640, h=480),
                               source_roi=dict(x=0, y=0, w=640, h=480), confidence=1,
                               hole_validation={}, selection_validation={})
        segmenter = SimpleNamespace(model_path=Path("test.xml"), segment=lambda *args, **kwargs: tray)
        seen = Event()
        landmarks = []
        def predict_hand(*args):
            seen.set()
            return landmarks

        with (
            patch("backend.app.hardware.live_detection.HandModel") as hands,
            patch("backend.app.hardware.live_detection.LiveYolo") as objects,
            patch("backend.app.services.capture_session.ForeignObjectDetector") as baseline_detector,
            patch.object(service, "_get_testbed_segmenter", return_value=segmenter),
        ):
            hands.return_value.predict.side_effect = predict_hand
            objects.return_value.predict.return_value = []
            baseline_detector.return_value.detect.return_value = {}
            camera.live_detection.start()
            self.addCleanup(camera.live_detection.stop)
            session = service.session.start()
            camera.live_detection.submit(baseline)
            self.assertTrue(seen.wait(2))
            self.assertFalse(camera.recording.status()[0])
            landmarks = [[(.5, .5)] * 21]
            camera.live_detection.submit(placement)
            self.assertEqual(camera.live_detection.counts(finish_hands=True)["hands"], 1)
            self.assertTrue(camera.recording.status()[0])
            start = monotonic()
            noise = np.random.default_rng(7)
            for index in range(40):
                frame = noise.integers(0, 256, placement.shape, dtype=np.uint8)
                camera.recording.append(frame, start + .12 * (index + 1))
            reading.update(weight_g=4.56, reading_id=2)
            current = placement
            captured = service.capture_in_session(session["id"])
            self.assertTrue(service.session.status()["recording_paused"])
            self.assertFalse(camera.recording.status()[0])
            self.assertTrue(service.finish_review_recording(captured))
            self.repository.save(captured)
            folder = self.repository.session_dir(captured["id"]) / "capture"
            raw = folder / "video.raw.avi"
            final = folder / "video.webm"
            self.assertTrue(raw.is_file())
            self.assertFalse(final.exists())
            self.assertTrue(Path(captured["paths"]["before_placement"]).is_file())
            self.assertTrue(captured["pre_placement_check"]["testbed_clear"])
            self.assertEqual(captured["pre_placement_check"]["weight_g"], 0.0)
            self.assertEqual(captured["live_detections"]["hands"], 1)
            self.assertIsNone(service.session.status())
            self.assertEqual(self.repository.get(captured["id"])["weight_g"], 4.56)

            # A second session holds compression even after the ten-second threshold.
            next_session = service.session.start()
            sleep(10.2)
            self.assertTrue(raw.is_file())
            self.assertFalse(final.exists())
            service.session.cancel(next_session["id"])
            deadline = monotonic() + 60
            while raw.exists() and monotonic() < deadline:
                sleep(.1)
            self.assertFalse(raw.exists())
            self.assertLess(final.stat().st_size, 200_000)
            _verify(final, 4.1, 10.0)

    def test_large_video_preserves_duration_under_200_kb(self):
        folder = self.enter_temp_directory()
        raw = folder / "video.raw.avi"
        final = folder / "video.webm"
        frame_count, fps = 321, 10
        noise = np.random.default_rng(17)
        writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"MJPG"), fps, (96, 72))
        try:
            self.assertTrue(writer.isOpened())
            for _ in range(frame_count):
                writer.write(noise.integers(0, 256, (72, 96, 3), dtype=np.uint8))
        finally:
            writer.release()

        encode_video(raw, final)

        self.assertLess(final.stat().st_size, 200_000)
        _verify(final, frame_count / fps, 10.0)
