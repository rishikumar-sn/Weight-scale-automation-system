from __future__ import annotations

import json
import logging
import shutil
import uuid
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from threading import RLock
from typing import Any

import cv2
import numpy as np

from ..analysis.vision import (
    apriltag_roi_from_detection,
    build_jewellery_mask,
    crop,
    detect_apriltag,
    marker_ignore_mask,
    roi_to_normalized,
    roi_to_pixels,
    translate_roi_to_crop,
)
from ..analysis.testbed_segmentation import TestbedSegmenter
from ..core.config import TESTBED_MODEL_PATHS
from ..domain.weights import format_captured_weight
from .capture_session import CaptureSession
from .compression_service import prioritize_capture
from .packet_scan_service import ACCEPTED_TARE_SCAN_STATUSES, PacketScanService
from .report_service import ReportService


logger = logging.getLogger(__name__)


class CaptureService:
    def __init__(self, camera, scale, settings_store, repository, artifact_finalizer=None, *, baseline_detector_factory=None) -> None:
        self.camera = camera
        self.scale = scale
        self.settings_store = settings_store
        self.repository = repository
        self.artifact_finalizer = artifact_finalizer
        self.session = CaptureSession(camera, scale, repository, artifact_finalizer,
                                      self._essae_video_platform_mask,
                                      baseline_detector_factory=baseline_detector_factory)
        self.review_lock = RLock()
        self.packet_scanner = PacketScanService(settings_store)
        self.reports = ReportService()
        self._testbed_segmenter: TestbedSegmenter | None = None
        self._testbed_lock = RLock()
        self._testbed_model = None
        self._event_lock = RLock()
        self._scale_events = OrderedDict()
        self.scale.on_reading = self.record_scale_reading

    def record_scale_reading(self, reading: dict[str, Any]) -> None:
        if reading.get("model") != "accet_cg1003l":
            self.session.on_weight_reading(reading)
            return
        # Freeze pixels in the serial reader, before UI polling or model inference.
        try:
            if reading.get("unit") != "g":
                raise RuntimeError("Change the weight scale mode to grams (g), then press the scale button again.")
            frame, camera_status = self.camera.snapshot_frame()
            reading = {**reading, "frame_captured_at": datetime.now().astimezone().isoformat(timespec="milliseconds")}
            event = (time.monotonic(), frame, camera_status, reading, None)
        except Exception as exc:
            event = (time.monotonic(), None, None, reading, str(exc))
        with self._event_lock:
            self._scale_events[reading["reading_id"]] = event
            while len(self._scale_events) > 4:
                self._scale_events.popitem(last=False)
        # ACZET does not stream weight continuously, but an automatic session
        # can react immediately to a new transmitted gram reading.
        self.session.on_weight_reading(reading)

    def _capture_inputs(self, reading_id: int | None):
        settings = self.settings_store.get()
        model = settings.get("scale", {}).get("model") if isinstance(settings, dict) else None
        if model != "accet_cg1003l":
            if reading_id is not None:
                raise RuntimeError("Scale selection changed. Capture again with the selected scale.")
            frame, camera_status = self.camera.snapshot_frame()
            return frame, camera_status, {
                **self.scale.snapshot(),
                "frame_captured_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            }
        if reading_id is None:
            raise RuntimeError("Press the ACZET scale button to capture the image and weight.")
        with self._event_lock:
            event = self._scale_events.pop(reading_id, None)
        if event is None or time.monotonic() - event[0] > 3:
            raise RuntimeError("This scale event expired or was already captured. Press the scale button again.")
        _, frame, camera_status, reading, error = event
        if error:
            raise RuntimeError(error)
        if reading.get("unit") != "g" or reading.get("weight_g") is None:
            raise RuntimeError("Change the weight scale mode to grams (g), then press the scale button again.")
        return frame, camera_status, reading

    def _get_testbed_segmenter(self, model: str | None = None) -> TestbedSegmenter:
        with self._testbed_lock:
            model = model or self.settings_store.get()["scale"].get("model", "embsys_wm")
            path = TESTBED_MODEL_PATHS[model]
            if self._testbed_segmenter is None or self._testbed_segmenter.model_path != path or self._testbed_model != model:
                # Drop the previous ONNX session before loading the other scale.
                self._testbed_segmenter = None
                self._testbed_segmenter = TestbedSegmenter(
                    path,
                    inset_px=12 if model == "essae_jx500" else 2,
                    outer_inset_ratio=0.035 if model in {"essae_jx500", "accet_cg1003l"} else 0.0,
                    exclude_circle=model == "essae_jx500",
                )
            self._testbed_model = model
            return self._testbed_segmenter

    def _essae_video_platform_mask(self, frame: np.ndarray) -> np.ndarray:
        settings = self.settings_store.get()
        height, width = frame.shape[:2]
        rois = settings["rois"]
        tag = settings["apriltag"]
        detected = detect_apriltag(
            frame, roi_to_pixels(rois.get("apriltag"), width, height), int(tag["id"]),
            float(tag["width_mm"]), float(tag["height_mm"]),
        )
        with self._testbed_lock:
            testbed = self._get_testbed_segmenter("essae_jx500").segment(
                frame, apriltag=detected,
                guide=roi_to_pixels(rois.get("testbed_guide"), width, height),
            )
        mask = testbed.source_mask.copy()
        tag_roi = apriltag_roi_from_detection(frame.shape, detected)
        mask[marker_ignore_mask(frame.shape, tag_roi) > 0] = 0
        return mask

    @prioritize_capture
    def apply_scale(self, model: str) -> dict[str, Any]:
        with self._testbed_lock:
            if model not in TESTBED_MODEL_PATHS:
                raise ValueError("Unsupported scale model")
            self._get_testbed_segmenter(model)
            with self._event_lock:
                self._scale_events.clear()
            return self.settings_store.select_scale(model)

    @staticmethod
    def _save(path: Path, image: np.ndarray) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), image):
            raise RuntimeError(f"Could not save image: {path}")
        return str(path)

    @prioritize_capture
    def refresh_apriltag_roi(self) -> dict[str, Any]:
        """Detect the configured tag in the current frame and persist its padded ROI."""
        frame, _ = self.camera.snapshot_frame()
        settings = self.settings_store.get()
        tag = settings["apriltag"]
        detected = detect_apriltag(
            frame,
            None,
            int(tag["id"]),
            float(tag["width_mm"]),
            float(tag["height_mm"]),
        )
        pixel_roi = apriltag_roi_from_detection(frame.shape, detected)
        height, width = frame.shape[:2]
        normalized_roi = roi_to_normalized(pixel_roi, width, height)
        saved = self.settings_store.update({"rois": {"apriltag": normalized_roi}})
        return {"settings": saved, "roi": normalized_roi, "detection": detected}

    @staticmethod
    def _evidence_image(
        image: np.ndarray,
        weight_text: str,
        captured_at: datetime,
        caption: str | None = None,
    ) -> np.ndarray:
        result = image.copy()
        height, width = result.shape[:2]
        timestamp_text = captured_at.strftime("%d-%m-%Y  %I:%M:%S %p")
        scale = max(0.8, min(width, height) / 900.0)
        margin = max(18, int(26 * scale))
        panel_height = max(112, int(150 * scale))
        panel_left = margin
        panel_top = height - margin - panel_height
        panel_right = width - margin
        panel_bottom = height - margin

        # A single high-contrast panel keeps the evidence visible while making
        # its two most important facts immediately readable.
        overlay = result.copy()
        cv2.rectangle(overlay, (panel_left, panel_top), (panel_right, panel_bottom), (10, 16, 25), -1)
        cv2.addWeighted(overlay, 0.93, result, 0.07, 0, result)
        accent_width = max(5, int(7 * scale))
        cv2.rectangle(result, (panel_left, panel_top), (panel_left + accent_width, panel_bottom), (45, 154, 220), -1)

        content_left = panel_left + max(18, int(26 * scale))
        label_y = panel_top + max(25, int(33 * scale))
        value_y = panel_bottom - max(18, int(23 * scale))
        divider_x = panel_left + int((panel_right - panel_left) * 0.47)
        label_scale = max(0.46, 0.52 * scale)
        weight_scale = max(1.05, 1.65 * scale)
        timestamp_scale = max(0.58, 0.76 * scale)
        label_thickness = max(1, int(2 * scale))
        value_thickness = max(2, int(3 * scale))
        gold = (83, 199, 244)

        cv2.putText(
            result, (caption or "Captured weight").upper(), (content_left, label_y),
            cv2.FONT_HERSHEY_SIMPLEX, label_scale, gold, label_thickness, cv2.LINE_AA,
        )
        cv2.putText(
            result, weight_text, (content_left, value_y), cv2.FONT_HERSHEY_SIMPLEX,
            weight_scale, (255, 255, 255), value_thickness, cv2.LINE_AA,
        )
        cv2.line(
            result, (divider_x, panel_top + int(22 * scale)),
            (divider_x, panel_bottom - int(22 * scale)), (100, 108, 118),
            max(1, int(2 * scale)), cv2.LINE_AA,
        )
        timestamp_x = divider_x + max(18, int(25 * scale))
        cv2.putText(
            result, "CAPTURED DATE & TIME", (timestamp_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX, label_scale, gold, label_thickness, cv2.LINE_AA,
        )
        cv2.putText(
            result, timestamp_text, (timestamp_x, value_y), cv2.FONT_HERSHEY_SIMPLEX,
            timestamp_scale, (255, 255, 255), value_thickness, cv2.LINE_AA,
        )
        return result

    def recording_enabled(self) -> bool:
        return self.settings_store.get().get("capture", {}).get("record_video", True)

    def apply_recording(self, enabled: bool) -> dict[str, Any]:
        with self.review_lock, self.session.lock:
            if not enabled:
                session = self.session.status()
                if session and session.get("capture_id"):
                    state = self.repository.get(session["capture_id"])
                    if state and self.finish_review_recording(state):
                        self.repository.save(state)
                self.session.cancel()
            return self.settings_store.update({"capture": {"record_video": enabled}})

    def arm_for_loan(self, loan_id: int, *, operation="capture_jewellery", job_id=None):
        """Automatically capture the session-start evidence when a loan is assigned."""
        if not self.recording_enabled():
            return None
        with self.review_lock, self.session.lock:
            current = self.session.status()
            if (current and current.get("scope") == loan_id and current.get("operation") == operation
                    and current.get("job_id") == job_id):
                return current
            if current:
                self.close_recording()
            try:
                return self.session.start(scope=loan_id, automatic=True, operation=operation, job_id=job_id)
            except Exception:
                # The camera may still be starting. The next assignment poll retries;
                # normal still-photo capture remains available.
                logger.debug("Could not arm recording for loan %s", loan_id, exc_info=True)
                return None

    @prioritize_capture
    def capture_without_baseline(self, reading_id=None, *, inputs=None, **capture_options):
        """Start a recording from the actual photo if assignment-time arming was unavailable."""
        with self.review_lock, self.session.lock:
            inputs = inputs if inputs is not None else self._capture_inputs(reading_id)
            self._jewellery_weight(inputs[2])
            try:
                session = self.session.resume_review(None, inputs[2])
                session["scope"] = capture_options.get("loan_id")
                self.session.ensure_recording(session, inputs[0], inputs[2])
                self.session.pause_for_review(session, inputs[1], inputs[2])
            except Exception:
                logger.exception("Could not start optional capture video")
                self.session.cancel()
                return self.capture(inputs=inputs, **capture_options)
            try:
                state = self.capture(inputs=inputs, session=session, **capture_options)
            except Exception:
                self.session.cancel(session["id"], finished=True)
                raise
            self.session.remember_capture(session, state["id"])
            return state

    @prioritize_capture
    def capture_in_session(self, session_id: str, reading_id: int | None = None, **capture_options) -> dict[str, Any]:
        with self.review_lock:
            with self.session.lock:
                inputs = self._capture_inputs(reading_id)
                self._jewellery_weight(inputs[2])
                current = self.session.status()
                automatic = current and current["id"] == session_id and current.get("automatic")
                try:
                    session = self.session.claim(session_id, inputs[1], inputs[2])
                except RuntimeError:
                    if not automatic:
                        raise
                    self.session.cancel(session_id, finished=True)
                    return self.capture_without_baseline(inputs=inputs, **capture_options)
            try:
                self.session.ensure_recording(session, inputs[0], inputs[2])
                self.session.pause_for_review(session, inputs[1], inputs[2])
                state = self.capture(inputs=inputs, session=session, **capture_options)
            except Exception:
                self.session.cancel(session_id, finished=True)
                raise
            self.session.remember_capture(session, state["id"])
            return state

    @prioritize_capture
    def recapture_for_review(self, capture_id: str, reading_id: int | None = None, **capture_options) -> dict[str, Any]:
        with self.review_lock:
            previous = (self.repository.get(capture_id) if capture_options.get("loan_id") is not None
                        else self.repository.latest_in_run())
            if not previous or previous["id"] != capture_id or previous["status"] not in ("captured", "awaiting_confirmation", "rejected"):
                raise RuntimeError("Open the latest capture review before recapturing.")
            inputs = self._capture_inputs(reading_id)
            frame, _, reading = inputs
            if self._jewellery_weight(reading) == 0:
                raise RuntimeError("Place the jewellery on the scale before capturing.")
            if not self.recording_enabled():
                return self.capture(inputs=inputs, **capture_options)
            session = self.session.resume_review(capture_id, reading)
            session["scope"] = capture_options.get("loan_id")
            try:
                self.session.ensure_recording(session, frame, reading)
                self.session.pause_for_review(session, inputs[1], reading)
                state = self.capture(inputs=inputs, session=session, **capture_options)
            except Exception:
                if not session.get("capture_id"):
                    self.session.cancel(session["id"])
                raise
            self.session.remember_capture(session, state["id"])
            return state

    def finish_review_recording(self, state: dict[str, Any]) -> bool:
        with self.session.lock:
            session = self.session.review_for(state["id"])
            if session is None:
                return False
            try:
                if "live_detections" not in session:
                    self.session.finish_recording(session)
                if ("frame" in session and "pre_placement_check" not in state
                        and state.get("weight") and state.get("settings_snapshot")):
                    try:
                        self.session.attach_baseline(state, session, None, state["weight"], None,
                                                     state["settings_snapshot"])
                    except Exception:
                        logger.exception("Could not attach pre-placement evidence for %s", state["id"])
                self.session.attach_recording(state, session)
                if self.artifact_finalizer and state["paths"].get("video"):
                    raw = Path(state["paths"]["video"]).with_name("video.raw.avi")
                    self.artifact_finalizer.schedule_video(raw)
            except Exception:
                logger.exception("Could not save optional video evidence for %s", state["id"])
                state.setdefault("live_detections", {})["recording_error"] = "Video evidence could not be finalized."
            finally:
                self.session.cancel(session["id"])
            return True

    def close_recording(self, scope=None):
        with self.review_lock, self.session.lock:
            current = self.session.status()
            if not current or (scope is not None and current.get("scope") != scope):
                return
            if current.get("capture_id"):
                state = self.repository.get(current["capture_id"])
                if state and self.finish_review_recording(state):
                    self.repository.save(state)
            self.session.cancel(current["id"])

    @staticmethod
    def _jewellery_weight(scale_snapshot):
        if scale_snapshot.get("model") != "accet_cg1003l" and scale_snapshot.get("unit") not in (None, "g"):
            raise RuntimeError("ct capture is not allowed. Switch the scale to grams (g) and try again.")
        weight = scale_snapshot.get("weight_g")
        reading_age_ms = scale_snapshot.get("age_ms")
        if (weight is None or reading_age_ms is None or float(reading_age_ms) > 3000
                or not scale_snapshot.get("connected")):
            raise RuntimeError(
                "A current scale reading is not available. Check the USB scale and try again."
            )
        return weight

    @prioritize_capture
    def capture(self, reading_id: int | None = None, *, loan_id: int | None = None,
                loan_kind: str | None = None, replaces: str | None = None,
                defer_preparation: bool = False, inputs=None, session=None) -> dict[str, Any]:
        frame, camera_snapshot, scale_snapshot = inputs if inputs is not None else self._capture_inputs(reading_id)
        captured_at = scale_snapshot.get("frame_captured_at")
        now = datetime.fromisoformat(captured_at) if captured_at else datetime.now().astimezone()
        if scale_snapshot.get("model") != "accet_cg1003l" and scale_snapshot.get("unit") not in (None, "g"):
            raise RuntimeError("ct capture is not allowed. Switch the scale to grams (g) and try again.")
        weight = scale_snapshot.get("weight_g")
        reading_age_ms = scale_snapshot.get("age_ms")
        if (
            weight is None
            or reading_age_ms is None
            or float(reading_age_ms) > 3000
            or not scale_snapshot.get("connected")
        ):
            raise RuntimeError(
                "A current scale reading is not available. Check the USB scale and try again."
            )
        capture_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        session_dir = self.repository.session_dir(capture_id)
        source_dir = session_dir / "capture"
        source_dir.mkdir(parents=True, exist_ok=True)
        settings = self.settings_store.get()
        weight_text = format_captured_weight({
            "weight_g": weight, "weight": scale_snapshot, "settings_snapshot": settings,
        })
        paths = {
            "original": self._save(source_dir / "original.png", frame),
            "evidence": self._save(source_dir / "evidence.jpg", self._evidence_image(frame, weight_text, now)),
        }
        state: dict[str, Any] = {
            "id": capture_id,
            "status": "captured",
            "captured_at": now.isoformat(timespec="milliseconds"),
            "updated_at": now.isoformat(timespec="milliseconds"),
            "weight_g": weight,
            "weight": scale_snapshot,
            "camera": camera_snapshot,
            "settings_snapshot": settings,
            "paths": paths,
            "classification": {},
            "route": {},
            "result": {},
            "job": {
                "status": "idle",
                "stage": "",
                "message": "",
                "percent": 0,
                "seconds_remaining": 0,
                "error": None,
            },
        }
        if loan_id is not None:
            state.update(loan_id=loan_id, loan_kind=loan_kind)
            if replaces:
                state["loan_replaces"] = replaces
        if not defer_preparation:
            self._prepare(state, frame, session=session)
        return self.repository.save(state)

    @prioritize_capture
    def prepare_for_analysis(self, state: dict[str, Any]) -> None:
        if (state.get("paths") or {}).get("working"):
            return
        frame = cv2.imread(state["paths"]["original"])
        if frame is None:
            raise RuntimeError("The captured photo is unavailable. Please recapture.")
        with self.session.lock:
            self._prepare(state, frame, session=self.session.review_for(state["id"]))
        self.repository.save(state)

    def _prepare(self, state: dict[str, Any], frame: np.ndarray, *, session=None) -> None:
        source_dir = Path(state["paths"]["original"]).parent
        settings = state["settings_snapshot"]
        height, width = frame.shape[:2]
        apriltag_roi = roi_to_pixels(settings["rois"].get("apriltag"), width, height)
        tag = settings["apriltag"]
        detected = detect_apriltag(
            frame, apriltag_roi, int(tag["id"]),
            float(tag["width_mm"]), float(tag["height_mm"]),
        )
        calibration = {"available": True, **detected}
        effective_apriltag_roi = apriltag_roi_from_detection(frame.shape, detected)
        with self._testbed_lock:
            segmenter = self._get_testbed_segmenter(settings["scale"]["model"])
            testbed = segmenter.segment(
                frame, apriltag=detected,
                guide=roi_to_pixels(settings["rois"].get("testbed_guide"), width, height),
            )
            testbed_model_path = segmenter.model_path
            del segmenter
        processing = testbed.image
        processing_roi = testbed.processing_roi
        working_tag_roi = translate_roi_to_crop(
            effective_apriltag_roi, processing_roi, processing.shape[1], processing.shape[0]
        )
        ignore_mask = marker_ignore_mask(processing.shape, working_tag_roi)
        clean_processing = processing.copy()
        clean_processing[ignore_mask > 0] = 255
        # Treat everything outside the segmented platform as an erase region.
        # build_jewellery_mask expands erase regions slightly, which prevents
        # the polygon-to-white transition from becoming a false jewellery item.
        analysis_ignore_mask = cv2.bitwise_or(
            ignore_mask, np.where(testbed.mask > 0, 0, 255).astype(np.uint8)
        )
        prepared, jewellery_mask = build_jewellery_mask(
            clean_processing, analysis_ignore_mask
        )
        jewellery_mask = cv2.bitwise_and(
            jewellery_mask.astype(np.uint8), testbed.mask.astype(np.uint8)
        )
        prepared[testbed.mask == 0] = 255
        prepared[jewellery_mask == 0] = 255
        state["paths"].update({
            "working": self._save(source_dir / "working.png", clean_processing),
            "prepared": self._save(source_dir / "prepared.png", prepared),
            "mask": self._save(source_dir / "mask.png", jewellery_mask * 255),
            "testbed_mask": self._save(source_dir / "testbed_mask.png", testbed.mask * 255),
            "testbed_source_mask": self._save(
                source_dir / "testbed_source_mask.png", testbed.source_mask * 255
            ),
        })
        state.update({
            "rois": {
                "processing": processing_roi,
                "testbed_source": testbed.source_roi,
                "apriltag": effective_apriltag_roi,
                "configured_apriltag": apriltag_roi,
                "working_apriltag": working_tag_roi,
            },
            "testbed": {
                "model": str(testbed_model_path),
                "confidence": testbed.confidence,
                "hole_validation": testbed.hole_validation,
                "selection_validation": testbed.selection_validation,
                "masking": "polygon_with_white_square_padding",
            },
            "calibration": calibration,
        })
        if session is not None and "frame" in session:
            self.session.attach_baseline(state, session, testbed, state["weight"], effective_apriltag_roi, settings)

    def _begin_tare_recording(self, mode, loan_id, job_id, inputs):
        if not self.recording_enabled():
            return None
        frame, camera, reading = inputs
        if reading.get("model") is None or reading.get("reading_id") is None:
            return None
        with self.review_lock, self.session.lock:
            current = self.session.status()
            if current and (current.get("scope"), current.get("operation"), current.get("job_id")) != (
                loan_id, mode, job_id,
            ):
                return None
            if current and current.get("capture_id"):
                previous = self.repository.get(current["capture_id"])
                if previous and self.finish_review_recording(previous):
                    self.repository.save(previous)
                current = None
            try:
                session = (self.session.claim(current["id"], camera, reading, finishing=False)
                           if current else None)
            except RuntimeError:
                self.session.cancel(current["id"], finished=True)
                session = None
            if session is None:
                session = self.session.resume_review(None, reading)
                session.update(scope=loan_id, operation=mode, job_id=job_id)
            try:
                self.session.ensure_recording(session, frame, reading)
                self.session.pause_for_review(session, camera, reading)
                return session
            except Exception:
                logger.exception("Could not start optional tare video")
                self.session.cancel(session["id"], finished=True)
                return None

    def attach_tare_review(self, state, recording, *, finalize=False):
        if recording is None:
            return
        with self.review_lock, self.session.lock:
            self.session.remember_capture(recording, state["id"])
            if finalize:
                self.finish_review_recording(state)

    @prioritize_capture
    def capture_tare(self, mode: str, reading_id: int | None = None, *,
                     loan_id: int | None = None, expected_packet: str | None = None,
                     los_tare_job_id: str | None = None, check_active=None,
                     save_capture=None) -> dict[str, Any]:
        inputs = self._capture_inputs(reading_id)
        self._jewellery_weight(inputs[2])
        if check_active:
            check_active()
        try:
            recording = self._begin_tare_recording(mode, loan_id, los_tare_job_id, inputs)
        except Exception:
            logger.exception("Could not prepare optional tare recording")
            recording = None
        try:
            return self._capture_tare(
                mode, inputs, loan_id=loan_id, expected_packet=expected_packet,
                los_tare_job_id=los_tare_job_id, check_active=check_active,
                save_capture=save_capture, recording=recording,
            )
        except Exception:
            if recording is not None:
                self.session.cancel(recording["id"], finished=True)
            raise

    def _capture_tare(self, mode: str, inputs, *,
                     loan_id: int | None = None, expected_packet: str | None = None,
                     los_tare_job_id: str | None = None, check_active=None,
                     save_capture=None, recording=None) -> dict[str, Any]:
        """Save a packet tare image and scale reading without requiring an AprilTag."""
        if mode not in {"pledge", "release"}:
            raise ValueError("Tare mode must be pledge or release")

        frame, camera_snapshot, scale_snapshot = inputs
        captured_at = scale_snapshot.get("frame_captured_at")
        now = datetime.fromisoformat(captured_at) if captured_at else datetime.now().astimezone()
        if scale_snapshot.get("model") != "accet_cg1003l" and scale_snapshot.get("unit") not in (None, "g"):
            raise RuntimeError("ct capture is not allowed. Switch the scale to grams (g) and try again.")
        weight = scale_snapshot.get("weight_g")
        reading_age_ms = scale_snapshot.get("age_ms")
        if (
            weight is None
            or reading_age_ms is None
            or float(reading_age_ms) > 3000
            or not scale_snapshot.get("connected")
        ):
            raise RuntimeError(
                "A current scale reading is not available. Check the USB scale and try again."
            )

        if check_active:
            packet = self.packet_scanner.scan(frame, check_active=check_active)
            check_active()
        else:
            packet = self.packet_scanner.scan(frame)
        capture_id = f"tare_{mode}_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        source_dir = self.repository.session_dir(capture_id) / "capture"
        state: dict[str, Any] = {
            "id": capture_id,
            "capture_type": "tare",
            "tare_mode": mode,
            "status": "complete",
            "captured_at": now.isoformat(timespec="milliseconds"),
            "updated_at": now.isoformat(timespec="milliseconds"),
            "weight_g": float(weight),
            "weight": scale_snapshot,
            "camera": camera_snapshot,
            "settings_snapshot": self.settings_store.get(),
            "paths": {},
            "classification": {},
            "route": {},
            "result": {"tare_mode": mode, "packet": packet},
            "job": {
                "status": "complete",
                "stage": "Complete",
                "message": f"{mode.title()} tare captured. {packet['message']}",
                "percent": 100,
                "seconds_remaining": 0,
                "error": None,
            },
        }
        if loan_id is not None:
            number = packet["packet_number"]
            if not number:
                verification = packet["message"]
            elif expected_packet is not None and number != expected_packet:
                verification = f"Packet {number} differs from pledge packet {expected_packet}. Scan the pledge packet."
                number = None
            elif packet["status"] not in ACCEPTED_TARE_SCAN_STATUSES:
                verification = "The scanned code and printed packet ID differ. Recapture the packet."
                number = None
            else:
                self.repository.check_tare_packet(loan_id, mode, number)
                verification = packet["message"]
            state.update(loan_id=loan_id, loan_kind=mode, loan_packet=number, loan_verification=verification)
            if los_tare_job_id is not None:
                state.update(
                    los_tare_job_id=los_tare_job_id,
                    los_verified_packet=number,
                    loan_packet=None,
                )
        state["paths"]["original"] = self._save(source_dir / "original.png", frame)
        evidence_path = source_dir / "evidence.png"
        self.reports.generate_tare_result_image(state).save(evidence_path)
        state["paths"]["evidence"] = str(evidence_path)
        try:
            if save_capture:
                save_capture(state, recording)
            else:
                self.attach_tare_review(state, recording, finalize=True)
                self.repository.save(state)
        except Exception:
            if not self.repository.manifest_path(capture_id).exists():
                shutil.rmtree(source_dir.parent, ignore_errors=True)
            raise
        return state
