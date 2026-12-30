"""Manage recording and optional pre-placement evidence for a capture."""
from __future__ import annotations

from contextlib import ExitStack
from decimal import Decimal
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from time import monotonic
from uuid import uuid4

import cv2
import numpy as np

from ..analysis.vision import (
    apriltag_roi_from_detection, build_jewellery_mask, detect_apriltag,
    marker_ignore_mask,
)
from ..analysis.foreign_objects import ForeignObjectDetector
from ..core.config import FOREIGN_OBJECT_MODEL_PATH


logger = logging.getLogger(__name__)
WEIGHT_RECORDING_THRESHOLD_G = Decimal("0.010")


def baseline_details(initial, final, testbed_clear: bool | None) -> dict:
    weight = initial["weight_g"]
    same_scale = (initial["model"], initial.get("connection_id")) == (
        final.get("model"), final.get("connection_id"),
    )
    zero_id = final.get("zero_reading_id")
    return {
        "weight_g": weight,
        "captured_at": initial["captured_at"],
        "scale_reading": {key: initial.get(key) for key in ("model", "reading_id", "reading_at", "raw")},
        "testbed_clear": testbed_clear,
        "zero_at_start": weight == 0,
        "zero_reading_before_capture": (
            same_scale and zero_id is not None
            and initial["reading_id"] < zero_id < final["reading_id"]
        ),
        "tare_verified": same_scale and final.get("weight_mode") == "net" and final.get("stable") is True,
    }


def inspect_testbed(frame, platform_mask, tag_roi, item_settings, *, detector=None,
                    camera_rotation=0) -> dict:
    """Inspect the session-start image within the usable testbed surface."""
    unknown = {"testbed_clear": None, "detected_objects": []}
    if frame.shape[:2] != platform_mask.shape:
        return unknown
    platform = (platform_mask > 0).astype(np.uint8)
    x, y, width, height = cv2.boundingRect(platform)
    if not width or not height:
        return unknown

    # The platform mask already excludes the independently detected circular
    # hole. Pad the hole and AprilTag separately from the wider rim margin.
    kernel = np.ones((25, 25), np.uint8)
    usable = cv2.erode(platform, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    marker = cv2.dilate(marker_ignore_mask(frame.shape, tag_roi), kernel)
    usable[marker > 0] = 0
    outline = np.zeros_like(platform)
    contours, _ = cv2.findContours(platform, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(outline, contours, -1, 1, cv2.FILLED)
    rim_margin = max(12, round(min(width, height) * .035))
    rim_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rim_margin + 1, 2 * rim_margin + 1))
    usable &= cv2.erode(outline, rim_kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if not np.any(usable):
        return unknown

    min_area = max(int(item_settings.get("min_area_px", 350)),
                   float(item_settings.get("min_area_ratio", .00045)) * width * height)
    if detector is not None:
        result = detector.detect(frame, usable, camera_rotation=camera_rotation, include_jewellery=True)
        labels = {"foreign_obj": "unidentified foreign object", "plastic_packet": "plastic packet"}
        objects = sorted({labels.get(item["label"], item["label"])
                          for key in ("detections", "recognized_objects", "jewellery_instances")
                          for item in result.get(key, [])
                          if item["testbed_pixels"] >= max(min_area, .5 * item["mask_pixels"])})
        if objects:
            return {"testbed_clear": False, "detected_objects": objects}

    # Absolute white thresholds classify the grey Essae tray and uneven
    # illumination as material. Use local contrast for the residual check.
    scene = frame[y:y + height, x:x + width]
    _, foreground = build_jewellery_mask(scene, adaptive_only=True)
    foreground[usable[y:y + height, x:x + width] == 0] = 0
    _, _, stats, _ = cv2.connectedComponentsWithStats(foreground)
    if np.any(stats[1:, cv2.CC_STAT_AREA] >= min_area):
        # Foreground alone cannot establish whether a region is a real object
        # or a shadow. Keep an ambiguous baseline explicitly unverified.
        return unknown
    return {"testbed_clear": True, "detected_objects": []}


class CaptureSession:
    def __init__(self, camera, scale, repository, compression, essae_video_platform_mask, *,
                 baseline_detector_factory=None) -> None:
        self.camera = camera
        self.scale = scale
        self.repository = repository
        self.compression = compression
        self.essae_video_platform_mask = essae_video_platform_mask
        self.lock = RLock()
        self._current = None
        self._baseline_detector = None
        self._baseline_detector_factory = baseline_detector_factory

    def start(self, scope=None, *, automatic=False, operation="capture_jewellery", job_id=None):
        with self.lock:
            if self._current:
                raise RuntimeError("A jewellery session is already open.")
            with ExitStack() as resources:
                if self.compression and not automatic:
                    resources.enter_context(self.compression.activity())
                frame, camera = self.camera.snapshot_frame()
                reading = self.scale.snapshot()
                if (reading.get("weight_g") is None or reading.get("unit") != "g"
                        or not reading.get("connected") or reading.get("stable") is False):
                    if not automatic:
                        raise RuntimeError("A fresh, stable reading in grams is required. "
                                           "For ACZET, press the scale button on the clear testbed, then start the session.")
                    # Button-triggered scales may have no fresh reading when LOS assigns a loan.
                    # Preserve the image and record the initial weight as unavailable.
                    reading = {**reading, "weight_g": None}
                directory = Path(resources.enter_context(TemporaryDirectory(
                    prefix="jewellery-session-", dir=self.repository.sessions_dir.parent,
                )))
                self.camera.recording.clear_error()
                path = directory / "video.raw.avi"
                session = {
                    "id": uuid4().hex,
                    "scope": scope,
                    "operation": operation,
                    "job_id": job_id,
                    "automatic": automatic,
                    "frame": frame,
                    "weight": {**reading, "captured_at": camera["captured_at"]},
                    "camera": camera,
                    "video_path": path,
                    "recording_trigger": None,
                }
                # Both automatic triggers use the live detector's single
                # atomic start callback. Keep tracking even if video fails.
                def record_trigger(frame, stamp, source):
                    session["recording_trigger"] = source
                    if automatic and self.compression:
                        session["resources"].enter_context(self.compression.activity())
                    self.camera.recording.start(path, frame, stamp, omit_idle=scope is not None)
                    return True

                session["resources"] = resources.pop_all()
                jewellery = operation == "capture_jewellery"
                platform_mask = self.essae_video_platform_mask if jewellery and reading["model"] == "essae_jx500" else None
                try:
                    self.camera.live_detection.watch_testbed(record_trigger, platform_mask=platform_mask,
                                                             verify_foreign=jewellery)
                except Exception:
                    session["resources"].close()
                    raise
                self._current = session
                return self.status()

    def on_weight_reading(self, reading):
        """Start on a fresh change of more than 10 mg from the session baseline."""
        session = self._current
        if session is None:
            return
        with self.lock:
            if session is not self._current:
                return
            reviewing = session.get("review_paused", False)
            if reviewing:
                initial = session["review_weight"]
                expected_camera = session["review_camera"]
            else:
                if ("frame" not in session or session.get("recording_trigger")
                        or session.get("finishing") or session.get("capture_id")):
                    return
                initial = session.get("trigger_weight", session["weight"])
                expected_camera = session["camera"]
            if ((reading.get("model") == "accet_cg1003l" and not session.get("automatic") and not reviewing)
                    or reading.get("model") != initial.get("model")
                    or not reading.get("connected") or reading.get("unit") != "g"
                    or reading.get("reading_id", 0) <= initial.get("reading_id", 0)
                    or reading.get("weight_g") is None):
                return
            if (initial.get("weight_g") is None
                    or reading.get("connection_id") != initial.get("connection_id")):
                if not reviewing and session.get("automatic"):
                    session["trigger_weight"] = reading.copy()
                return
            delta = Decimal(str(reading["weight_g"])) - Decimal(str(initial["weight_g"]))
            if not reviewing and session.get("automatic"):
                if delta < -WEIGHT_RECORDING_THRESHOLD_G:
                    session["trigger_weight"] = reading.copy()
                    return
            else:
                # A decrease is as relevant as an increase during review.
                delta = abs(delta)
            if delta <= WEIGHT_RECORDING_THRESHOLD_G:
                return
            stamp = monotonic()
            try:
                frame, camera = self.camera.snapshot_frame()
            except Exception:
                logger.debug("Camera frame unavailable for the weight recording trigger", exc_info=True)
                return
            if (camera.get("rotation") != expected_camera.get("rotation")
                    or camera.get("resolution") != expected_camera.get("resolution")):
                return
            if reviewing:
                self.camera.live_detection.trigger_review_recording(frame, stamp, "weight")
            else:
                self.camera.live_detection.trigger_recording(frame, stamp, "weight")

    def resume_review(self, capture_id, reading):
        with self.lock:
            session = self.review_for(capture_id)
            if session is not None:
                return session
            if self._current:
                raise RuntimeError("This photo is no longer the active review.")
            with ExitStack() as resources:
                if self.compression:
                    resources.enter_context(self.compression.activity())
                directory = Path(resources.enter_context(TemporaryDirectory(
                    prefix="jewellery-session-", dir=self.repository.sessions_dir.parent,
                )))
                self.camera.recording.clear_error()
                self._current = {
                    "id": uuid4().hex,
                    "weight": reading,
                    "video_path": directory / "video.raw.avi",
                    "resources": resources.pop_all(),
                }
                return self._current

    def ensure_recording(self, session, frame, reading):
        with self.lock:
            if session is self._current:
                stamp = monotonic()
                triggered = self.camera.live_detection.trigger_recording(frame, stamp, "capture")
                if not triggered:
                    if self.camera.recording.is_open():
                        self.camera.recording.resume(frame, stamp)
                    elif self.camera.recording.start(
                        session["video_path"], frame, stamp, omit_idle=session.get("scope") is not None,
                    ):
                        session["recording_trigger"] = "capture"
                jewellery = session.get("operation", "capture_jewellery") == "capture_jewellery"
                platform_mask = self.essae_video_platform_mask if jewellery and reading["model"] == "essae_jx500" else None
                self.camera.live_detection.observe_testbed(platform_mask=platform_mask, verify_foreign=jewellery)

    def pause_for_review(self, session, camera, reading):
        """Pause immediately after the still photo; resume only on activity."""
        with self.lock:
            if session is not self._current:
                return

            def pause():
                if not self.camera.recording.pause():
                    return False
                session["review_weight"] = reading.copy()
                session["review_camera"] = camera.copy()
                session["review_paused"] = True
                return True

            def resume(frame, stamp, source):
                if not self.camera.recording.resume(frame, stamp):
                    return False
                session["review_paused"] = False
                session.setdefault("review_resumes", []).append(source)
                return True

            self.camera.live_detection.watch_review(pause, resume)

    def remember_capture(self, session, capture_id):
        with self.lock:
            if session is self._current:
                session["capture_id"] = capture_id
                session.pop("finishing", None)

    def status(self):
        with self.lock:
            if not self._current or self._current.get("finishing"):
                return None
            recording, error = self.camera.recording.status()
            detector = self.camera.live_detection
            return {
                "id": self._current["id"],
                "scope": self._current.get("scope"),
                "operation": self._current.get("operation", "capture_jewellery"),
                "job_id": self._current.get("job_id"),
                "automatic": bool(self._current.get("automatic")),
                "weight_g": self._current["weight"]["weight_g"],
                "reading_id": self._current["weight"]["reading_id"],
                "recording": recording,
                "recording_paused": bool(self._current.get("review_paused")),
                "recording_trigger": self._current.get("recording_trigger"),
                "recording_error": error,
                "capture_id": self._current.get("capture_id"),
                "hand_tracking": detector.hand_status,
                "counts": detector.counts(),
            }

    def review_for(self, capture_id):
        session = self._current
        if session and session.get("capture_id") == capture_id:
            return session
        return None

    def claim(self, session_id, camera, reading, *, finishing=True):
        session = self._current
        if not session or session["id"] != session_id or session.get("finishing") or session.get("capture_id"):
            raise RuntimeError("Start a jewellery session with the testbed clear before capturing.")
        if not session.get("automatic") and reading["reading_id"] <= session["weight"]["reading_id"]:
            raise RuntimeError("Place the jewellery and take a new scale reading.")
        if (camera["rotation"] != session["camera"]["rotation"]
                or camera["resolution"] != session["camera"]["resolution"]
                or reading.get("model") != session["weight"]["model"]
                or (not session.get("automatic")
                    and reading.get("connection_id") != session["weight"].get("connection_id"))):
            self.cancel()
            raise RuntimeError("The camera or scale configuration changed. Start a new session.")
        if finishing:
            session["finishing"] = True
        return session

    def finish_recording(self, session):
        session["raw_video"] = self.camera.recording.stop()
        detector = self.camera.live_detection
        session["live_detections"] = {
            **detector.finish(),
            "hand_tracking": detector.hand_status,
            "recording_trigger": session.get("recording_trigger"),
            "review_resumes": session.get("review_resumes", []),
        }
        _, session["recording_error"] = self.camera.recording.status()

    def attach_baseline(self, state, session, testbed, final, tag_roi, settings):
        folder = self.repository.session_dir(state["id"]) / "capture"
        frame = session["frame"]
        marker = settings["apriltag"]
        baseline_tag = None
        if testbed is not None and tag_roi:
            try:
                baseline_tag = detect_apriltag(frame, tag_roi, int(marker["id"]),
                                               float(marker["width_mm"]), float(marker["height_mm"]))
            except RuntimeError:
                pass
        check = {"testbed_clear": None, "detected_objects": []}
        if baseline_tag and testbed is not None and tag_roi and state.get("calibration"):
            delta = np.asarray(baseline_tag["corners"]) - np.asarray(state["calibration"]["corners"])
            # A moved fixture invalidates the final image's tray mask on the baseline.
            if np.max(np.linalg.norm(delta, axis=1)) <= max(5, .1 * min(tag_roi["w"], tag_roi["h"])):
                baseline_roi = apriltag_roi_from_detection(frame.shape, baseline_tag)
                items = settings.get("analysis", {}).get("item_separation", {})
                try:
                    detector = None
                    if (settings.get("models") or {}).get("foreign_objects", True):
                        if self._baseline_detector is None:
                            self._baseline_detector = (self._baseline_detector_factory()
                                                       if self._baseline_detector_factory is not None
                                                       else ForeignObjectDetector(FOREIGN_OBJECT_MODEL_PATH))
                        detector = self._baseline_detector
                    check = inspect_testbed(frame, testbed.source_mask, baseline_roi, items,
                                           detector=detector, camera_rotation=session["camera"]["rotation"])
                except Exception:
                    logger.exception("Could not verify the pre-placement testbed")
        evidence = folder / "before_placement.jpg"
        scale = min(1, 960 / max(frame.shape[:2]))
        if scale < 1:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        timestamp = session["weight"]["captured_at"].replace("T", " ")[:19]
        weight = session["weight"]["weight_g"]
        frame = cv2.copyMakeBorder(frame, 0, 34, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
        weight_text = f"{weight:.3f} g" if weight is not None else "Weight unavailable"
        cv2.putText(frame, f"Before placement   {weight_text}   {timestamp}", (8, frame.shape[0] - 11),
                    cv2.FONT_HERSHEY_SIMPLEX, min(.65, frame.shape[1] / 730), (255, 255, 255), 1, cv2.LINE_AA)
        if not cv2.imwrite(str(evidence), frame, [cv2.IMWRITE_JPEG_QUALITY, 80]):
            raise RuntimeError("Could not save the pre-placement evidence image.")
        state["paths"]["before_placement"] = str(evidence)
        state["pre_placement_check"] = {
            **baseline_details(session["weight"], final, check["testbed_clear"]),
            "detected_objects": check["detected_objects"],
        }

    def attach_recording(self, state, session):
        folder = self.repository.session_dir(state["id"]) / "capture"
        state["live_detections"] = session["live_detections"]
        if session["raw_video"]:
            raw = folder / "video.raw.avi"
            session["raw_video"].replace(raw)
            state["paths"]["video"] = str(folder / "video.webm")
        elif session["recording_error"]:
            state["live_detections"]["recording_error"] = session["recording_error"]

    def cancel(self, session_id=None, *, finished=False):
        with self.lock:
            if not self._current or (session_id is not None and self._current["id"] != session_id):
                return
            if self._current.get("finishing") and not finished:
                return
            session, self._current = self._current, None
            try:
                self.camera.live_detection.pause()
                self.camera.recording.stop(save=False)
            finally:
                session["resources"].close()
