"""Track hand-triggered placement and verify objects on hand-free frames."""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass

import cv2
import numpy as np

from ..analysis.foreign_objects import FOREIGN_OBJECT_THRESHOLDS
from ..analysis.live_models import Detection, HandModel, LiveYolo, box_area, class_key, intersection_area, overlap
from ..analysis.vision import roi_to_pixels


logger = logging.getLogger(__name__)
FOREIGN = {label.replace("_", " ") for label in FOREIGN_OBJECT_THRESHOLDS} | {"foreign object"}
ANOMALY_INTERVAL = .5
HAND_CLEAR_SECONDS = .4
HAND_MISS_SECONDS = 1.0
TRACK_LOST_SECONDS = 1.0
TRACK_MATCH_IOU = .35
FOREIGN_CONFIRM_SECONDS = 2.5
SHORT_FOREIGN_CONFIRM_SECONDS = 1.0
SHORT_FOREIGN_CONFIRM_SAMPLES = 3
SHORT_FOREIGN_CONFIDENCE = .70
SHORT_FOREIGN_MATCH_IOU = .70
SHORT_WINDOW_SECONDS = HAND_CLEAR_SECONDS + FOREIGN_CONFIRM_SECONDS + ANOMALY_INTERVAL


@dataclass
class _ObjectTrack:
    label: str
    box: tuple[int, int, int, int]
    first_seen: float
    last_seen: float
    counted: bool = False
    samples: int = 1


class LiveDetection:
    def __init__(self, settings_provider=None):
        self._settings_provider = settings_provider
        self._ready = threading.Condition()
        self._thread = None
        self._hand_thread = None
        self._model = None
        self.hand_status = "loading"
        self._hand_start = None
        self._review_start = None
        self._review_since = 0.0
        self._platform_mask_provider = None
        self._hand_frames = deque(maxlen=4)
        self._hand_submitted = self._hand_checked = 0.0
        self._stopping = False
        self._paused = True
        self._pending = None
        self._generation = 0
        self._clear_since = self._last_hand_sample = None
        self._object_samples_since = self._last_object_sample = None
        self._foreign_check_available = False
        self._verify_foreign = True
        self._detection_counts = {"gold": 0, "hands": 0, "foreign_objects": 0}
        self._visible_hands = 0
        self._hand_testbed_started = None
        self._hand_testbed_max_seconds = 0.0
        self._object_tracks = {"gold": [], "foreign_objects": []}
        self._confirmed_foreign = []
        self._short_frames = []
        self._short_windows = []

    def start(self):
        with self._ready:
            if self._thread and self._thread.is_alive():
                return
            self._stopping = False
            self._paused = True
            self.hand_status = "loading"
            self._model = None
            self._thread = threading.Thread(target=self._run, name="live-model-inference", daemon=True)
            # Load MediaPipe before the first session, independently of OpenVINO.
            self._hand_thread = threading.Thread(target=self._run_hands, name="live-hands", daemon=True)
            self._hand_thread.start()
            self._thread.start()

    def watch_testbed(self, callback, *, platform_mask=None, verify_foreign=True):
        """Arm hand inference until a placement starts the recording."""
        with self._ready:
            if self._paused and not self._stopping:
                self.reset()
                self._hand_start = callback
                self._platform_mask_provider = platform_mask
                self._verify_foreign = verify_foreign

    def trigger_recording(self, frame, stamp, source):
        """Accept exactly one start trigger for an armed session."""
        with self._ready:
            if self._stopping or not self._paused or self._hand_start is None:
                return False
            if not self._hand_start(frame, stamp, source):
                return False
            self._hand_start = None
            self._paused = False
            return True

    def watch_review(self, pause_recording, resume_recording):
        """Pause the writer and arm a one-shot resume while tracking continues."""
        with self._ready:
            self._review_start = resume_recording if pause_recording() else None
            self._review_since = time.monotonic()

    def trigger_review_recording(self, frame, stamp, source):
        with self._ready:
            if self._stopping or self._review_start is None or stamp < self._review_since:
                return False
            if not self._review_start(frame, stamp, source):
                return False
            self._review_start = None
            return True

    def observe_testbed(self, *, platform_mask=None, verify_foreign=True):
        with self._ready:
            if self._paused and not self._stopping:
                self._hand_start = None
                self._platform_mask_provider = platform_mask
                self._verify_foreign = verify_foreign
                self._paused = False

    def pause(self):
        """Stop live inference until the next capture cycle starts."""
        with self._ready:
            self._paused = True
            self._hand_start = None
            self.reset()

    def accepting(self):
        with self._ready:
            return not self._stopping and (not self._paused or self._hand_start is not None)

    def stop(self):
        with self._ready:
            self._hand_start = None
            self._stopping = True
            self.reset()
            threads = (self._thread, self._hand_thread)
            self._ready.notify_all()
        for thread in threads:
            if thread:
                thread.join(timeout=5)

    def reset(self):
        with self._ready:
            self._generation += 1
            self._review_start = None
            self._review_since = 0.0
            self._platform_mask_provider = None
            self._hand_frames.clear()
            self._hand_submitted = self._hand_checked = 0.0
            self._ready.notify_all()
            self._pending = None
            self._clear_since = self._last_hand_sample = None
            self._object_samples_since = self._last_object_sample = None
            self._foreign_check_available = False
            self._detection_counts = {"gold": 0, "hands": 0, "foreign_objects": 0}
            self._visible_hands = 0
            self._hand_testbed_started = None
            self._hand_testbed_max_seconds = 0.0
            self._object_tracks = {"gold": [], "foreign_objects": []}
            self._confirmed_foreign = []
            self._short_frames = []
            self._short_windows = []

    def submit(self, frame, rotation=0):
        with self._ready:
            if not self._stopping and (not self._paused or self._hand_start is not None):
                stamp = time.monotonic()
                # Preserve the next frame for MediaPipe even during a burst.
                # Bound memory and latency by replacing older waiting frames.
                if len(self._hand_frames) == self._hand_frames.maxlen:
                    del self._hand_frames[1]
                self._hand_frames.append((self._generation, stamp, frame, rotation))
                self._hand_submitted = stamp
                self._ready.notify_all()

    def _run_hands(self):
        with ExitStack() as resources:
            try:
                model = HandModel(resources)
                self.hand_status = "ready"
            except Exception:
                self.hand_status = "unavailable"
                logger.exception("Could not load live hand model")
                return
            while True:
                with self._ready:
                    self._ready.wait_for(lambda: self._stopping or self._hand_frames)
                    if self._stopping:
                        return
                    generation, stamp, frame, rotation = self._hand_frames.popleft()
                try:
                    hands = model.predict(frame, stamp)
                except Exception:
                    logger.exception("Live hand model failed")
                    with self._ready:
                        if generation == self._generation:
                            self._interrupt_object_check()
                    continue
                with self._ready:
                    if generation != self._generation or self._stopping:
                        continue
                    self._hand_checked = stamp
                    self._ready.notify_all()
                    if self._paused:
                        # Commit the triggering frame before the next camera frame.
                        if not hands or not self.trigger_recording(frame, stamp, "hand"):
                            continue

                    if hands:
                        self.trigger_review_recording(frame, stamp, "hand")
                    if self._verify_foreign:
                        self._check_hand_free_frame(hands, generation, stamp, frame, rotation)
                    if hands:
                        self._last_visible_hand = stamp
                    elif self._visible_hands and stamp - self._last_visible_hand < HAND_MISS_SECONDS:
                        # Bridge brief landmark misses for hand-entry counts.
                        continue
                    self._update_hand_count(hands, stamp, frame.shape[:2])

    def _interrupt_object_check(self):
        self._pending = self._clear_since = self._last_hand_sample = None
        self._object_samples_since = self._last_object_sample = None
        self._short_frames = []
        # Retain confirmed objects across occlusions, but discard pending streaks.
        self._object_tracks["foreign_objects"] = [
            track for track in self._object_tracks["foreign_objects"] if track.counted
        ]

    def _check_hand_free_frame(self, hands, generation, stamp, frame, rotation):
        if hands:
            self._close_short_window(stamp)
        if hands or (self._last_hand_sample is not None
                     and stamp - self._last_hand_sample > HAND_MISS_SECONDS):
            self._interrupt_object_check()
        self._last_hand_sample = stamp
        if hands:
            return
        if self._clear_since is None:
            self._clear_since = stamp
        if stamp - self._clear_since >= HAND_CLEAR_SECONDS:
            if self._platform_mask_provider is not None:
                self._remember_short_frame(stamp, frame, rotation)
            self._pending = generation, self._clear_since, stamp, frame, rotation
            self._ready.notify_all()

    def _remember_short_frame(self, stamp, frame, rotation):
        if stamp - self._clear_since > SHORT_WINDOW_SECONDS:
            self._short_frames.clear()
            return
        if self._short_frames and stamp - self._short_frames[-1][0] < ANOMALY_INTERVAL:
            return
        # Keep full-resolution samples without retaining many large camera
        # arrays. Their original timestamps govern the confirmation interval.
        try:
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if ok:
                self._short_frames.append((stamp, encoded, rotation))
        except cv2.error:
            logger.exception("Could not retain a hand-free testbed sample")

    def _close_short_window(self, stamp):
        if (self._clear_since is not None and stamp - self._clear_since <= SHORT_WINDOW_SECONDS
                and len(self._short_frames) >= SHORT_FOREIGN_CONFIRM_SAMPLES
                and self._short_frames[-1][0] - self._short_frames[0][0] >= SHORT_FOREIGN_CONFIRM_SECONDS):
            self._short_windows.append(self._short_frames)
        self._short_frames = []

    def _run(self):
        try:
            # Compile before the first placement interval so a short gap is
            # not consumed by model startup.
            model = LiveYolo()
        except Exception:
            logger.exception("Could not load live anomaly model")
            return
        with self._ready:
            self._model = model
        due = 0.0
        last_window = None
        platform_mask = None
        last_mask_error = None
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._stopping or self._pending is not None)
                if self._stopping:
                    return
                generation, clear_since, stamp, frame, rotation = self._pending
                self._pending = None
                mask_provider = self._platform_mask_provider
            window = generation, clear_since, frame.shape[:2], rotation
            if window == last_window and stamp < due:
                continue
            if window != last_window:
                platform_mask = None
            last_window = window
            due = stamp + ANOMALY_INTERVAL
            if mask_provider is not None and platform_mask is None:
                try:
                    # The anchored tray and its fixture are fixed through this hand-free interval.
                    platform_mask = mask_provider(frame)
                except Exception as exc:
                    if window != last_mask_error:
                        logger.warning("Could not verify the Essae video testbed: %s", exc)
                        last_mask_error = window
                    continue
            try:
                predictions = model.predict(frame, stamp, rotation=rotation)
                if platform_mask is None:
                    tray = self._testbed_roi(frame.shape[:2])
                else:
                    x, y, width, height = cv2.boundingRect(platform_mask)
                    tray = (x, y, x + width, y + height)
            except Exception:
                logger.exception("Live anomaly model failed")
                with self._ready:
                    if generation == self._generation and clear_since == self._clear_since:
                        self._interrupt_object_check()
                continue
            with self._ready:
                # A hand returning during inference invalidates this result.
                if (generation == self._generation and clear_since == self._clear_since
                        and not self._stopping and tray):
                    self._record_object_results(predictions, stamp, tray, platform_mask)

    def finish(self):
        with self._ready:
            counts = self.counts(finish_hands=True)
            if self._last_hand_sample is not None:
                self._close_short_window(self._last_hand_sample)
            windows = self._short_windows
            provider = self._platform_mask_provider
            model = self._model
            confirmed = self._confirmed_foreign.copy()
            self.pause()
        # The next placement can cover a small object before the live worker
        # finishes inference. Verify the saved hand-free samples independently
        # of the live worker's processing speed, before returning the report.
        if provider is not None and model is not None:
            additions = self._verify_short_windows(windows, model, provider, confirmed)
            if additions:
                counts["foreign_objects"] += additions
                counts["foreign_check_available"] = True
        return counts

    def _verify_short_windows(self, windows, model, provider, confirmed):
        additions = 0
        for samples in windows:
            try:
                verifier = LiveDetection()
                platform = None
                for stamp, encoded, rotation in samples:
                    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                    if frame is None:
                        break
                    if platform is None:
                        platform = provider(frame)
                        x, y, width, height = cv2.boundingRect(platform)
                        tray = (x, y, x + width, y + height)
                    predictions = self._predict_testbed(model, frame, stamp, rotation, tray)
                    strong = self._short_foreign_detections(predictions, tray, platform)
                    verifier._update_object_count(
                        "foreign_objects", strong, stamp, confirmation_seconds=SHORT_FOREIGN_CONFIRM_SECONDS,
                        minimum_samples=SHORT_FOREIGN_CONFIRM_SAMPLES, match_iou=SHORT_FOREIGN_MATCH_IOU,
                    )
                for box in verifier._confirmed_foreign:
                    if not any(overlap(box, previous) >= TRACK_MATCH_IOU for previous in confirmed):
                        confirmed.append(box)
                        additions += 1
            except Exception:
                logger.exception("Could not verify a short hand-free placement interval")
        return additions

    def counts(self, *, finish_hands=False):
        with self._ready:
            if finish_hands:
                # Snapshot the target so incoming frames cannot extend the wait.
                target, generation = self._hand_submitted, self._generation
                self._ready.wait_for(
                    lambda: self._hand_checked >= target or generation != self._generation,
                    timeout=.2,
                )
            longest = self._hand_testbed_max_seconds
            if self._hand_testbed_started is not None:
                longest = max(longest, time.monotonic() - self._hand_testbed_started)
            return {
                **self._detection_counts,
                "hand_testbed_seconds": round(longest, 1),
                "foreign_check_available": self._foreign_check_available,
                "foreign_confirmation_seconds": FOREIGN_CONFIRM_SECONDS,
                "short_foreign_confirmation_seconds": SHORT_FOREIGN_CONFIRM_SECONDS,
            }

    def _testbed_roi(self, source_shape):
        if source_shape is None or self._settings_provider is None:
            return None
        rois = self._settings_provider().get("rois") or {}
        height, width = source_shape
        tray = roi_to_pixels(rois.get("testbed_guide"), width, height)
        if tray is None:
            tag = roi_to_pixels(rois.get("apriltag"), width, height)
            if tag is None:
                return None
            span = max(tag["w"], tag["h"])
            side = max(1, round(span * 9.15))
            x = max(0, round(tag["x"] - .30 * span))
            y = max(0, round(tag["y"] - .30 * span))
            tray = {"x": x, "y": y, "w": min(side, width - x), "h": min(side, height - y)}
        return tray["x"], tray["y"], tray["x"] + tray["w"], tray["y"] + tray["h"]

    def _hand_in_testbed(self, hands, source_shape):
        if not hands:
            return False
        try:
            tray = self._testbed_roi(source_shape)
            if tray:
                left, top, right, bottom = tray
                height, width = source_shape
                for hand in hands:
                    if len(hand) == 21:
                        palm = np.asarray([hand[index] for index in (0, 5, 9, 13, 17)])
                        x, y = palm.mean(axis=0) * [width, height]
                        if left <= x <= right and top <= y <= bottom:
                            return True
        except (KeyError, TypeError, ValueError):
            logger.exception("Could not calculate live hand position on testbed")
        return False

    def _update_hand_count(self, hands, stamp=None, source_shape=None):
        visible = len(hands)
        self._detection_counts["hands"] += max(0, visible - self._visible_hands)
        self._visible_hands = visible
        stamp = time.monotonic() if stamp is None else float(stamp)
        if self._hand_in_testbed(hands, source_shape):
            if self._hand_testbed_started is None:
                self._hand_testbed_started = stamp
            self._hand_testbed_max_seconds = max(
                self._hand_testbed_max_seconds, stamp - self._hand_testbed_started,
            )
        elif self._hand_testbed_started is not None:
            self._hand_testbed_max_seconds = max(
                self._hand_testbed_max_seconds, stamp - self._hand_testbed_started,
            )
            self._hand_testbed_started = None

    def _update_object_count(self, key, detections, stamp, *, confirmation_seconds=FOREIGN_CONFIRM_SECONDS,
                             minimum_samples=1, match_iou=TRACK_MATCH_IOU):
        tracks = [
            track for track in self._object_tracks[key]
            if stamp - track.last_seen <= TRACK_LOST_SECONDS
        ]
        updated = []
        for item in detections:
            label = class_key(item.name)
            matches = [
                (overlap(item.box, track.box), index)
                for index, track in enumerate(tracks)
                if label == track.label
            ]
            score, index = max(matches, default=(0.0, -1))
            if score >= match_iou:
                track = tracks.pop(index)
                track.box = item.box
                track.last_seen = stamp
                track.samples += 1
            else:
                track = _ObjectTrack(label, item.box, stamp, stamp)

            if not track.counted and (key != "foreign_objects" or (
                    track.samples >= minimum_samples
                    and stamp - track.first_seen >= confirmation_seconds - 1e-6)):
                self._detection_counts[key] += 1
                track.counted = True
                if key == "foreign_objects":
                    self._foreign_check_available = True
                    self._confirmed_foreign.append(track.box)
            updated.append(track)
        # A missed detection breaks a pending streak. Keep confirmed tracks
        # briefly so a short occlusion does not count the same object twice.
        self._object_tracks[key] = updated + [track for track in tracks if track.counted]

    @staticmethod
    def _on_platform(item, platform_mask, minimum_share=.5):
        """Compare the anomaly silhouette with the usable Essae platform."""
        x, y, width, height = cv2.boundingRect(np.concatenate(item.contours))
        left, top = max(0, x), max(0, y)
        right = min(platform_mask.shape[1], x + width)
        bottom = min(platform_mask.shape[0], y + height)
        if right <= left or bottom <= top:
            return False
        footprint = np.zeros((bottom - top, right - left), dtype=np.uint8)
        contours = [contour - np.array([left, top], dtype=np.int32) for contour in item.contours]
        cv2.fillPoly(footprint, contours, 1)
        usable = platform_mask[top:bottom, left:right] > 0
        pixels = np.count_nonzero(footprint)
        return pixels > 0 and np.count_nonzero(footprint & usable) >= minimum_share * pixels

    @staticmethod
    def _predict_testbed(model, frame, stamp, rotation, tray):
        x1, y1, x2, y2 = tray
        pad = round(.08 * max(x2 - x1, y2 - y1))
        left, top = max(0, x1 - pad), max(0, y1 - pad)
        right, bottom = min(frame.shape[1], x2 + pad), min(frame.shape[0], y2 + pad)
        offset = np.array([left, top])
        predictions = model.predict(frame[top:bottom, left:right], stamp, rotation=rotation)
        return [
            Detection(tuple(np.asarray(item.box) + np.tile(offset, 2)), item.name, item.confidence,
                      tuple(contour + offset for contour in item.contours))
            for item in predictions
            if class_key(item.name) in FOREIGN and item.confidence >= SHORT_FOREIGN_CONFIDENCE
        ]

    def _short_foreign_detections(self, predictions, tray, platform_mask):
        return [
            item for item in predictions
            if item.contours and class_key(item.name) in FOREIGN
            and item.confidence >= SHORT_FOREIGN_CONFIDENCE and box_area(item.box) > 0
            and intersection_area(item.box, tray) >= .8 * box_area(item.box)
            and self._on_platform(item, platform_mask, minimum_share=.75)
        ]

    def _record_object_results(self, predictions, stamp, tray, platform_mask=None):
        if (self._last_object_sample is None
                or stamp - self._last_object_sample > TRACK_LOST_SECONDS):
            self._object_samples_since = stamp
        self._last_object_sample = stamp
        if stamp - self._object_samples_since >= FOREIGN_CONFIRM_SECONDS:
            self._foreign_check_available = True

        on_bed = [
            item for item in predictions
            if box_area(item.box) > 0 and intersection_area(item.box, tray) >= .8 * box_area(item.box)
        ]
        gold = [item for item in on_bed if class_key(item.name) in {"jewellery", "jewelry"}]
        foreign = [
            item for item in on_bed if item.contours and class_key(item.name) in FOREIGN
            and (platform_mask is None or self._on_platform(item, platform_mask))
        ]
        self._update_object_count("gold", gold, stamp)
        self._update_object_count("foreign_objects", foreign, stamp)
