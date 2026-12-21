"""Placement detectors for the station's MediaPipe and OpenVINO exports."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .foreign_objects import FOREIGN_OBJECT_THRESHOLDS, OBJECT_THRESHOLDS
from .testbed_segmentation import TestbedSegmenter
from ..core.config import FOREIGN_OBJECT_MODEL_PATH, PROJECT_ROOT


DETECTION_MODELS = PROJECT_ROOT / "models" / "detection"
CONFIDENCE = .45


@dataclass(frozen=True)
class Detection:
    box: tuple[int, int, int, int]
    name: str
    confidence: float
    contours: tuple[np.ndarray, ...] = ()


class HandModel:
    def __init__(self, resources):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        self.timestamp = -1
        self.contrast = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8))
        asset = BaseOptions(model_asset_path=str(DETECTION_MODELS / "hand_landmarker.task"))
        self.tracker = resources.enter_context(vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=asset, running_mode=vision.RunningMode.VIDEO, num_hands=2,
                min_hand_detection_confidence=CONFIDENCE, min_hand_presence_confidence=CONFIDENCE,
            )
        ))
        self.recovery = resources.enter_context(vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=asset, num_hands=2, min_hand_detection_confidence=CONFIDENCE - .10,
                min_hand_presence_confidence=CONFIDENCE,
            )
        ))

        # Initialize both detection paths before a real hand can enter.
        self.predict(np.zeros((768, 432, 3), dtype=np.uint8), 0.0)

    def _image(self, rgb):
        return self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)

    def predict(self, image, stamp):
        height, width = image.shape[:2]
        scale = min(1, 768 / max(height, width))
        if scale < 1:
            image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                               interpolation=cv2.INTER_AREA)
        self.timestamp = max(self.timestamp + 1, int(stamp * 1000))
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = self.tracker.detect_for_video(self._image(rgb), self.timestamp)
        if result.hand_landmarks:
            return [[(p.x, p.y) for p in hand] for hand in result.hand_landmarks]

        height, width = image.shape[:2]
        light, a, b = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2LAB))
        enhanced = cv2.cvtColor(cv2.merge((self.contrast.apply(light), a, b)), cv2.COLOR_LAB2RGB)
        border = max(1, round(min(height, width) * .15))
        padded = cv2.copyMakeBorder(enhanced, border, border, border, border,
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))
        result = self.recovery.detect(self._image(padded))
        ph, pw = padded.shape[:2]
        return [[((p.x * pw - border) / width, (p.y * ph - border) / height)
                 for p in hand] for hand in result.hand_landmarks]


class LiveYolo(TestbedSegmenter):
    """Reuse the app's letterbox, segmentation output and mask decoders."""

    def __init__(self):
        path = FOREIGN_OBJECT_MODEL_PATH
        super().__init__(path)

    @staticmethod
    def _restore_box(box, source_shape, rotation):
        height, width = source_shape
        x1, y1, x2, y2 = box
        if rotation == 90:
            restored = (width - y2, x1, width - y1, x2)
        elif rotation == 180:
            restored = (width - x2, height - y2, width - x1, height - y1)
        elif rotation == 270:
            restored = (y1, height - x2, y2, height - x1)
        else:
            restored = box
        return np.clip(restored, 0, [width, height, width, height])

    def _class_thresholds(self):
        thresholds = np.full(len(self.names), CONFIDENCE, dtype=np.float32)
        for class_id, name in self.names.items():
            label = class_key(name).replace(" ", "_")
            thresholds[class_id] = FOREIGN_OBJECT_THRESHOLDS.get(
                label, OBJECT_THRESHOLDS.get(label, CONFIDENCE)
            )
        return thresholds

    def predict(self, image, stamp, rotation=0):
        rotation %= 360
        if rotation not in (0, 90, 180, 270):
            raise ValueError("Camera rotation must be a multiple of 90 degrees")
        inference_image = (
            np.ascontiguousarray(np.rot90(image, rotation // 90))
            if rotation else image
        )
        tensor, transform = self._preprocess(inference_image)
        predictions, prototypes = self._segmentation_outputs(self.session.run(None, {self.input_name: tensor}))
        class_end = 4 + len(self.names)
        if predictions.shape[:2] != (1, class_end + prototypes.shape[1]):
            raise ValueError(f"Unexpected live YOLO output shape: {predictions.shape}")
        rows = predictions[0].T
        scores = rows[:, 4:class_end]
        classes = scores.argmax(axis=1)
        confidence = scores.max(axis=1)
        class_thresholds = self._class_thresholds()
        valid = (
            np.isfinite(rows).all(axis=1)
            & (confidence >= class_thresholds[classes])
            & (rows[:, 2:4] > 0).all(axis=1)
        )
        rows, classes, confidence = rows[valid], classes[valid], confidence[valid]
        boxes = rows[:, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2
        if self.end_to_end:
            kept = range(len(boxes))
        else:
            kept = np.asarray(cv2.dnn.NMSBoxesBatched(
                boxes.tolist(), confidence.tolist(), classes.tolist(),
                float(class_thresholds.min()), .45,
            ), dtype=int).reshape(-1) if len(boxes) else ()
        height, width = inference_image.shape[:2]
        mask_scale = min(1, 640 / max(height, width))
        mask_shape = (max(1, round(height * mask_scale)), max(1, round(width * mask_scale)))
        offset = np.array([transform["left"], transform["top"]] * 2)
        detections = []
        for index in kept:
            box = boxes[index].copy()
            box[2:] += box[:2]
            source_box = np.clip((box - offset) / transform["scale"], 0, [width, height] * 2)
            if rotation:
                source_box = self._restore_box(source_box, image.shape[:2], rotation)
            contours = ()
            mask = self._decode_mask(rows[index, class_end:], prototypes, box, transform, mask_shape)
            if rotation:
                mask = np.ascontiguousarray(np.rot90(mask, -(rotation // 90)))
            outlines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = tuple(
                (outline.reshape(-1, 2) * [image.shape[1] / mask.shape[1],
                                           image.shape[0] / mask.shape[0]]).astype(np.int32)
                for outline in outlines if len(outline) >= 3
            )
            detections.append(Detection(tuple(source_box.astype(int)), self.names[classes[index]],
                                        float(confidence[index]), contours))
        return detections


def class_key(name):
    return ' '.join(name.lower().replace('_', ' ').replace('-', ' ').split())


def intersection_area(first, second):
    x1, y1, x2, y2 = first
    a1, b1, a2, b2 = second
    return max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))


def box_area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def overlap(first, second):
    intersection = intersection_area(first, second)
    union = box_area(first) + box_area(second) - intersection
    return intersection / union if union > 0 else 0
