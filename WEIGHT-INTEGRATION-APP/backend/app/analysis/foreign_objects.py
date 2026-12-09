from __future__ import annotations

import ast
from pathlib import Path

import cv2
import numpy as np

from .testbed_segmentation import TestbedSegmenter


FOREIGN_OBJECT_THRESHOLDS = {"foreign_obj": 0.45, "plastic_packet": 0.35, "paper": 0.15}
OBJECT_THRESHOLDS = {"coin": 0.50, "bar": 0.50}
# Positive support is permissive; explicit anomaly detections remain decisive.
JEWELLERY_INSTANCE_THRESHOLD = 0.30
# Lower-confidence support must not create new "objects together" rejections.
JEWELLERY_PLACEMENT_THRESHOLD = 0.50
GROUP_COMPONENT_CROP_SCALE = 4.5
GROUP_COMPONENT_MIN_COVERAGE = 0.50
GROUP_COMPONENT_MIN_CONFIDENCE = 0.50


def object_warning(label: str) -> str:
    return (f"{label.capitalize()} present in the capture. Verify whether it is gold before proceeding; "
            "the image model identifies the object type and does not verify gold content or purity.")


def assign_recognized_objects(check: dict, components: list[dict]) -> bool:
    """Require unique mask ownership before bypassing the jewellery classifier.

    Ambiguous/merged coin or bar masks require recapture, never a SigLIP guess.
    """
    claimed = {}
    failures = set()
    objects = check.get("recognized_objects", [])
    for number, detection in enumerate(objects, 1):
        overlaps = detection.get("component_overlaps", [])
        significant = [m for m in overlaps if m["component_share"] >= 0.20]
        owners = [m for m in significant if m["component_share"] >= 0.50]
        if len(owners) != 1 or len(significant) != 1:
            failures.add(number)
            continue
        index = owners[0]["component_index"]
        if not 1 <= index <= len(components):
            failures.add(number)
            continue
        claimed.setdefault(index, []).append(number)
    for index, numbers in claimed.items():
        if len(numbers) > 1:
            failures.update(numbers)
        else:
            components[index - 1]["recognized_object"] = objects[numbers[0] - 1]
    check["object_assignment_failure_indices"] = sorted(failures)
    return not failures


class ForeignObjectDetector(TestbedSegmenter):
    """Run the segmentation model on raw pixels, then filter by the testbed polygon.

    Reuse the testbed decoder's letterboxing and prototype-mask mapping so both
    models retain the original camera coordinates, including non-square images.
    """

    def __init__(self, model_path: str | Path) -> None:
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"Foreign-object segmentation model not found: {model_path}")
        super().__init__(model_path)
        metadata = self.session.get_modelmeta().custom_metadata_map
        names = ast.literal_eval(metadata.get("names", "{}"))
        self.names = ({int(key): value for key, value in names.items()}
                      if isinstance(names, dict) else dict(enumerate(names)))
        classes = set(self.names.values())
        if len(self.names) != 6 or classes != {*FOREIGN_OBJECT_THRESHOLDS, *OBJECT_THRESHOLDS, "jewellery"}:
            raise RuntimeError(f"The six-class coin/bar segmentation model is required; got: {self.names}")
        if set(self.names) != set(range(len(self.names))):
            raise RuntimeError("Foreign-object model class indices must be contiguous")

    def detect(self, image_bgr: np.ndarray, testbed_mask: np.ndarray, *,
               components: list[dict] | None = None, camera_rotation: int = 0) -> dict:
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("Foreign-object detection requires the raw BGR capture")
        if testbed_mask is None or testbed_mask.shape != image_bgr.shape[:2] or not np.any(testbed_mask):
            raise ValueError("Foreign-object detection requires the full-frame testbed mask")
        # Captures are stored after the display rotation. Infer in the sensor's
        # orientation, then restore masks before polygon/component association.
        if camera_rotation % 90:
            raise ValueError("Camera rotation must be a multiple of 90 degrees")
        turns = (camera_rotation % 360) // 90
        inference_image = np.ascontiguousarray(np.rot90(image_bgr, turns)) if turns else image_bgr
        tensor, transform = self._preprocess(inference_image)
        outputs = self.session.run(None, {self.input_name: tensor})
        predictions, prototypes = self._segmentation_outputs(outputs)
        class_count = len(self.names)
        if (prototypes.ndim != 4 or prototypes.shape[0] != 1
                or predictions.ndim != 3 or predictions.shape[0] != 1
                or predictions.shape[1] != 4 + class_count + prototypes.shape[1]):
            raise RuntimeError(f"Unsupported foreign-object model outputs: {predictions.shape}, {prototypes.shape}")
        rows = predictions[0].T
        scores = rows[:, 4:4 + class_count]
        classes = np.argmax(scores, axis=1)
        detections = []
        jewellery_instances = []
        recognized_objects = []
        for class_id, label in self.names.items():
            if label == "jewellery" and components is not None:
                threshold = JEWELLERY_INSTANCE_THRESHOLD
            elif label in FOREIGN_OBJECT_THRESHOLDS:
                threshold = FOREIGN_OBJECT_THRESHOLDS[label]
            elif label in OBJECT_THRESHOLDS:
                threshold = OBJECT_THRESHOLDS[label]
            else:
                continue
            indices = np.flatnonzero((classes == class_id) & np.isfinite(rows).all(axis=1)
                                     & (scores[:, class_id] >= threshold)
                                     & (rows[:, 2] > 0) & (rows[:, 3] > 0))
            if not len(indices):
                continue
            boxes = rows[indices, :4].copy()
            boxes[:, :2] -= boxes[:, 2:] / 2
            confidences = scores[indices, class_id]
            # Suppress duplicates separately for each class. Jewellery must never
            # suppress a paper/packet detection covering the same jewel.
            kept = cv2.dnn.NMSBoxes(boxes.tolist(), confidences.tolist(), 0.0, 0.45)
            for local_index in np.asarray(kept, dtype=int).reshape(-1):
                row = rows[indices[local_index]]
                x, y, width, height = boxes[local_index]
                box = np.array([x, y, x + width, y + height], dtype=np.float32)
                mask = self._decode_mask(row[4 + class_count:], prototypes, box,
                                         transform, inference_image.shape[:2])
                if turns:
                    mask = np.ascontiguousarray(np.rot90(mask, -turns))
                overlap = (mask > 0) & (testbed_mask > 0)
                if not np.any(overlap):
                    continue
                bx, by, bw, bh = cv2.boundingRect(overlap.astype(np.uint8))
                detection = {"label": label, "confidence": float(confidences[local_index]),
                             "threshold": threshold, "testbed_pixels": int(np.count_nonzero(overlap)),
                             "bbox": {"x": bx, "y": by, "w": bw, "h": bh}}
                if components is not None:
                    detection["component_overlaps"] = self._component_overlaps(mask, components)
                if label in OBJECT_THRESHOLDS:
                    # Retain the actual segmented silhouette in full-frame coordinates.
                    contours, _ = cv2.findContours(overlap.astype(np.uint8), cv2.RETR_EXTERNAL,
                                                  cv2.CHAIN_APPROX_SIMPLE)
                    detection["mask_contours"] = [c.reshape(-1, 2).tolist() for c in contours]
                    recognized_objects.append(detection)
                elif label == "jewellery":
                    jewellery_instances.append(detection)
                else:
                    detections.append(detection)
        result = {"passed": not detections, "model": str(self.model_path),
                "model_classes": dict(self.names), "model_class_count": len(self.names),
                "inference_rotation_degrees": (-camera_rotation) % 360,
                "inference_shape": list(inference_image.shape),
                "thresholds": dict(FOREIGN_OBJECT_THRESHOLDS), "detections": detections,
                "region_filter": "segmentation_mask_intersects_testbed_polygon",
                "input_image": "raw_full_frame",
                "input_shape": list(image_bgr.shape),
                "testbed_pixels": int(np.count_nonzero(testbed_mask))}
        result["recognized_objects"] = recognized_objects
        result["object_thresholds"] = dict(OBJECT_THRESHOLDS)
        if components is not None:
            result["jewellery_threshold"] = JEWELLERY_INSTANCE_THRESHOLD
            result["jewellery_instances"] = jewellery_instances
            result["foreign_component_indices"] = sorted({
                match["component_index"] for detection in detections
                for match in detection["component_overlaps"]
                if match["component_share"] >= 0.5
            })
            result["placement_check"] = self._placement_check(jewellery_instances)
        return result

    def verify_group_component(self, image_bgr: np.ndarray, testbed_mask: np.ndarray,
                               component: dict, *, camera_rotation: int = 0) -> dict:
        """Check a missed small component at a higher scale using raw pixels."""
        box = component["bbox"]
        x, y, width, height = (int(box[key]) for key in ("x", "y", "w", "h"))
        side = round(max(width, height) * GROUP_COMPONENT_CROP_SCALE)
        frame_height, frame_width = image_bgr.shape[:2]
        if side >= min(frame_height, frame_width):
            return {"passed": False, "reason": "component_too_large_for_crop"}
        left = max(0, min(x + (width - side) // 2, frame_width - side))
        top = max(0, min(y + (height - side) // 2, frame_height - side))
        region = np.s_[top:top + side, left:left + side]
        local = {**component, "bbox": {**box, "x": x - left, "y": y - top}}
        result = self.detect(image_bgr[region], testbed_mask[region],
                             components=[local], camera_rotation=camera_rotation)
        evidence = {"crop_bbox": {"x": left, "y": top, "w": side, "h": side}, "passed": False}
        if not result["passed"] or result["recognized_objects"] or not result["placement_check"]["passed"]:
            return {**evidence, "reason": "conflicting_crop_detection"}
        matches = [
            (match["component_share"], instance["confidence"])
            for instance in result["jewellery_instances"]
            for match in instance["component_overlaps"]
            if instance["confidence"] >= GROUP_COMPONENT_MIN_CONFIDENCE
            and match["component_share"] >= GROUP_COMPONENT_MIN_COVERAGE
        ]
        if not matches:
            return {**evidence, "reason": "insufficient_crop_support"}
        share, confidence = max(matches)
        return {**evidence, "passed": True, "jewellery_mask_share": share, "confidence": confidence}

    @staticmethod
    def _component_overlaps(mask: np.ndarray, components: list[dict]) -> list[dict]:
        """Associate actual foreground pixels, never enclosing rectangles alone."""
        matches = []
        for index, component in enumerate(components, 1):
            box, local = component["bbox"], component["mask"]
            x, y, w, h = (int(box[key]) for key in ("x", "y", "w", "h"))
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(mask.shape[1], x+w), min(mask.shape[0], y+h)
            if x1 >= x2 or y1 >= y2:
                continue
            foreground = local[y1-y:y2-y, x1-x:x2-x] > 0
            intersection = int(np.count_nonzero(foreground & (mask[y1:y2, x1:x2] > 0)))
            if intersection:
                matches.append({"component_index": index, "pixels": intersection,
                                "component_share": intersection / max(1, int(np.count_nonzero(local)))})
        return matches

    @staticmethod
    def _placement_check(instances: list[dict]) -> dict:
        by_component: dict[int, list[dict]] = {}
        for instance in instances:
            if float(instance.get("confidence", 0.0)) < JEWELLERY_PLACEMENT_THRESHOLD:
                continue
            overlaps = instance["component_overlaps"]
            total = sum(match["pixels"] for match in overlaps)
            if not total:
                continue
            best = max(overlaps, key=lambda match: match["pixels"])
            # Model masks can fill bangle interiors. Assign using the fraction
            # of intersected foreground, not the fraction of that filled disk.
            if best["pixels"] >= 350 and best["pixels"] / total >= 0.85:
                by_component.setdefault(best["component_index"], []).append(instance)
        affected = []
        for index, matches in by_component.items():
            if len(matches) > 1:
                affected.append({"component_index": index, "instance_count": len(matches)})
        return {"passed": not affected, "affected_components": affected,
                "method": "multiple_jewellery_instances_in_one_foreground_component",
                "confidence_threshold": JEWELLERY_PLACEMENT_THRESHOLD}
