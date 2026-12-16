from __future__ import annotations

import json
import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from ..analysis.openvino_session import OpenVinoSession
from ..analysis.annotations import (identify_result_image, jewel_reference,
                                    render_bead_evidence, render_capture_review)
from ..analysis.small_footprint import small_footprint_fallback
from ..analysis.idol_verification import pedestal_component, verify_idol_instance
from ..analysis.bangle_orientation import detect_bangle_orientation
from ..analysis.bangle_placement import check_bangle_placement, PLACEMENT_MESSAGE
from ..analysis.beads import analyze_bead_detections, onnx_image_size, prepare_onnx_input
from ..analysis.vision import separate_jewellery_items
from ..analysis.marker_continuity import resolve_marker_fragments, MARKER_PLACEMENT_MESSAGE
from ..analysis.rim_filter import (
    rim_candidates, remap_component_check, SIGLIP_JEWELLERY_VETO_CONFIDENCE,
)
from ..analysis.foreign_objects import ForeignObjectDetector, assign_recognized_objects, object_warning
from ..analysis.rejection_evidence import rejection_regions, rejection_summary, source_bbox
from ..analysis.component_presence import (
    component_presence_check, blocks_jewellery_labels, empty_classification, PRESENCE_MESSAGE,
)
from ..analysis.thread_segmentation import ThreadSegmenter, project_thread_mask
from ..analysis.thread_classifier import (
    EMPTY_TESTBED_MESSAGE, THREAD_ONLY_MESSAGE, JewelThreadClassifier, strong_jewellery_support,
)
from ..analysis.real_print import (RealPrintClassifier, blocks_real_print, PRINT_MESSAGE,
                                   PRINT_REVIEW_MESSAGE, PRINT_UNAVAILABLE_MESSAGE)
from .compression_service import prioritize_capture
from ..core.config import PROJECT_ROOT, FOREIGN_OBJECT_MODEL_PATH
from ..domain.bangle_sizes import bangle_size
from ..domain.ring_sizes import ring_size
from ..domain.workflow import BEAD_LABELS, label_key, route_for_label
from ..domain.weights import (
    stone_weight_fields,
    stone_estimation_enabled,
    weight_summary,
    without_stone_weight_estimates,
)


for module_path in (
    PROJECT_ROOT / "StoneDetection",
    PROJECT_ROOT / "Dimension",
):
    if str(module_path) not in sys.path:
        sys.path.insert(0, str(module_path))

from Classification.jewelry_classifier import (  # noqa: E402
    GOD_IDOL_SUBCLASS, JewelryZeroShotClassifier, NOT_GOLD_LABEL, PredictionResult,
)
from Classification.patch32_classifier import Patch32Classifier  # noqa: E402
from Dimension.bangle_detector import detect_bangle, gold_bangle_mask  # noqa: E402
from Dimension.finger_ring_detector import RingDimensionsUnavailable  # noqa: E402
import StoneDetection.jewel_gem_hsv_report as stone_detection  # noqa: E402


BEAD_NMS_SMALL_IOU = 0.45
BEAD_NMS_MEDIUM_IOU = 0.60
BEAD_NMS_LARGE_IOU = 0.72
BEAD_DETECTION_SCORE_THRESHOLD = 0.35
BEAD_OLD_MODEL_SCORE_THRESHOLD = 0.50
FINGER_RING_MAX_OUTER_SPAN_MM = 35.0
BANGLE_MIN_OUTER_SPAN_MM = 40.0


def _apriltag_scale_mm_per_pixel(calibration: dict[str, Any] | None) -> float:
    """Return one area-preserving scale from the AprilTag X/Y calibration."""
    calibration = calibration or {}
    if not calibration.get("available") or not calibration.get("found"):
        message = str(calibration.get("message") or "AprilTag was not detected")
        raise RuntimeError(
            f"Dimension measurement requires AprilTag calibration: {message}. "
            "Keep the complete tag visible and capture again."
        )
    try:
        scale_x = float(calibration["mm_per_pixel_x"])
        scale_y = float(calibration["mm_per_pixel_y"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("AprilTag calibration does not contain valid X/Y scales") from exc
    if not np.isfinite([scale_x, scale_y]).all() or scale_x <= 0.0 or scale_y <= 0.0:
        raise RuntimeError("AprilTag calibration scales must be finite and positive")

    # A circle's measured area spans both image axes.  The geometric mean is
    # the correct single linear scale for preserving that area when the camera
    # has a small X/Y pixel-scale difference.
    return float(math.sqrt(scale_x * scale_y))


def _ring_bangle_dimension_fallback(
    predicted_label: str,
    item_mask: np.ndarray,
    calibration: dict[str, Any] | None,
) -> tuple[str, dict[str, Any]]:
    """Resolve only ring/bangle conflicts using calibrated physical size.

    A deliberately unused 35--40 mm guard band prevents borderline or noisy
    measurements from changing the semantic prediction.
    """
    label = str(predicted_label).strip()
    evidence: dict[str, Any] = {
        "available": False,
        "applied": False,
        "input_label": label,
        "output_label": label,
    }
    if label not in {"Finger Ring", "Bangle"}:
        evidence["reason"] = "not a finger-ring/bangle prediction"
        return label, evidence

    calibration = calibration or {}
    if not calibration.get("available") or not calibration.get("found"):
        evidence["reason"] = "AprilTag calibration unavailable"
        return label, evidence

    try:
        scale_x = float(calibration["mm_per_pixel_x"])
        scale_y = float(calibration["mm_per_pixel_y"])
    except (KeyError, TypeError, ValueError):
        evidence["reason"] = "AprilTag calibration scales unavailable"
        return label, evidence
    if not np.isfinite([scale_x, scale_y]).all() or scale_x <= 0.0 or scale_y <= 0.0:
        evidence["reason"] = "AprilTag calibration scales invalid"
        return label, evidence

    foreground = np.asarray(item_mask) > 0
    points = cv2.findNonZero(foreground.astype(np.uint8))
    if points is None:
        evidence["reason"] = "item mask has no foreground"
        return label, evidence

    _, _, width_px, height_px = cv2.boundingRect(points)
    width_mm = float(width_px * scale_x)
    height_mm = float(height_px * scale_y)
    outer_span_mm = max(width_mm, height_mm)
    evidence.update(
        {
            "available": True,
            "width_mm": width_mm,
            "height_mm": height_mm,
            "outer_span_mm": outer_span_mm,
            "finger_ring_max_mm": FINGER_RING_MAX_OUTER_SPAN_MM,
            "bangle_min_mm": BANGLE_MIN_OUTER_SPAN_MM,
        }
    )

    corrected_label = label
    if label == "Bangle" and outer_span_mm <= FINGER_RING_MAX_OUTER_SPAN_MM:
        corrected_label = "Finger Ring"
        evidence["reason"] = "measured span is physically finger-ring sized"
    elif label == "Finger Ring" and outer_span_mm >= BANGLE_MIN_OUTER_SPAN_MM:
        corrected_label = "Bangle"
        evidence["reason"] = "measured span is physically bangle sized"
    else:
        evidence["reason"] = "measurement does not justify a ring/bangle override"

    evidence["applied"] = corrected_label != label
    evidence["output_label"] = corrected_label
    return corrected_label, evidence


def _bead_nms_iou_threshold(
    bbox: list[int],
    image_shape: tuple[int, ...],
) -> float:
    """Allow more overlap between detections when beads are large in-frame."""
    image_height, image_width = image_shape[:2]
    x1, y1, x2, y2 = bbox
    relative_size = max(
        max(0, x2 - x1) / max(1, image_width),
        max(0, y2 - y1) / max(1, image_height),
    )
    if relative_size >= 0.06:
        return BEAD_NMS_LARGE_IOU
    if relative_size >= 0.035:
        return BEAD_NMS_MEDIUM_IOU
    return BEAD_NMS_SMALL_IOU


def _box_iou(first: list[int], second: list[int]) -> float:
    intersection_width = max(0, min(first[2], second[2]) - max(first[0], second[0]))
    intersection_height = max(0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = intersection_width * intersection_height
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = first_area + second_area - intersection
    return float(intersection / union) if union > 0 else 0.0


def _adaptive_bead_nms(
    boxes: list[list[int]],
    scores: list[float],
    image_shape: tuple[int, ...],
    model_sources: list[str] | None = None,
) -> list[int]:
    """Greedy NMS with an IoU threshold derived from each bead's image-relative size."""
    selected: list[int] = []
    for candidate_index in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
        candidate_box = boxes[candidate_index]
        candidate_iou = _bead_nms_iou_threshold(candidate_box, image_shape)
        duplicate = False
        for selected_index in selected:
            selected_iou = _bead_nms_iou_threshold(boxes[selected_index], image_shape)
            iou_threshold = max(candidate_iou, selected_iou)
            if model_sources and model_sources[candidate_index] != model_sources[selected_index]:
                # Cross-model duplicates need stricter suppression even for large beads.
                iou_threshold = BEAD_NMS_SMALL_IOU
            if _box_iou(candidate_box, boxes[selected_index]) > iou_threshold:
                duplicate = True
                break
        if not duplicate:
            selected.append(candidate_index)
    return selected


def _box_center_in_region(bbox: list[int], region: dict[str, int] | None) -> bool:
    """Keep a full-frame detection only when its centre belongs to the requested jewel."""
    if not region:
        return True
    center_x = (bbox[0] + bbox[2]) / 2.0
    center_y = (bbox[1] + bbox[3]) / 2.0
    return (
        int(region["x"]) <= center_x < int(region["x"]) + int(region["w"])
        and int(region["y"]) <= center_y < int(region["y"]) + int(region["h"])
    )


class OnnxBeadDetector:
    def __init__(
        self,
        model_path: Path,
        providers: list[str] | None = None,
        additional_model_paths: list[Path] | None = None,
    ) -> None:
        providers = ["CPUExecutionProvider"]
        if model_path.suffix == ".xml":
            self.session = OpenVinoSession(model_path)
        else:
            self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = onnx_image_size(self.session)
        self.model_name = model_path.name
        self.model_metadata = self.session.get_modelmeta().custom_metadata_map or {}
        self.additional_detectors = [
            OnnxBeadDetector(path, providers=providers)
            for path in (additional_model_paths or [])
        ]

    def _predict(
        self, image: np.ndarray, threshold: float,
    ) -> tuple[list[list[int]], list[float]]:
        """Decode this model's boxes into the original raw image coordinates."""
        height, width = image.shape[:2]
        tensor, scale, left, top = prepare_onnx_input(image, self.input_size)
        output = np.asarray(self.session.run(None, {self.input_name: tensor})[0])
        predictions = output[0] if output.ndim == 3 and output.shape[0] == 1 else output
        if predictions.ndim == 2 and predictions.shape[0] == 5:
            predictions = predictions.T
        boxes: list[list[int]] = []
        scores: list[float] = []
        if predictions.ndim == 2 and predictions.shape[1] >= 5:
            for cx, cy, box_width, box_height, score, *_ in predictions:
                if not np.isfinite([cx, cy, box_width, box_height, score]).all() or float(score) < threshold:
                    continue
                x1 = int(round((float(cx) - float(box_width) / 2 - left) / scale))
                y1 = int(round((float(cy) - float(box_height) / 2 - top) / scale))
                x2 = int(round((float(cx) + float(box_width) / 2 - left) / scale))
                y2 = int(round((float(cy) + float(box_height) / 2 - top) / scale))
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(width - 1, x2), min(height - 1, y2)
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2])
                    scores.append(float(score))
        return boxes, scores

    def predict_full_frame(self, image: np.ndarray, threshold: float = BEAD_DETECTION_SCORE_THRESHOLD) -> list[dict]:
        """Infer every ensemble member once, before any per-jewel filtering."""
        predictions = []
        for detector in [self, *self.additional_detectors]:
            model_threshold = (BEAD_OLD_MODEL_SCORE_THRESHOLD
                               if Path(detector.model_name).stem == "beadfinder_old" else threshold)
            boxes, scores = detector._predict(image, model_threshold)
            predictions.append({"model": detector.model_name, "threshold": model_threshold,
                                "input_size": detector.input_size, "boxes": boxes, "scores": scores})
        return predictions

    def run(
        self,
        image: np.ndarray,
        threshold: float = BEAD_DETECTION_SCORE_THRESHOLD,
        detection_region: dict[str, int] | None = None,
        measurement_scale: dict[str, Any] | None = None,
        detection_mask: np.ndarray | None = None,
        predictions: list[dict] | None = None,
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        height, width = image.shape[:2]
        if detection_mask is not None and detection_mask.shape != (height, width):
            raise ValueError("Bead detection mask must match the full-frame image dimensions")
        boxes: list[list[int]] = []
        scores: list[float] = []
        model_sources: list[str] = []
        models = [self, *self.additional_detectors]
        model_results: list[dict[str, Any]] = []
        if predictions is None:
            predictions = self.predict_full_frame(image, threshold)
        for prediction in predictions:
            accepted = 0
            for box, score in zip(prediction["boxes"], prediction["scores"]):
                if not _box_center_in_region(box, detection_region):
                    continue
                if detection_mask is not None and detection_mask[
                    (box[1] + box[3]) // 2, (box[0] + box[2]) // 2,
                ] <= 0:
                    continue
                # Analysis annotates detections; keep cached model outputs independent.
                boxes.append(list(box))
                scores.append(score)
                model_sources.append(prediction["model"])
                accepted += 1
            model_results.append({
                "model": prediction["model"],
                "score_threshold": float(prediction["threshold"]),
                "model_input_size": {
                    "height": prediction["input_size"][0], "width": prediction["input_size"][1],
                },
                "region_candidate_count": accepted,
            })
        selected = _adaptive_bead_nms(boxes, scores, image.shape, model_sources)
        candidates = [
            {"bbox": boxes[index], "score": round(scores[index], 4),
             "model": model_sources[index]}
            for index in selected
        ]
        detections = [dict(candidate) for candidate in candidates]
        bead_analysis = analyze_bead_detections(image, detections, measurement_scale)
        beads_detected = bool(detections)

        # Rendering happens only after inference, NMS and size analysis finish.
        annotated = render_bead_evidence(image, detections, bead_analysis, detection_region)
        onnx_annotated = render_bead_evidence(image, detections, bead_analysis, detection_region,
                                             title="BEAD DETECTION")
        bead_status = "Beads detected" if beads_detected else "Beads not detected"
        return {
            "found": beads_detected,
            "beads_detected": beads_detected,
            "status": bead_status,
            "risk": "High" if beads_detected else "Low",
            "candidate_count": len(candidates),
            "onnx_count": len(candidates),
            "onnx_detections": candidates,
            "detections": detections,
            "count": len(detections),
            "decision_source": "onnx_ensemble" if len(models) > 1 else "onnx_detector",
            "decision_reason": (
                f"The {len(models)} detector(s) found {len(detections)} merged candidate"
                f"{'s' if len(detections) != 1 else ''} using confidence thresholds "
                + ", ".join(f"{model['model']}: {model['score_threshold']:.2f}" for model in model_results)
                + "."
            ),
            **bead_analysis,
            "models": model_results,
            "model": self.model_name,
            "score_threshold": float(threshold),
            "model_input_size": {
                "height": self.input_size[0],
                "width": self.input_size[1],
                "source": "ONNX imgsz metadata/input tensor",
            },
            "model_metadata": {
                key: self.model_metadata[key]
                for key in ("task", "imgsz", "stride", "names", "version")
                if key in self.model_metadata
            },
            "nms_iou": {
                "cross_model": BEAD_NMS_SMALL_IOU,
                "small": BEAD_NMS_SMALL_IOU,
                "medium": BEAD_NMS_MEDIUM_IOU,
                "large": BEAD_NMS_LARGE_IOU,
                "size_basis": "maximum box dimension relative to image dimensions",
            },
            "detection_region": detection_region,
        }, annotated, onnx_annotated


class AnalysisService:
    def __init__(self, repository, artifact_finalizer=None) -> None:
        self.repository = repository
        self.artifact_finalizer = artifact_finalizer
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="jewellery-analysis")
        self._model_lock = threading.RLock()
        self._classifier: JewelryZeroShotClassifier | None = None
        self._beads: OnnxBeadDetector | None = None
        self._foreign_objects: ForeignObjectDetector | None = None
        self._thread: ThreadSegmenter | None = None
        self._jewel_thread: JewelThreadClassifier | None = None
        self._real_print: RealPrintClassifier | None = None
        self._active_capture: str | None = None

    @staticmethod
    def _now() -> str:
        return datetime.now().astimezone().isoformat(timespec="milliseconds")

    def shutdown(self) -> None:
        # A running inference task cannot be cancelled safely midway through
        # native ONNX/OpenCV work. Let it finish, while cancelling work that has
        # not started, so Python does not exit underneath a native worker.
        self._executor.shutdown(wait=True, cancel_futures=True)

    @staticmethod
    def _model_enabled(state: dict, key: str) -> bool:
        return (state.get("settings_snapshot", {}).get("models") or {}).get(key, True)

    @staticmethod
    def _skipped_check(reason: str = "disabled_in_settings") -> dict:
        return {"passed": True, "skipped": True, "method": reason, "items": []}

    def preload_models(self, settings: dict | None = None) -> None:
        """Load all analysis gates before accepting captures."""
        self._get_classifier()
        self._get_beads()
        state = {"settings_snapshot": settings or {}}
        for key, load in (("foreign_objects", self._get_foreign_objects),
                          ("thread_only", self._get_jewel_thread),
                          ("real_print", self._get_real_print)):
            if self._model_enabled(state, key):
                load()

    def _get_real_print(self) -> RealPrintClassifier:
        with self._model_lock:
            if self._real_print is None:
                self._real_print = RealPrintClassifier(PROJECT_ROOT / 'models/classification/real-print-mobilenetv3.onnx')
            return self._real_print

    def _check_real_print(self,state: dict,separated: list[dict],item_dir: Path) -> dict:
        original=cv2.imread(state['paths'].get('original',''))
        if original is None: raise RuntimeError('Original camera image is unavailable for REAL/PRINT verification')
        model=self._get_real_print();origin=state['rois']['processing'];checks=[]
        for index,item in enumerate(separated,1):
            mask=(item['mask']>0).astype(np.uint8)
            if not np.any(mask): raise RuntimeError('Empty candidate mask in REAL/PRINT verification')
            x,y,w,h=cv2.boundingRect(mask);bbox=item['bbox']
            box=[origin['x']+bbox['x']+x,origin['y']+bbox['y']+y,w,h]
            views,crop_boxes=model.crops(original,box)
            paths={}
            for view,pixels in zip(('tight','context'),views):
                path=item_dir/f'item_{index:02d}_real_print_{view}.png'
                if not cv2.imwrite(str(path),pixels): raise RuntimeError('Could not archive REAL/PRINT input crop')
                paths[view]=str(path)
            checks.append(dict(item_index=index,bbox=item['bbox'],source_bbox=dict(zip(('x','y','w','h'),box)),
                crop_boxes=dict(zip(('tight','context'),crop_boxes)),paths=paths,**model.classify(views)))
        return dict(passed=bool(checks) and all(item['passed'] for item in checks),items=checks,
                    method='original_pixel_dual_crop_real_print',recapture_only=True)

    def _get_jewel_thread(self) -> JewelThreadClassifier:
        with self._model_lock:
            if self._jewel_thread is None:
                self._jewel_thread = JewelThreadClassifier(
                    PROJECT_ROOT / "models" / "classification" / "jewel-thread-small.onnx"
                )
            return self._jewel_thread

    def _get_thread(self) -> ThreadSegmenter:
        with self._model_lock:
            if self._thread is None:
                self._thread = ThreadSegmenter(PROJECT_ROOT / "models" / "segmentation" / "thread.xml")
            return self._thread

    def _get_classifier(self) -> JewelryZeroShotClassifier:
        with self._model_lock:
            if self._classifier is None:
                self._classifier = Patch32Classifier(providers=self._onnx_providers())
            return self._classifier

    @staticmethod
    def _onnx_providers() -> list[str]:
        return ["CPUExecutionProvider"]

    def _get_beads(self) -> OnnxBeadDetector:
        with self._model_lock:
            if self._beads is None:
                self._beads = OnnxBeadDetector(
                    PROJECT_ROOT / "models" / "detection" / "bead_finder.xml",
                    providers=self._onnx_providers(),
                    additional_model_paths=[
                        PROJECT_ROOT / "models" / "detection" / "beadfinder_old.xml",
                    ],
                )
            return self._beads

    def _get_foreign_objects(self) -> ForeignObjectDetector:
        with self._model_lock:
            if self._foreign_objects is None:
                self._foreign_objects = ForeignObjectDetector(FOREIGN_OBJECT_MODEL_PATH)
            return self._foreign_objects

    def _check_foreign_objects(self, state: dict[str, Any], separated: list[dict] | None = None) -> dict[str, Any]:
        paths = state["paths"]
        raw = cv2.imread(paths.get("original", ""))
        testbed_mask = cv2.imread(paths.get("testbed_source_mask", ""), cv2.IMREAD_GRAYSCALE)
        if raw is None or testbed_mask is None:
            raise RuntimeError("The raw capture or full-frame testbed mask is unavailable; recapture.")
        camera_rotation = int((state.get("settings_snapshot", {}).get("camera") or {}).get("rotation", 0))
        orientation = {"camera_rotation": camera_rotation} if camera_rotation else {}
        if separated is None:
            return self._get_foreign_objects().detect(raw, testbed_mask, **orientation)
        origin = state["rois"]["processing"]
        components = [
            {"bbox": {**item["bbox"], "x": item["bbox"]["x"] + origin["x"],
                      "y": item["bbox"]["y"] + origin["y"]}, "mask": item["mask"]}
            for item in separated
        ]
        return self._get_foreign_objects().detect(raw, testbed_mask, components=components, **orientation)

    def _verify_missed_group_components(self, state: dict, separated: list[dict], presence: dict) -> None:
        paths = state["paths"]
        raw = cv2.imread(paths["original"])
        testbed_mask = cv2.imread(paths["testbed_source_mask"], cv2.IMREAD_GRAYSCALE)
        if raw is None or testbed_mask is None:
            return
        rotation = int((state.get("settings_snapshot", {}).get("camera") or {}).get("rotation", 0))
        detector = self._get_foreign_objects()
        for item in presence["items"]:
            if item["passed"]:
                continue
            component = separated[item["source_component_index"] - 1]
            try:
                check = detector.verify_group_component(
                    raw, testbed_mask, {"bbox": item["source_bbox"], "mask": component["mask"]},
                    camera_rotation=rotation,
                )
            except Exception as exc:
                check = {"passed": False, "reason": "crop_verification_failed", "error": str(exc)}
            item["group_crop_check"] = check
            if check["passed"]:
                item.update(passed=True, reason="supported_by_group_crop")
        presence["passed"] = bool(presence["items"]) and all(item["passed"] for item in presence["items"])

    def _verify_idol_component(self, state: dict, component: dict) -> dict | None:
        if not self._model_enabled(state, "real_print") or not self._model_enabled(state, "thread_only"):
            return None
        try:
            classifier = self._get_classifier()
            rgb = cv2.cvtColor(component["crop_bgr"], cv2.COLOR_BGR2RGB)
            prediction = classifier.classify_image(Image.fromarray(rgb))
            if (prediction.jewellery_subclass or {}).get("id") != GOD_IDOL_SUBCLASS:
                return None
            paths = state["paths"]
            raw = cv2.imread(paths["original"])
            testbed = cv2.imread(paths["testbed_source_mask"], cv2.IMREAD_GRAYSCALE)
            if raw is None or testbed is None:
                return None
            rotation = int((state.get("settings_snapshot", {}).get("camera") or {}).get("rotation", 0))
            return verify_idol_instance(
                self._get_foreign_objects(), raw, testbed, source_bbox(state, component["bbox"]),
                component["mask"], camera_rotation=rotation,
            )
        except Exception:
            return None

    def _disambiguate_idol_pedestals(self, state: dict, separated: list[dict], check: dict) -> None:
        # Successful bar assignments use the existing bar review path.
        retained, pedestals = [], []
        for detection in check.get("recognized_objects", []):
            index = pedestal_component(detection, check.get("jewellery_instances", []))
            evidence = (self._verify_idol_component(state, separated[index - 1])
                        if index is not None and 1 <= index <= len(separated) else None)
            if evidence:
                pedestals.append({"detection": detection, "verification": evidence})
            else:
                retained.append(detection)
        if pedestals:
            check["recognized_objects"] = retained
            check["idol_pedestal_detections"] = pedestals

    def _verify_unmatched_idols(self, state: dict, separated: list[dict], presence: dict) -> None:
        if not any(item["passed"] for item in presence["items"]):
            return
        for item in presence["items"]:
            if item["passed"]:
                continue
            evidence = self._verify_idol_component(state, separated[item["source_component_index"] - 1])
            if evidence:
                item.update(evidence, passed=True, reason="supported_by_idol_crop")
        presence["passed"] = all(item["passed"] for item in presence["items"])

    def _check_bangle_placement(self, item: dict[str, Any], label: str) -> dict[str, Any]:
        if label_key(label) != "bangle":
            item.pop("placement_check", None)
            return {"passed": True, "method": "not_a_bangle"}
        path = (item.get("paths") or {}).get("mask")
        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE) if path else None
        evidence = check_bangle_placement(mask)
        item["placement_check"] = evidence
        return evidence

    def _reject_bangle_placement(self, state: dict[str, Any], items: list[dict[str, Any]]) -> None:
        affected = [{"item_index": int(item["index"]), "bbox": item["bbox"],
                     **item["placement_check"]} for item in items
                    if not (item.get("placement_check") or {}).get("passed", True)]
        state["placement_check"] = {"passed": False, "method": "bangle_opening_geometry",
                                    "affected_items": affected}
        state["rejection_kind"] = "placement"
        state["rejection_reason"] = PLACEMENT_MESSAGE
        state["route"] = {}
        state["result"] = {}
        # A merged component is not a reliable jewel count. Keep its evidence
        # separately, rather than presenting it as a confirmed single jewel.
        state["classification"] = {"count": 0, "items": [], "labels": [],
                                   "confirmed": False, "predicted_label": "",
                                   "confirmed_label": None}
        state["status"] = "rejected"
        state["updated_at"] = self._now()
        self.repository.save(state)
        self._save_rejected_review(state)

    def _route_for_item(self, item: dict[str, Any], label: str) -> dict[str, Any]:
        if label_key(label) != "bangle":
            item.pop("bangle_orientation", None)
            return route_for_label(label)
        paths = item.get("paths") or {}
        mask = cv2.imread(paths["mask"], cv2.IMREAD_GRAYSCALE) if paths.get("mask") else None
        image = cv2.imread(paths["working"]) if paths.get("working") else None
        evidence = detect_bangle_orientation(
            mask, gold_mask=gold_bangle_mask(image) if image is not None else None
        )
        item["bangle_orientation"] = evidence
        return route_for_label(label, bangle_orientation=evidence["orientation"])

    def _idol_group_near_tray_edge(self, state: dict, separated: list[dict],
                                  check: dict, valid_area_mask: np.ndarray | None) -> bool:
        if valid_area_mask is None or len(separated) < 2 or not self._model_enabled(state, "rim_filter"):
            return False
        if not np.any(valid_area_mask):
            return False
        left, top, width, height = cv2.boundingRect(valid_area_mask)
        edge_items = set()
        for index, item in enumerate(separated, 1):
            x, y, w, h = (item["bbox"][key] for key in ("x", "y", "w", "h"))
            horizontal = w >= 0.30 * width and min(y - top, top + height - y - h) <= 0.04 * height
            vertical = h >= 0.30 * height and min(x - left, left + width - x - w) <= 0.04 * width
            if horizontal or vertical:
                edge_items.add(index)
        if not edge_items:
            return False
        supported = component_presence_check(check, len(separated))["items"]
        return any(item["passed"] and item["source_component_index"] not in edge_items
                   and self._verify_idol_component(state, separated[item["source_component_index"] - 1])
                   for item in supported)

    def _exclude_verified_rim_strips(self, state: dict, separated: list[dict],
                                    check: dict, testbed_mask: np.ndarray | None, *,
                                    trace_coloured_rail: bool = False) -> tuple[list[dict], dict]:
        original_path = (state.get("paths") or {}).get("original")
        original_frame = cv2.imread(str(original_path)) if original_path else None
        roi = (state.get("rois") or {}).get("processing") or {}
        # Read actual pixels beyond the white-backed working testbed crop.
        evidence = rim_candidates(separated, check, testbed_mask,
                                  state.get("calibration"), state.get("testbed"),
                                  original_frame, (roi.get("x", 0), roi.get("y", 0)),
                                  trace_coloured_rail=trace_coloured_rail)
        state["rim_edge_check"] = evidence
        ignored = set()
        for record in evidence["items"]:
            if not record["candidate"]:
                continue
            index = record["source_component_index"]
            if separated[index - 1].get("recognized_object"):
                record["reason"] = "coin_bar_detected_by_segmentation"
                continue
            if record["reason"] == "unsupported_tray_rail_shadow":
                record["ignored"] = True
                ignored.add(index)
                continue
            raw = separated[index - 1]["raw_crop_bgr"]
            try:
                # Category competition alone can call a tray strip a ring.
                # Strong positive semantics/gallery evidence vetoes exclusion;
                # weak guesses never override positive instance-mask evidence.
                classifier = self._get_classifier()
                image = Image.fromarray(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
                prediction = classifier.classify_image(image)
                record["semantic_check"] = {
                    "label": prediction.label, "confidence": float(prediction.confidence),
                    "gallery_match": bool(prediction.gallery_match),
                    "is_gold_jewelry": bool(prediction.is_gold_jewelry),
                }
                if not np.isfinite(prediction.confidence) or not 0 <= prediction.confidence <= 1:
                    record["reason"] = "invalid_semantic_confidence_preserved"
                    continue
                if prediction.is_gold_jewelry and (
                    prediction.gallery_match or prediction.confidence >= SIGLIP_JEWELLERY_VETO_CONFIDENCE
                ):
                    record["reason"] = "positive_siglip_evidence_preserved"
                    continue
            except Exception as exc:
                record.update(reason="semantic_check_unavailable_preserved", error=str(exc))
                continue
            record.update(ignored=True, reason="verified_outer_rim_strip")
            ignored.add(index)
        evidence["ignored_component_indices"] = sorted(ignored)
        if not ignored:
            return separated, check
        retained = [index for index in range(1, len(separated) + 1) if index not in ignored]
        return ([separated[index - 1] for index in retained],
                remap_component_check(check, retained))

    @prioritize_capture
    def classify(self, capture_id: str, *, count_multiple_only: bool = False) -> dict[str, Any]:
        state = self.repository.get(capture_id)
        if not state:
            raise KeyError(capture_id)
        if blocks_real_print(state):
            # A detected print/review failure is latched to this capture.
            # Reclassification and correction cannot restore acceptance.
            return self._reject_unverified_capture(state,state.get('rejection_kind') or 'print_detected',
                state.get('rejection_reason') or PRINT_MESSAGE)
        for key in ("rim_edge_check", "component_presence_check", "thread_only_check",
                    "placement_check", "object_assignment_check", "rejection_regions",
                    "rejection_kind", "rejection_reason", "real_print_check", "marker_placement_check"):
            state.pop(key, None)
        image = cv2.imread(state["paths"]["working"])
        mask = cv2.imread(state["paths"]["mask"], cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise RuntimeError("The captured jewellery image or Otsu mask is unavailable")
        settings = (
            (state.get("settings_snapshot") or {}).get("analysis") or {}
        ).get("item_separation") or {}
        valid_area_path = state["paths"].get("testbed_mask")
        valid_area_mask = cv2.imread(valid_area_path, cv2.IMREAD_GRAYSCALE) if valid_area_path else None
        separated = separate_jewellery_items(
            image,
            mask,
            min_area_px=int(settings.get("min_area_px", 350)),
            min_area_ratio=float(settings.get("min_area_ratio", 0.00045)),
            padding_px=int(settings.get("padding_px", 18)),
            valid_area_mask=valid_area_mask,
        )
        original_path = state["paths"].get("original")
        separated, marker_check = resolve_marker_fragments(
            image, separated,
            original=cv2.imread(original_path) if original_path else None,
            processing_roi=(state.get("rois") or {}).get("processing"),
            tag_roi=(state.get("rois") or {}).get("working_apriltag"),
            corners=(state.get("calibration") or {}).get("corners"),
            valid_area_mask=valid_area_mask,
        )
        state["marker_placement_check"] = marker_check
        state["foreground_components"] = [
            {"source_component_index": index, "bbox": item["bbox"],
             "source_bbox": source_bbox(state, item["bbox"])}
            for index, item in enumerate(separated, 1)
        ]
        if not marker_check["passed"]:
            # These checks have not run on this attempt; do not annotate stale
            # anomalies from an earlier classification beside the marker error.
            state.pop("foreign_object_check", None)
            state.pop("other_objects", None)
            return self._reject_unverified_capture(
                state, "marker_placement", MARKER_PLACEMENT_MESSAGE,
            )
        try:
            check = (self._check_foreign_objects(state, separated)
                     if self._model_enabled(state, "foreign_objects") else self._skipped_check())
        except Exception as exc:
            # A retry must not retain old classifications when verification fails.
            state["foreign_object_check"] = {"passed": False, "detections": [],
                                             "error": str(exc), "method": "verification_failed"}
            return self._reject_unverified_capture(
                state, "verification_unavailable",
                "Object verification is unavailable. Please recapture after verification is restored.",
            )
        state["foreign_object_check"] = check
        foreign_indices = set(check.get("foreign_component_indices", []))
        state["other_objects"] = [
            {"source_component_index": index, "bbox": item["bbox"], "kind": "foreign_object"}
            for index, item in enumerate(separated, 1) if index in foreign_indices
        ]
        separated = [item for index, item in enumerate(separated, 1) if index not in foreign_indices]
        placement = check.get("placement_check") or {"passed": True}
        anomaly_blocked = blocks_jewellery_labels({"foreign_object_check": check})
        if not placement["passed"] or anomaly_blocked:
            state["rejection_kind"] = "foreign_objects" if anomaly_blocked else "placement"
            labels = ", ".join(sorted({d["label"].replace("_", " ") for d in check["detections"]}))
            state["rejection_reason"] = (
                f"Other objects detected ({labels}). Remove them and recapture."
                if anomaly_blocked else
                "Jewels are kept together. Keep them well separated and recapture the image."
            )
            # Anomaly and placement gates must pass before either classifier.
            # A valid jewel elsewhere on the tray cannot cancel an anomaly.
            state["route"] = {}
            state["result"] = {}
            state["classification"] = {"count": 0, "items": [], "labels": [],
                                       "confirmed": False, "predicted_label": "",
                                       "confirmed_label": None}
            state["status"] = "rejected"
            state["updated_at"] = self._now()
            self.repository.save(state)
            self._save_rejected_review(state)
            return state
        # Explicit anomalies/placement remain authoritative and return above.
        # Exclude proven rim strips before thread/type classification. The
        # supported jewellery crops/masks are returned byte-for-byte unchanged.
        trace_idol_rail = self._idol_group_near_tray_edge(state, separated, check, valid_area_mask)
        if trace_idol_rail:
            alternative = separate_jewellery_items(
                image, mask,
                min_area_px=int(settings.get("min_area_px", 350)),
                min_area_ratio=float(settings.get("min_area_ratio", 0.00045)),
                padding_px=int(settings.get("padding_px", 18)),
                valid_area_mask=valid_area_mask, keep_boundary_strips_separate=True,
            )
            alternative, alternative_marker = resolve_marker_fragments(
                image, alternative, original=cv2.imread(original_path) if original_path else None,
                processing_roi=(state.get("rois") or {}).get("processing"),
                tag_roi=(state.get("rois") or {}).get("working_apriltag"),
                corners=(state.get("calibration") or {}).get("corners"),
                valid_area_mask=valid_area_mask,
            )
            same_count_refined = (
                len(alternative) == len(separated)
                and any(new["bbox"] != old["bbox"] for new, old in zip(alternative, separated))
                and all(0.95 * old["area_px"] <= new["area_px"] <= old["area_px"]
                        for new, old in zip(alternative, separated))
            )
            if alternative_marker["passed"] and (len(alternative) > len(separated) or same_count_refined):
                try:
                    alternative_check = self._check_foreign_objects(state, alternative)
                except Exception:
                    alternative_check = {"passed": False}
                if (alternative_check["passed"] and not blocks_jewellery_labels({"foreign_object_check": alternative_check})
                        and alternative_check["placement_check"]["passed"]):
                    separated, check = alternative, alternative_check
                    state["marker_placement_check"] = alternative_marker
                    state["foreground_components"] = [
                        {"source_component_index": index, "bbox": item["bbox"],
                         "source_bbox": source_bbox(state, item["bbox"])}
                        for index, item in enumerate(separated, 1)
                    ]
        self._disambiguate_idol_pedestals(state, separated, check)
        if not assign_recognized_objects(check, separated):
            state["object_assignment_check"] = {"passed": False}
            return self._reject_unverified_capture(
                state, "unverified_foreground",
                "A coin or bar could not be matched to one separate object. Keep objects well separated and recapture.",
            )
        if self._model_enabled(state, "rim_filter") and not check.get("skipped"):
            separated, check = self._exclude_verified_rim_strips(
                state, separated, check, valid_area_mask, trace_coloured_rail=trace_idol_rail,
            )
        else:
            state["rim_edge_check"] = self._skipped_check()
        state["foreign_object_check"] = check
        if not separated:
            state["component_presence_check"] = component_presence_check(check, 0)
            return self._reject_unverified_capture(
                state, "unverified_foreground",
                "No verified jewellery was found. Keep the jewellery clearly visible and recapture.",
            )

        item_dir = self.repository.session_dir(capture_id) / "items"
        item_dir.mkdir(parents=True, exist_ok=True)
        # Preserve every gate input, including rejected captures, for review
        # and retraining. Keep each separated item independent of its neighbours.
        item_paths = []
        for index, item in enumerate(separated, 1):
            paths = {"raw": str(item_dir / f"item_{index:02d}_raw.png"),
                     "working": str(item_dir / f"item_{index:02d}.png"),
                     "mask": str(item_dir / f"item_{index:02d}_mask.png")}
            for key, pixels in (("raw", item["raw_crop_bgr"]),
                                ("working", item["crop_bgr"]), ("mask", item["mask"] * 255)):
                if not cv2.imwrite(paths[key], pixels):
                    raise RuntimeError(f"Could not save separated item {index}: {key}")
            item_paths.append(paths)
        presence = (component_presence_check(check, len(separated))
                    if self._model_enabled(state, "component_presence") and not check.get("skipped")
                    else self._skipped_check("anomaly_model_disabled" if check.get("skipped") else "disabled_in_settings"))
        supported_indices = {item["source_component_index"] for item in presence["items"] if item["passed"]}
        # Every separated raw item crop uses the crop-trained model, after
        # anomaly/placement checks and before jewellery-type classification.
        thread_checks = []
        for index, item in enumerate(separated, 1):
            if item.get("recognized_object"):
                result = self._skipped_check("coin_bar_detected_by_segmentation")
            elif self._model_enabled(state, "thread_only"):
                model = self._get_jewel_thread()
                result = model.classify(item["raw_crop_bgr"])
                if (index in supported_indices and result["label"] == "thread_only"
                        and result["confidence"] <= 0.75
                        and (strong_jewellery_support(check.get("jewellery_instances", []), index)
                             or detect_bangle_orientation(item["mask"])["orientation"] == "flat")):
                    result = model.recheck_quarter_turns(item["raw_crop_bgr"], result)
            else:
                result = self._skipped_check()
            thread_checks.append({
                "item_index": index, "bbox": item["bbox"], "paths": item_paths[index - 1],
                "applicable": True, **result,
            })
        state["thread_only_check"] = {
            "passed": all(item["passed"] for item in thread_checks), "items": thread_checks,
            "skipped": not self._model_enabled(state, "thread_only"),
        }
        if not state["thread_only_check"]["passed"]:
            failed = [item for item in thread_checks if not item["passed"]]
            state["rejection_kind"] = "empty_testbed" if all(item["label"] == "empty_testbed" for item in failed) else "thread_only"
            state["rejection_reason"] = " ".join(
                f"Item {item['item_index']}: " + (EMPTY_TESTBED_MESSAGE if item["label"] == "empty_testbed" else THREAD_ONLY_MESSAGE)
                for item in failed
            )
            state["route"] = {}
            state["result"] = {}
            state["classification"] = {"count": 0, "items": [], "labels": [],
                                       "confirmed": False, "predicted_label": "",
                                       "confirmed_label": None}
            state["status"] = "rejected"
            state["updated_at"] = self._now()
            self.repository.save(state)
            self._save_rejected_review(state)
            return state

        for item in presence["items"]:
            component = separated[item["source_component_index"] - 1]
            item["source_bbox"] = source_bbox(state, component["bbox"])
            retained_sources = check.get("retained_source_component_indices")
            if retained_sources:
                item["original_component_index"] = retained_sources[item["source_component_index"] - 1]
        state["component_presence_check"] = presence
        if (len(separated) > 1 and not presence["passed"]
                and any(item["passed"] for item in presence["items"])):
            # Use crops for pieces missed alongside full-frame detections in a
            # group. A scene with no verified objects still requires recapture.
            self._verify_missed_group_components(state, separated, presence)
        if not presence["passed"]:
            self._verify_unmatched_idols(state, separated, presence)
        if not presence["passed"]:
            # Do not assign a type (or learn a correction) to a shadow/edge simply
            # because the category classifier must choose a jewellery class.
            return self._reject_unverified_capture(state, "unverified_foreground", PRESENCE_MESSAGE)

        try:
            print_check = (self._check_real_print(state,separated,item_dir)
                           if self._model_enabled(state, "real_print") else {
                               **self._skipped_check(),
                               "items": [self._skipped_check() for _ in separated],
                           })
        except Exception as exc:
            state['real_print_check']=dict(passed=False,items=[],error=str(exc),recapture_only=True)
            return self._reject_unverified_capture(state,'real_print_unavailable',PRINT_UNAVAILABLE_MESSAGE)
        state['real_print_check']=print_check
        if not print_check['passed']:
            printed=any(item.get('label')=='PRINT' for item in print_check['items'])
            return self._reject_unverified_capture(state,'print_detected' if printed else 'real_print_review',
                PRINT_MESSAGE if printed else PRINT_REVIEW_MESSAGE)

        if count_multiple_only and len(separated) > 1:
            state.update(
                status="awaiting_confirmation", classification={"count": len(separated), "items": []},
                updated_at=self._now(),
            )
            return self.repository.save(state)

        classifier = self._get_classifier() if any(not item.get("recognized_object") for item in separated) else None
        classified_items: list[dict[str, Any]] = []
        for index, separated_item in enumerate(separated, start=1):
            crop_path = Path(item_paths[index - 1]["working"])
            raw_crop_path = Path(item_paths[index - 1]["raw"])
            mask_path = Path(item_paths[index - 1]["mask"])
            recognized = separated_item.get("recognized_object")
            if recognized:
                label = recognized["label"].capitalize()
                classified_items.append({
                    "index": index, "bbox": separated_item["bbox"],
                    "area_px": int(separated_item["area_px"]),
                    "paths": {**item_paths[index - 1], "prepared": str(crop_path)},
                    "predicted_label": label, "model_label": label,
                    "model_confidence": recognized["confidence"], "confidence": recognized["confidence"],
                    "decision_source": "anomaly_segmentation", "classifier_label": label,
                    "confirmed_label": None, "confirmed": False, "scores": [],
                    "thread_check": thread_checks[index - 1], "real_print_check": print_check['items'][index - 1],
                    "gold_verification_reason": "gold_content_not_verified", "gold_warning": object_warning(label),
                    "recognized_object": recognized,
                })
                continue
            raw_crop_rgb = cv2.cvtColor(
                separated_item["raw_crop_bgr"],
                cv2.COLOR_BGR2RGB,
            )
            foreign_object, semantic_reason = (
                classifier.check_non_jewelry(Image.fromarray(raw_crop_rgb))
                if self._model_enabled(state, "semantic_validation") else (False, "disabled_in_settings")
            )
            if foreign_object:
                # Keep the raw-image eliminator's decision, but finish checking
                # the other separated objects so mixed captures can be reviewed.
                raw_image = Image.fromarray(raw_crop_rgb)
                prediction = PredictionResult(
                    label=NOT_GOLD_LABEL, confidence=1.0, scores=[],
                    image_path=str(crop_path), original_image=raw_image,
                    cropped_image=raw_image, is_gold_jewelry=False,
                    gold_verification_reason=semantic_reason,
                    decision_source="strong_non_jewelry",
                )
            else:
                crop_rgb = cv2.cvtColor(separated_item["crop_bgr"], cv2.COLOR_BGR2RGB)
                prediction = classifier.classify_image(Image.fromarray(crop_rgb), image_path=str(crop_path))
            footprint_label, footprint_fallback = small_footprint_fallback(
                prediction.label, prediction.scores, separated_item["mask"],
                state.get("calibration"), gallery_match=prediction.gallery_match,
            )
            predicted_label, dimension_fallback = _ring_bangle_dimension_fallback(
                footprint_label,
                separated_item["mask"],
                state.get("calibration"),
            )
            decision_source = ("small_footprint_fallback" if footprint_fallback["applied"]
                               else prediction.decision_source)
            if dimension_fallback["applied"]:
                decision_source = "dimension_ring_bangle_fallback"
            classified_items.append({
                "index": index,
                "bbox": separated_item["bbox"],
                "area_px": int(separated_item["area_px"]),
                "paths": {
                    "raw": str(raw_crop_path),
                    "working": str(crop_path),
                    "prepared": str(crop_path),
                    "mask": str(mask_path),
                },
                "predicted_label": predicted_label,
                "thread_check": thread_checks[index - 1],
                "real_print_check": print_check['items'][index - 1],
                "model_label": prediction.model_label,
                "jewellery_subclass": prediction.jewellery_subclass,
                "model_confidence": float(prediction.model_confidence),
                "decision_source": decision_source,
                "classifier_label": prediction.label,
                "classifier_decision_source": prediction.decision_source,
                "dimension_fallback": dimension_fallback,
                "small_footprint_fallback": footprint_fallback,
                "semantic_validation_reason": semantic_reason,
                "confirmed_label": None,
                "confirmed": False,
                "confidence": (footprint_fallback["candidate_confidence"] if footprint_fallback["applied"]
                               else float(prediction.confidence)),
                "gallery_match": bool(prediction.gallery_match),
                "gallery_similarity": float(prediction.gallery_similarity),
                "gallery_support": int(prediction.gallery_support),
                "gallery_margin": float(prediction.gallery_margin),
                "gold_verification_reason": prediction.gold_verification_reason,
                "scores": [
                    {
                        "label": score.label,
                        "confidence": float(score.confidence),
                        "similarity": float(score.similarity),
                    }
                    for score in prediction.scores
                ],
            })


        for item in classified_items:
            if label_key(item["predicted_label"]) == "bangle":
                self._route_for_item(item, item["predicted_label"])

        non_jewellery = [item for item in classified_items
                         if route_for_label(item["predicted_label"])["key"] == "no_analysis"]
        state["other_objects"].extend(
            {"bbox": item["bbox"], "kind": "non_jewellery",
             "reason": item["gold_verification_reason"]} for item in non_jewellery
        )
        classified_items = [item for item in classified_items if item not in non_jewellery]
        for index, item in enumerate(classified_items, 1):
            item["index"] = index
        predicted_labels = [str(item["predicted_label"]) for item in classified_items]
        state["classification"] = {
            # These aggregate fields keep old clients and reports readable.
            "model_id": getattr(classifier, "text_model_id", ""),
            "predicted_label": ", ".join(predicted_labels),
            "confirmed_label": None,
            "confirmed": False,
            "confidence": float(np.mean([item["confidence"] for item in classified_items])) if classified_items else 0.0,
            "count": len(classified_items),
            "labels": predicted_labels,
            "items": classified_items,
        }
        if not check["passed"] or non_jewellery:
            state["rejection_kind"] = "foreign_objects" if not check["passed"] else "non_jewellery"
            state["status"] = "rejected"
            state["rejection_reason"] = "Remove the other objects from the testbed and recapture."
            state["updated_at"] = self._now()
            self.repository.save(state)
            self._save_rejected_review(state)
            return state
        for item in classified_items:
            if self._model_enabled(state, "bangle_placement"):
                self._check_bangle_placement(item, item["predicted_label"])
        if any(not (item.get("placement_check") or {}).get("passed", True) for item in classified_items):
            self._reject_bangle_placement(state, classified_items)
            return state
        annotated_path = self._save_classified_evidence(state, classified_items, confirmed=False)
        state["paths"]["evidence"] = annotated_path
        state["paths"]["classified"] = annotated_path
        state["status"] = "awaiting_confirmation"
        state["updated_at"] = self._now()
        self.repository.save(state)
        return state

    @prioritize_capture
    def confirm_and_start(
        self,
        capture_id: str,
        label: str | None,
        learn: bool,
        item_confirmations: list[dict[str, Any]] | None = None,
        override_not_gold: bool = False,
        save_only: bool = False,
        piece_count: int | None = None,
    ) -> dict[str, Any]:
        state = self.repository.get(capture_id)
        if not state:
            raise KeyError(capture_id)
        if state.get("status") == "rejected" or (state.get("foreign_object_check") or {}).get("passed") is False:
            raise RuntimeError(state.get("rejection_reason") or "Foreign objects detected; recapture.")
        if blocks_jewellery_labels(state):
            raise RuntimeError(state.get("rejection_reason") or PRESENCE_MESSAGE)
        if (state.get("thread_only_check") or {}).get("passed") is False:
            raise RuntimeError(state.get("rejection_reason") or THREAD_ONLY_MESSAGE)
        classification = state.get("classification") or {}
        classified_items = classification.get("items") or []
        if not classified_items:
            raise RuntimeError("Check the item type before confirming it")

        if save_only and state.get("status") != "awaiting_confirmation":
            raise RuntimeError("Corrections can only be saved while awaiting confirmation")

        confirmations_by_index = {
            int(item["index"]): item for item in (item_confirmations or [])
        }
        if item_confirmations and (
            len(item_confirmations) != len(classified_items)
            or set(confirmations_by_index) != {int(item["index"]) for item in classified_items}
        ):
            raise RuntimeError("Confirm one item type for every detected jewel")
        pending_confirmations: list[tuple[dict[str, Any], str, bool, dict[str, Any]]] = []
        for item in classified_items:
            confirmation = confirmations_by_index.get(int(item["index"]))
            confirmed_label = str(
                (confirmation or {}).get("label")
                or (label if len(classified_items) == 1 else "")
                or item.get("predicted_label")
                or ""
            ).strip()
            if not confirmed_label:
                raise RuntimeError(f"Choose an item type for jewel {item['index']}")
            if item.get("decision_source") == "anomaly_segmentation" and confirmed_label != item["predicted_label"]:
                raise RuntimeError("Coin/bar types come from the segmentation model. Recapture to change the detected type.")
            if (
                route_for_label(str(item.get("predicted_label") or ""))["key"] == "no_analysis"
                and route_for_label(confirmed_label)["key"] != "no_analysis"
            ):
                raise RuntimeError(
                    f"Jewel {item['index']} was classified as Not Gold Jewelry and cannot be overwritten. "
                    "Remove the object and recapture."
                )
            should_learn = bool((confirmation or {}).get("learn", learn))
            pending_confirmations.append(
                (item, confirmed_label, should_learn, self._route_for_item(item, confirmed_label))
            )

        rejected_predictions = [
            int(item["index"])
            for item in classified_items
            if route_for_label(str(item.get("predicted_label") or ""))["key"] == "no_analysis"
        ]
        rejected_confirmations = [
            int(item["index"])
            for item, confirmed_label, _should_learn, _route in pending_confirmations
            if route_for_label(confirmed_label)["key"] == "no_analysis"
        ]
        if rejected_confirmations and not save_only:
            jewels = ", ".join(str(index) for index in rejected_confirmations)
            raise RuntimeError(
                f"Jewel(s) {jewels} are confirmed as Not Gold Jewelry. "
                "Remove the object and recapture."
            )
        if rejected_predictions and not save_only:
            jewels = ", ".join(str(index) for index in rejected_predictions)
            raise RuntimeError(
                f"Jewel(s) {jewels} were classified as Not Gold Jewelry. "
                "Detailed analysis is blocked; remove the object and recapture."
            )

        for item, confirmed_label, _learn, _route in pending_confirmations:
            if self._model_enabled(state, "bangle_placement"):
                self._check_bangle_placement(item, confirmed_label)
        if any(not (item.get("placement_check") or {}).get("passed", True)
               for item, _label, _learn, _route in pending_confirmations):
            self._reject_bangle_placement(state, classified_items)
            raise RuntimeError(PLACEMENT_MESSAGE)

        confirmed_labels: list[str] = []
        routes: list[dict[str, Any]] = []
        for item, confirmed_label, should_learn, item_route in pending_confirmations:
            learn_rejection = save_only and item_route["key"] == "no_analysis"
            if item.get("decision_source") != "anomaly_segmentation" and (
                (learn_rejection or (should_learn and confirmed_label != item.get("predicted_label")))
                and confirmed_label != item.get("gallery_saved_label")
            ):
                self._get_classifier().learn_correction(item["paths"]["working"], confirmed_label)
                item["gallery_saved_label"] = confirmed_label
            if save_only:
                item["correction_label"] = confirmed_label
                continue
            item["confirmed_label"] = confirmed_label
            item["confirmed"] = True
            item["learned"] = should_learn and item.get("decision_source") != "anomaly_segmentation"
            item["route"] = item_route
            confirmed_labels.append(confirmed_label)
            routes.append(item["route"])

        if save_only:
            state["classification"] = classification
            state["updated_at"] = self._now()
            self.repository.save(state)
            return state

        classification["items"] = classified_items
        classification["confirmed_label"] = ", ".join(confirmed_labels)
        classification["confirmed_labels"] = confirmed_labels
        classification["labels"] = confirmed_labels
        classification["confirmed"] = True
        classification["not_gold_override"] = bool(rejected_predictions)
        classification["count"] = len(classified_items)
        state["piece_count"] = piece_count if piece_count is not None else len(classified_items)
        state["classification"] = classification
        state["route"] = {
            "key": "multi_item" if len(routes) > 1 else routes[0]["key"],
            "dimension": any(route.get("dimension") for route in routes),
            "beads": any(route.get("beads") for route in routes),
            "stones": any(route.get("stones") for route in routes),
            "items": routes,
        }
        annotated_path = self._save_classified_evidence(state, classified_items, confirmed=True)
        state["paths"]["evidence"] = annotated_path
        state["status"] = "processing"
        state["job"] = {
            "status": "queued",
            "stage": "Preparing",
            "message": "Preparing your results",
            "percent": 1,
            "seconds_remaining": self._estimated_total(state["route"]),
            "stage_started_epoch": time.time(),
            "stage_estimate": self._estimated_total(state["route"]),
            "error": None,
        }
        state["updated_at"] = self._now()
        self.repository.save(state)
        self._active_capture = capture_id
        self._executor.submit(self._run, capture_id)
        return state

    def _reject_unverified_capture(self, state: dict[str, Any], kind: str, reason: str) -> dict[str, Any]:
        state.update(status="rejected", rejection_kind=kind, rejection_reason=reason,
                     classification=empty_classification(), route={}, result={}, updated_at=self._now())
        self.repository.save(state)
        self._save_rejected_review(state)
        return state

    def _save_rejected_review(self, state: dict[str, Any]) -> None:
        """Best-effort display of an existing rejection; never change its gate."""
        state["rejection_regions"] = rejection_regions(state)
        state["rejection_reason"] = rejection_summary(state, state["rejection_regions"])
        self.repository.save(state)
        original = (state.get("paths") or {}).get("original")
        if not original:
            return
        try:
            photo = cv2.imread(str(original))
            if photo is None:
                return
            rendered = render_capture_review(photo, state, (state.get("classification") or {}).get("items") or [], rejected=True)
            path = self.repository.session_dir(state["id"]) / "capture" / "classified_evidence.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            if cv2.imwrite(str(path), rendered):
                state["paths"]["evidence"] = str(path)
                self.repository.save(state)
        except Exception:  # Display failures must never replace the existing rejection.
            # An export failure must not replace or bypass the original rejection.
            return

    def _save_classified_evidence(
        self,
        state: dict[str, Any],
        items: list[dict[str, Any]],
        *,
        confirmed: bool,
    ) -> str:
        image = cv2.imread(state["paths"]["original"])
        if image is None:
            raise RuntimeError("The original captured image is unavailable")
        image = render_capture_review(image, state, items, confirmed=confirmed)
        path = self.repository.session_dir(state["id"]) / "capture" / "classified_evidence.jpg"
        if not cv2.imwrite(str(path), image):
            raise RuntimeError("Could not save the classified capture image")
        return str(path)

    @staticmethod
    def _estimated_total(route: dict[str, Any]) -> int:
        item_routes = route.get("items") or [route]
        return max(3, sum(
            (8 if item_route.get("dimension") else 0)
            + (7 if item_route.get("beads") else 0)
            + (35 if item_route.get("stones") else 0)
            for item_route in item_routes
        ))

    def public_state(self, state: dict[str, Any]) -> dict[str, Any]:
        payload = json.loads(json.dumps(state))
        if blocks_real_print(payload):
            payload.setdefault('rejection_kind','print_detected')
            payload.setdefault('rejection_reason',PRINT_MESSAGE)
        if blocks_jewellery_labels(payload):
            payload.update(classification=empty_classification(), route={}, result={}, status="rejected")
            payload.setdefault("rejection_reason", "Remove the other objects and recapture.")
        if payload.get("status") == "rejected":
            payload["rejection_regions"] = rejection_regions(payload)
            payload["rejection_reason"] = rejection_summary(payload, payload["rejection_regions"])
        job = payload.get("job") or {}
        if job.get("status") in {"queued", "running"}:
            deadline = float(job.get("stage_started_epoch", time.time())) + float(job.get("stage_estimate", 0))
            job["seconds_remaining"] = max(0, int(math.ceil(deadline - time.time())))
        return payload

    def _update_job(
        self,
        state: dict[str, Any],
        stage: str,
        message: str,
        percent: int,
        estimate: int,
    ) -> None:
        state["job"] = {
            "status": "running",
            "stage": stage,
            "message": message,
            "percent": percent,
            "seconds_remaining": estimate,
            "stage_started_epoch": time.time(),
            "stage_estimate": estimate,
            "error": None,
        }
        state["updated_at"] = self._now()
        self.repository.save(state)

    @staticmethod
    def _save_json(path: Path, payload: dict[str, Any]) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return str(path)

    def _run_dimension(self, state: dict[str, Any], item: dict[str, Any] | None = None) -> dict[str, Any]:
        calibration = state.get("calibration") or {}
        paths = (item or {}).get("paths") or state["paths"]
        label = str((item or {}).get("confirmed_label") or (state.get("classification") or {}).get("confirmed_label") or "")
        is_ring = label_key(label) in {"finger ring", "ring"}
        if is_ring:
            confirmation = item if item is not None else state.get("classification") or {}
            if (confirmation.get("confirmed") is not True
                    or label_key(confirmation.get("confirmed_label")) not in {"finger ring", "ring"}):
                return {"applicable": False, "status": "skipped",
                        "reason": "Confirm the jewellery category as Finger Ring before measuring."}
        if label_key(label) == "bangle":
            target = item if item is not None else {"paths": paths}
            self._route_for_item(target, label)
            orientation = target["bangle_orientation"]
            if not orientation["measurement_allowed"]:
                return {"applicable": False, "status": "skipped",
                        "reason": orientation["reason"], "bangle_orientation": orientation}
        suffix = f"item_{int(item['index']):02d}" if item else "dimensions"

        output = self.repository.session_dir(state["id"]) / "results" / "dimensions" / f"{suffix}.png"
        output.parent.mkdir(parents=True, exist_ok=True)

        def unavailable_ring(reason: str, opening_visible: bool | None = None) -> dict[str, Any]:
            from ..analysis.annotations import add_side_panel
            image = cv2.imread(paths["working"])
            if image is None:
                raise FileNotFoundError(f"Could not load ring image: {paths['working']}")
            image = add_side_panel(image, "DIMENSION ANALYSIS", [
                ("RING MEASUREMENT", "Unavailable"), ("RETAKE GUIDANCE", reason),
            ])
            image = identify_result_image(image, jewel_reference(item))
            cv2.imwrite(str(output), image)
            return {"applicable": False, "status": "skipped", "opening_visible": opening_visible,
                    "reason": reason, "image": str(output)}

        try:
            mm_per_pixel = _apriltag_scale_mm_per_pixel(calibration)
        except RuntimeError as exc:
            if not is_ring:
                raise
            return unavailable_ring(str(exc))
        try:
            result = detect_bangle(
                paths["working"], scale=mm_per_pixel, debug=False, jewel_type=label,
            )
        except RingDimensionsUnavailable as exc:
            if not is_ring:
                raise
            return unavailable_ring(str(exc), opening_visible=False)
        annotated = cv2.imread(str(result["annotated_path"]))
        if annotated is not None:
            annotated = identify_result_image(annotated, jewel_reference(item))
            cv2.imwrite(str(output), annotated)
        return {
            "applicable": True,
            "outer_diameter_mm": result.get("od_mm"),
            "inner_diameter_mm": result.get("id_mm"),
            "bangle_size": bangle_size(result.get("id_mm")) if label_key(label) == "bangle" else None,
            **({
                "ring_size": ring_size(result.get("id_mm")),
                "opening_visible": True,
                "is_open_ring_estimate": result.get("is_open_ring_estimate", False),
                "opening_description": result.get("opening_description", "Visible; ellipse fitted"),
                "measurement_note": result.get("measurement_note", "Ellipse long axis; assumes a circular band"),
                "estimate_note": result.get("estimate_note"),
                "visible_arc_fraction": result.get("visible_arc_fraction"),
                "largest_missing_arc_degrees": result.get("largest_missing_arc_degrees"),
                "inner_circumference_mm": math.pi * result["id_mm"],
                "inner_major_axis_mm": result["inner_major_axis_px"] * mm_per_pixel,
                "inner_minor_axis_mm": result["inner_minor_axis_px"] * mm_per_pixel,
                "inner_axis_ratio": result["inner_axis_ratio"],
                "diameter_basis": result["diameter_basis"],
            } if is_ring else {}),
            "thickness_mm": result.get("wall_thickness_mm"),
            "calibration_source": "AprilTag",
            "apriltag_id": calibration.get("id"),
            "mm_per_pixel": mm_per_pixel,
            "image": str(output) if output.exists() else result.get("annotated_path"),
        }

    @staticmethod
    def _original_image(state: dict[str, Any], capture_context: dict | None = None) -> np.ndarray:
        if capture_context is not None and "original" in capture_context:
            return capture_context["original"]
        image = cv2.imread(state["paths"]["original"])
        if image is None:
            raise RuntimeError("Original full-resolution capture is unavailable")
        if capture_context is not None:
            capture_context["original"] = image
        return image

    def _run_beads(self, state: dict[str, Any], item: dict[str, Any] | None = None,
                   *, capture_context: dict | None = None) -> dict[str, Any]:
        # Preserve the full-frame scale/context used for training. Apply the
        # testbed polygon and per-jewel bounds only to the decoded predictions.
        image = self._original_image(state, capture_context)
        if image is None:
            raise RuntimeError("Could not load the original captured full-frame image")
        mask_path = state["paths"].get("testbed_source_mask")
        detection_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) if mask_path else None
        if detection_mask is None:
            raise RuntimeError("The full-frame testbed mask is unavailable; capture again")
        processing_roi = (state.get("rois") or {}).get("processing")
        if not processing_roi:
            raise RuntimeError("The testbed coordinate mapping is unavailable; capture again")
        detection_region = dict(processing_roi)
        if item is not None:
            bbox = item["bbox"]
            # The processing origin can be negative because the testbed view
            # includes virtual square padding. No resize is applied to it.
            detection_region = {
                "x": int(processing_roi["x"]) + int(bbox["x"]),
                "y": int(processing_roi["y"]) + int(bbox["y"]),
                "w": int(bbox["w"]),
                "h": int(bbox["h"]),
            }
        calibration = state.get("calibration") or {}
        measurement_scale = None
        if calibration.get("available") and calibration.get("found"):
            measurement_scale = {
                "mm_per_pixel_x": calibration.get("mm_per_pixel_x"),
                "mm_per_pixel_y": calibration.get("mm_per_pixel_y"),
            }
        detector = self._get_beads()
        predictions = None
        if capture_context is not None:
            if "bead_predictions" not in capture_context:
                capture_context["bead_predictions"] = detector.predict_full_frame(image)
            predictions = capture_context["bead_predictions"]
        result, annotated, onnx_annotated = detector.run(
            image,
            threshold=BEAD_DETECTION_SCORE_THRESHOLD,
            detection_region=detection_region,
            measurement_scale=measurement_scale,
            detection_mask=detection_mask,
            predictions=predictions,
        )
        suffix = f"item_{int(item['index']):02d}" if item else "beads"
        path = self.repository.session_dir(state["id"]) / "results" / "beads" / f"{suffix}.png"
        onnx_path = self.repository.session_dir(state["id"]) / "results" / "beads" / f"{suffix}_onnx.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        annotated = identify_result_image(annotated, jewel_reference(item))
        onnx_annotated = identify_result_image(onnx_annotated, jewel_reference(item))
        cv2.imwrite(str(path), annotated)
        cv2.imwrite(str(onnx_path), onnx_annotated)
        result["image"] = str(path)
        result["onnx_image"] = str(onnx_path)
        result["input_source"] = "full_frame"
        result["coordinate_space"] = "full_frame"
        result["region_filter"] = "box_center_in_testbed_mask_and_jewel_region"
        return result

    def _run_stones(self, state: dict[str, Any], item: dict[str, Any] | None = None,
                   *, capture_context: dict | None = None) -> dict[str, Any]:
        label = (item or {}).get("confirmed_label") or (state.get("classification") or {}).get("confirmed_label")
        if label_key(label) in {"finger ring", "ring"}:
            return {"applicable": False, "status": "skipped", "reason": "Analysis is disabled for finger rings."}
        # Preserve the established segmentation input. Raw platform context is
        # supplied separately below for final gap/material verification; the
        # working/prepared item is white-composited outside its mask.
        paths = (item or {}).get("paths") or state["paths"]
        image = cv2.imread(paths["working"])
        mask = cv2.imread(paths["mask"], cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise RuntimeError("Jewellery image or mask is unavailable")
        mask = (mask > 0).astype(np.uint8)
        thread_result = None
        thread_mask = None
        if label_key(label) in BEAD_LABELS and self._model_enabled(state, "thread_segmentation"):
            original = self._original_image(state, capture_context)
            if capture_context is None:
                source_mask, thread_metadata = self._get_thread().detect(original)
            else:
                if "thread_prediction" not in capture_context:
                    capture_context["thread_prediction"] = self._get_thread().detect(original)
                source_mask, thread_metadata = capture_context["thread_prediction"]
            # Each necklace owns its status/count; never mutate shared metadata.
            thread_result = dict(thread_metadata)
            origin = (state.get("rois") or {}).get("processing")
            if not origin:
                raise RuntimeError("Thread coordinate mapping is unavailable; capture again")
            bbox = (item or {}).get("bbox") or {"x": 0, "y": 0}
            thread_mask = project_thread_mask(source_mask, mask.shape,
                int(origin["x"]) + int(bbox["x"]), int(origin["y"]) + int(bbox["y"]))
            thread_mask = ((thread_mask > 0) & (mask > 0)).astype(np.uint8)
            found = bool(np.any(thread_mask))
            thread_result.update({"applicable": True, "found": found,
                "status": "Thread is present" if found else "Thread is not present",
                "excluded_pixels": int(np.count_nonzero(thread_mask)),
                "exclusion": "segmented_pixels_only"})
        # Preserve the original pixels for color analysis; reuse this capture's decode.
        original = self._original_image(state, capture_context)
        origin = (state.get("rois") or {}).get("processing") or {"x": 0, "y": 0}
        bbox = (item or {}).get("bbox") or {"x": 0, "y": 0}
        ox, oy = int(origin["x"]) + int(bbox["x"]), int(origin["y"]) + int(bbox["y"])
        if original is None:
            raise RuntimeError("Original full-resolution capture is unavailable for stone color analysis")
        from StoneDetection.gemstone_colors import original_color_crop
        original_color = original_color_crop(original, ox, oy, image.shape[:2])
        classification = state.get("classification") or {}
        classified_items = classification.get("items") or []
        jewel_count = int(classification.get("count") or len(classified_items) or 1)
        estimate_weight = jewel_count == 1 and state.get("piece_count", 1) == 1 and stone_estimation_enabled(state)
        if not estimate_weight:
            from StoneDetection.median_stone_analysis import analyze_median_colors
            analysis = analyze_median_colors(original_color, mask, thread_mask)
        else:
            preset_candidates = stone_detection.build_candidates_from_component_mask(
                image,
                mask,
                min_area=max(80, int(mask.size * 0.0005)),
                max_candidates=12,
                reject_border_touching=False,
                min_area_ratio_to_largest=0.01,
            )
            preset_candidates = [
                candidate
                for candidate in preset_candidates
                if stone_detection.has_enough_gold_for_stone_detection(
                    candidate["crop_bgr"], candidate["crop_mask"]
                )
            ]
            analysis_settings = (
                state.get("analysis_settings")
                or (state.get("settings_snapshot") or {}).get("analysis")
                or {}
            )
            calibration = state.get("calibration") or {}
            measurement_scale = None
            if calibration.get("available") and calibration.get("found"):
                try:
                    scale_x = float(calibration["mm_per_pixel_x"])
                    scale_y = float(calibration["mm_per_pixel_y"])
                    if np.isfinite([scale_x, scale_y]).all() and scale_x > 0 and scale_y > 0:
                        measurement_scale = {
                            "mm_per_pixel_x": scale_x,
                            "mm_per_pixel_y": scale_y,
                        }
                except (KeyError, TypeError, ValueError):
                    measurement_scale = None
            verification_image = cv2.imread(paths["raw"]) if paths.get("raw") else None
            if verification_image is None or verification_image.shape != image.shape:
                # Legacy/imported sessions may omit their independent raw crop.
                # The existing native-capture mapping is an aligned raw reference.
                verification_image = original_color
            analysis = stone_detection.analyze_image_bgr(
                image,
                original_color_bgr=original_color,
                verification_image_bgr=verification_image,
                # The application renders its final gallery below with item details.
                render_gallery=False,
                source_name=paths["prepared"],
                zoom_scale=1,
                preset_candidates=preset_candidates,
                external_mask=mask,
                stone_exclusion_mask=thread_mask,
                color_correction=analysis_settings.get("color_correction"),
                background_calibration=analysis_settings.get("background_calibration"),
                analysis_normalization=analysis_settings.get("normalization"),
                # Convert the final stone union from pixels to mm² using the same
                # AprilTag calibration used by dimension analysis.  The stone
                # risk level uses this calibrated face-up area when available.
                measurement_scale=measurement_scale,
                learned_stone_profiles=analysis_settings.get("learned_stone_profiles"),
                # OpenCV refinement keeps every accepted color-region candidate
                # without running a separate neural segmentation for each stone.
                fastsam_model=None,
                fastsam_lock=None,
            )
        report = analysis["report"]
        if thread_result is not None:
            report["thread"] = thread_result
        suffix = f"item_{int(item['index']):02d}" if item else "capture"
        output_dir = self.repository.session_dir(state["id"]) / "results" / "stones" / suffix
        output_dir.mkdir(parents=True, exist_ok=True)
        gallery_path = output_dir / "stones.png"
        risk = report.get("stone_surface_risk") or {}
        measurements = report.get("stone_measurements") or {}
        area = measurements.get("total_area_mm2")
        stones_found = bool(report["stones_found"]) if "stones_found" in report else str(risk.get("level") or "NONE") != "NONE"
        area_text = f"{float(area):.2f} mm\u00b2" if stones_found and area is not None else "Not reported"
        from StoneDetection.gemstone_colors import stone_description
        description = stone_description(
            [entry for jewel in report.get("jewels", []) for entry in jewel.get("color_predictions", [])],
            str(label or "jewellery"), stones_found,
        )
        report["stone_description"] = description
        report["reflection_notice"] = None
        gallery_weights = None
        if estimate_weight:
            # Reuse the overall result/UI calculation, including caps and ranges.
            gallery_weights = weight_summary({
                **state,
                "result": {"count": 1, "items": [{
                    "stones": {"found": stones_found, **stone_weight_fields(measurements, stones_found)},
                    "beads": ((state.get("result") or {}).get("beads") or {}),
                }]},
            })
        stone_metric = ("STONE SURFACE AREA", area_text)
        if estimate_weight:
            stone_g = gallery_weights.get("stone_g")
            stone_metric = ("STONE WEIGHT (ESTIMATED)", f"{stone_g:.2f} g" if stone_g is not None else "Unavailable")
        summary_fields = ([("RESULT", str(risk.get("status") or "No stones")), stone_metric]
                          if estimate_weight else [])
        if description["summary"]:
            summary_fields.append(("STONE INSIGHTS", description["summary"]))
            if estimate_weight:
                summary_fields.append(("NOTE", description["color_note"]))
        elif not summary_fields:
            summary_fields.append(("RESULT", str(risk.get("status") or "No stones")))
        if thread_result is not None:
            summary_fields.append(("THREAD", thread_result["status"]))
        gallery = stone_detection.build_result_gallery(analysis["jewel_views"], summary_fields=summary_fields, item_reference=jewel_reference(item), weights=gallery_weights, description_only=not estimate_weight)
        cv2.imwrite(str(gallery_path), gallery)
        report_path = self._save_json(
            output_dir / "result.json",
            report if estimate_weight else without_stone_weight_estimates(report),
        )
        result = {
            # Risk NONE includes calibrated sub-5 mm² regions suppressed as
            # likely reflections/texture rather than reported as real stones.
            **description,
            "weight_estimation_enabled": estimate_weight,
            "reflection_flagged": False,
            "reflection_notice": None,
            "found": stones_found,
            "risk_level": risk.get("level") if not estimate_weight else str(risk.get("level") or "NONE"),
            "risk_status": str(risk.get("status") or "No stones"),
            "stone_area_mm2": measurements.get("total_area_mm2") if stones_found else None,
            "measurement_basis": risk.get("basis"),
            "color_uncertain": bool(report.get("color_uncertain")),
            "image": str(gallery_path),
            "report": report_path,
        }
        if thread_result is not None:
            result["thread"] = thread_result
        if estimate_weight:
            result.update(stone_weight_fields(measurements, stones_found))
        return result

    @prioritize_capture
    def _run(self, capture_id: str) -> None:
        state = self.repository.get(capture_id)
        if not state:
            return
        if blocks_real_print(state) or state.get("status") == "rejected" or (state.get("thread_only_check") or {}).get("passed") is False:
            return
        try:
            classified_items = (state.get("classification") or {}).get("items") or []
            # Also enforce the current policy for queued captures with old routes.
            for item in classified_items:
                if label_key(item.get("confirmed_label")) in {"finger ring", "ring", "bangle"}:
                    item["route"] = self._route_for_item(item, item["confirmed_label"])
            for item in classified_items:
                if self._model_enabled(state, "bangle_placement"):
                    self._check_bangle_placement(item, item.get("confirmed_label") or "")
            if any(not (item.get("placement_check") or {}).get("passed", True) for item in classified_items):
                self._reject_bangle_placement(state, classified_items)
                state["job"] = {"status": "failed", "stage": "Placement check",
                                "message": PLACEMENT_MESSAGE, "percent": 0,
                                "seconds_remaining": 0, "error": PLACEMENT_MESSAGE}
                self.repository.save(state)
                return
            capture_context: dict[str, Any] = {}  # Lifetime is this job only.
            result_items: list[dict[str, Any]] = []
            completed_steps = 0
            total_steps = max(1, sum(
                int(bool((item.get("route") or {}).get(key)))
                for item in classified_items
                for key in ("dimension", "beads", "stones")
            ))
            for item in classified_items:
                item_result: dict[str, Any] = {
                    "index": int(item["index"]),
                    "label": item["confirmed_label"],
                    "bbox": item["bbox"],
                    "route": dict(item["route"]),
                    "bangle_orientation": item.get("bangle_orientation"),
                    "errors": [],
                    "gold_warning": item.get("gold_warning"),
                }
                route = item_result["route"]
                operations = (
                    ("dimensions", "Measuring", "Measuring jewel size", 8, self._run_dimension),
                    ("beads", "Checking beads", "Detecting round beads", 7, self._run_beads),
                    ("stones", "Checking stones", "Detecting stone regions", 35, self._run_stones),
                )
                for key, stage, message, estimate, operation in operations:
                    route_key = "dimension" if key == "dimensions" else key
                    if not route.get(route_key):
                        continue
                    percent = min(95, 5 + int((completed_steps / total_steps) * 90))
                    self._update_job(
                        state,
                        stage,
                        f"Jewel {item['index']}/{len(classified_items)}: {message}",
                        percent,
                        estimate,
                    )
                    try:
                        if key in {"beads", "stones"}:
                            item_result[key] = operation(state, item, capture_context=capture_context)
                        else:
                            item_result[key] = operation(state, item)
                    except Exception as exc:  # Keep mixed-item analysis progressing.
                        item_result["errors"].append({"stage": key, "message": str(exc)})
                    completed_steps += 1
                item_result["status"] = "complete" if not item_result["errors"] else "partial"
                result_items.append(item_result)

            result: dict[str, Any] = {
                "count": len(result_items),
                "labels": [item["label"] for item in result_items],
                "items": result_items,
            }
            # Preserve the original single-item response shape for API clients.
            if len(result_items) == 1:
                for key in ("dimensions", "beads", "stones"):
                    if key in result_items[0]:
                        result[key] = result_items[0][key]
            state = self.repository.get(capture_id) or state
            state["result"] = result
            # Persist the current routing policy for reports and reopened results.
            for item, item_result in zip((state.get("classification") or {}).get("items") or [], result_items):
                item["route"] = item_result["route"]
                if item_result.get("bangle_orientation") is not None:
                    item["bangle_orientation"] = item_result["bangle_orientation"]
            state.setdefault("route", {}).update({
                "key": "multi_item" if len(result_items) > 1 else (
                    result_items[0]["route"]["key"] if result_items else "no_analysis"
                ),
                "dimension": any(item["route"].get("dimension") for item in result_items),
                "beads": any(item["route"].get("beads") for item in result_items),
                "stones": any(item["route"].get("stones") for item in result_items),
                "items": [item["route"] for item in result_items],
            })
            if len(result_items) == 1 and state.get("piece_count", 1) == 1:
                result["stone_weight_estimation_enabled"] = stone_estimation_enabled(state)
                result["weights"] = weight_summary(state)
            if self.artifact_finalizer is not None:
                state["storage"] = {"status": "queued", "lossless": True,
                                    "processed_after_results": True,
                                    "presentation_artifacts": "compressed_on_demand"}
            state["status"] = "complete"
            warnings = sum(len(item.get("errors") or []) for item in result_items)
            state["job"] = {
                "status": "complete",
                "stage": "Complete",
                "message": "Your results are ready" if not warnings else f"Results ready with {warnings} analysis warning(s)",
                "percent": 100,
                "seconds_remaining": 0,
                "error": None,
            }
            state["updated_at"] = self._now()
            self.repository.save(state)
            if self.artifact_finalizer is not None:
                try:
                    self.artifact_finalizer.schedule(state)
                except Exception as exc:
                    # Optional storage work must never turn ready results into failure.
                    self.repository.update_storage(capture_id, state["updated_at"], {
                        "status": "partial", "lossless": True,
                        "errors": [{"path": capture_id, "message": str(exc)}],
                    })
        except Exception as exc:  # noqa: BLE001
            state = self.repository.get(capture_id) or state
            state["status"] = "failed"
            state["job"] = {
                "status": "failed",
                "stage": "Stopped",
                "message": "The jewellery could not be fully checked",
                "percent": int((state.get("job") or {}).get("percent", 0)),
                "seconds_remaining": 0,
                "error": str(exc),
            }
            state["updated_at"] = self._now()
            self.repository.save(state)
        finally:
            self._active_capture = None
