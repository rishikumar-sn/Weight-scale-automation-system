from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from .openvino_session import OpenVinoSession


class TestbedDetectionError(RuntimeError):
    pass


@dataclass(frozen=True)
class TestbedRoi:
    """A square, white-backed view whose non-white pixels are inside the testbed."""

    image: np.ndarray
    mask: np.ndarray
    source_mask: np.ndarray
    source_roi: dict[str, int]
    processing_roi: dict[str, int]
    confidence: float
    hole_validation: dict[str, Any] | None = None
    selection_validation: dict[str, Any] | None = None


class TestbedSegmenter:
    """Decode Ultralytics segmentation exports, excluding the circular tray hole."""

    __test__ = False

    def __init__(
        self,
        model_path: str | Path,
        *,
        confidence_threshold: float = 0.50,
        mask_threshold: float = 0.50,
        inset_px: int = 2,
        outer_inset_ratio: float = 0.0,
        providers: list[str] | None = None,
        exclude_circle: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Testbed segmentation model not found: {self.model_path}")
        self.confidence_threshold = float(confidence_threshold)
        self.mask_threshold = float(mask_threshold)
        self.inset_px = max(0, int(inset_px))
        self.outer_inset_ratio = max(0.0, float(outer_inset_ratio))
        if self.model_path.suffix == ".xml":
            self.session = OpenVinoSession(self.model_path)
        else:
            self.session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        model_input = self.session.get_inputs()[0]
        shape = model_input.shape
        if len(shape) != 4 or not isinstance(shape[2], int) or not isinstance(shape[3], int):
            raise RuntimeError(f"Unsupported testbed model input shape: {shape}")
        self.input_name = model_input.name
        self.input_height = int(shape[2])
        self.input_width = int(shape[3])
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.end_to_end = str(metadata.get("end2end", "")).lower() == "true"
        names = ast.literal_eval(metadata.get("names", "{0: 'test-bed'}"))
        self.names = dict(enumerate(names)) if isinstance(names, list) else names
        if set(self.names) != set(range(len(self.names))):
            raise RuntimeError(f"Unsupported segmentation classes: {self.names}")
        normalized = {str(name).lower().replace("-", "").replace("_", "").replace(" ", ""): key
                      for key, name in self.names.items()}
        # ForeignObjectDetector also reuses this decoder for its own class set.
        self.testbed_class_id = normalized.get("testbed", 0)
        self.circle_class_id = normalized.get("circle") if exclude_circle else None
        # ACZET has a continuous tray: jewellery-shaped voids in the platform
        # prediction are occlusions, not physical holes. Restore the interior.
        # On fixtures with a circle class, restore first and subtract only the
        # independently anchored physical hole below. Other decoders retain
        # their existing mask behavior when circle exclusion is enabled.
        self.fill_platform_holes = not exclude_circle or self.circle_class_id is not None

    def segment(self, image_bgr: np.ndarray, *, apriltag: dict[str, Any] | None = None,
                guide: dict[str, int] | None = None) -> TestbedRoi:
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("Testbed segmentation requires a BGR colour image")

        try:
            mask, confidence, hole, hole_validation, selection = self._detect_masks(image_bgr, apriltag, guide)
        except TestbedDetectionError:
            # Weak tray/rim contrast can suppress the correct platform proposal.
            # Re-run the same model and anchor checks on a brighter copy.
            enhanced = cv2.convertScaleAbs(image_bgr, alpha=1.3)
            mask, confidence, hole, hole_validation, selection = self._detect_masks(enhanced, apriltag, guide)
            selection["inference_variant"] = "contrast_enhanced"
        source_mask = self._clean_mask(mask, fill_holes=self.fill_platform_holes)
        if hole is not None:
            # Fill missing hole pixels, then expand its boundary so its rim cannot
            # become jewellery. Subtract AFTER platform closing/erosion.
            contours, _ = cv2.findContours(hole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(hole, contours, -1, 1, cv2.FILLED)
            size = self.inset_px * 2 + 1
            hole = cv2.dilate(hole, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
            source_mask[hole > 0] = 0
        if not np.any(source_mask):
            raise RuntimeError("The detected testbed mask is empty")
        roi = self._square_roi(image_bgr, source_mask, confidence)
        return TestbedRoi(roi.image, roi.mask, roi.source_mask, roi.source_roi,
                          roi.processing_roi, roi.confidence, hole_validation, selection)

    def _detect_masks(self, image_bgr, apriltag, guide):
        tensor, transform = self._preprocess(image_bgr)
        outputs = self.session.run(None, {self.input_name: tensor})
        prediction, prototypes = self._segmentation_outputs(outputs)
        if prediction.shape[1] != 4 + len(self.names) + prototypes.shape[1]:
            raise RuntimeError(f"Unsupported segmentation outputs: {prediction.shape}, {prototypes.shape}")
        coefficient_start = 4 + len(self.names)
        hole = None
        hole_validation = None
        if self.circle_class_id is not None:
            circle_row, circle_box, hole_validation = self._anchored_circle(
                prediction, prototypes, transform, image_bgr.shape[:2], apriltag
            )
            hole = self._decode_mask(circle_row[coefficient_start:], prototypes, circle_box,
                                     transform, image_bgr.shape[:2])
            hole = self._single_hole_mask(hole)
        source_mask, confidence, selection = self._select_testbed(
            prediction, prototypes, transform, image_bgr.shape[:2], apriltag, hole, guide
        )
        return source_mask, confidence, hole, hole_validation, selection

    def _segmentation_outputs(self, outputs):
        if len(outputs) != 2:
            raise RuntimeError("Segmentation requires detection and mask outputs")
        prediction, prototypes = map(np.asarray, outputs)
        if not getattr(self, "end_to_end", False):
            return prediction, prototypes
        if (prediction.ndim != 3 or prediction.shape[0] != 1 or prototypes.ndim != 4
                or prototypes.shape[0] != 1 or prediction.shape[2] != 6 + prototypes.shape[1]):
            raise RuntimeError(f"Unexpected end-to-end segmentation outputs: {prediction.shape}, {prototypes.shape}")
        # Ultralytics end-to-end rows are xyxy, confidence, class ID, then mask coefficients.
        rows = prediction[0]
        rows = rows[np.isfinite(rows).all(axis=1)]
        class_ids = rows[:, 5].astype(int)
        valid = ((class_ids == rows[:, 5]) & (class_ids >= 0) & (class_ids < len(self.names))
                 & (rows[:, 4] > 0) & np.all(rows[:, 2:4] > rows[:, :2], axis=1))
        rows, class_ids = rows[valid], class_ids[valid]
        decoded = np.zeros((len(rows), 4 + len(self.names) + prototypes.shape[1]), dtype=prediction.dtype)
        decoded[:, :2] = (rows[:, :2] + rows[:, 2:4]) / 2
        decoded[:, 2:4] = rows[:, 2:4] - rows[:, :2]
        decoded[np.arange(len(rows)), 4 + class_ids] = rows[:, 4]
        decoded[:, 4 + len(self.names):] = rows[:, 6:]
        return decoded.T[None], prototypes

    def _select_testbed(self, prediction, prototypes, transform, source_shape,
                        apriltag, hole=None, guide=None):
        """Physical anchors establish validity; a loose guide only breaks close ties.

        Check the filled outer contour before trimming the rim or subtracting the
        tag/fixture. A segmentation can legitimately omit their interior pixels.
        Never clip the selected mask to the guide, even when the guide is stale.
        """
        points = np.asarray((apriltag or {}).get("corners", []), dtype=np.float64)
        if (not (apriltag or {}).get("found") or points.shape != (4, 2)
                or not np.isfinite(points).all()
                or abs(cv2.contourArea(points.astype(np.float32))) < 1):
            raise RuntimeError("Keep the AprilTag visible and recapture.")
        height, width = source_shape
        pixels = np.rint(points).astype(np.int32)
        if (np.any(pixels < 0) or np.any(pixels[:, 0] >= width)
                or np.any(pixels[:, 1] >= height)):
            raise RuntimeError("Keep the entire AprilTag inside the image and recapture.")
        rows = np.asarray(prediction)[0].T
        scores = rows[:, 4 + self.testbed_class_id]
        valid = np.flatnonzero(np.isfinite(rows).all(axis=1)
                               & (scores >= self.confidence_threshold)
                               & (rows[:, 2] > 0) & (rows[:, 3] > 0))
        if not len(valid):
            self._best_detection(prediction)  # Preserve the confidence diagnostic.
        boxes = [[float(rows[i, 0] - rows[i, 2] / 2),
                  float(rows[i, 1] - rows[i, 3] / 2),
                  float(rows[i, 2]), float(rows[i, 3])] for i in valid]
        # Collapse near-identical proposals before decoding full-resolution masks.
        keep = cv2.dnn.NMSBoxes(boxes, scores[valid].tolist(), 0.0, .85)
        candidates = []
        for offset in np.asarray(keep).reshape(-1):
            index = valid[int(offset)]
            row = rows[index]
            cx, cy, w, h = row[:4]
            box = np.array([cx-w/2, cy-h/2, cx+w/2, cy+h/2], np.float32)
            mask = self._decode_mask(row[4 + len(self.names):], prototypes, box,
                                     transform, source_shape)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            # Only one connected physical tray can contain both anchors.
            for contour in contours:
                if not all(cv2.pointPolygonTest(contour, tuple(map(float, point)), False) >= 0
                           for point in points):
                    continue
                outer = np.zeros(source_shape, np.uint8)
                cv2.drawContours(outer, [contour], -1, 1, cv2.FILLED)
                hole_share = None
                if hole is not None:
                    hole_share = float(np.count_nonzero(hole & outer) / max(1, np.count_nonzero(hole)))
                    if hole_share < .95:
                        continue
                guide_share = 0.0
                if guide:
                    x1, y1 = max(0, guide["x"]), max(0, guide["y"])
                    x2 = min(width, guide["x"] + guide["w"])
                    y2 = min(height, guide["y"] + guide["h"])
                    if x2 > x1 and y2 > y1:
                        guide_share = float(np.count_nonzero(outer[y1:y2, x1:x2])
                                            / max(1, np.count_nonzero(outer)))
                confidence = float(scores[index])
                # At most two confidence points: the optional reference cannot
                # rescue invalid anchors or outweigh a clear model preference.
                rank = confidence + .02 * guide_share
                evidence = {"anchor": "apriltag_and_circle" if hole is not None else "apriltag",
                            "tag_inside": True, "hole_inside_share": hole_share,
                            "guide_applied": bool(guide), "guide_overlap_share": guide_share,
                            "guide_bonus": .02 * guide_share}
                candidates.append((rank, confidence, mask & outer, evidence))
        if not candidates:
            raise TestbedDetectionError("No testbed contains the AprilTag and required tray fixture; recapture.")
        _, confidence, mask, evidence = max(candidates, key=lambda candidate: candidate[:2])
        evidence["valid_candidates"] = len(candidates)
        return mask, confidence, evidence

    def _anchored_circle(self, prediction, prototypes, transform, source_shape, apriltag):
        """Locate the fixed Essae fixture in AprilTag coordinates, not by score alone.

        The installed tray has its fixture about 121 mm along the tag's negative
        Y axis from corner zero. Coordinates are in printed marker widths, so
        translation, camera rotation and image scale do not change this layout.
        Other tray layouts must supply their own geometry before using this rule.
        """
        points = np.asarray((apriltag or {}).get("corners", []), dtype=np.float64)
        if not (apriltag or {}).get("found") or points.shape != (4, 2) or not np.isfinite(points).all():
            raise RuntimeError("Remove the object on the marker and recapture.")
        canonical = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
        matrix, _, rank, _ = np.linalg.lstsq(
            np.column_stack((points, np.ones(4))), canonical, rcond=None
        )
        if rank < 3 or np.linalg.cond(matrix[:2]) > 2.0:
            raise RuntimeError("Keep the marker and circular hole visible and recapture.")
        rows = np.asarray(prediction)[0].T
        scores = rows[:, 4 + self.circle_class_id]
        valid = np.flatnonzero(np.isfinite(rows).all(axis=1)
                               & (scores >= self.confidence_threshold)
                               & (rows[:, 2] > 0) & (rows[:, 3] > 0))
        candidates = []
        for index in valid:
            row = rows[index]
            cx, cy, width, height = row[:4]
            box = np.array([cx-width/2, cy-height/2, cx+width/2, cy+height/2], np.float32)
            mask = self._decode_mask(row[4 + len(self.names):], prototypes, box, transform, source_shape)
            mask = self._single_hole_mask(mask)
            if not np.any(mask):
                continue
            x, y, w, h = cv2.boundingRect(mask)
            centre = np.array([x + w/2, y + h/2, 1.0]) @ matrix
            span_x = np.linalg.norm(np.array([w, 0.0]) @ matrix[:2])
            span_y = np.linalg.norm(np.array([0.0, h]) @ matrix[:2])
            distance = float(np.linalg.norm(centre - [-0.35, -12.1]))
            if distance <= 0.9 and 1.3 <= span_x <= 2.3 and 1.3 <= span_y <= 2.3:
                candidates.append((distance, -float(scores[index]), row, box, centre, (x, y, w, h)))
        if not candidates:
            raise TestbedDetectionError("Keep the circular hole clear and visible and recapture.")
        _, negative_score, row, box, centre, bounds = min(candidates, key=lambda candidate: (candidate[1], candidate[0]))
        return row, box, {"anchor": "apriltag", "confidence": -negative_score,
                          "centre_in_tag_widths": centre.tolist(),
                          "bbox": dict(zip(("x", "y", "w", "h"), bounds))}

    @staticmethod
    def _single_hole_mask(mask: np.ndarray) -> np.ndarray:
        """One physical fixture hole, never several disconnected circle blobs."""
        count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
        if count <= 1:
            return np.zeros_like(mask)
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        hole = (labels == largest).astype(np.uint8)
        contours, _ = cv2.findContours(hole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(hole, contours, -1, 1, cv2.FILLED)
        return hole

    def _preprocess(self, image_bgr: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        height, width = image_bgr.shape[:2]
        scale = min(self.input_width / width, self.input_height / height)
        resized_width = max(1, int(round(width * scale)))
        resized_height = max(1, int(round(height * scale)))
        left = (self.input_width - resized_width) // 2
        top = (self.input_height - resized_height) // 2
        canvas = np.full((self.input_height, self.input_width, 3), 114, dtype=np.uint8)
        canvas[top : top + resized_height, left : left + resized_width] = cv2.resize(
            image_bgr, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
        )
        tensor = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        return tensor, {
            "scale": scale,
            "left": left,
            "top": top,
            "resized_width": resized_width,
            "resized_height": resized_height,
        }

    def _best_detection(
        self, prediction: np.ndarray, class_id: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, float]:
        rows = np.asarray(prediction, dtype=np.float32)
        if rows.ndim != 3 or rows.shape[0] != 1:
            raise RuntimeError(f"Unsupported testbed detection output shape: {rows.shape}")
        rows = rows[0].T
        if rows.shape[1] < 6:
            raise RuntimeError(f"Unsupported testbed prediction width: {rows.shape[1]}")
        if class_id is None:
            class_id = getattr(self, "testbed_class_id", 0)
        scores = rows[:, 4 + class_id]
        valid = np.flatnonzero(np.isfinite(rows).all(axis=1) & (scores >= self.confidence_threshold)
                               & (rows[:, 2] > 0) & (rows[:, 3] > 0))
        if not len(valid):
            best = float(np.nanmax(scores)) if scores.size else 0.0
            raise TestbedDetectionError(
                f"Testbed was not detected (best confidence {best:.3f}, "
                f"required {self.confidence_threshold:.3f})"
            )
        index = int(valid[np.argmax(scores[valid])])
        row = rows[index]
        center_x, center_y, width, height = row[:4]
        box = np.array(
            [center_x - width / 2, center_y - height / 2, center_x + width / 2, center_y + height / 2],
            dtype=np.float32,
        )
        return row, box, float(scores[index])

    def _decode_mask(
        self,
        coefficients: np.ndarray,
        prototypes: np.ndarray,
        box: np.ndarray,
        transform: dict[str, Any],
        source_shape: tuple[int, int],
    ) -> np.ndarray:
        proto = np.asarray(prototypes, dtype=np.float32)
        if proto.ndim != 4 or proto.shape[0] != 1:
            raise RuntimeError(f"Unsupported testbed mask output shape: {proto.shape}")
        proto = proto[0]
        channels, mask_height, mask_width = proto.shape
        if coefficients.shape[0] != channels:
            raise RuntimeError(
                f"Mask coefficient count {coefficients.shape[0]} does not match {channels} prototypes"
            )
        logits = coefficients @ proto.reshape(channels, -1)
        mask = (1.0 / (1.0 + np.exp(-np.clip(logits, -80.0, 80.0)))).reshape(
            mask_height, mask_width
        )

        scaled_box = box.copy()
        scaled_box[[0, 2]] *= mask_width / self.input_width
        scaled_box[[1, 3]] *= mask_height / self.input_height
        x1, y1, x2, y2 = scaled_box
        columns = np.arange(mask_width, dtype=np.float32)[None, :]
        rows = np.arange(mask_height, dtype=np.float32)[:, None]
        mask *= (columns >= x1) & (columns < x2) & (rows >= y1) & (rows < y2)
        mask = cv2.resize(mask, (self.input_width, self.input_height), interpolation=cv2.INTER_LINEAR)

        left = int(transform["left"])
        top = int(transform["top"])
        resized_width = int(transform["resized_width"])
        resized_height = int(transform["resized_height"])
        mask = mask[top : top + resized_height, left : left + resized_width]
        source_height, source_width = source_shape
        mask = cv2.resize(mask, (source_width, source_height), interpolation=cv2.INTER_LINEAR)
        return (mask >= self.mask_threshold).astype(np.uint8)

    def _clean_mask(self, mask: np.ndarray, *, fill_holes: bool = False) -> np.ndarray:
        binary = (mask > 0).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if count <= 1:
            return np.zeros_like(binary)
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        binary = (labels == largest).astype(np.uint8)
        if fill_holes:
            # Objects on the platform may leave gaps in its prediction. Restore
            # the interior before subtracting the independently detected hole.
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(binary, contours, -1, 1, cv2.FILLED)
        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            iterations=1,
        )
        # The tray prediction includes its raised rim. Its width scales with
        # the tray in the camera frame, rather than with a fixed pixel count.
        # Keep this outer margin independent of the circular-hole expansion:
        # widening the hole would unnecessarily erase nearby jewellery.
        _, _, width, height = cv2.boundingRect(binary)
        inset = max(self.inset_px, int(round(min(width, height) * getattr(self, "outer_inset_ratio", 0.0))))
        if inset:
            size = inset * 2 + 1
            binary = cv2.erode(
                binary,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)),
                iterations=1,
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        return binary

    @staticmethod
    def _square_roi(image_bgr: np.ndarray, source_mask: np.ndarray, confidence: float) -> TestbedRoi:
        x, y, width, height = cv2.boundingRect(source_mask)
        if width <= 0 or height <= 0:
            raise RuntimeError("Could not calculate testbed bounds")
        side = max(width, height)
        pad_left = (side - width) // 2
        pad_top = (side - height) // 2
        cropped_image = image_bgr[y : y + height, x : x + width]
        cropped_mask = source_mask[y : y + height, x : x + width]
        square_image = np.full((side, side, 3), 255, dtype=np.uint8)
        square_mask = np.zeros((side, side), dtype=np.uint8)
        target = square_image[pad_top : pad_top + height, pad_left : pad_left + width]
        target_mask = square_mask[pad_top : pad_top + height, pad_left : pad_left + width]
        target[cropped_mask > 0] = cropped_image[cropped_mask > 0]
        target_mask[cropped_mask > 0] = 1
        return TestbedRoi(
            image=square_image,
            mask=square_mask,
            source_mask=source_mask,
            source_roi={"x": x, "y": y, "w": width, "h": height},
            # This virtual square origin maps coordinates in the padded output
            # back to the original camera frame without losing the white padding.
            processing_roi={
                "x": x - pad_left,
                "y": y - pad_top,
                "w": side,
                "h": side,
            },
            confidence=confidence,
        )
