from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def roi_to_pixels(roi: dict[str, Any] | None, width: int, height: int) -> dict[str, int] | None:
    if not roi:
        return None
    x = max(0, min(width - 1, int(round(float(roi["x"]) * width))))
    y = max(0, min(height - 1, int(round(float(roi["y"]) * height))))
    w = max(1, int(round(float(roi["width"]) * width)))
    h = max(1, int(round(float(roi["height"]) * height)))
    w = min(w, width - x)
    h = min(h, height - y)
    return {"x": x, "y": y, "w": w, "h": h}


def translate_roi_to_crop(
    child: dict[str, int] | None,
    parent: dict[str, int] | None,
    crop_width: int,
    crop_height: int,
) -> dict[str, int] | None:
    if not child:
        return None
    x = child["x"] - (parent["x"] if parent else 0)
    y = child["y"] - (parent["y"] if parent else 0)
    x2 = min(crop_width, x + child["w"])
    y2 = min(crop_height, y + child["h"])
    x = max(0, x)
    y = max(0, y)
    if x2 <= x or y2 <= y:
        return None
    return {"x": x, "y": y, "w": x2 - x, "h": y2 - y}


def crop(image: np.ndarray, roi: dict[str, int] | None) -> np.ndarray:
    if not roi:
        return image.copy()
    return image[roi["y"] : roi["y"] + roi["h"], roi["x"] : roi["x"] + roi["w"]].copy()


def detect_apriltag(
    image: np.ndarray,
    roi: dict[str, int] | None,
    marker_id: int,
    width_mm: float,
    height_mm: float,
) -> dict[str, Any]:
    if not hasattr(cv2, "aruco") or not hasattr(cv2.aruco, "DICT_APRILTAG_36h11"):
        raise RuntimeError("AprilTag support is unavailable in OpenCV")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    detectors = []
    # APRILTAG selects AprilTag's quad detector, not just a corner refinement.
    # It finds the small printed platform marker that the default ArUco contour
    # detector can reject. Keep the contour detector as a compatibility fallback.
    for method in (cv2.aruco.CORNER_REFINE_APRILTAG, cv2.aruco.CORNER_REFINE_SUBPIX):
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = method
        detectors.append(cv2.aruco.ArucoDetector(dictionary, parameters))

    # The configured ROI is a speed hint, not a hard dependency. Camera or
    # platform movement can leave the tag visible while making that crop too
    # tight for AprilTag's required surrounding border. Retry on the complete
    # frame before declaring calibration unavailable.
    selected = None
    attempts = [(None, "raw", "full_frame_fallback")]
    if roi is not None:
        height, width = image.shape[:2]
        pad = max(8, min(roi["w"], roi["h"]) // 2)
        x, y = max(0, roi["x"] - pad), max(0, roi["y"] - pad)
        expanded = {"x": x, "y": y,
                    "w": min(width, roi["x"] + roi["w"] + pad) - x,
                    "h": min(height, roi["y"] + roi["h"] + pad) - y}
        attempts = [
            (roi, "raw", "configured_roi"),
            *attempts,
            (expanded, "raw", "expanded_roi"),
            (roi, "denoised", "configured_roi_denoised"),
            (expanded, "enhanced", "expanded_roi_enhanced"),
        ]
    attempts.append((None, "enhanced", "full_frame_enhanced"))
    for detection_roi, mode, detection_scope in attempts:
        gray = cv2.cvtColor(crop(image, detection_roi), cv2.COLOR_BGR2GRAY)
        if mode != "raw":
            # Median filtering can recover a noisy border. Keep the same tag
            # decoder and use the configured region for this retry.
            gray = cv2.medianBlur(gray, 3)
        if mode == "enhanced":
            gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        for detector in detectors:
            corners, ids, _ = detector.detectMarkers(gray)
            if ids is not None and marker_id in ids.reshape(-1).tolist():
                selected = corners[ids.reshape(-1).tolist().index(marker_id)][0]
                break
        if selected is not None:
            break
    if selected is None:
        raise RuntimeError(
            f"AprilTag {marker_id} could not be read. Keep the entire marker visible and recapture."
        )
    points = selected.astype(np.float32)
    if detection_roi:
        points[:, 0] += detection_roi["x"]
        points[:, 1] += detection_roi["y"]
    top = float(np.linalg.norm(points[1] - points[0]))
    right = float(np.linalg.norm(points[2] - points[1]))
    bottom = float(np.linalg.norm(points[3] - points[2]))
    left = float(np.linalg.norm(points[0] - points[3]))
    horizontal_px = (top + bottom) / 2.0
    vertical_px = (left + right) / 2.0
    return {
        "found": True,
        "id": marker_id,
        "detection_scope": detection_scope,
        "corners": points.tolist(),
        "mm_per_pixel_x": width_mm / max(horizontal_px, 1e-6),
        "mm_per_pixel_y": height_mm / max(vertical_px, 1e-6),
    }


def apriltag_roi_from_detection(
    image_shape: tuple[int, ...],
    detection: dict[str, Any],
    *,
    padding_ratio: float = 0.35,
    minimum_padding_px: int = 8,
) -> dict[str, int]:
    """Build a clipped rectangular ROI around detected tag corners.

    The extra band includes the printed tag's quiet zone and a little platform
    background, ensuring thresholding cannot retain a dark fringe around it.
    """
    height, width = image_shape[:2]
    points = np.asarray(detection.get("corners"), dtype=np.float32).reshape(-1, 2)
    if len(points) != 4 or not np.isfinite(points).all():
        raise ValueError("AprilTag detection does not contain four valid corners")

    tag_width = max(
        float(np.linalg.norm(points[1] - points[0])),
        float(np.linalg.norm(points[2] - points[3])),
    )
    tag_height = max(
        float(np.linalg.norm(points[2] - points[1])),
        float(np.linalg.norm(points[3] - points[0])),
    )
    pad_x = max(int(minimum_padding_px), int(np.ceil(tag_width * max(0.0, padding_ratio))))
    pad_y = max(int(minimum_padding_px), int(np.ceil(tag_height * max(0.0, padding_ratio))))
    x1 = max(0, int(np.floor(float(points[:, 0].min()))) - pad_x)
    y1 = max(0, int(np.floor(float(points[:, 1].min()))) - pad_y)
    x2 = min(width, int(np.ceil(float(points[:, 0].max()))) + pad_x + 1)
    y2 = min(height, int(np.ceil(float(points[:, 1].max()))) + pad_y + 1)
    return {"x": x1, "y": y1, "w": max(1, x2 - x1), "h": max(1, y2 - y1)}


def roi_to_normalized(roi: dict[str, int], width: int, height: int) -> dict[str, float]:
    return {
        "x": roi["x"] / width,
        "y": roi["y"] / height,
        "width": roi["w"] / width,
        "height": roi["h"] / height,
    }


def marker_ignore_mask(shape: tuple[int, ...], roi: dict[str, int] | None) -> np.ndarray:
    mask = np.zeros(shape[:2], dtype=np.uint8)
    if roi:
        pad = max(5, int(round(max(roi["w"], roi["h"]) * 0.08)))
        x1 = max(0, roi["x"] - pad)
        y1 = max(0, roi["y"] - pad)
        x2 = min(shape[1], roi["x"] + roi["w"] + pad)
        y2 = min(shape[0], roi["y"] + roi["h"] + pad)
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    return mask


def _threshold(image: np.ndarray, white_background: bool) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    if white_background:
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        _, fixed = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY_INV)
        result = cv2.bitwise_or(otsu, fixed)
    else:
        result = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 10
        )
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((3, 3), np.uint8), iterations=1)
    hue, saturation, value = cv2.split(hsv)
    color = ((saturation > 45) & (value > 28) & (((hue >= 5) & (hue <= 110)) | (hue >= 125)))
    color = cv2.dilate(
        color.astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )
    result = cv2.bitwise_or(result, edges)
    result = cv2.bitwise_or(result, color)
    return cv2.morphologyEx(
        result,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=2,
    )


def _score(mask: np.ndarray) -> float:
    binary = (mask > 0).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    inner = []
    border = []
    h, w = binary.shape
    minimum = max(80, int(binary.size * 0.0005))
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < minimum:
            continue
        x, y, cw, ch = (int(stats[index, key]) for key in (
            cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT
        ))
        (border if x <= 1 or y <= 1 or x + cw >= w - 1 or y + ch >= h - 1 else inner).append(area)
    if not inner:
        return -1_000_000.0
    ratio = float(binary.mean())
    return max(inner) + len(inner) * 250 - (max(border, default=0) * 0.75) - (binary.size * ratio if ratio > 0.45 else 0)


def build_jewellery_mask(image: np.ndarray, erase_mask: np.ndarray | None = None, *,
                         adaptive_only: bool = False) -> tuple[np.ndarray, np.ndarray]:
    corners = [image[0, 0], image[0, -1], image[-1, 0], image[-1, -1]]
    preferred_white = float(np.mean([item.mean() for item in corners])) > 180
    masks = ([_threshold(image, False)] if adaptive_only
             else [_threshold(image, preferred_white), _threshold(image, not preferred_white)])
    padded_erase: np.ndarray | None = None
    if erase_mask is not None:
        padded_erase = cv2.dilate(
            (erase_mask > 0).astype(np.uint8),
            np.ones((25, 25), np.uint8),
            iterations=1,
            # The crop exterior is also outside the valid analysis area.
            # A testbed can reach the crop edge with no zero-mask pixels
            # left there; include that exterior when expanding the erase
            # region so a surviving tray rim cannot become another jewel.
            borderType=cv2.BORDER_CONSTANT,
            borderValue=1,
        )
        # Score the same valid area that will be returned. A complex necklace
        # can touch the testbed boundary and connect the useful adaptive mask
        # to the platform outline. Scoring before removing that outline makes
        # both candidates appear border-connected and can select the fallback
        # mask that covers the entire gray platform.
        for candidate in masks:
            candidate[padded_erase > 0] = 0
    mask = max(masks, key=_score)
    if padded_erase is not None:
        mask[padded_erase > 0] = 0
    mask = (mask > 0).astype(np.uint8)
    prepared = np.full_like(image, 255)
    prepared[mask > 0] = image[mask > 0]
    return prepared, mask


def _restore_enclosed_dark_regions(
    image: np.ndarray,
    component_mask: np.ndarray,
) -> np.ndarray:
    """Restore dark stone interiors lost by local adaptive thresholding.

    A polished black stone can be nearly uniform in its centre. Adaptive
    thresholding then retains its reflective rim but treats the centre like
    background. Only dark holes fully enclosed by the selected jewellery
    component are restored; ordinary openings retain the sampled background
    colour and remain empty.
    """
    component = (component_mask > 0).astype(np.uint8)
    component_area = int(cv2.countNonZero(component))
    if component_area <= 0:
        return component

    inverse = (component == 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(inverse, connectivity=8)
    if count <= 1:
        return component

    border_labels = set(
        np.unique(
            np.concatenate(
                (labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1])
            )
        ).tolist()
    )
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    outside_pixels = gray[component == 0]
    if outside_pixels.size == 0:
        return component
    background_luma = float(np.median(outside_pixels))
    dark_limit = background_luma - 18.0
    max_hole_area = max(16, int(round(component_area * 0.08)))
    restored = component.copy()

    for label in range(1, count):
        if label in border_labels:
            continue
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < 4 or area > max_hole_area:
            continue
        pixels = labels == label
        values = gray[pixels]
        if (
            float(np.median(values)) <= dark_limit
            and float(np.mean(values <= dark_limit)) >= 0.75
        ):
            restored[pixels] = 1

    return restored


def separate_jewellery_items(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    min_area_px: int | None = None,
    min_area_ratio: float = 0.00045,
    padding_px: int = 18,
    valid_area_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Return spatially separated jewels from the shared Otsu foreground mask.

    Each returned crop contains only its own connected component on white. This
    prevents neighbouring jewels from influencing SigLIP or a downstream
    dimension/stone detector. Objects must be placed with a visible gap; two
    touching objects are intentionally treated as one instead of inventing an
    unreliable split. With a valid-area mask, visible strands crossing the
    safety inset can establish ownership of disconnected edge fragments.
    """
    if image is None or image.size == 0:
        raise ValueError("A non-empty jewellery image is required")
    if mask is None or mask.shape[:2] != image.shape[:2]:
        raise ValueError("The jewellery mask must match the image dimensions")

    binary = (mask > 0).astype(np.uint8)
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    height, width = binary.shape
    minimum = max(
        80,
        int(min_area_px or 0),
        int(round(binary.size * max(0.0, float(min_area_ratio)))),
    )
    if valid_area_mask is not None:
        if valid_area_mask.shape[:2] != binary.shape:
            raise ValueError("The valid area mask must match the image dimensions")
        # The safety inset in build_jewellery_mask can cut a necklace's
        # chain or bead off at the platform edge. Use foreground continuity
        # only within that erased band to recover component ownership. Never
        # restore those pixels to the measurement/classification mask.
        valid = (valid_area_mask > 0).astype(np.uint8)
        inner = cv2.erode(valid, np.ones((25, 25), np.uint8),
                          borderType=cv2.BORDER_CONSTANT, borderValue=0)
        band = (valid > 0) & (inner == 0)
        continuity = binary | ((_threshold(image, False) > 0) & band).astype(np.uint8)
        _, continuity_labels = cv2.connectedComponents(continuity, connectivity=8)
        groups: dict[int, list[int]] = {}
        samples = {}
        for index in range(1, count):
            if stats[index, cv2.CC_STAT_AREA] >= minimum:
                x, y, w, h = stats[index, :4]
                local_y, local_x = np.argwhere(labels[y:y + h, x:x + w] == index)[0]
                y, x = y + local_y, x + local_x
                samples[index] = (y, x)
                groups.setdefault(int(continuity_labels[y, x]), []).append(index)
        near_edge = cv2.dilate(band.astype(np.uint8), np.ones((25, 25), np.uint8))
        _, _, tray_width, tray_height = cv2.boundingRect(valid)
        strand_labels = None
        for members in groups.values():
            # An ambiguous connection between several pieces can be the tray
            # rim. Keep the old broad foreground rule for tiny fragments only.
            if len(members) != 2:
                continue
            small, large = sorted(members, key=lambda i: stats[i, cv2.CC_STAT_AREA])
            area = int(stats[small, cv2.CC_STAT_AREA])
            fragment = labels == small
            at_edge = np.count_nonzero(fragment & (near_edge > 0)) >= area * 0.5
            tiny_edge_fragment = (area <= minimum * 2
                                  and area * 100 <= stats[large, cv2.CC_STAT_AREA]
                                  and at_edge)
            if not tiny_edge_fragment:
                _, _, fragment_width, fragment_height = stats[small, :4]
                # A long, thin rail fragment can share the colour of gold in
                # shadow. Keep it separate so the rim filter can verify it.
                if at_edge and (
                    (fragment_width >= tray_width * 0.30 and fragment_width >= 8 * fragment_height)
                    or (fragment_height >= tray_height * 0.30 and fragment_height >= 8 * fragment_width)
                ):
                    continue
                if strand_labels is None:
                    # The tray outline can connect large pieces in the general
                    # mask. Require continuous, locally dark gold-coloured
                    # pixels through the erased band, without closing gaps.
                    hue, saturation, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    background = cv2.medianBlur(gray, 31).astype(np.int16)
                    strand = (band & (hue >= 8) & (hue <= 45) & (saturation >= 45)
                              & (value > 28) & (gray < background - 12))
                    _, strand_labels = cv2.connectedComponents(binary | strand.astype(np.uint8), connectivity=8)
                if strand_labels[samples[small]] != strand_labels[samples[large]]:
                    continue
            labels[fragment] = large
            x1 = min(stats[small, 0], stats[large, 0])
            y1 = min(stats[small, 1], stats[large, 1])
            x2 = max(stats[small, 0] + stats[small, 2], stats[large, 0] + stats[large, 2])
            y2 = max(stats[small, 1] + stats[small, 3], stats[large, 1] + stats[large, 3])
            stats[large] = (x1, y1, x2 - x1, y2 - y1, stats[large, 4] + area)
            stats[small, cv2.CC_STAT_AREA] = 0
    items: list[dict[str, Any]] = []
    for component_index in range(1, count):
        area = int(stats[component_index, cv2.CC_STAT_AREA])
        if area < minimum:
            continue
        x = int(stats[component_index, cv2.CC_STAT_LEFT])
        y = int(stats[component_index, cv2.CC_STAT_TOP])
        component_width = int(stats[component_index, cv2.CC_STAT_WIDTH])
        component_height = int(stats[component_index, cv2.CC_STAT_HEIGHT])
        if component_width < 10 or component_height < 10:
            continue
        aspect = max(component_width, component_height) / max(1, min(component_width, component_height))
        extent = area / max(1, component_width * component_height)
        if aspect > 10.0 and area < minimum * 6:
            continue
        if extent < 0.01 and area < minimum * 10:
            continue

        x1 = max(0, x - max(0, padding_px))
        y1 = max(0, y - max(0, padding_px))
        x2 = min(width, x + component_width + max(0, padding_px))
        y2 = min(height, y + component_height + max(0, padding_px))
        local_component = (labels[y1:y2, x1:x2] == component_index).astype(np.uint8)
        source = image[y1:y2, x1:x2]
        local_mask = _restore_enclosed_dark_regions(source, local_component)
        crop_image = np.full((y2 - y1, x2 - x1, 3), 255, dtype=np.uint8)
        crop_image[local_mask > 0] = source[local_mask > 0]
        items.append({
            "bbox": {"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1},
            "area_px": int(cv2.countNonZero(local_mask)),
            # Keep the untouched camera pixels for models trained on natural
            # backgrounds.  ``crop_bgr`` remains the Otsu-isolated version
            # used by classification and segmentation.
            "raw_crop_bgr": source.copy(),
            "crop_bgr": crop_image,
            "mask": local_mask,
        })

    # Stable reading order makes item numbers repeatable across runs.
    items.sort(key=lambda item: (item["bbox"]["y"], item["bbox"]["x"]))
    return items


def reconnect_jewellery_fragments(
    image: np.ndarray, foreground: np.ndarray, first: dict, second: dict, scale: float,
) -> dict | None:
    """Recover a link lost during opening when the original image supports it."""
    left, right = (item["bbox"] for item in (first, second))
    x = min(left["x"], right["x"])
    y = min(left["y"], right["y"])
    x2 = max(left["x"] + left["w"], right["x"] + right["w"])
    y2 = max(left["y"] + left["h"], right["y"] + right["h"])
    source = image[y:y2, x:x2]
    parts = []
    for item in (first, second):
        box = item["bbox"]
        top, start = box["y"] - y, box["x"] - x
        part = np.zeros(source.shape[:2], dtype=np.uint8)
        part[top:top + box["h"], start:start + box["w"]] = item["mask"] > 0
        parts.append(part > 0)
    if np.any(parts[0] & parts[1]):
        return None
    distance = cv2.distanceTransform((~parts[0]).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    if distance[parts[1]].min() * scale > 2:
        return None

    # Require both the pre-opening foreground and the warm metal pixels to
    # connect the parts. A grey shadow in the pre-opening mask cannot join them.
    warm = cv2.inRange(cv2.cvtColor(source, cv2.COLOR_BGR2HSV), (7, 40, 40), (48, 255, 255))
    for pixels in (foreground[y:y2, x:x2], warm):
        count, labels = cv2.connectedComponents((pixels > 0).astype(np.uint8), connectivity=8)
        signatures = [np.bincount(labels[part], minlength=count)[1:] for part in parts]
        if not np.any((signatures[0] >= 0.5 * parts[0].sum()) & (signatures[1] >= 0.5 * parts[1].sum())):
            return None

    # The link is evidence for ownership only. Keep exactly the original item
    # pixels so the analysis never gains shadow or interpolated foreground.
    union = parts[0] | parts[1]
    isolated = np.full_like(source, 255)
    isolated[union] = source[union]
    return {
        "bbox": {"x": x, "y": y, "w": x2 - x, "h": y2 - y},
        "area_px": int(np.count_nonzero(union)),
        "raw_crop_bgr": source.copy(),
        "crop_bgr": isolated,
        "mask": union.astype(np.uint8),
    }


def group_photo_outlines(image: np.ndarray, roi: dict, valid_mask: np.ndarray,
                         marker_roi: dict | None, count: int) -> list[tuple[int, int, int, int]]:
    """Locate presentation-only outlines on a group photo using the tray geometry."""
    x, y, w, h = (roi[key] for key in ("x", "y", "w", "h"))
    if x < 0 or y < 0 or x + w > image.shape[1] or y + h > image.shape[0] or valid_mask.shape != (h, w):
        return []
    tray = image[y:y + h, x:x + w].copy()
    erase = cv2.bitwise_or(marker_ignore_mask(tray.shape, marker_roi),
                           np.where(valid_mask > 0, 0, 255).astype(np.uint8))
    tray[erase > 0] = 255
    _, mask = build_jewellery_mask(tray, erase)
    pieces = separate_jewellery_items(tray, mask, min_area_px=180, min_area_ratio=0.00015, padding_px=0)
    band = min(w, h) * 0.085
    boxes = []
    for piece in pieces:
        left, top, width, height = (piece["bbox"][key] for key in ("x", "y", "w", "h"))
        horizontal_rim = width >= 3 * height and height < band / 2 and min(top, h - top - height) + height <= band
        vertical_rim = height >= 3 * width and width < band / 2 and min(left, w - left - width) + width <= band
        if not horizontal_rim and not vertical_rim:
            boxes.append((x + left, y + top, x + left + width - 1, y + top + height - 1))
    return boxes if len(boxes) == count else []
