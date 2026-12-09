"""Conservative, calibrated exclusion of unsupported outer tray-rim strips.

Position alone never establishes that a component is a rim. Missing or
ambiguous evidence retains the component for the existing rejection gates.
"""
from __future__ import annotations

from copy import deepcopy
import cv2
import numpy as np

from .component_presence import component_presence_check


RIM_BAND_MM = 5.0
MAX_STRIP_THICKNESS_MM = 3.0
MAX_REGISTERED_STRIP_THICKNESS_MM = 4.0
MIN_STRIP_ASPECT = 3.0
SIGLIP_JEWELLERY_VETO_CONFIDENCE = 0.70


def _tray_rail_trace(edges, bounds, xs, ys, scale):
    """Match broad or corner-spanning fragments to paired edges of a tray lip."""
    x, y, width, height = bounds
    search_radius = int(np.ceil(12 / scale))
    residual = np.full(xs.size, np.inf)
    for edge_image, start, cross, length, depth, along, across in (
        (edges, x, y, width, height, xs, ys),
        (edges.T, y, x, height, width, ys, xs),
    ):
        for side in (cross, cross + depth - 1):
            low, high = max(0, side - search_radius), side + search_radius
            if not np.any(np.abs(across - side) <= search_radius):
                continue
            lines = cv2.HoughLinesP(
                edge_image[low:high, start:start + length], 1, np.pi / 720, 55,
                minLineLength=int(length * 0.30), maxLineGap=int(5 / scale),
            )
            if lines is None:
                continue
            u1, v1, u2, v2 = lines[:, 0].T
            aligned = np.abs(v2 - v1) < np.abs(u2 - u1) * 0.10
            u1, v1, u2, v2 = (values[aligned] for values in (u1, v1, u2, v2))
            first, last = start + np.minimum(u1, u2), start + np.maximum(u1, u2)
            slope = (v2 - v1) / (u2 - u1)
            intercept = low + v1 - slope * (start + u1)
            # A second long, parallel edge establishes the width of the lip.
            # A single line could have been produced by the component itself.
            overlap_start = np.maximum(first[:, None], first)
            overlap_end = np.minimum(last[:, None], last)
            midpoint = (overlap_start + overlap_end) / 2
            slope_delta = slope[:, None] - slope
            separation_mm = np.abs(slope_delta * midpoint + intercept[:, None] - intercept) * scale
            paired = np.any((overlap_end - overlap_start >= length * 0.20)
                            & (np.abs(slope_delta) <= 0.023)
                            & (separation_mm >= 2.2) & (separation_mm <= 8.4), axis=1)
            for lo, hi, gradient, offset in zip(first[paired], last[paired], slope[paired],
                                                intercept[paired]):
                expected = gradient * along + offset
                # Allow a short extension for curvature at rounded corners.
                past_end = np.maximum(lo - along, along - hi)
                error = np.maximum(np.abs(across - expected), 0.45 * past_end)
                residual = np.minimum(residual, error)
    distance_mm = residual * scale
    close_share = float(np.mean(distance_mm <= 3.5))
    maximum = float(distance_mm.max())
    return {"matched": close_share >= 0.90 and maximum <= 4.5,
            "close_share": close_share,
            "maximum_distance_mm": maximum if np.isfinite(maximum) else None}


def _continuing_rim(item, outer, distance, scales, frame, origin, record, *, registered=False):
    """Require a visible rail beyond BOTH foreground proposal endpoints.

    The fixed-profile check samples 10 mm beyond each end. Strips up to 4 mm
    thick can use 3 mm with bounded registration to follow corners and illumination.
    Use original pixels, never white padding. Missing, clipped or inconsistent
    observations preserve the component.
    """
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        return False
    mask = (item['mask'] > 0).astype(np.uint8)
    x, y, w, h = (int(item['bbox'][k]) for k in ('x', 'y', 'w', 'h'))
    fx, fy = x + origin[0], y + origin[1]
    raw = item.get('raw_crop_bgr')
    if (not isinstance(fx, (int, np.integer)) or not isinstance(fy, (int, np.integer))
            or fx < 0 or fy < 0 or fx+w > frame.shape[1] or fy+h > frame.shape[0]
            or raw is None or raw.shape != (h, w, 3)
            or not np.array_equal(frame[fy:fy+h, fx:fx+w][mask > 0], raw[mask > 0])):
        return False
    values = distance[y:y+h, x:x+w][mask > 0]
    scale = float(scales.max())
    limit = min(10.0 / scale, min(outer.shape) * 0.06)
    if values.max() > limit or np.any(outer[y:y+h, x:x+w][mask > 0] == 0):
        return False
    (cx, cy), (a, b), angle = cv2.minAreaRect(cv2.findNonZero(mask))
    if a < b:
        a, b, angle = b, a, angle + 90
    thickness_limit = MAX_REGISTERED_STRIP_THICKNESS_MM if registered else 7.0
    if ((b+1)*scale > thickness_limit or (a+1)/(b+1) < 8
            or (not registered and values.max()-values.min() > (b+1)*1.5)):
        return False
    _, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None and np.any(hierarchy[0, :, 3] >= 0):
        return False
    theta = np.deg2rad(angle)
    along = np.array([np.cos(theta), np.sin(theta)])
    across = np.array([-along[1], along[0]])
    centre = np.array([x+cx+origin[0], y+cy+origin[1]])
    extension_mm = 3.0 if registered else 10.0
    extension = extension_mm / scale
    shift_px = min(12, int(2.5 / scale)) if registered else 0
    # Skip 1 mm at the endpoints to avoid the same proposal's antialiasing.
    gap = 1.0 / float(scales.min())
    if gap >= extension:
        return False
    sections = [np.linspace(-a*.3, a*.3, 80),
                np.linspace(-a/2-extension, -a/2-gap, 50),
                np.linspace(a/2+gap, a/2+extension, 50)]
    profiles, patches = [], []
    for offsets in sections:
        depth = np.arange(-b/2-8-shift_px, b/2+9+shift_px)
        coords = centre + offsets[None, :, None]*along + depth[:, None, None]*across
        if (coords[..., 0].min() < 0 or coords[..., 1].min() < 0
                or coords[..., 0].max() >= frame.shape[1]-1
                or coords[..., 1].max() >= frame.shape[0]-1):
            return False
        patch = cv2.remap(frame, coords[..., 0].astype(np.float32),
                          coords[..., 1].astype(np.float32), cv2.INTER_LINEAR).astype(float)
        patches.append(patch)
        profiles.append(np.median(patch, axis=1))
    if registered and shift_px:
        # The rim bends near corners and illumination varies along its length.
        # Match the complete cross-section, allowing a small physical shift and
        # brightness offset; never match only a cropped, uniform part of a rail.
        reference = profiles[0][shift_px:-shift_px]
        contrast = float(np.ptp(reference.mean(axis=1)))
        errors, shares = [], []
        for patch in patches:
            best = np.full(patch.shape[1], np.inf)
            for shift in range(-shift_px, shift_px+1):
                sample = patch[shift_px+shift:shift_px+shift+len(reference)]
                delta = sample-reference[:, None, :]
                offset = np.clip(delta.mean(axis=(0, 2)), -15, 15)
                error = np.mean(np.abs(delta-offset[None, :, None]), axis=(0, 2))
                error[np.ptp(sample.mean(axis=2), axis=0) < 40] = np.inf
                best = np.minimum(best, error)
            errors.append(float(np.median(best)))
            shares.append(float(np.mean(best <= 15)))
        record['rim_registered_continuation'] = dict(
            extension_mm=extension_mm, maximum_shift_px=shift_px,
            contrast=contrast, thickness_mm=(b+1)*scale, aspect=(a+1)/(b+1),
            median_profile_errors=[v if np.isfinite(v) else None for v in errors],
            matching_column_shares=shares)
        return contrast >= 40 and max(errors) <= 15 and min(shares) >= 0.8
    if registered:
        return False
    reference = profiles[0]
    contrast = float(np.ptp(reference.mean(axis=1)))
    errors = [float(np.mean(np.abs(p-reference))) for p in profiles[1:]]
    # Median agreement alone could hide an unrelated object in a side sample.
    shares = [float(np.mean(np.mean(np.abs(p-reference[:, None, :]), axis=(0, 2)) <= 20))
              for p in patches]
    record['rim_continuation'] = dict(extension_mm=10.0, contrast=contrast,
                                      band_px=float(limit), thickness_mm=(b+1)*scale,
                                      aspect=(a+1)/(b+1),
                                      side_profile_errors=errors, matching_column_shares=shares)
    return contrast >= 40 and max(errors) <= 15 and min(shares) >= 0.8


def rim_candidates(items: list[dict], check: dict, testbed_mask: np.ndarray | None,
                   calibration: dict | None, testbed: dict | None,
                   original_frame: np.ndarray | None = None, origin: tuple = (0, 0)) -> dict:
    """Find unsupported outer strips using neutral geometry or a visible rail.

    Use foreground pixels, not padded crop boxes. Fill internal mask holes so
    the AprilTag and tray fixture cannot masquerade as the outer boundary.
    Require another positively supported jewel; an empty tray is never accepted.
    """
    result = {"method": "calibrated_outer_boundary_strip", "items": [],
              "candidate_indices": [], "ignored_component_indices": []}
    calibration, testbed = calibration or {}, testbed or {}
    if (check.get("passed") is not True or check.get("detections")
            or not (check.get("placement_check") or {}).get("passed", True)):
        result["reason"] = "anomaly_or_placement_block"
        return result
    try:
        testbed_confidence = float(testbed.get("confidence") or 0)
    except (TypeError, ValueError):
        testbed_confidence = 0.0
    if (not calibration.get("found") or not calibration.get("available")
            or not np.isfinite(testbed_confidence) or testbed_confidence < 0.5):
        result["reason"] = "detected_testbed_and_apriltag_required"
        return result
    try:
        scales = np.array([float(calibration["mm_per_pixel_x"]),
                           float(calibration["mm_per_pixel_y"])])
    except (KeyError, ValueError, TypeError):
        scales = np.array([0.0, 0.0])
    if not np.isfinite(scales).all() or np.min(scales) <= 0:
        result["reason"] = "invalid_calibration"
        return result
    if testbed_mask is None or testbed_mask.ndim != 2 or not np.any(testbed_mask):
        result["reason"] = "missing_testbed_polygon"
        return result
    presence = component_presence_check(check, len(items))
    if not any(entry["passed"] for entry in presence["items"]):
        result["reason"] = "no_supported_jewellery"
        return result
    outer = np.zeros(testbed_mask.shape, np.uint8)
    contours, _ = cv2.findContours((testbed_mask > 0).astype(np.uint8),
                                  cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) != 1:
        result["reason"] = "ambiguous_testbed_polygon"
        return result
    cv2.drawContours(outer, contours, -1, 1, cv2.FILLED)
    distance = cv2.distanceTransform(np.pad(outer, 1), cv2.DIST_L2,
                                     cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    # Both limits must hold: calibrated physical distance and a narrow relative
    # band. A bad/huge scale cannot turn the whole tray into its border.
    band_px = min(RIM_BAND_MM / float(scales.max()), min(outer.shape) * 0.04)
    result["band_px"] = float(band_px)
    outer_x, outer_y, outer_w, outer_h = cv2.boundingRect(contours[0])
    rail_bounds = (outer_x + origin[0], outer_y + origin[1], outer_w, outer_h)
    fx, fy, fw, fh = rail_bounds
    rail_available = (original_frame is not None
                      and original_frame.ndim == 3 and original_frame.shape[2] == 3
                      and 0 <= fx < fx + fw <= original_frame.shape[1]
                      and 0 <= fy < fy + fh <= original_frame.shape[0]
                      and (testbed.get("selection_validation") or {}).get("anchor") == "apriltag_and_circle")
    rail_edges = None
    scale = float(scales.max())
    for index, (item, support) in enumerate(zip(items, presence["items"]), 1):
        record = {"source_component_index": index, "bbox": dict(item["bbox"]),
                  "jewellery_mask_share": support["jewellery_mask_share"],
                  "candidate": False, "ignored": False}
        result["items"].append(record)
        # Even partial instance support is enough to protect a possible jewel.
        if support["jewellery_mask_share"] > 0:
            record["reason"] = "jewellery_overlap_preserved"
            continue
        mask = (item["mask"] > 0).astype(np.uint8)
        x, y, w, h = (int(item["bbox"][key]) for key in ("x", "y", "w", "h"))
        if (mask.shape != (h, w) or x < 0 or y < 0 or x+w > outer.shape[1]
                or y+h > outer.shape[0] or not mask.any()):
            record["reason"] = "invalid_component_geometry"
            continue
        values = distance[y:y+h, x:x+w][mask > 0]
        record["maximum_boundary_distance_px"] = float(values.max())
        # Broader/coloured lips need independent image evidence of a continuing
        # fixture. The original narrow neutral rule below remains unchanged.
        if _continuing_rim(item, outer, distance, scales, original_frame, origin, record):
            record.update(candidate=True, reason="continuing_outer_rim_profile")
            result["candidate_indices"].append(index)
            continue
        if _continuing_rim(item, outer, distance, scales, original_frame, origin,
                           record, registered=True):
            record.update(candidate=True, reason="registered_outer_rim_profile")
            result["candidate_indices"].append(index)
            continue
        if np.any(outer[y:y+h, x:x+w][mask > 0] == 0) or values.max() > band_px:
            # A coarse testbed polygon can span both edges of the physical lip.
            # A matched physical rail explains broad, neutral Otsu fragments.
            record["reason"] = "interior_or_ambiguous_position"
            if (rail_available and values.min() > 0 and values.max() * scale <= 10
                    and max(w / outer_w, h / outer_h) >= 0.30):
                ys, xs = np.nonzero(mask)
                if max(np.ptp(xs) / outer_w, np.ptp(ys) / outer_h) < 0.30:
                    continue
                xs, ys = xs + x + origin[0], ys + y + origin[1]
                pixels = original_frame[ys, xs]
                hsv = cv2.cvtColor(pixels[None], cv2.COLOR_BGR2HSV)[0]
                if np.mean((hsv[:, 1] >= 60) & (hsv[:, 2] >= 45)) < 0.02:
                    if rail_edges is None:
                        gray = cv2.cvtColor(original_frame, cv2.COLOR_BGR2GRAY)
                        rail_edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 10, 30)
                    trace = _tray_rail_trace(rail_edges, rail_bounds, xs, ys, scale)
                    record["tray_rail_trace"] = trace
                    if trace["matched"]:
                        record.update(candidate=True, reason="unsupported_tray_rail_shadow")
                        result["candidate_indices"].append(index)
            continue
        points = cv2.findNonZero(mask)
        _, (a, b), _ = cv2.minAreaRect(points)
        thin, long = sorted((float(a)+1.0, float(b)+1.0))
        record.update(thickness_mm=thin * float(scales.max()), aspect=long / thin)
        if thin * scales.max() > MAX_STRIP_THICKNESS_MM or long / thin < MIN_STRIP_ASPECT:
            record["reason"] = "not_a_thin_boundary_strip"
            continue
        # A pin pointing into the tray is near the edge too. A rim strip must
        # run along it: its distance variation must fit its short dimension.
        distance_span = float(values.max() - values.min())
        record["boundary_distance_span_px"] = distance_span
        if distance_span > thin * 1.5:
            record["reason"] = "does_not_follow_boundary"
            continue
        # Closed ring/chain-loop shapes are not rim strips.
        _, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is not None and np.any(hierarchy[0, :, 3] >= 0):
            record["reason"] = "closed_opening_preserved"
            continue
        raw = item["raw_crop_bgr"]
        if raw.shape[:2] != mask.shape:
            record["reason"] = "raw_crop_unavailable"
            continue
        hsv = cv2.cvtColor(raw, cv2.COLOR_BGR2HSV)
        # Protect coloured metal, stones and thread; a rim must be neutral.
        coloured = (hsv[:, :, 1] >= 60) & (hsv[:, :, 2] >= 45)
        colour_share = float(np.mean(coloured[mask > 0]))
        record["coloured_foreground_share"] = colour_share
        if colour_share >= 0.02:
            record["reason"] = "coloured_foreground_preserved"
            continue
        record.update(candidate=True, reason="unsupported_neutral_outer_strip")
        result["candidate_indices"].append(index)
    return result


def remap_component_check(check: dict, retained_indices: list[int]) -> dict:
    """Retain detector evidence after exclusions without shifting ownership."""
    result = deepcopy(check)
    mapping = {source: index for index, source in enumerate(retained_indices, 1)}
    for detection in result.get("jewellery_instances", []) + result.get("recognized_objects", []):
        matches = []
        for match in detection.get("component_overlaps", []):
            source = match["component_index"]
            if source in mapping:
                matches.append({**match, "source_component_index": source,
                                "component_index": mapping[source]})
        detection["component_overlaps"] = matches
    result["retained_source_component_indices"] = retained_indices
    return result
