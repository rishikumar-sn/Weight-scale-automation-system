#!/usr/bin/env python3
"""Candidate refinement and post-segmentation analysis for stone analysis V2.

This module deliberately has no Hailo dependency.  A shared FastSAM-compatible
sampler may be supplied by the integrated application; otherwise every
candidate follows the OpenCV/seed fallback path.
"""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
import math
from pathlib import Path
from typing import Any
from weakref import ref

import cv2
import numpy as np


# Candidate/refinement configuration.  These values are intentionally kept in
# one place because camera resolution and jewel scale vary in production.
FASTSAM_STONE_REFINEMENT_ENABLED = True
STONE_CANDIDATE_MIN_AREA = 6
STONE_CANDIDATE_MAX_COUNT = 48
# Keep neural refinement bounded separately; cheap, verified colored faces may
# exceed the ordinary proposal budget on dense necklaces.
STONE_OVERFLOW_MAX_COUNT = 128
STONE_FASTSAM_MAX_CANDIDATES = 8
STONE_CROP_PADDING_RATIO = 2.0
STONE_CROP_MIN_SIZE = 64
STONE_CROP_MAX_SIZE = 384
STONE_FASTSAM_MIN_SEED_OVERLAP = 0.45
STONE_FASTSAM_MAX_GROWTH = 18.0
STONE_FASTSAM_MAX_GOLD_OVERLAP = 0.38
STONE_METAL_RING_WIDTH = 4
STONE_BLACK_MAX_LIGHTNESS = 28.0
STONE_BLACK_MAX_CHROMA = 12.0
STONE_LOW_RISK_THRESHOLD = 5.0
STONE_MODERATE_RISK_THRESHOLD = 20.0
HIGH_RISK_STONE_THRESHOLD = 40.0
STONE_HIGH_REGION_COUNT = 10
STONE_NEUTRAL_MICRO_MIN_GROUP_COUNT = 3
STONE_NEUTRAL_MICRO_LINK_DISTANCE_PX = 24.0
STONE_LOW_AREA_THRESHOLD_MM2 = 5.0
STONE_MEDIUM_AREA_THRESHOLD_MM2 = 50.0
STONE_HIGH_AREA_THRESHOLD_MM2 = 100.0
STONE_SMALL_JEWELLERY_MAX_AREA_MM2 = 50.0


def should_reject_neutral_candidate(
    color: str,
    area_px: int,
    broad_gold_share: float,
    strict_gold_share: float,
    source_methods: list[str] | tuple[str, ...] | set[str] | None = None,
    *,
    minimum_area_px: int = 20,
) -> bool:
    """Return whether a neutral V2 region is too small or likely metal.

    The broad gold range intentionally includes dark, low-saturation gold
    shadows.  Those HSV values also describe polished black stone faces, so a
    broad-gold overlap is not reliable evidence against a region that has
    already classified as black.  Strict gold remains useful for black stones;
    white/colorless regions continue to use the broad mask because bright gold
    reflections are their main false-positive mode.
    """
    if color not in {"White/Colorless", "Black"}:
        return False
    if int(area_px) < int(minimum_area_px):
        return True
    if color == "White/Colorless":
        return float(broad_gold_share) > 0.20
    if float(strict_gold_share) > 0.30:
        return True
    # When broad gold still occupies much of a black-classified region, demand
    # independent evidence of a coherent dark face. This rejects tiny gold
    # filigree cavities that color seeds alone can mistake for black stones.
    sources = set(source_methods or ())
    if "non_gold_chromatic_face" in sources:
        return False
    return float(broad_gold_share) > 0.30 and not {
        "structural",
        "dark_structure",
    }.issubset(sources)


def _binary(mask: np.ndarray, shape: tuple[int, int] | None = None) -> np.ndarray:
    result = np.asarray(mask)
    if result.ndim == 3:
        result = result[:, :, 0]
    result = np.where(result > 0, 255, 0).astype(np.uint8)
    if shape is not None and result.shape != shape:
        result = cv2.resize(
            result,
            (shape[1], shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    return result


def is_warm_metal_shadow(color: str, image_bgr: np.ndarray, mask: np.ndarray) -> bool:
    """Reject neutral-classified regions whose raw pixels retain gold colour.

    Dark saturated gold has low LAB chroma because it is underexposed. Edge
    enclosure also occurs in filigree, so neither cue proves a black stone.
    Check raw HSV before normalization can remove the warm shadow colour.
    Neutral black and chromatic red/green/blue/purple faces remain eligible.
    """
    # A tiny glare spot can also label an otherwise dark gold recess white.
    if color not in {"Black", "White/Colorless"}:
        return False
    pixels = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)[mask > 0]
    if not len(pixels):
        return False
    warm_shadow = (
        (pixels[:, 0] >= 6) & (pixels[:, 0] <= 45)
        & (pixels[:, 1] >= 65) & (pixels[:, 2] <= 110)
    )
    return float(np.mean(warm_shadow)) >= 0.60


def build_material_context(image_bgr: np.ndarray, jewel_mask: np.ndarray) -> dict[str, Any]:
    """Cache unnormalized colour and real platform statistics once per jewel."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hue, saturation, value = cv2.split(hsv)
    warm = (hue >= 6) & (hue <= 45) & (saturation >= 65)
    chromatic = ((hue < 6) | (hue > 45)) & (saturation >= 65) & (value >= 30)
    outside = jewel_mask == 0
    # Ignore artificial white padding when a real platform sample is present.
    sample = outside & (np.min(image_bgr, axis=2) < 250)
    center = None
    close = None
    if np.count_nonzero(sample) >= 24:
        center = np.median(lab[sample], axis=0)
        delta = lab - center
        close = ((np.abs(delta[:, :, 0]) <= 14)
                 & (np.linalg.norm(delta[:, :, 1:], axis=2) <= 7))
    return dict(hsv=hsv, lab=lab, warm=warm, chromatic=chromatic,
                background_center=center, background_close=close)


def stone_material_evidence(
    image_bgr: np.ndarray, mask: np.ndarray, jewel_mask: np.ndarray,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure raw material cues without modifying a candidate or its pixels."""
    valid = mask > 0
    if not np.any(valid):
        return {}
    context = context if context is not None else build_material_context(image_bgr, jewel_mask)
    hsv, lab = context['hsv'], context['lab']
    warm, chromatic = context['warm'], context['chromatic']
    value = hsv[:, :, 2]
    surround = (_ring(mask, 3) > 0) & (jewel_mask > 0)
    center, close = context['background_center'], context['background_close']
    background_share = float(np.mean(close[valid])) if close is not None else None
    background_distance = float(np.median(np.linalg.norm(lab[valid] - center, axis=1))) if center is not None else None
    return {
        'warm_share': round(float(np.mean(warm[valid])), 4),
        'dark_warm_share': round(float(np.mean((warm & (value <= 110))[valid])), 4),
        'chromatic_share': round(float(np.mean(chromatic[valid])), 4),
        'warm_surround_share': round(float(np.mean(warm[surround])), 4) if np.any(surround) else 0.0,
        'median_hsv': [round(float(v), 2) for v in np.median(hsv[valid], axis=0)],
        'value_p90': round(float(np.percentile(value[valid], 90)), 3),
        'median_lab': [round(float(v), 2) for v in np.median(lab[valid], axis=0)],
        'lightness_std': round(float(np.std(lab[:, :, 0][valid])), 3),
        'background_share': round(background_share, 4) if background_share is not None else None,
        'background_distance': round(background_distance, 3) if background_distance is not None else None,
        'background_lab': [round(float(v), 2) for v in center] if center is not None else None,
        **{k: round(v, 4) for k,v in _shape_metrics(mask).items()},
    }


def filter_false_material_instances(
    image_bgr: np.ndarray, jewel_mask: np.ndarray,
    instances: list[dict[str, Any]], *, zoom_scale: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Reject independently verified gaps/metal after all growth and splitting.

    This never alters seeds, accepted boundaries, proposal order or RNG state.
    Reject whole regions only, retaining every pixel of an eligible stone.
    Colour/enclosure alone is insufficient: dark warm metal requires a clipped,
    dim face and a warm surround; platform gaps require neutral, uniform pixels.
    """
    if not instances:
        return instances, {'enabled': True, 'rejections': [], 'removed_area_px': 0}
    context = build_material_context(image_bgr, jewel_mask)
    kept, rejections = [], []
    for instance in instances:
        evidence = stone_material_evidence(image_bgr, instance['mask'], jewel_mask, context)
        reason = None
        hue, saturation, value = evidence['median_hsv']
        area = int(cv2.countNonZero(instance['mask']))
        # Native-pixel bound prevents a tiny recess heuristic becoming a
        # full-face rule when a caller zooms its analysis image.
        small_face = area <= 250 * max(1, int(zoom_scale)) ** 2
        if (small_face and hue <= 18 and saturation >= 240 and value <= 85
                and evidence['value_p90'] <= 90
                and evidence['lightness_std'] <= 18
                and evidence['warm_surround_share'] >= 0.90):
            reason = 'dim_clipped_warm_metal_recess'
        elif (instance.get('color') == 'White/Colorless'
              and evidence['background_share'] is not None
              and evidence['background_share'] >= 0.65
              and evidence['chromatic_share'] <= 0.05
              and evidence['lightness_std'] <= 14):
            reason = 'uniform_platform_gap'
        elif (set(instance.get('source_methods') or ()).issubset({
                    'structural', 'edge_enclosure', 'local_contrast', 'white_colorless_structure'})
              and 'structural' in (instance.get('source_methods') or ())
              and instance.get('color') == 'White/Colorless'
              and saturation <= 45 and value <= 170
              and evidence['lightness_std'] <= 16
              and evidence['warm_surround_share'] <= 0.05):
            reason = 'unsupported_neutral_hardware'
        else:
            classification = instance.get('color_classification') or {}
            secondary = set(classification.get('secondary_colors') or ())
            sources = set(instance.get('source_methods') or ())
            # A mixed label containing only black/white votes is not chromatic
            # stone evidence. Large, dim, poorly metal-enclosed neutral
            # structures include earring supports. Preserve small neutral
            # faces, dark beads, coloured faces and strongly enclosed settings.
            if (not small_face and instance.get('color') == 'Multicolor/Color-changing'
                    and secondary == {'Black', 'White/Colorless'}
                    and {'structural', 'white_colorless_structure'}.issubset(sources)
                    and 'non_gold_chromatic_face' not in sources
                    and saturation <= 60 and 85 <= value <= 170
                    and evidence['lightness_std'] <= 45
                    and evidence['value_p90'] <= 190
                    and evidence['chromatic_share'] <= 0.40
                    and evidence['warm_surround_share'] <= 0.60):
                reason = 'unsupported_neutral_structure'
        if reason and not instance.get('learned_matches'):
            rejections.append({'region_id': instance.get('region_id'),
                'candidate_id': instance.get('candidate_id'), 'reason': reason,
                'area_px': area, 'evidence': evidence})
        else:
            kept.append(instance)
    return kept, {'enabled': True, 'rejections': rejections,
                  'removed_area_px': sum(r['area_px'] for r in rejections)}


def _bbox(mask: np.ndarray) -> list[int]:
    points = cv2.findNonZero(mask)
    if points is None:
        return [0, 0, 0, 0]
    return [int(value) for value in cv2.boundingRect(points)]


def _centroid(mask: np.ndarray) -> list[int]:
    moments = cv2.moments(mask, binaryImage=True)
    if moments["m00"] <= 0:
        x, y, width, height = _bbox(mask)
        return [x + width // 2, y + height // 2]
    return [
        int(round(moments["m10"] / moments["m00"])),
        int(round(moments["m01"] / moments["m00"])),
    ]


def _largest_contour(mask: np.ndarray) -> np.ndarray | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(contours, key=cv2.contourArea) if contours else None


def _shape_metrics(mask: np.ndarray) -> dict[str, float]:
    area = max(1, int(cv2.countNonZero(mask)))
    contour = _largest_contour(mask)
    x, y, width, height = _bbox(mask)
    if contour is None:
        return {
            "compactness": 0.0,
            "solidity": 0.0,
            "aspect_ratio": 99.0,
            "bbox_area": float(max(1, width * height)),
        }
    perimeter = float(cv2.arcLength(contour, True))
    contour_area = max(0.0, float(cv2.contourArea(contour)))
    hull_area = max(1.0, float(cv2.contourArea(cv2.convexHull(contour))))
    return {
        "compactness": (
            4.0 * math.pi * contour_area / (perimeter * perimeter)
            if perimeter > 0
            else 0.0
        ),
        "solidity": contour_area / hull_area,
        "aspect_ratio": max(width, height) / float(max(1, min(width, height))),
        "bbox_area": float(max(1, width * height)),
    }


def _ring(mask: np.ndarray, width: int = STONE_METAL_RING_WIDTH) -> np.ndarray:
    size = max(3, int(width) * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.bitwise_and(cv2.dilate(mask, kernel), cv2.bitwise_not(mask))


def _metal_surround_ratio(mask: np.ndarray, gold_mask: np.ndarray) -> float:
    ring = _ring(mask)
    ring_area = int(cv2.countNonZero(ring))
    if ring_area <= 0:
        return 0.0
    return cv2.countNonZero(cv2.bitwise_and(ring, gold_mask)) / float(ring_area)


def build_color_measurement_image(
    image_bgr: np.ndarray,
    jewel_mask: np.ndarray,
    background_calibration: dict[str, Any] | None = None,
) -> np.ndarray:
    """Build a conservative color image without CLAHE or chroma boosting."""
    measured = image_bgr.copy()
    center = (background_calibration or {}).get("bgr_center")
    if isinstance(center, (list, tuple)) and len(center) == 3:
        reference = np.asarray(center, dtype=np.float32)
        reference_hsv = cv2.cvtColor(
            np.uint8([[np.clip(reference, 0, 255)]]),
            cv2.COLOR_BGR2HSV,
        )[0, 0]
        # Apply a white-reference gain only when the saved background sample is
        # bright and nearly neutral.  A coloured test bed is not a white card.
        if int(reference_hsv[1]) <= 45 and int(reference_hsv[2]) >= 100:
            target = float(np.mean(reference))
            gains = np.clip(target / np.maximum(reference, 1.0), 0.85, 1.18)
            measured = np.clip(
                measured.astype(np.float32) * gains.reshape(1, 1, 3),
                0,
                255,
            ).astype(np.uint8)
    measured[_binary(jewel_mask, measured.shape[:2]) == 0] = (255, 255, 255)
    return measured


def _structural_components(
    image_bgr: np.ndarray,
    jewel_mask: np.ndarray,
    gold_mask: np.ndarray,
) -> list[dict[str, Any]]:
    jewel = _binary(jewel_mask, image_bgr.shape[:2])
    jewel_area = max(1, int(cv2.countNonZero(jewel)))
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.linalg.norm(lab[:, :, 1:3] - 128.0, axis=2)
    local_mean = cv2.GaussianBlur(gray, (0, 0), 4.0)
    local_contrast = cv2.absdiff(gray, local_mean)
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(sobel_x, sobel_y)
    canny = cv2.Canny(gray, 45, 135)
    canny = cv2.bitwise_and(canny, jewel)
    enclosed = cv2.morphologyEx(
        canny,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=2,
    )
    contours, _ = cv2.findContours(enclosed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boundary = cv2.bitwise_and(
        jewel,
        cv2.bitwise_not(cv2.erode(jewel, np.ones((3, 3), np.uint8))),
    )
    components: list[dict[str, Any]] = []
    max_area = max(30, int(jewel_area * 0.12))
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < STONE_CANDIDATE_MIN_AREA or area > max_area:
            continue
        mask = np.zeros_like(jewel)
        cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
        mask = cv2.bitwise_and(mask, jewel)
        area_px = int(cv2.countNonZero(mask))
        if area_px < STONE_CANDIDATE_MIN_AREA:
            continue
        metrics = _shape_metrics(mask)
        if metrics["aspect_ratio"] > 4.5 or metrics["solidity"] < 0.55:
            continue
        outline = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        outline_px = max(1, int(cv2.countNonZero(outline)))
        edge_enclosure = cv2.countNonZero(cv2.bitwise_and(outline, canny)) / float(outline_px)
        contrast_score = min(1.0, float(np.median(local_contrast[mask > 0])) / 28.0)
        gradient_score = min(1.0, float(np.median(gradient[outline > 0])) / 90.0)
        boundary_share = cv2.countNonZero(cv2.bitwise_and(mask, boundary)) / float(area_px)
        metal_surround = _metal_surround_ratio(mask, gold_mask)
        gold_continuity = cv2.countNonZero(
            cv2.bitwise_and(mask, gold_mask)
        ) / float(area_px)
        median_chroma = float(np.median(chroma[mask > 0]))
        score = (
            0.20 * min(1.0, metrics["compactness"] / 0.75)
            + 0.18 * metrics["solidity"]
            + 0.22 * min(1.0, edge_enclosure / 0.35)
            + 0.16 * contrast_score
            + 0.12 * gradient_score
            + 0.12 * metal_surround
            - 0.30 * boundary_share
            - 0.14 * gold_continuity
        )
        if score < 0.52:
            continue
        source_methods = ["structural", "edge_enclosure", "local_contrast"]
        median_l = float(np.median(lab[:, :, 0][mask > 0])) * 100.0 / 255.0
        median_b = float(np.median(lab[:, :, 2][mask > 0])) - 128.0
        if median_chroma <= 14.0:
            source_methods.append("white_colorless_structure")
        if median_b >= 13.0 and metal_surround >= 0.20:
            source_methods.append("yellow_structure")
        if median_l <= 32.0:
            source_methods.append("dark_structure")
        components.append(
            {
                "mask": mask,
                "confidence": round(float(min(0.95, score)), 3),
                "source_methods": source_methods,
                "structural_score": round(float(score), 3),
                "edge_enclosure": round(float(edge_enclosure), 3),
                "local_contrast_score": round(float(contrast_score), 3),
                "metal_surround_ratio": round(float(metal_surround), 3),
                "gold_continuity": round(float(gold_continuity), 3),
            }
        )
    components.sort(
        key=lambda item: (-float(item["confidence"]), -cv2.countNonZero(item["mask"]))
    )
    return components


def _non_gold_color_components(
    image_bgr: np.ndarray,
    jewel_mask: np.ndarray,
    gold_mask: np.ndarray,
) -> list[dict[str, Any]]:
    """Find saturated stone faces left after HSV gold subtraction.

    This is deliberately complementary to the existing HSV/LAB and structural
    seed paths.  It is especially useful for dark blue, purple, green and red
    stones whose highlights can fragment the conservative color seed.
    """
    jewel = _binary(jewel_mask, image_bgr.shape[:2])
    jewel_area = max(1, int(cv2.countNonZero(jewel)))
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    colored = np.where((saturation >= 48) & (value >= 24), 255, 0).astype(np.uint8)
    residual = cv2.bitwise_and(colored, jewel)
    residual = cv2.bitwise_and(residual, cv2.bitwise_not(_binary(gold_mask, jewel.shape)))
    residual = cv2.morphologyEx(
        residual,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )
    residual = cv2.bitwise_and(residual, jewel)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(residual, 8)
    components: list[dict[str, Any]] = []
    maximum_area = max(40, int(jewel_area * 0.16))
    non_metal_color = (
        (saturation >= 65) & (value >= 30)
        & ((hsv[:, :, 0] < 6) | (hsv[:, :, 0] > 45)) & (gold_mask == 0)
    )
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < STONE_CANDIDATE_MIN_AREA:
            continue
        mask = np.where(labels == label, 255, 0).astype(np.uint8)
        if area > maximum_area:
            # Touching beads can connect a whole strand. Split its coherent
            # chromatic faces before applying the per-stone area guard.
            # Warm, non-gold shadows can bridge adjacent beads and inflate
            # the global distance peak. Remove those bridges before finding
            # bead centers; keep this stricter path local to oversized strands.
            original_parts = _watershed_split(image_bgr, mask, 80, max_parts=128)
            chromatic_mask = np.where(
                (mask > 0) & non_metal_color, 255, 0
            ).astype(np.uint8)
            face_count, face_labels, face_stats, _ = cv2.connectedComponentsWithStats(
                chromatic_mask, 8
            )
            parts = []
            for face_label in range(1, face_count):
                if int(face_stats[face_label, cv2.CC_STAT_AREA]) < 80:
                    continue
                face = np.where(face_labels == face_label, 255, 0).astype(np.uint8)
                split_faces = _watershed_split(image_bgr, face, 80, max_parts=128)
                if len(split_faces) > 1:
                    # Watershed can assign a narrow stone rim to background.
                    # Recover at most two pixels, strictly inside the strong
                    # non-metal face, using the nearest split's ownership.
                    split_union = np.zeros_like(face)
                    for split_face in split_faces:
                        split_union |= split_face
                    distance, owners = cv2.distanceTransformWithLabels(
                        cv2.bitwise_not(split_union), cv2.DIST_L2, 5,
                        labelType=cv2.DIST_LABEL_CCOMP,
                    )
                    owner_to_face = np.zeros(int(owners.max()) + 1, np.int32)
                    for index, split_face in enumerate(split_faces, 1):
                        owner_to_face[np.unique(owners[split_face > 0])] = index
                    nearest = owner_to_face[owners]
                    fillable = (face > 0) & (distance <= 2.0)
                    split_faces = [
                        cv2.bitwise_or(split_face, np.where(
                            fillable & (nearest == index), 255, 0
                        ).astype(np.uint8))
                        for index, split_face in enumerate(split_faces, 1)
                    ]
                split_union = np.zeros_like(face)
                for split_face in split_faces:
                    split_union |= split_face
                # A background watershed basin can also swallow a whole dim
                # bead. Remove thin leftover rims before proposing those
                # remaining compact cores; normal face guards still apply.
                leftover = cv2.bitwise_and(face, cv2.bitwise_not(split_union))
                leftover = cv2.morphologyEx(
                    leftover, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
                )
                core_count, core_labels, core_stats, _ = cv2.connectedComponentsWithStats(leftover, 8)
                for core_label in range(1, core_count):
                    if int(core_stats[core_label, cv2.CC_STAT_AREA]) >= 80:
                        core = np.where(core_labels == core_label, 255, 0).astype(np.uint8)
                        split_faces.extend(_watershed_split(image_bgr, core, 80, max_parts=128))
                # Opening the strong mask supplies independent compact cores
                # where a watershed background basin swallowed an entire bead.
                opened = cv2.morphologyEx(
                    face, cv2.MORPH_OPEN,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
                )
                opened_count, opened_labels, opened_stats, _ = cv2.connectedComponentsWithStats(opened, 8)
                covered = np.zeros_like(face)
                for split_face in split_faces:
                    covered |= split_face
                for opened_label in range(1, opened_count):
                    if int(opened_stats[opened_label, cv2.CC_STAT_AREA]) < 80:
                        continue
                    core = np.where(opened_labels == opened_label, 255, 0).astype(np.uint8)
                    for core_part in _watershed_split(image_bgr, core, 80, max_parts=128):
                        core_area = max(1, cv2.countNonZero(core_part))
                        if cv2.countNonZero(cv2.bitwise_and(core_part, covered)) / core_area < 0.90:
                            split_faces.append(core_part)
                parts.extend(split_faces)
            proposals = [(part, False) for part in original_parts] if len(original_parts) > 1 else []
            proposals.extend((part, True) for part in parts)
            legacy_union = np.zeros_like(mask)
            for part, recovered_faces in proposals:
                part_area = int(cv2.countNonZero(part))
                if not 80 <= part_area <= maximum_area:
                    continue
                valid = part > 0
                metrics = _shape_metrics(part)
                if (float(np.mean(non_metal_color[valid])) < 0.80
                        or metrics["solidity"] < 0.55
                        or metrics["aspect_ratio"] > 3.5
                        or metrics["compactness"] < 0.18):
                    continue
                if recovered_faces:
                    overlap = cv2.countNonZero(cv2.bitwise_and(part, legacy_union))
                    if overlap / float(part_area) >= 0.90:
                        continue
                else:
                    legacy_union |= part
                components.append({
                    "mask": part, "confidence": 0.86,
                    "source_methods": ["non_gold_chromatic_face"] if recovered_faces else [],
                    "median_saturation": round(float(np.median(saturation[valid])), 1),
                    "median_value": round(float(np.median(value[valid])), 1),
                })
            continue
        shape = _shape_metrics(mask)
        if shape["aspect_ratio"] > 5.0 or shape["solidity"] < 0.35:
            continue
        median_saturation = float(np.median(saturation[mask > 0]))
        median_value = float(np.median(value[mask > 0]))
        confidence = min(
            0.92,
            0.68
            + min(0.14, median_saturation / 255.0 * 0.14)
            + min(0.08, shape["compactness"] * 0.08),
        )
        components.append(
            {
                "mask": mask,
                "confidence": round(float(confidence), 3),
                "median_saturation": round(median_saturation, 1),
                "median_value": round(median_value, 1),
            }
        )
    components.sort(
        key=lambda item: (-float(item["confidence"]), -cv2.countNonZero(item["mask"]))
    )
    return components


def _non_gold_neutral_components(
    image_bgr: np.ndarray,
    jewel_mask: np.ndarray,
    gold_mask: np.ndarray,
) -> list[dict[str, Any]]:
    """Find complete low-saturation stone faces after removing gold metal."""
    jewel = _binary(jewel_mask, image_bgr.shape[:2])
    jewel_area = max(1, int(cv2.countNonZero(jewel)))
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    expanded_gold = cv2.dilate(
        _binary(gold_mask, jewel.shape),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )
    neutral = np.where((saturation <= 82) & (value >= 48), 255, 0).astype(np.uint8)
    residual = cv2.bitwise_and(neutral, jewel)
    residual = cv2.bitwise_and(residual, cv2.bitwise_not(expanded_gold))
    residual = cv2.morphologyEx(
        residual,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=1,
    )
    residual = cv2.bitwise_and(residual, jewel)
    canny = cv2.bitwise_and(cv2.Canny(gray, 40, 125), jewel)
    jewel_boundary = cv2.bitwise_and(
        jewel,
        cv2.bitwise_not(cv2.erode(jewel, np.ones((3, 3), np.uint8))),
    )

    count, labels, stats, _ = cv2.connectedComponentsWithStats(residual, 8)
    components: list[dict[str, Any]] = []
    maximum_area = max(80, int(jewel_area * 0.12))
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        width = int(stats[label, cv2.CC_STAT_WIDTH])
        height = int(stats[label, cv2.CC_STAT_HEIGHT])
        if not 12 <= area <= maximum_area or min(width, height) < 4:
            continue
        mask = np.where(labels == label, 255, 0).astype(np.uint8)
        shape = _shape_metrics(mask)
        if shape["aspect_ratio"] > 3.8 or shape["solidity"] < 0.42:
            continue
        outline = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        outline_px = max(1, int(cv2.countNonZero(outline)))
        edge_enclosure = cv2.countNonZero(cv2.bitwise_and(outline, canny)) / float(outline_px)
        boundary_share = cv2.countNonZero(cv2.bitwise_and(mask, jewel_boundary)) / float(area)
        metal_surround = _metal_surround_ratio(mask, gold_mask)
        if boundary_share > 0.32:
            continue
        if edge_enclosure < 0.10 and metal_surround < 0.16:
            continue
        confidence = min(
            0.76,
            0.62
            + min(0.10, edge_enclosure * 0.25)
            + min(0.09, metal_surround * 0.15)
            + min(0.05, shape["compactness"] * 0.06),
        )
        components.append(
            {
                "mask": mask,
                "confidence": round(float(confidence), 3),
                "edge_enclosure": round(float(edge_enclosure), 3),
                "metal_surround_ratio": round(float(metal_surround), 3),
            }
        )
    components.sort(
        key=lambda item: (-float(item["confidence"]), -cv2.countNonZero(item["mask"]))
    )
    return components


class _MaskOverlapCounter:
    """Exact overlap counts for unchanged uint8 masks in one generation pass.

    Generation replaces merged seed arrays rather than mutating them. Weak
    references avoid retaining obsolete arrays and protect against reused IDs.
    """

    def __init__(self) -> None:
        self._bounds: dict[int, tuple] = {}

    def _bbox(self, mask: np.ndarray) -> tuple[int, int, int, int]:
        key = id(mask)
        cached = self._bounds.get(key)
        if cached is None or cached[0]() is not mask:
            cached = (ref(mask), cv2.boundingRect(mask))
            self._bounds[key] = cached
        return cached[1]

    def __call__(self, first: np.ndarray, second: np.ndarray) -> int:
        x1, y1, w1, h1 = self._bbox(first)
        x2, y2, w2, h2 = self._bbox(second)
        left, top = max(x1, x2), max(y1, y2)
        right, bottom = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
        if left >= right or top >= bottom:
            return 0
        return int(cv2.countNonZero(cv2.bitwise_and(
            first[top:bottom, left:right], second[top:bottom, left:right],
        )))


def generate_stone_candidates(
    image_bgr: np.ndarray,
    jewel_mask: np.ndarray,
    seed_regions: list[dict[str, Any]],
    gold_mask: np.ndarray,
    glare_mask: np.ndarray | None = None,
    max_candidates: int = STONE_CANDIDATE_MAX_COUNT,
    recover_overflow: bool = True,
) -> list[dict[str, Any]]:
    """Convert color/learned seeds and structural evidence into candidates."""
    overlap_count = _MaskOverlapCounter()
    shape = image_bgr.shape[:2]
    jewel = _binary(jewel_mask, shape)
    candidates: list[dict[str, Any]] = []
    for region in seed_regions:
        proposal = _binary(region.get("mask"), shape)
        seed = _binary(region.get("seed_mask", proposal), shape)
        seed = cv2.bitwise_and(seed, jewel)
        if cv2.countNonZero(seed) < STONE_CANDIDATE_MIN_AREA:
            continue
        sources = ["hsv_lab"]
        source_label = str(region.get("source") or "").strip()
        if source_label:
            sources.append(source_label)
        if region.get("learned_matches"):
            sources.append("learned_profile")
        expansion = region.get("stone_region_expansion") or {}
        if expansion.get("method"):
            sources.append(str(expansion["method"]))
        confidence = 0.58
        confidence += min(0.16, float(region.get("circularity", 0.0)) * 0.12)
        confidence += min(0.10, len(region.get("learned_matches") or []) * 0.10)
        candidates.append(
            {
                "candidate_id": len(candidates) + 1,
                "seed_mask": seed,
                "proposal_mask": proposal,
                "bbox": _bbox(seed),
                "centroid": _centroid(seed),
                "source_methods": sorted(set(sources)),
                "initial_color_votes": dict(region.get("color_mix_percent") or {
                    str(region.get("color") or "Unknown"): 100.0
                }),
                "seed_area_px": int(cv2.countNonZero(seed)),
                "confidence": round(min(0.95, confidence), 3),
                "source_region": region,
            }
        )

    # User-proposed path: remove HSV-gold pixels first, then use the remaining
    # saturated color regions as complete stone-face proposals.  Merge these
    # with an existing conservative seed when possible so missed facets expand
    # the same instance instead of creating duplicate stones.
    for residual in _non_gold_color_components(image_bgr, jewel, gold_mask):
        mask = residual["mask"]
        area = max(1, int(cv2.countNonZero(mask)))
        duplicate: dict[str, Any] | None = None
        for candidate in candidates:
            # Supplemental faces must not alter existing seeds or their order.
            if "non_gold_chromatic_face" in residual.get("source_methods", []):
                break
            if "non_gold_chromatic_face" in candidate["source_methods"]:
                continue
            overlap = overlap_count(mask, candidate["seed_mask"])
            if overlap / float(min(area, max(1, candidate["seed_area_px"]))) >= 0.25:
                duplicate = candidate
                break
        if duplicate is not None:
            merged_seed = cv2.bitwise_or(duplicate["seed_mask"], mask)
            duplicate["seed_mask"] = merged_seed
            duplicate["proposal_mask"] = cv2.bitwise_or(
                duplicate["proposal_mask"], mask
            )
            duplicate["bbox"] = _bbox(merged_seed)
            duplicate["centroid"] = _centroid(merged_seed)
            duplicate["seed_area_px"] = int(cv2.countNonZero(merged_seed))
            duplicate["source_methods"] = sorted(
                set(duplicate["source_methods"] + ["non_gold_hsv_residual"]
                    + residual.get("source_methods", []))
            )
            duplicate["confidence"] = max(
                float(duplicate["confidence"]), float(residual["confidence"])
            )
            continue
        candidates.append(
            {
                "candidate_id": len(candidates) + 1,
                "seed_mask": mask,
                "proposal_mask": mask.copy(),
                "bbox": _bbox(mask),
                "centroid": _centroid(mask),
                "source_methods": ["non_gold_hsv_residual"] + residual.get("source_methods", []),
                "initial_color_votes": {},
                "seed_area_px": area,
                "confidence": residual["confidence"],
                "residual_median_saturation": residual["median_saturation"],
                "residual_median_value": residual["median_value"],
                "source_region": {},
            }
        )

    # Clear/white stones have too little saturation for the colored residual.
    # Give their complete non-gold connected face to the existing verifier and
    # refinement stages instead of relying only on tiny specular fragments.
    # Keep this complement intentionally small so neutral reflections cannot
    # displace the stronger colored proposals from the global candidate cap.
    for neutral in _non_gold_neutral_components(image_bgr, jewel, gold_mask)[:12]:
        mask = neutral["mask"]
        area = max(1, int(cv2.countNonZero(mask)))
        duplicate: dict[str, Any] | None = None
        for candidate in candidates:
            if "non_gold_chromatic_face" in candidate["source_methods"]:
                continue
            overlap = overlap_count(mask, candidate["seed_mask"])
            if overlap / float(min(area, max(1, candidate["seed_area_px"]))) >= 0.30:
                duplicate = candidate
                break
        if duplicate is not None:
            merged_seed = cv2.bitwise_or(duplicate["seed_mask"], mask)
            duplicate["seed_mask"] = merged_seed
            duplicate["proposal_mask"] = cv2.bitwise_or(duplicate["proposal_mask"], mask)
            duplicate["bbox"] = _bbox(merged_seed)
            duplicate["centroid"] = _centroid(merged_seed)
            duplicate["seed_area_px"] = int(cv2.countNonZero(merged_seed))
            duplicate["source_methods"] = sorted(
                set(duplicate["source_methods"] + ["non_gold_neutral_residual"])
            )
            duplicate["confidence"] = max(
                float(duplicate["confidence"]), float(neutral["confidence"])
            )
            continue
        candidates.append(
            {
                "candidate_id": len(candidates) + 1,
                "seed_mask": mask,
                "proposal_mask": mask.copy(),
                "bbox": _bbox(mask),
                "centroid": _centroid(mask),
                "source_methods": ["non_gold_neutral_residual"],
                "initial_color_votes": {"White/Colorless": 100.0},
                "seed_area_px": area,
                "confidence": neutral["confidence"],
                "neutral_edge_enclosure": neutral["edge_enclosure"],
                "neutral_metal_surround_ratio": neutral["metal_surround_ratio"],
                "source_region": {},
            }
        )

    for structural in _structural_components(image_bgr, jewel, gold_mask):
        mask = structural["mask"]
        area = max(1, int(cv2.countNonZero(mask)))
        duplicate: dict[str, Any] | None = None
        for candidate in candidates:
            if "non_gold_chromatic_face" in candidate["source_methods"]:
                continue
            overlap = overlap_count(mask, candidate["seed_mask"])
            if overlap / float(min(area, max(1, candidate["seed_area_px"]))) >= 0.45:
                duplicate = candidate
                break
        if duplicate is not None:
            duplicate["source_methods"] = sorted(
                set(duplicate["source_methods"] + structural["source_methods"])
            )
            duplicate["structural_score"] = structural["structural_score"]
            duplicate["metal_surround_ratio"] = structural["metal_surround_ratio"]
            duplicate["gold_continuity"] = structural["gold_continuity"]
            duplicate["confidence"] = round(
                max(float(duplicate["confidence"]), float(structural["confidence"])),
                3,
            )
            continue
        candidates.append(
            {
                "candidate_id": len(candidates) + 1,
                "seed_mask": mask,
                "proposal_mask": mask.copy(),
                "bbox": _bbox(mask),
                "centroid": _centroid(mask),
                "source_methods": structural["source_methods"],
                "initial_color_votes": {},
                "seed_area_px": area,
                "confidence": structural["confidence"],
                "structural_score": structural["structural_score"],
                "metal_surround_ratio": structural["metal_surround_ratio"],
                "gold_continuity": structural["gold_continuity"],
                "source_region": {},
            }
        )

    if glare_mask is not None:
        glare = cv2.bitwise_and(_binary(glare_mask, shape), jewel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(glare, 8)
        for label in range(1, count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if not 6 <= area <= max(40, int(cv2.countNonZero(jewel) * 0.02)):
                continue
            seed = np.where(labels == label, 255, 0).astype(np.uint8)
            if any(
                overlap_count(seed, item["seed_mask"]) > 0
                for item in candidates
                if "non_gold_chromatic_face" not in item["source_methods"]
            ):
                continue
            candidates.append(
                {
                    "candidate_id": len(candidates) + 1,
                    "seed_mask": seed,
                    "proposal_mask": seed.copy(),
                    "bbox": _bbox(seed),
                    "centroid": _centroid(seed),
                    "source_methods": ["reflection_evidence"],
                    "initial_color_votes": {},
                    "seed_area_px": area,
                    # Reflection alone is deliberately below the FastSAM
                    # acceptance priority and never confirms a stone by itself.
                    "confidence": 0.42,
                    "source_region": {},
                }
            )

    candidates.sort(
        key=lambda item: (
            "non_gold_chromatic_face" in item["source_methods"],
            -float(item["confidence"]), -int(item["seed_area_px"]),
        )
    )
    supplemental = [c for c in candidates if "non_gold_chromatic_face" in c["source_methods"]]
    candidates = [c for c in candidates if "non_gold_chromatic_face" not in c["source_methods"]]
    for candidate in supplemental:
        candidate["supplemental_face"] = True
    limit = max(1, int(max_candidates))
    primary = candidates[:limit]
    # Confidence sorting can fill the budget with tiny, saturated metal
    # fragments before larger, dimmer stone faces. Keep the original budget
    # and ordering intact, but rescue independently supported complete faces.
    # These candidates cannot compete with primary seeds during refinement.
    overflow = []
    overflow_pool = candidates[limit:] + supplemental if recover_overflow else []
    overflow_lab = None
    overflow_hsv = None
    overflow_chromatic = None
    for candidate in overflow_pool:
        if candidate["seed_area_px"] < 80:
            continue
        sources = set(candidate["source_methods"])
        if not sources.intersection({"non_gold_hsv_residual", "non_gold_neutral_residual", "hsv_lab"}):
            continue
        if overflow_lab is None:
            overflow_lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
            overflow_hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
            hue, saturation, value = cv2.split(overflow_hsv)
            overflow_chromatic = (
                (saturation >= 65) & (value >= 30)
                & ((hue < 6) | (hue > 45)) & (gold_mask == 0)
            )
        # A whole strand may form one residual component and exceed its area
        # limit. Independently segmented HSV/LAB faces still provide evidence;
        # do not require the rejected strand's residual tag to recover them.
        # Their rescue requires a substantial, compact, strongly chromatic
        # non-metal face, so warm gold and neutral reflections remain excluded.
        if not sources.intersection({"non_gold_hsv_residual", "non_gold_neutral_residual"}):
            valid = candidate["seed_mask"] > 0
            shape_metrics = _shape_metrics(candidate["seed_mask"])
            if not (
                float(np.mean(overflow_chromatic[valid])) >= 0.80
                and shape_metrics["aspect_ratio"] <= 3.5
                and shape_metrics["solidity"] >= 0.55
                and shape_metrics["compactness"] >= 0.18
            ):
                continue
            candidate["source_methods"] = sorted(sources | {"non_gold_chromatic_face"})
        classification = classify_stone_instance_color(
            image_bgr, candidate["seed_mask"], gold_mask=gold_mask,
            lab_image=overflow_lab, hsv_image=overflow_hsv,
        )
        color = classification["color"]
        supported_color = color in {
            "Red", "Pink", "Green", "Blue", "Purple/Violet",
        }
        # Low-light LAB chroma collapses on red/green faces. Their median can
        # be black, or their dark body and colored highlight can vote mixed.
        # A display-color label must not veto independent HSV segmentation.
        # Require a substantial, metal-enclosed non-gold chromatic face for
        # these ambiguous labels; neutral holes/reflections stay excluded.
        if color in {"Black", "Multicolor/Color-changing"} and "non_gold_hsv_residual" in sources:
            valid = candidate["seed_mask"] > 0
            chromatic = (
                (overflow_hsv[:, :, 1] >= 48)
                & (overflow_hsv[:, :, 2] >= 24)
                & (gold_mask == 0)
            )
            chromatic_share = float(np.mean(chromatic[valid]))
            shape_metrics = _shape_metrics(candidate["seed_mask"])
            supported_color = (
                chromatic_share >= 0.75
                and shape_metrics["aspect_ratio"] <= 2.5
                and shape_metrics["solidity"] >= 0.45
                and shape_metrics["compactness"] >= 0.12
                and (
                    _metal_surround_ratio(candidate["seed_mask"], gold_mask) >= 0.35
                    or (
                        "non_gold_chromatic_face" in sources
                        and float(np.mean(overflow_chromatic[valid])) >= 0.80
                        and shape_metrics["solidity"] >= 0.55
                        and shape_metrics["compactness"] >= 0.18
                    )
                )
            )
            if supported_color:
                # Preserve the independent evidence through final neutral
                # filtering. Broad gold also overlaps shadowed colored facets;
                # strict-gold and raw warm-metal checks still apply.
                candidate["source_methods"] = sorted(sources | {"non_gold_chromatic_face"})
        if not supported_color or float(classification["color_confidence"]) < 0.65:
            continue
        # Achromatic overflow stays excluded: shadowed background gaps between
        # beads can resemble white/black stones. Ambiguous labels above require
        # independent chromatic support; white recovery remains unchanged.
        candidate["overflow_recovery"] = True
        overflow.append(candidate)
        if len(overflow) >= STONE_OVERFLOW_MAX_COUNT:
            break
    candidates = primary + overflow
    for index, candidate in enumerate(candidates, start=1):
        candidate["candidate_id"] = index
    return candidates


def _candidate_crop_bbox(candidate: dict[str, Any], image_shape: tuple[int, int]) -> list[int]:
    x, y, width, height = candidate["bbox"]
    target = int(round(max(width, height) * (1.0 + STONE_CROP_PADDING_RATIO)))
    target = max(STONE_CROP_MIN_SIZE, min(STONE_CROP_MAX_SIZE, target))
    center_x, center_y = candidate["centroid"]
    x1 = max(0, center_x - target // 2)
    y1 = max(0, center_y - target // 2)
    x2 = min(image_shape[1], x1 + target)
    y2 = min(image_shape[0], y1 + target)
    x1 = max(0, x2 - target)
    y1 = max(0, y2 - target)
    return [int(x1), int(y1), int(x2), int(y2)]


def _refinement_metrics(
    mask: np.ndarray,
    seed: np.ndarray,
    jewel_mask: np.ndarray,
    gold_mask: np.ndarray,
    strict_gold_mask: np.ndarray,
) -> dict[str, float]:
    area = max(1, int(cv2.countNonZero(mask)))
    seed_area = max(1, int(cv2.countNonZero(seed)))
    jewel_area = max(1, int(cv2.countNonZero(jewel_mask)))
    seed_overlap = cv2.countNonZero(cv2.bitwise_and(mask, seed))
    shape = _shape_metrics(mask)
    jewel_boundary = cv2.bitwise_and(
        jewel_mask,
        cv2.bitwise_not(cv2.erode(jewel_mask, np.ones((3, 3), np.uint8))),
    )
    x, y, width, height = _bbox(mask)
    sx, sy, sw, sh = _bbox(seed)
    return {
        "seed_area_px": float(seed_area),
        "refined_area_px": float(area),
        "growth_ratio": area / float(seed_area),
        "seed_overlap": seed_overlap / float(seed_area),
        "jewel_area_fraction": area / float(jewel_area),
        "gold_overlap": cv2.countNonZero(cv2.bitwise_and(mask, gold_mask)) / float(area),
        "strict_gold_overlap": cv2.countNonZero(cv2.bitwise_and(mask, strict_gold_mask)) / float(area),
        "bbox_growth": (width * height) / float(max(1, sw * sh)),
        "boundary_touch_percentage": cv2.countNonZero(
            cv2.bitwise_and(mask, jewel_boundary)
        ) / float(area),
        "compactness": shape["compactness"],
        "solidity": shape["solidity"],
        "aspect_ratio": shape["aspect_ratio"],
        "metal_surround_ratio": _metal_surround_ratio(mask, gold_mask),
    }


def _accept_refinement(metrics: dict[str, float], structural_score: float) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    growth_limit = min(
        STONE_FASTSAM_MAX_GROWTH,
        7.0 + max(0.0, structural_score) * 10.0,
    )
    jewel_fraction_limit = 0.12 if metrics["seed_area_px"] < 80 else 0.32
    if metrics["seed_overlap"] < STONE_FASTSAM_MIN_SEED_OVERLAP:
        reasons.append("insufficient_seed_overlap")
    if metrics["growth_ratio"] > growth_limit:
        reasons.append("excessive_area_growth")
    if metrics["jewel_area_fraction"] > jewel_fraction_limit:
        reasons.append("covers_too_much_of_jewel")
    if metrics["strict_gold_overlap"] > STONE_FASTSAM_MAX_GOLD_OVERLAP:
        reasons.append("strict_gold_overlap")
    if metrics["boundary_touch_percentage"] > 0.42:
        reasons.append("jewel_boundary_following")
    if metrics["aspect_ratio"] > 5.0 and metrics["compactness"] < 0.30:
        reasons.append("long_thin_gold_structure")
    if metrics["solidity"] < 0.35:
        reasons.append("irregular_low_solidity")
    return not reasons, reasons


def refine_candidate_with_fastsam(
    image_bgr: np.ndarray,
    jewel_mask: np.ndarray,
    candidate: dict[str, Any],
    fastsam_model: Any,
    gold_mask: np.ndarray,
    strict_gold_mask: np.ndarray,
    inference_lock: Any = None,
) -> dict[str, Any] | None:
    """Run shared FastSAM once on a padded candidate crop and score every mask."""
    if fastsam_model is None or not FASTSAM_STONE_REFINEMENT_ENABLED:
        return None
    x1, y1, x2, y2 = _candidate_crop_bbox(candidate, image_bgr.shape[:2])
    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    with (inference_lock if inference_lock is not None else nullcontext()):
        detections = fastsam_model.infer(
            crop,
            conf_thres=0.20,
            iou_thres=0.70,
            mask_thres=0.50,
        )
    best: dict[str, Any] | None = None
    for detection in detections:
        local = _binary(detection.mask, crop.shape[:2])
        proposed = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
        proposed[y1:y2, x1:x2] = local
        proposed = cv2.bitwise_and(proposed, jewel_mask)
        metrics = _refinement_metrics(
            proposed,
            candidate["seed_mask"],
            jewel_mask,
            gold_mask,
            strict_gold_mask,
        )
        accepted, rejected_reasons = _accept_refinement(
            metrics,
            float(candidate.get("structural_score", 0.0)),
        )
        if not accepted:
            continue
        contains_centroid = bool(
            proposed[candidate["centroid"][1], candidate["centroid"][0]] > 0
        )
        score = (
            0.24 * metrics["seed_overlap"]
            + 0.16 * min(1.0, float(detection.score))
            + 0.14 * min(1.0, metrics["compactness"] / 0.75)
            + 0.12 * metrics["solidity"]
            + 0.12 * (1.0 - min(1.0, metrics["strict_gold_overlap"]))
            + 0.10 * min(1.0, metrics["metal_surround_ratio"] / 0.55)
            + 0.12 * float(contains_centroid)
        )
        if best is None or score > best["confidence"]:
            best = {
                "mask": proposed,
                "method": "fastsam",
                "confidence": round(float(score), 3),
                "diagnostics": {
                    **{key: round(float(value), 4) for key, value in metrics.items()},
                    "contains_candidate_centroid": contains_centroid,
                    "crop_bbox": [x1, y1, x2, y2],
                    "fastsam_score": round(float(detection.score), 4),
                    "rejected_reasons": rejected_reasons,
                },
            }
    return best


def _components_touching_seed(mask: np.ndarray, seed: np.ndarray) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return np.zeros_like(mask)
    support = cv2.dilate(seed, np.ones((3, 3), np.uint8))
    keep: list[int] = []
    for label in range(1, count):
        if np.any((labels == label) & (support > 0)):
            keep.append(label)
    if not keep:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        keep = [largest]
    return np.where(np.isin(labels, keep), 255, 0).astype(np.uint8)


def refine_candidate_with_opencv(
    image_bgr: np.ndarray,
    jewel_mask: np.ndarray,
    candidate: dict[str, Any],
    gold_mask: np.ndarray,
    strict_gold_mask: np.ndarray,
) -> dict[str, Any] | None:
    """Use seeded GrabCut, then retain the prior conservative OpenCV proposal."""
    x1, y1, x2, y2 = _candidate_crop_bbox(candidate, image_bgr.shape[:2])
    crop = image_bgr[y1:y2, x1:x2]
    local_jewel = jewel_mask[y1:y2, x1:x2]
    local_seed = candidate["seed_mask"][y1:y2, x1:x2]
    local_proposal = candidate["proposal_mask"][y1:y2, x1:x2]
    local_strict_gold = strict_gold_mask[y1:y2, x1:x2]
    # Recovery already supplies a complete face. Validate that proposal below
    # without randomized GrabCut, preserving the RNG sequence for later jewels.
    if (crop.size and cv2.countNonZero(local_seed) >= STONE_CANDIDATE_MIN_AREA
            and not candidate.get("overflow_recovery")):
        grab_mask = np.full(local_seed.shape, cv2.GC_PR_BGD, dtype=np.uint8)
        grab_mask[local_jewel == 0] = cv2.GC_BGD
        probable = cv2.dilate(
            cv2.bitwise_or(local_seed, local_proposal),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        )
        grab_mask[probable > 0] = cv2.GC_PR_FGD
        definite = cv2.erode(local_seed, np.ones((3, 3), np.uint8))
        if cv2.countNonZero(definite) == 0:
            definite = local_seed
        grab_mask[local_strict_gold > 0] = cv2.GC_BGD
        grab_mask[local_seed > 0] = cv2.GC_PR_FGD
        grab_mask[definite > 0] = cv2.GC_FGD
        try:
            cv2.grabCut(
                crop,
                grab_mask,
                None,
                np.zeros((1, 65), np.float64),
                np.zeros((1, 65), np.float64),
                2,
                cv2.GC_INIT_WITH_MASK,
            )
            local_result = np.where(
                (grab_mask == cv2.GC_FGD) | (grab_mask == cv2.GC_PR_FGD),
                255,
                0,
            ).astype(np.uint8)
            local_result = _components_touching_seed(local_result, local_seed)
            proposed = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
            proposed[y1:y2, x1:x2] = local_result
            proposed = cv2.bitwise_and(proposed, jewel_mask)
            metrics = _refinement_metrics(
                proposed,
                candidate["seed_mask"],
                jewel_mask,
                gold_mask,
                strict_gold_mask,
            )
            accepted, rejected_reasons = _accept_refinement(
                metrics,
                float(candidate.get("structural_score", 0.0)),
            )
            if accepted:
                return {
                    "mask": proposed,
                    "method": "opencv",
                    "confidence": round(
                        0.46
                        + 0.22 * metrics["seed_overlap"]
                        + 0.12 * metrics["compactness"],
                        3,
                    ),
                    "diagnostics": {
                        **{key: round(float(value), 4) for key, value in metrics.items()},
                        "opencv_method": "seeded_grabcut",
                        "rejected_reasons": rejected_reasons,
                    },
                }
        except cv2.error:
            pass

    proposal = cv2.bitwise_and(candidate["proposal_mask"], jewel_mask)
    metrics = _refinement_metrics(
        proposal,
        candidate["seed_mask"],
        jewel_mask,
        gold_mask,
        strict_gold_mask,
    )
    accepted, rejected_reasons = _accept_refinement(
        metrics,
        float(candidate.get("structural_score", 0.0)),
    )
    if accepted:
        return {
            "mask": proposal,
            "method": "opencv",
            "confidence": round(0.42 + 0.20 * metrics["seed_overlap"], 3),
            "diagnostics": {
                **{key: round(float(value), 4) for key, value in metrics.items()},
                "opencv_method": "existing_adaptive_refinement",
                "rejected_reasons": rejected_reasons,
            },
        }
    return None


def refine_stone_candidate(
    image_bgr: np.ndarray,
    jewel_mask: np.ndarray,
    candidate: dict[str, Any],
    gold_mask: np.ndarray,
    strict_gold_mask: np.ndarray,
    fastsam_model: Any = None,
    inference_lock: Any = None,
    allow_fastsam: bool = True,
) -> dict[str, Any]:
    """Refine a candidate without ever forcing a rejected FastSAM mask."""
    fastsam_error: str | None = None
    if allow_fastsam and fastsam_model is not None:
        try:
            result = refine_candidate_with_fastsam(
                image_bgr,
                jewel_mask,
                candidate,
                fastsam_model,
                gold_mask,
                strict_gold_mask,
                inference_lock=inference_lock,
            )
            if result is not None:
                return result
        except Exception as exc:  # Hailo failure must not stop stone analysis.
            fastsam_error = str(exc)
    result = refine_candidate_with_opencv(
        image_bgr,
        jewel_mask,
        candidate,
        gold_mask,
        strict_gold_mask,
    )
    if result is not None:
        if fastsam_error:
            result["diagnostics"]["fastsam_error"] = fastsam_error
        return result
    seed = cv2.bitwise_and(candidate["seed_mask"], jewel_mask)
    metrics = _refinement_metrics(
        seed,
        candidate["seed_mask"],
        jewel_mask,
        gold_mask,
        strict_gold_mask,
    )
    source_methods = set(candidate.get("source_methods") or [])
    fallback_accepted = not (
        source_methods == {"reflection_evidence"}
        or (
            metrics["strict_gold_overlap"] > 0.65
            and not (
                "yellow_structure" in source_methods
                and float(candidate.get("structural_score", 0.0)) >= 0.65
                and float(candidate.get("metal_surround_ratio", 0.0)) >= 0.18
            )
            and "learned_profile" not in source_methods
        )
    )
    return {
        "mask": seed,
        "method": "seed_fallback",
        "accepted": fallback_accepted,
        "confidence": round(min(0.55, float(candidate.get("confidence", 0.4))), 3),
        "diagnostics": {
            **{key: round(float(value), 4) for key, value in metrics.items()},
            "fastsam_error": fastsam_error,
            "fallback_reason": (
                "no_acceptable_refined_mask"
                if fallback_accepted
                else "reflection_or_gold_seed_lacks_boundary_support"
            ),
        },
    }


def _watershed_split(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    min_area: int,
    max_parts: int = 8,
) -> list[np.ndarray]:
    area = int(cv2.countNonZero(mask))
    if area < min_area * 3:
        return [mask]
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    peak = float(distance.max())
    if peak < 2.0:
        return [mask]
    peaks = np.where(distance >= peak * 0.56, 255, 0).astype(np.uint8)
    peaks = cv2.morphologyEx(peaks, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, markers = cv2.connectedComponents(peaks)
    if count <= 2 or count > max_parts + 1:
        return [mask]
    watershed_markers = markers.astype(np.int32) + 1
    watershed_markers[mask == 0] = 1
    watershed_markers[(mask > 0) & (peaks == 0)] = 0
    cv2.watershed(image_bgr, watershed_markers)
    parts: list[np.ndarray] = []
    for label in range(2, count + 1):
        part = np.where((watershed_markers == label) & (mask > 0), 255, 0).astype(np.uint8)
        if cv2.countNonZero(part) >= min_area:
            parts.append(part)
    retained = sum(cv2.countNonZero(part) for part in parts)
    return parts if len(parts) >= 2 and retained >= area * 0.70 else [mask]


def build_final_stone_instances(
    image_bgr: np.ndarray,
    jewel_mask: np.ndarray,
    candidates: list[dict[str, Any]],
    gold_mask: np.ndarray,
    strict_gold_mask: np.ndarray,
    fastsam_model: Any = None,
    inference_lock: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Refine, de-duplicate and split candidates into visible stone instances."""
    occupied = np.zeros(jewel_mask.shape, dtype=np.uint8)
    instances: list[dict[str, Any]] = []
    candidate_diagnostics: list[dict[str, Any]] = []
    method_counts: Counter[str] = Counter()
    fastsam_used = 0
    seed_distances: list[np.ndarray] = []
    for candidate in candidates:
        distance_input = np.full(jewel_mask.shape, 255, dtype=np.uint8)
        distance_input[candidate["seed_mask"] > 0] = 0
        seed_distances.append(cv2.distanceTransform(distance_input, cv2.DIST_L2, 3))
    for candidate_index, candidate in enumerate(candidates):
        allow_fastsam = bool(
            fastsam_used < STONE_FASTSAM_MAX_CANDIDATES
            and float(candidate.get("confidence", 0.0)) >= 0.55
            and not candidate.get("overflow_recovery")
        )
        refined = refine_stone_candidate(
            image_bgr,
            jewel_mask,
            candidate,
            gold_mask,
            strict_gold_mask,
            fastsam_model=fastsam_model,
            inference_lock=inference_lock,
            allow_fastsam=allow_fastsam,
        )
        if allow_fastsam and fastsam_model is not None:
            fastsam_used += 1
        mask = refined["mask"]
        competing_seed_indexes = [
            index
            for index, other in enumerate(candidates)
            if index != candidate_index
            and not (other.get("supplemental_face") and not candidate.get("supplemental_face"))
            and not (
                other.get("overflow_recovery")
                and not candidate.get("overflow_recovery")
            )
            and cv2.countNonZero(
                cv2.bitwise_and(mask, other["seed_mask"])
            ) > 0
        ]
        if competing_seed_indexes:
            nearest_other = np.minimum.reduce(
                [seed_distances[index] for index in competing_seed_indexes]
            )
            ownership = seed_distances[candidate_index] <= nearest_other
            mask = np.where((mask > 0) & ownership, 255, 0).astype(np.uint8)
            refined["diagnostics"]["nearest_seed_instance_separation"] = True
        area = max(1, int(cv2.countNonZero(mask)))
        overlap = cv2.countNonZero(cv2.bitwise_and(mask, occupied)) / float(area)
        reflection_only = set(candidate.get("source_methods") or []) == {
            "reflection_evidence"
        }
        source_methods = set(candidate.get("source_methods") or [])
        has_direct_color_evidence = bool(
            source_methods.intersection({"hsv_lab", "learned_profile"})
        )
        refined_gold_overlap = float(
            (refined.get("diagnostics") or {}).get("gold_overlap", 0.0)
        )
        # Plain chain links can look compact and strongly enclosed because every
        # link supplies its own bright/dark edge. If a structural-only proposal
        # is mostly classified as gold, it is metal texture rather than a stone.
        metal_texture_only = (
            not has_direct_color_evidence
            and refined_gold_overlap >= 0.55
        )
        accepted = (
            bool(refined.get("accepted", True))
            and not reflection_only
            and not metal_texture_only
            # A verified supplemental face may mostly overlap an old partial
            # mask. Keep only its uncovered pixels below, preserving that mask.
            and (overlap < 0.62 or bool(candidate.get("supplemental_face")))
        )
        if accepted and (overlap > 0 or candidate.get("overflow_recovery")):
            protected = occupied
            if candidate.get("overflow_recovery"):
                # Leave a pixel between recovery and prior instances so the
                # downstream touching-mask separator cannot erode old faces.
                protected = cv2.dilate(occupied, np.ones((3, 3), np.uint8))
            mask = cv2.bitwise_and(mask, cv2.bitwise_not(protected))
            accepted = cv2.countNonZero(mask) >= STONE_CANDIDATE_MIN_AREA
        diagnostic = {
            "candidate_id": int(candidate["candidate_id"]),
            "candidate_method": list(candidate["source_methods"]),
            "segmentation_method": refined["method"],
            "seed_area_px": int(candidate["seed_area_px"]),
            "accepted": bool(accepted),
            "metal_texture_rejected": bool(metal_texture_only),
            "candidate_confidence": float(candidate["confidence"]),
            "overflow_recovery": bool(candidate.get("overflow_recovery")),
            "boundary_confidence": float(refined["confidence"]),
            "overlap_with_accepted_instances": round(float(overlap), 4),
            **refined["diagnostics"],
        }
        candidate_diagnostics.append(diagnostic)
        if not accepted:
            continue
        parts = _watershed_split(
            image_bgr,
            mask,
            max(STONE_CANDIDATE_MIN_AREA, int(candidate["seed_area_px"] * 0.25)),
        )
        for part in parts:
            source_region = dict(candidate.get("source_region") or {})
            if candidate.get("overflow_recovery"):
                source_region["overflow_recovery"] = True
            source_region.update(
                {
                    "mask": part,
                    "seed_mask": candidate["seed_mask"],
                    "area_px": int(cv2.countNonZero(part)),
                    "bbox": _bbox(part),
                    "center": _centroid(part),
                    "candidate_id": int(candidate["candidate_id"]),
                    "source_methods": list(candidate["source_methods"]),
                    "segmentation_method": refined["method"],
                    "boundary_confidence": float(refined["confidence"]),
                    "refinement_diagnostics": dict(refined["diagnostics"]),
                    "watershed_split": len(parts) > 1,
                }
            )
            instances.append(source_region)
            occupied = cv2.bitwise_or(occupied, part)
            method_counts[refined["method"]] += 1
    for index, instance in enumerate(instances, start=1):
        instance["region_id"] = index
    return instances, {
        "candidate_count": len(candidates),
        "overflow_candidate_count": sum(bool(c.get("overflow_recovery")) for c in candidates),
        "accepted_candidate_count": sum(bool(item["accepted"]) for item in candidate_diagnostics),
        "stone_instance_count": len(instances),
        "fastsam_candidate_calls": fastsam_used,
        "segmentation_method_counts": dict(method_counts),
        "candidates": candidate_diagnostics,
    }


def filter_unsupported_neutral_instances(
    instances: list[dict[str, Any]],
    *,
    min_single_area_px: int,
    min_group_count: int = STONE_NEUTRAL_MICRO_MIN_GROUP_COUNT,
    link_distance_px: float = STONE_NEUTRAL_MICRO_LINK_DISTANCE_PX,
) -> tuple[list[dict[str, Any]], int]:
    """Reject isolated tiny black/white regions after final V2 refinement.

    Legacy color candidates may carry ``micro_stone_supported`` because nearby
    seeds formed a group.  Some of those seeds are later rejected as gold
    texture, so that flag is stale by the time V2 has produced its final
    instances.  Recompute support from the surviving instances instead of
    allowing one dark clasp/shadow pixel group to report a stone.
    """
    neutral_colors = {"Black", "White/Colorless"}
    supported: set[int] = set()
    minimum_count = max(2, int(min_group_count))
    maximum_distance = max(1.0, float(link_distance_px))

    for color in neutral_colors:
        indexes = [
            index
            for index, instance in enumerate(instances)
            if instance.get("color") == color
            and int(instance.get("area_px", 0)) < int(min_single_area_px)
            and not bool(instance.get("learned_matches"))
        ]
        parents = {index: index for index in indexes}

        def find(index: int) -> int:
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        for offset, left in enumerate(indexes):
            left_center = instances[left].get("center") or [0, 0]
            for right in indexes[offset + 1:]:
                right_center = instances[right].get("center") or [0, 0]
                distance = math.hypot(
                    float(left_center[0]) - float(right_center[0]),
                    float(left_center[1]) - float(right_center[1]),
                )
                if distance > maximum_distance:
                    continue
                left_root, right_root = find(left), find(right)
                if left_root != right_root:
                    parents[right_root] = left_root

        groups: dict[int, list[int]] = {}
        for index in indexes:
            groups.setdefault(find(index), []).append(index)
        for group in groups.values():
            if len(group) >= minimum_count:
                supported.update(group)

    filtered: list[dict[str, Any]] = []
    rejected = 0
    for index, instance in enumerate(instances):
        is_unsupported_micro_neutral = (
            instance.get("color") in neutral_colors
            and int(instance.get("area_px", 0)) < int(min_single_area_px)
            and not bool(instance.get("learned_matches"))
            and index not in supported
        )
        if is_unsupported_micro_neutral:
            rejected += 1
            continue
        if index in supported:
            instance["final_micro_stone_supported"] = True
        filtered.append(instance)
    return filtered, rejected


def _basic_lab_color(l_star: float, a_star: float, b_star: float) -> str:
    chroma = math.hypot(a_star, b_star)
    if l_star <= STONE_BLACK_MAX_LIGHTNESS and chroma <= STONE_BLACK_MAX_CHROMA:
        return "Black"
    # Chromatic evidence takes precedence over darkness.  This is the critical
    # dark-green-versus-black rule.
    if a_star <= -7.0 and chroma >= 10.0:
        return "Green"
    if b_star <= -25.0 and a_star < 45.0:
        return "Blue"
    if a_star >= 14.0 and b_star >= -15.0 and b_star < 14.0 and l_star >= 38.0:
        return "Pink"
    if a_star >= 22.0 and b_star <= -15.0:
        return "Purple/Violet"
    if a_star >= 12.0 and b_star >= 20.0 and b_star > a_star * 1.15:
        return "Orange"
    if b_star >= 15.0 and -9.0 <= a_star <= 18.0:
        return "Yellow/Gold"
    if a_star >= 20.0 and b_star >= 8.0:
        return "Red"
    if chroma <= 12.0 and l_star >= 45.0:
        return "White/Colorless"
    if l_star <= 34.0 and chroma <= 18.0:
        return "Black"
    return "White/Colorless" if chroma < 15.0 else "Multicolor/Color-changing"


def classify_stone_instance_color(
    color_image_bgr: np.ndarray,
    instance_mask: np.ndarray,
    gold_mask: np.ndarray | None = None,
    lab_image: np.ndarray | None = None,
    hsv_image: np.ndarray | None = None,
) -> dict[str, Any]:
    """Classify one final instance from robust interior LAB statistics."""
    mask = _binary(instance_mask, color_image_bgr.shape[:2])
    area = int(cv2.countNonZero(mask))
    if area >= 30:
        eroded = cv2.erode(mask, np.ones((3, 3), np.uint8))
        if cv2.countNonZero(eroded) >= max(8, int(area * 0.35)):
            mask = eroded
    lab = (
        lab_image.astype(np.float32, copy=False)
        if lab_image is not None
        else cv2.cvtColor(color_image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    )
    hsv = (
        hsv_image.astype(np.float32, copy=False)
        if hsv_image is not None
        else cv2.cvtColor(color_image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    )
    l_star = lab[:, :, 0] * (100.0 / 255.0)
    a_star = lab[:, :, 1] - 128.0
    b_star = lab[:, :, 2] - 128.0
    chroma = np.hypot(a_star, b_star)
    valid = (mask > 0) & (l_star > 8.0) & (l_star < 96.0)
    if np.count_nonzero(valid) < 6:
        valid = mask > 0
    if not np.any(valid):
        return {
            "color": "White/Colorless",
            "display_color": "White/Colorless",
            "color_confidence": 0.0,
            "lab_median": [0.0, 0.0, 0.0],
            "secondary_colors": [],
        }
    median_l = float(np.median(l_star[valid]))
    median_a = float(np.median(a_star[valid]))
    median_b = float(np.median(b_star[valid]))
    median_chroma = float(math.hypot(median_a, median_b))
    color = _basic_lab_color(median_l, median_a, median_b)

    ys, xs = np.where(valid)
    labels = [
        _basic_lab_color(float(l_star[y, x]), float(a_star[y, x]), float(b_star[y, x]))
        for y, x in zip(ys, xs)
    ]
    counts = Counter(labels)
    label_array = np.asarray(labels, dtype=object)
    min_y = int(ys.min())
    min_x = int(xs.min())
    local_ys = ys - min_y
    local_xs = xs - min_x
    local_shape = (
        int(ys.max()) - min_y + 1,
        int(xs.max()) - min_x + 1,
    )
    meaningful: list[tuple[str, int]] = []
    valid_count = max(1, len(labels))
    for label, count in counts.most_common():
        if label == "Multicolor/Color-changing" or count / float(valid_count) < 0.18:
            continue
        cluster_mask = np.zeros(local_shape, dtype=np.uint8)
        label_points = label_array == label
        cluster_mask[local_ys[label_points], local_xs[label_points]] = 255
        component_count, _, stats, _ = cv2.connectedComponentsWithStats(cluster_mask, 8)
        largest = max(
            (int(stats[index, cv2.CC_STAT_AREA]) for index in range(1, component_count)),
            default=0,
        )
        if largest >= max(5, int(valid_count * 0.06)):
            meaningful.append((label, count))
    secondary_colors = [label for label, _ in meaningful if label != color]
    if len(meaningful) >= 2 and meaningful[1][1] / float(valid_count) >= 0.18:
        color = "Multicolor/Color-changing"
        secondary_colors = [label for label, _ in meaningful[:3]]

    dominant_share = counts.most_common(1)[0][1] / float(valid_count)
    confidence = min(0.98, 0.48 + 0.50 * dominant_share)
    display_color = (
        "Multicolor / Mixed Appearance"
        if color == "Multicolor/Color-changing"
        else color
    )
    diagnostics: dict[str, Any] = {}
    if color == "Yellow/Gold" and gold_mask is not None:
        metal_surround = _metal_surround_ratio(instance_mask, gold_mask)
        diagnostics["metal_surround_ratio"] = round(metal_surround, 3)
        if metal_surround < 0.18:
            diagnostics["classification_warning"] = "possible_yellow_gold_stone_low_enclosure"
            confidence = min(confidence, 0.55)
    return {
        "color": color,
        "display_color": display_color,
        "color_confidence": round(float(confidence), 3),
        "lab_median": [round(median_l, 2), round(median_a, 2), round(median_b, 2)],
        "lab_chroma": round(median_chroma, 2),
        "hsv_median": [
            round(float(np.median(hsv[:, :, channel][valid])), 2)
            for channel in range(3)
        ],
        "secondary_colors": secondary_colors,
        "valid_color_pixel_count": int(valid_count),
        **diagnostics,
    }


def calculate_stone_surface_risk(
    stone_percentage: float,
    stone_instance_count: int,
    reflection_risk: bool = False,
    low_threshold: float = STONE_LOW_RISK_THRESHOLD,
    moderate_threshold: float = STONE_MODERATE_RISK_THRESHOLD,
    high_threshold: float = STONE_MODERATE_RISK_THRESHOLD,
    stone_area_mm2: float | None = None,
    low_area_threshold_mm2: float = STONE_LOW_AREA_THRESHOLD_MM2,
    medium_area_threshold_mm2: float = STONE_MEDIUM_AREA_THRESHOLD_MM2,
    high_area_threshold_mm2: float = STONE_HIGH_AREA_THRESHOLD_MM2,
    jewellery_area_mm2: float | None = None,
    small_jewellery_max_area_mm2: float = STONE_SMALL_JEWELLERY_MAX_AREA_MM2,
) -> dict[str, Any]:
    """Return risk from calibrated area, falling back to pixel coverage.

    Sub-5 mm² candidates on ordinary-sized jewellery are treated as likely
    false detections.  On jewellery whose calibrated face-up footprint is at
    most 50 mm², coverage remains meaningful, so those candidates are graded
    relative to that footprint instead of being discarded unconditionally.
    """
    coverage = max(0.0, float(stone_percentage))
    count = max(0, int(stone_instance_count))
    calibrated_area = (
        max(0.0, float(stone_area_mm2))
        if stone_area_mm2 is not None
        else None
    )
    jewellery_area = (
        max(0.0, float(jewellery_area_mm2))
        if jewellery_area_mm2 is not None
        else None
    )
    suppressed_as_noise = False
    small_jewellery_relative_risk = False
    if count <= 0 or coverage <= 0.0:
        level, status = "NONE", "No stones"
    elif calibrated_area is not None:
        if calibrated_area > float(high_area_threshold_mm2):
            level, status = "HIGH", "High stones region"
        elif calibrated_area >= float(medium_area_threshold_mm2):
            level, status = "MEDIUM", "Medium stones"
        elif calibrated_area >= float(low_area_threshold_mm2):
            level, status = "LOW", "Low stones"
        elif jewellery_area is not None and jewellery_area <= float(small_jewellery_max_area_mm2):
            small_jewellery_relative_risk = True
            if coverage >= float(high_threshold):
                level, status = "HIGH", "High stones region"
            elif coverage >= float(moderate_threshold):
                level, status = "MEDIUM", "Medium stones"
            elif coverage >= float(low_threshold):
                level, status = "LOW", "Low stones"
            else:
                level, status = "NONE", "No stones"
                suppressed_as_noise = True
        else:
            level, status = "NONE", "No stones"
            suppressed_as_noise = True
    elif coverage >= float(high_threshold) or count >= STONE_HIGH_REGION_COUNT:
        level, status = "HIGH", "High stones region"
    elif coverage >= float(low_threshold):
        level, status = "MEDIUM", "Medium stones"
    else:
        level, status = "LOW", "Low stones"
    return {
        "level": level,
        "status": status,
        "stone_surface_coverage_percent": round(coverage, 2),
        "stone_instance_count": count,
        "high_risk": level == "HIGH",
        "reflection_risk": bool(reflection_risk),
        "stone_area_mm2": (
            round(calibrated_area, 3)
            if calibrated_area is not None
            else None
        ),
        "jewellery_area_mm2": (
            round(jewellery_area, 3)
            if jewellery_area is not None
            else None
        ),
        "suppressed_as_likely_false_detection": suppressed_as_noise,
        "thresholds": {
            "low_percent": float(low_threshold),
            "moderate_percent": float(moderate_threshold),
            "high_percent": float(high_threshold),
            "low_area_mm2": float(low_area_threshold_mm2),
            "medium_area_mm2": float(medium_area_threshold_mm2),
            "high_area_mm2": float(high_area_threshold_mm2),
            "small_jewellery_max_area_mm2": float(small_jewellery_max_area_mm2),
        },
        "basis": (
            "calibrated_stone_area_relative_to_jewellery_footprint"
            if small_jewellery_relative_risk
            else "calibrated_final_stone_area_mm2"
            if calibrated_area is not None
            else "final_stone_union_mask_over_segmented_jewel_mask"
        ),
    }


def build_stone_weight_feature_vector(
    report: dict[str, Any],
    weight_estimate: dict[str, Any],
    jewel_type: str = "",
    total_jewel_weight_g: float | None = None,
    view: str = "main",
) -> dict[str, Any]:
    """Return serializable image-derived features for future calibration."""
    measurements = report.get("stone_measurements") or {}
    instances = list(measurements.get("instances") or [])
    areas = [float(item.get("area_mm2", 0.0)) for item in instances]
    diameters = [float(item.get("equivalent_diameter_mm", 0.0)) for item in instances]
    shape_counts = Counter(str(item.get("shape") or "unknown") for item in instances)
    color_counts = Counter(str(item.get("color") or "Unknown") for item in instances)

    def summary(values: list[float]) -> dict[str, float]:
        if not values:
            return {"total": 0.0, "mean": 0.0, "median": 0.0, "minimum": 0.0, "maximum": 0.0}
        array = np.asarray(values, dtype=np.float64)
        return {
            "total": round(float(array.sum()), 4),
            "mean": round(float(array.mean()), 4),
            "median": round(float(np.median(array)), 4),
            "minimum": round(float(array.min()), 4),
            "maximum": round(float(array.max()), 4),
        }

    reflections = [jewel.get("reflection") or {} for jewel in report.get("jewels") or []]
    return {
        "schema_version": 2,
        "jewel_type": str(jewel_type or ""),
        "view": str(view or "main"),
        "total_jewel_weight_g": (
            round(float(total_jewel_weight_g), 4)
            if total_jewel_weight_g is not None
            else None
        ),
        "stone_surface_coverage_percent": float(report.get("stone_percentage", 0.0)),
        "stone_instance_count": int(report.get("stone_instance_count", len(instances))),
        "stone_area_mm2": summary(areas),
        "equivalent_diameter_mm": summary(diameters),
        "shape_counts": dict(shape_counts),
        "color_counts": dict(color_counts),
        "reflection_coverage_percent": round(
            sum(float(item.get("coverage_percent", 0.0)) for item in reflections),
            3,
        ),
        "maximum_reflection_density_percent": round(
            max((float(item.get("local_density_percent", 0.0)) for item in reflections), default=0.0),
            3,
        ),
        "physics_minimum_g": weight_estimate.get("estimated_total_minimum_g"),
        "physics_typical_g": weight_estimate.get(
            "estimated_total_typical_g",
            weight_estimate.get("estimated_total_average_g"),
        ),
        "physics_maximum_g": weight_estimate.get("estimated_total_maximum_g"),
    }


def save_debug_artifacts(
    output_dir: Path,
    image_bgr: np.ndarray,
    jewel_mask: np.ndarray,
    candidates: list[dict[str, Any]],
    instances: list[dict[str, Any]],
) -> dict[str, str]:
    """Save optional tuning artifacts.  The production caller keeps this off."""
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_union = np.zeros(jewel_mask.shape, dtype=np.uint8)
    structural_union = np.zeros(jewel_mask.shape, dtype=np.uint8)
    for candidate in candidates:
        candidate_union = cv2.bitwise_or(candidate_union, candidate["seed_mask"])
        if "structural" in candidate.get("source_methods", []):
            structural_union = cv2.bitwise_or(
                structural_union,
                candidate["seed_mask"],
            )
    instance_union = np.zeros(jewel_mask.shape, dtype=np.uint8)
    instance_ids = np.zeros((*jewel_mask.shape, 3), dtype=np.uint8)
    for index, instance in enumerate(instances, start=1):
        mask = instance["mask"]
        instance_union = cv2.bitwise_or(instance_union, mask)
        color = ((index * 83) % 255, (index * 151) % 255, (index * 211) % 255)
        instance_ids[mask > 0] = color
    overlay = image_bgr.copy()
    if cv2.countNonZero(instance_union):
        overlay[instance_union > 0] = cv2.addWeighted(
            overlay[instance_union > 0],
            0.45,
            np.full_like(overlay[instance_union > 0], (0, 0, 255)),
            0.55,
            0,
        )
    color_labels = image_bgr.copy()
    for instance in instances:
        center_x, center_y = _centroid(instance["mask"])
        cv2.putText(
            color_labels,
            str(instance.get("display_color") or instance.get("color") or "Stone"),
            (center_x, center_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )
    artifacts = {
        "01_original.jpg": image_bgr,
        "02_jewel_mask.png": jewel_mask,
        "03_candidate_seeds.png": candidate_union,
        "04_structural_candidates.png": structural_union,
        "05_refined_instances.png": instance_union,
        "06_instance_ids.png": instance_ids,
        "07_color_labels.jpg": color_labels,
        "08_final_overlay.jpg": overlay,
    }
    paths: dict[str, str] = {}
    for name, artifact in artifacts.items():
        path = output_dir / name
        cv2.imwrite(str(path), artifact)
        paths[name] = str(path)
    return paths
