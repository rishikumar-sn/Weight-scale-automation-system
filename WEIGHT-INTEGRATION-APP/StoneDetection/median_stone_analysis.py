"""Bounded color-only stone analysis for the Lite workflow."""
import cv2
import numpy as np

from StoneDetection.gemstone_colors import median_stone_color
from StoneDetection.jewel_gem_hsv_report import build_gold_mask


MAX_SIDE = 768
MAX_REGIONS = 24
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
SURROUND = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


def analyze_median_colors(original, jewel_mask, exclusion=None):
    height, width = jewel_mask.shape
    scale = min(1.0, MAX_SIDE / max(height, width))
    size = (max(1, round(scale * width)), max(1, round(scale * height)))
    working = cv2.resize(original, size, interpolation=cv2.INTER_AREA) if scale < 1 else original
    allowed = jewel_mask.astype(bool)
    display_mask = cv2.resize(allowed.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    mask = display_mask
    if exclusion is not None:
        allowed &= exclusion == 0
        mask = cv2.resize(allowed.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    hsv = cv2.cvtColor(working, cv2.COLOR_BGR2HSV)
    gold = build_gold_mask(hsv, mask) > 0
    interior = cv2.erode(mask, KERNEL, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    hue, saturation, value = cv2.split(hsv)
    # Shadows and glare can be neutral even on bare gold. Treat enclosed neutral
    # regions as uncertain and keep warm highlights out of the chromatic pass.
    warm = (hue >= 10) & (hue <= 38)
    chromatic = (saturation >= 65) & (value >= 50) & ~warm
    neutral = (saturation < 65) & ((value < 80) | (value >= 145))
    candidates = (interior & ~gold & (chromatic | neutral)).astype(np.uint8)
    candidates = cv2.morphologyEx(candidates, cv2.MORPH_OPEN, KERNEL)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(candidates)
    mask_area = max(1, int(np.count_nonzero(mask)))
    minimum = max(12, round(.0005 * mask_area))
    regions = []
    uncertain = np.count_nonzero(gold) < minimum and np.count_nonzero(mask) >= minimum
    overlay = working.copy()
    overlay[display_mask == 0] = 255
    region_ids = sorted(range(1, len(stats)), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    for index in [i for i in region_ids if stats[i, cv2.CC_STAT_AREA] >= minimum][:MAX_REGIONS]:
        x, y, w, h, area = map(int, stats[index])
        window = (slice(max(y - 4, 0), y + h + 4), slice(max(x - 4, 0), x + w + 4))
        region = labels[window] == index
        rim = (cv2.dilate(region.astype(np.uint8), SURROUND) > 0) & ~region
        gold_rim = int(np.count_nonzero(rim & gold[window])) / max(1, np.count_nonzero(rim))
        if gold_rim < .2:
            continue
        yy, xx = np.nonzero(region)
        yy += window[0].start
        xx += window[1].start
        points = np.linspace(0, len(yy) - 1, min(512, len(yy)), dtype=int)
        source_y = np.minimum(height - 1, ((yy[points] + .5) * height / size[1]).astype(int))
        source_x = np.minimum(width - 1, ((xx[points] + .5) * width / size[0]).astype(int))
        valid = allowed[source_y, source_x]
        color, confidence = median_stone_color(original[source_y[valid], source_x[valid]])
        if color == "Uncertain":
            uncertain = True
            continue
        fraction = area / mask_area
        regions.append(dict(
            region_id=len(regions) + 1, color=color, confidence=confidence,
            size="small" if fraction < .01 else "medium" if fraction < .05 else "large",
            area_px=round(area * height * width / (size[0] * size[1])), area_mm2=None,
            reportable=True, size_basis="relative mask area", continuous_area=fraction >= .15,
        ))
        overlay_view = overlay[window]
        overlay_view[region] = (overlay_view[region].astype(np.uint16) + (30, 220, 40)) // 2
    status = "Stone colors detected" if regions else "Stone colors uncertain" if uncertain else "No stones"
    return {
        "report": {
            "method": "median_color", "stones_found": bool(regions), "color_uncertain": bool(uncertain),
            "stone_surface_risk": {"status": status}, "jewels": [{"color_predictions": regions}],
        },
        "jewel_views": [{"jewel_id": 1, "overlay_bgr": overlay, "detected_colors": [r["color"] for r in regions]}],
    }
