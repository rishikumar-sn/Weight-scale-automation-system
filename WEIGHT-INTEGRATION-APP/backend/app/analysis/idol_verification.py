"""Independent mask evidence for a God Idol candidate missed on the full tray."""
from __future__ import annotations

import numpy as np


def verify_idol_instance(detector, image, testbed_mask, bbox, mask, *, camera_rotation):
    x, y, width, height = (bbox[key] for key in ("x", "y", "w", "h"))
    frame_height, frame_width = image.shape[:2]
    side = min(round(2.25 * max(width, height)), frame_width, frame_height)
    if side <= max(width, height):
        return None
    left = max(0, min(x + (width - side) // 2, frame_width - side))
    top = max(0, min(y + (height - side) // 2, frame_height - side))
    local_x, local_y = x - left, y - top
    if min(local_x, local_y) < 0 or local_x + width > side or local_y + height > side:
        return None

    region = np.s_[top:top + side, left:left + side]
    isolated = image[region].copy()
    foreground = np.zeros((side, side), dtype=bool)
    foreground[local_y:local_y + height, local_x:local_x + width] = mask > 0
    # Keep the candidate's camera pixels while removing nearby pieces from this view.
    tray_background = isolated[(testbed_mask[region] > 0) & ~foreground]
    if not len(tray_background):
        return None
    isolated[~foreground] = np.median(tray_background, axis=0).astype(np.uint8)
    result = detector.detect(
        isolated, testbed_mask[region], camera_rotation=camera_rotation,
        components=[{"bbox": {**bbox, "x": local_x, "y": local_y}, "mask": mask}],
    )
    if (not result["passed"] or result["recognized_objects"] or
            not result["placement_check"]["passed"] or len(result["jewellery_instances"]) != 1):
        return None
    instance = result["jewellery_instances"][0]
    share = max((m["component_share"] for m in instance["component_overlaps"]), default=0.0)
    if instance["confidence"] < 0.85 or share < 0.80:
        return None
    return {"jewellery_mask_share": share, "confidence": instance["confidence"]}


def pedestal_component(detection, jewellery_instances):
    """Locate a bar mask inside a larger independently detected jewellery item."""
    if detection["label"] != "bar":
        return None
    overlaps = detection["component_overlaps"]
    if len(overlaps) != 1:
        return None
    match = overlaps[0]
    if not 0.20 <= match["component_share"] < 0.40:
        return None
    if match["pixels"] < 0.80 * detection["testbed_pixels"]:
        return None
    index = match["component_index"]
    if any(
        instance["confidence"] >= 0.85
        and len([m for m in instance["component_overlaps"] if m["component_share"] >= 0.20]) == 1
        and any(m["component_index"] == index and m["component_share"] >= 0.80
                for m in instance["component_overlaps"])
        for instance in jewellery_instances
    ):
        return index
    return None
