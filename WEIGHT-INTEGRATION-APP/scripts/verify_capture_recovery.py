"""Exercise tray-edge continuity and capture detection retries."""

from pathlib import Path
import sys
from unittest.mock import Mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.analysis.rim_filter import _rim_edge_trace
from backend.app.analysis.testbed_segmentation import TestbedDetectionError, TestbedSegmenter
from backend.app.analysis.vision import detect_apriltag, separate_jewellery_items


def check_tray_edge_continuity():
    image = np.full((180, 180, 3), 215, np.uint8)
    mask = np.zeros(image.shape[:2], np.uint8)
    valid = np.ones_like(mask)
    gold = (40, 100, 155)
    for top in (30, 110):
        cv2.rectangle(image, (16, top), (46, top + 23), gold, -1)
        cv2.line(image, (7, top + 12), (19, top + 12), gold, 4)
        cv2.rectangle(mask, (12, top + 10), (20, top + 14), 1, -1)
        cv2.rectangle(mask, (16, top), (46, top + 23), 1, -1)

    separated = separate_jewellery_items(image, mask, valid_area_mask=valid)
    assert len(separated) == 2
    for colour, expected_count in ((gold, 1), ((100, 100, 100), 2)):
        connected = image.copy()
        cv2.line(connected, (7, 42), (7, 122), colour, 4)
        items = separate_jewellery_items(connected, mask, valid_area_mask=valid)
        assert len(items) == expected_count
        assert sum(item["area_px"] for item in items) == sum(item["area_px"] for item in separated)


def check_marker_retry():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    tag = cv2.aruco.generateImageMarker(dictionary, 1, 56)
    gray = np.full((440, 350), 150, np.uint8)
    gray[200:256, 150:206] = np.where(tag > 0, 150, 140)
    roi = {"x": 136, "y": 162, "w": 100, "h": 100}
    detection = detect_apriltag(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), roi, 1, 10, 10)
    assert detection["detection_scope"].endswith("_enhanced")
    np.testing.assert_allclose(np.mean(detection["corners"], axis=0), (177.5, 227.5), atol=1)

    gray[200:256, 150:206] = 150
    try:
        detect_apriltag(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), roi, 1, 10, 10)
    except RuntimeError as exc:
        assert "AprilTag 1 could not be read" in str(exc)
    else:
        raise AssertionError("Covered AprilTag was accepted")


def check_coloured_rail_shadow():
    scale = 0.2
    frame = np.full((120, 160, 3), (141, 156, 161), dtype=np.uint8)
    frame[38:50] = (57, 83, 96)
    edge = np.zeros(frame.shape[1], dtype=int)
    visible = np.ones_like(edge, dtype=bool)
    profiles = [(0, 0, 50, 1, edge, visible)]
    xs, ys = np.meshgrid(np.arange(35, 125), np.arange(44, 51))
    xs, ys = xs.ravel(), ys.ravel()
    assert _rim_edge_trace(profiles, xs, ys, scale, frame)

    for object_colour in ((15, 115, 190), (20, 20, 20)):
        occupied = frame.copy()
        occupied[ys, xs] = object_colour
        assert _rim_edge_trace(profiles, xs, ys, scale, occupied) is None


def check_tray_retry():
    segmenter = object.__new__(TestbedSegmenter)
    segmenter.fill_platform_holes = True
    segmenter.inset_px = segmenter.outer_inset_ratio = 0
    frame = np.full((100, 100, 3), 150, np.uint8)
    mask = np.ones(frame.shape[:2], np.uint8)
    anchors = {"anchor": "apriltag_and_circle"}
    segmenter._detect_masks = Mock(side_effect=[
        TestbedDetectionError("Testbed was not detected"),
        (mask, 0.85, None, None, anchors),
    ])
    tag = {"found": True}
    result = segmenter.segment(frame, apriltag=tag)
    original, enhanced = segmenter._detect_masks.call_args_list
    assert original.args[0] is frame
    np.testing.assert_array_equal(enhanced.args[0], cv2.convertScaleAbs(frame, alpha=1.3))
    assert original.args[1:] == enhanced.args[1:] == (tag, None)
    assert result.selection_validation["inference_variant"] == "contrast_enhanced"
    np.testing.assert_array_equal(result.image, frame)


if __name__ == "__main__":
    check_tray_edge_continuity()
    check_coloured_rail_shadow()
    check_marker_retry()
    check_tray_retry()
    print("PASS: tray-edge continuity and capture detection retries")
