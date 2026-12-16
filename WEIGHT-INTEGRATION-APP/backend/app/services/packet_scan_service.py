from __future__ import annotations

import os
from threading import Lock

from ..packet_scanner.config import (
    BLUR_THRESHOLD, DETECTION_CONFIDENCE, FED_BANK_PACKET_MODEL, NMS_IOU_THRESHOLD, PACKET_MODEL_PATHS,
)


ACCEPTED_TARE_SCAN_STATUSES = frozenset({"MATCH", "BARCODE_ONLY", "OCR_ONLY"})


class PacketScanService:
    """Share the packet detector and OCR models across tare captures."""

    def __init__(self, settings_store) -> None:
        self._settings_store = settings_store
        self._lock = Lock()
        self._scanner = None
        self._model = None

    def _load(self, model: str) -> None:
        if self._model == model:
            return
        path = PACKET_MODEL_PATHS[model]
        if not path.is_file():
            raise RuntimeError(f"Packet scanner model is missing: {path}")
        try:
            # PaddleX otherwise uses ten CPU threads, which can starve the
            # camera producer on this six-core capture PC during a tare scan.
            os.environ.setdefault("PADDLE_PDX_CPU_NUM_THREADS", "4")
            from ..packet_scanner.detector import Detector
            from ..packet_scanner.scanner import Scanner

            detector = Detector(path)
            if self._scanner is None:
                scanner = Scanner(detector)
                scanner.preload_ocr()
                if scanner.ocr_error:
                    raise RuntimeError(f"Packet OCR is unavailable: {scanner.ocr_error}")
                self._scanner = scanner
            else:
                self._scanner.detector = detector
            self._model = model
        except (ImportError, OSError) as exc:
            raise RuntimeError(f"Packet scanner dependencies are unavailable: {exc}") from exc

    def preload(self) -> None:
        with self._lock:
            self._load(self._settings_store.get()["packet_scanner"]["model"])

    def apply_model(self, model: str) -> dict:
        with self._lock:
            self._load(model)
            return self._settings_store.update({"packet_scanner": {"model": model}})

    def scan(self, frame, *, check_active=None) -> dict:
        with self._lock:
            if check_active:
                check_active()
            model = self._settings_store.get()["packet_scanner"]["model"]
            self._load(model)
            result = self._scanner.scan(
                frame, DETECTION_CONFIDENCE, NMS_IOU_THRESHOLD, BLUR_THRESHOLD,
                qr_code=model == FED_BANK_PACKET_MODEL, check_active=check_active,
            )
            return {
                "status": result.status,
                "model": model,
                "packet_number": result.barcode or result.ocr or None,
                "printed_packet_number": result.ocr or None,
                "barcode": result.barcode or None,
                "barcode_format": result.barcode_format or None,
                "barcode_matched": result.status == "MATCH",
                "message": result.message,
                "ocr_confidence": result.ocr_confidence,
                "detection_confidence": result.detection_confidence,
                "blur_score": result.blur_score,
                "provider": result.provider,
                "detections": [
                    {"confidence": detection.confidence, "points": detection.points.tolist()}
                    for detection in result.detections
                ],
            }
