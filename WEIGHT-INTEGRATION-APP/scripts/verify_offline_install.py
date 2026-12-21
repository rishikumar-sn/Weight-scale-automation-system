"""Smoke test CPU libraries, deployed models and OCR without external connections."""
from pathlib import Path
import argparse
import json
import os

from offline_runtime import configure, ROOT, BLOCKED_CONNECTIONS, OCR_MODEL_ROOT, OCR_MODELS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    configure()
    os.chdir(ROOT)
    from verify_cpu import main as verify_cpu
    verify_cpu()
    import cv2
    import numpy as np
    import onnxruntime as ort
    from PIL import Image
    import serial
    from PyQt5 import QtCore
    import reportlab
    import zxingcpp
    import torch
    # Real CPU operations, not just import checks.
    assert (torch.ones(2, 2) @ torch.ones(2, 2)).sum().item() == 8
    assert hasattr(cv2, "aruco"), "OpenCV contrib/AprilTag support missing"
    paths = [
        "models/classification/jewel-thread-small.onnx",
        "models/classification/real-print-mobilenetv3.onnx",
        "models/packet/barcodescanner.onnx",
        "models/packet/IIFL_Packetscanner.onnx",
        "models/packet/manapuram_packet.onnx",
        "models/packet/FEDbank_packet_scanner.onnx",
        "Classification/siglip2-base-patch32-256_vision_encoder.sim.onnx",
    ]
    for relative in paths:
        session = ort.InferenceSession(str(ROOT / relative), providers=["CPUExecutionProvider"])
        print("ONNX loaded on CPU:", relative, flush=True)
        del session

    from backend.app.analysis.foreign_objects import ForeignObjectDetector
    from backend.app.analysis.testbed_segmentation import TestbedSegmenter
    from backend.app.analysis.thread_segmentation import ThreadSegmenter
    from backend.app.services.analysis_service import OnnxBeadDetector

    ir_paths = []
    for name, factory, size in [
        ("detection/bead_finder", OnnxBeadDetector, 960),
        ("detection/beadfinder_old", OnnxBeadDetector, 640),
        ("segmentation/testbed", TestbedSegmenter, 640),
        ("segmentation/essaetestbed", TestbedSegmenter, 960),
        ("segmentation/anomalies", ForeignObjectDetector, 960),
        ("segmentation/thread", ThreadSegmenter, 640),
    ]:
        relative = f"models/{name}.xml"
        model = factory(ROOT / relative)
        model_input = model.session.get_inputs()[0]
        assert model_input.shape == [1, 3, size, size], relative
        outputs = model.session.run(None, {model_input.name: np.zeros(model_input.shape, np.float32)})
        assert all(np.isfinite(out).all() for out in outputs), relative
        if isinstance(model, TestbedSegmenter):
            prediction, prototypes = model._segmentation_outputs(outputs)
            assert prediction.ndim == 3 and prototypes.ndim == 4, relative
            assert prediction.shape[1] == 4 + len(model.names) + prototypes.shape[1], relative
        else:
            assert len(outputs) == 1 and outputs[0].shape[:2] == (1, 5), relative
        ir_paths.append(relative)
        print("OpenVINO INT8 CPU inference:", relative, flush=True)
        del model
    from backend.app.analysis.real_print import RealPrintClassifier
    real_print=RealPrintClassifier(ROOT/'models/classification/real-print-mobilenetv3.onnx')
    result=real_print.classify([np.full((100,120,3),180,np.uint8)]*2)
    assert result['label'] in {'REAL','PRINT','REVIEW'}
    print('REAL/PRINT checksum, preprocessing and CPU inference verified:',result['label'],flush=True)
    del real_print
    from Classification.patch32_classifier import Patch32Classifier
    classifier = Patch32Classifier()
    sample = np.full((256, 256, 3), 255, dtype=np.uint8)
    cv2.circle(sample, (128, 128), 64, (180, 140, 40), 16)
    prediction = classifier.classify_image(Image.fromarray(sample))
    print("Local classifier inference:", prediction.label, flush=True)
    del classifier
    from backend.app.packet_scanner.ocr_reader import OCRReader
    reader = OCRReader()
    image = np.full((180, 640, 3), 255, dtype=np.uint8)
    cv2.putText(image, "EKM9005L-00001659", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 2)
    results = list(reader._items(image))
    print("Bundled OCR inference:", results, flush=True)
    assert results, "OCR produced no text on smoke-test image"
    from contextlib import ExitStack
    from backend.app.analysis.live_models import HandModel

    with ExitStack() as resources:
        hand_model = HandModel(resources)
        assert hand_model.predict(np.zeros((480, 640, 3), dtype=np.uint8), 1) == []
    print("Bundled hand-tracking model loaded and ran on CPU.", flush=True)
    from tempfile import TemporaryDirectory
    from backend.app.hardware.video_compression import MAX_VIDEO_BYTES, encode_video

    with TemporaryDirectory() as temporary:
        raw = Path(temporary) / "video.raw.avi"
        final = Path(temporary) / "video.webm"
        writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
        assert writer.isOpened(), "Could not open the capture video writer"
        for _ in range(10):
            writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
        writer.release()
        encode_video(raw, final)
        assert 0 < final.stat().st_size < MAX_VIDEO_BYTES
    print("Bundled AV1 encoder and decoder verified under the 200 KB limit.", flush=True)
    # Verify the entire backend import graph, without acquiring camera/scale.
    from backend.app.main import app
    assert app is not None
    assert not BLOCKED_CONNECTIONS, f"Unexpected connection attempts: {BLOCKED_CONNECTIONS}"
    report = {"status": "passed", "python": __import__("sys").version,
              "runtime_cache": os.environ["XDG_CACHE_HOME"],
              "ocr_model_paths": [str(OCR_MODEL_ROOT / name) for name in OCR_MODELS],
              "external_connections": BLOCKED_CONNECTIONS, "ocr": results, "onnx_models_loaded": paths,
              "openvino_models_inferred": ir_paths, "hand_tracking_inferred": True, "av1_video_verified": True,
              "limits": "Camera, serial scale, complete captures and Linux system libraries require target-device testing."}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Offline installation smoke test passed.", flush=True)


if __name__ == "__main__":
    main()
