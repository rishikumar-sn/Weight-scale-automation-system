import cv2
import numpy as np
import zxingcpp

from .config import BARCODE_REGION_RATIO
from .identifier import packet_identifier


def region(image, ratio):
    h = image.shape[0]
    return image[int(h * ratio[0]):max(int(h * ratio[0]) + 1, int(h * ratio[1]))]


def read_barcode(image):
    upper = region(image, BARCODE_REGION_RATIO)
    variants = [("original", image), ("upper", upper),
                ("2x", cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)),
                ("upper_2x", cv2.resize(upper, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))]
    gray = cv2.cvtColor(upper, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    variants.extend([
        ("gray", gray), ("clahe", clahe),
        ("otsu", cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]),
        ("adaptive", cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5)),
        ("sharp", cv2.filter2D(gray, -1, np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]))),
    ])
    for name, candidate in variants:
        for result in zxingcpp.read_barcodes(candidate, formats=zxingcpp.BarcodeFormat.Code128,
                                               try_rotate=True, try_downscale=True, try_invert=True):
            value = packet_identifier(result.text)
            if value:
                return value, "Code128", candidate, name
    # Small camera labels often have only 1-2 pixels per narrow bar. A nearest-neighbor
    # upscale preserves those bar edges; fixed threshold handles low contrast on white labels.
    for name, crop in (("full", image), ("upper", upper)):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
        for factor in (2, 3, 4):
            for kind, base in (("gray", gray), ("clahe", clahe)):
                candidate = cv2.resize(base, None, fx=factor, fy=factor, interpolation=cv2.INTER_NEAREST)
                for binarizer in (zxingcpp.Binarizer.LocalAverage, zxingcpp.Binarizer.FixedThreshold):
                    for result in zxingcpp.read_barcodes(candidate, formats=zxingcpp.BarcodeFormat.Code128,
                                                         try_rotate=True, try_downscale=False, try_invert=True,
                                                         binarizer=binarizer):
                        value = packet_identifier(result.text)
                        if value:
                            return value, "Code128", candidate, f"{name}_{kind}_{factor}x_{binarizer}"
    return "", "", upper, "upper"


def read_qr_code(rectified, frame, points, *, check_active=None):
    # The rectified label corrects perspective. The padded camera crop also
    # preserves the original module edges if the warp smears a small QR code.
    padding = 20
    left, top = np.floor(points.min(axis=0)).astype(int) - padding
    right, bottom = np.ceil(points.max(axis=0)).astype(int) + padding + 1
    crop = frame[max(0, top):bottom, max(0, left):right]
    crops = (("rectified", rectified), ("camera_crop", crop))

    for name, image in crops:
        for variant, candidate in _qr_variants(image):
            if check_active:
                check_active()
            readings = zxingcpp.read_barcodes(candidate, formats=zxingcpp.BarcodeFormat.QRCode)
            values = {value for reading in readings if (value := packet_identifier(reading.text))}
            if len(values) == 1:
                return values.pop(), "QRCode", candidate, f"{name}_{variant}"
            if values:
                return "", "", candidate, "ambiguous"

    # OpenCV's bundled WeChat decoder works without external model files.
    decoder = cv2.wechat_qrcode.WeChatQRCode()
    for name, image in crops:
        for scale in (1, 2):
            if check_active:
                check_active()
            candidate = image if scale == 1 else cv2.resize(
                image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC,
            )
            readings, _ = decoder.detectAndDecode(candidate)
            values = {value for text in readings if (value := packet_identifier(text))}
            if len(values) == 1:
                return values.pop(), "QRCode", candidate, f"{name}_wechat_{scale}x"
            if values:
                return "", "", candidate, "ambiguous"

    decoder = cv2.QRCodeDetector()
    for name, image in crops:
        if check_active:
            check_active()
        text, _, _ = decoder.detectAndDecode(image)
        value = packet_identifier(text)
        if value:
            return value, "QRCode", image, f"{name}_opencv"
    return "", "", rectified, "unread"


def _qr_variants(image):
    yield "original", image
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    yield "2x", cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    yield "clahe", cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    yield "sharp", cv2.addWeighted(gray, 2, cv2.GaussianBlur(gray, (0, 0), 1), -1, 0)
    yield "adaptive", cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5,
    )
