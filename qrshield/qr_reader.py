"""Find and decode QR codes in an uploaded image or a camera photo."""

from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .qr_features import make_matrix

MAX_SIDE = 2400


@dataclass
class DecodedQR:
    payload: str
    matrix: np.ndarray
    corners: np.ndarray | None
    matrix_measured: bool  # False when the matrix had to be rebuilt from the text


class ImageError(ValueError):
    """The upload is not an image we can read."""


def load_image(data: bytes) -> np.ndarray:
    """Bytes to an RGB array: applies camera rotation, flattens transparency onto white."""
    try:
        image = Image.open(io.BytesIO(data))
        image = ImageOps.exif_transpose(image).convert("RGBA")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ImageError("This file is not a readable image.") from exc
    white = Image.new("RGBA", image.size, "white")
    image = Image.alpha_composite(white, image).convert("RGB")
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    return np.array(image)


def _attempts(gray: np.ndarray):
    """Progressively stronger clean-ups. Yields (image, scale, padding)."""
    pad = max(20, min(gray.shape) // 10)

    def padded(img):
        return cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)

    yield gray, 1.0, 0
    yield padded(gray), 1.0, pad
    for scale in (2.0, 0.5):
        if 60 < min(gray.shape) * scale and max(gray.shape) * scale < 3000:
            yield padded(cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                                    if scale < 1 else cv2.INTER_CUBIC)), scale, pad
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    yield padded(smooth), 1.0, pad
    yield padded(cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]), 1.0, pad
    yield padded(cv2.createCLAHE(3.0, (8, 8)).apply(gray)), 1.0, pad
    yield padded(255 - gray), 1.0, pad  # light modules on a dark background


def _valid(matrix) -> bool:
    return (matrix is not None and matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1]
            and matrix.shape[0] >= 21 and (matrix.shape[0] - 17) % 4 == 0)


def _build(payload: str, straight, corners, scale: float, pad: int) -> DecodedQR:
    measured = _valid(straight)
    if measured:
        matrix = straight < 128
    else:
        matrix = make_matrix(payload)
    if corners is not None:
        corners = (np.asarray(corners, dtype=float).reshape(-1, 2) - pad) / scale
    return DecodedQR(payload, matrix, corners, measured)


def read_qr_codes(rgb: np.ndarray) -> list[DecodedQR]:
    """Return every code found. An empty list means none could be decoded."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    detector = cv2.QRCodeDetector()
    for image, scale, pad in _attempts(gray):
        found: dict[str, DecodedQR] = {}
        try:
            ok, texts, points, straights = detector.detectAndDecodeMulti(image)
            if ok:
                for i, text in enumerate(texts):
                    if text and text not in found:
                        found[text] = _build(text, straights[i], points[i], scale, pad)
            if not found:
                text, points, straight = detector.detectAndDecode(image)
                if text:
                    found[text] = _build(text, straight, points, scale, pad)
        except (cv2.error, UnicodeDecodeError):
            continue
        if found:
            return list(found.values())
    return []
