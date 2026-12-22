"""Lossless RGB frame interchange and diagnostic drawing."""

from pathlib import Path

import cv2
import numpy as np


def decode_rgb(data: bytes) -> np.ndarray:
    """Read the recorded order, without applying camera orientation or dropping alpha."""
    if not data or (data.startswith(b"\x89PNG\r\n\x1a\n") and data[24:26] != b"\x08\x02"):
        raise ValueError("Expected RGB images")
    try:
        pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    except cv2.error as exc:
        raise ValueError("Expected RGB images") from exc
    if pixels is None or pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("Expected RGB images")
    return cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)


def encode_rgb(pixels: np.ndarray, extension: str = ".png", compression: int = 6) -> bytes:
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3 or not pixels.size:
        raise ValueError("Expected RGB images")
    extension = extension.lower()
    options = {
        ".png": [cv2.IMWRITE_PNG_COMPRESSION, compression],
        ".webp": [cv2.IMWRITE_WEBP_QUALITY, 101],  # Above 100 requests lossless WebP.
        ".jpg": [cv2.IMWRITE_JPEG_QUALITY, 75],
        ".jpeg": [cv2.IMWRITE_JPEG_QUALITY, 75],
        ".bmp": [],
        ".tiff": [],
        ".tif": [],
    }
    if extension not in options:
        raise ValueError(f"Unsupported image extension {extension!r}")
    ok, encoded = cv2.imencode(
        extension, cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR), options[extension]
    )
    if not ok:
        raise ValueError("Could not encode RGB frame")
    return encoded.tobytes()


def save_rgb(path: Path, pixels: np.ndarray) -> None:
    path.write_bytes(encode_rgb(pixels, path.suffix))


def label_rgb(pixels, position, text, color=(255, 255, 255)):
    x, y = position
    cv2.putText(pixels, text, (x, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv2.LINE_AA)
