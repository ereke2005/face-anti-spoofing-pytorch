"""Lightweight face detection/cropping with OpenCV Haar cascades (no extra download)."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

import warnings

_CASCADE = None


def _cascade() -> cv2.CascadeClassifier:
    global _CASCADE
    if _CASCADE is None:
        _CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if _CASCADE.empty():
            warnings.warn("Haar cascade file not found: no face will be detected. "
                          "Reinstall opencv-python-headless.")
    return _CASCADE


def crop_face(img: Image.Image, margin: float = 0.25):
    """Crop the largest detected face with a relative margin.

    Returns (cropped PIL image, box or None). Falls back to the full image when
    no face is found, so callers should check the box if detection matters.
    """
    rgb = np.asarray(img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    cascade = _cascade()
    if cascade.empty():
        return img.convert("RGB"), None
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return img.convert("RGB"), None
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    dx, dy = int(w * margin), int(h * margin)
    x0, y0 = max(0, x - dx), max(0, y - dy)
    x1, y1 = min(rgb.shape[1], x + w + dx), min(rgb.shape[0], y + h + dy)
    return Image.fromarray(rgb[y0:y1, x0:x1]), (int(x0), int(y0), int(x1), int(y1))
