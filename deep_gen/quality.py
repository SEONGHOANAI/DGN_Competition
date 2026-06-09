"""Lightweight generated-face quality checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class FaceQuality:
    score: float
    face_count: int
    eye_count: int
    sharpness: float
    face_area: float
    center_distance: float

    def to_dict(self) -> dict[str, float | int]:
        """Return a JSON-ready representation."""

        return asdict(self)


def _cascade(name: str) -> cv2.CascadeClassifier:
    path = str(Path(cv2.data.haarcascades) / name)
    classifier = cv2.CascadeClassifier(path)
    if classifier.empty():
        raise RuntimeError(f"Failed to load OpenCV cascade: {path}")
    return classifier


def score_face_quality(image_path: Path) -> FaceQuality:
    """Score whether an image looks like a usable single face frame."""

    image = Image.open(image_path).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    rgb = np.asarray(image, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    face_detector = _cascade("haarcascade_frontalface_default.xml")
    eye_detector = _cascade("haarcascade_eye.xml")
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=4,
        minSize=(48, 48),
    )
    if len(faces) == 0:
        return FaceQuality(
            score=0.0,
            face_count=0,
            eye_count=0,
            sharpness=sharpness,
            face_area=0.0,
            center_distance=1.0,
        )

    largest = max(faces, key=lambda box: int(box[2]) * int(box[3]))
    x, y, width, height = [int(value) for value in largest]
    face_area = float((width * height) / (256 * 256))
    center_x = (x + width / 2.0) / 256.0
    center_y = (y + height / 2.0) / 256.0
    center_distance = float(((center_x - 0.5) ** 2 + (center_y - 0.45) ** 2) ** 0.5)

    face_roi = gray[y : y + height, x : x + width]
    eyes = eye_detector.detectMultiScale(
        face_roi,
        scaleFactor=1.08,
        minNeighbors=4,
        minSize=(12, 12),
    )
    eye_count = int(min(len(eyes), 2))

    sharpness_score = min(sharpness / 120.0, 1.0)
    area_score = 1.0 - min(abs(face_area - 0.28) / 0.28, 1.0)
    center_score = 1.0 - min(center_distance / 0.35, 1.0)
    eye_score = eye_count / 2.0
    single_face_score = 1.0 if len(faces) == 1 else 0.75
    score = (
        0.30 * sharpness_score
        + 0.25 * eye_score
        + 0.20 * area_score
        + 0.20 * center_score
        + 0.05 * single_face_score
    )
    return FaceQuality(
        score=float(score),
        face_count=int(len(faces)),
        eye_count=eye_count,
        sharpness=sharpness,
        face_area=face_area,
        center_distance=center_distance,
    )

