"""Lightweight generated-face quality checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class FaceQuality:
    quality_backend: str
    score: float
    face_count: int
    eye_count: int
    sharpness: float
    face_area: float
    center_distance: float
    face_confidence: float | None = None
    landmark_symmetry: float | None = None
    embedding: np.ndarray | None = None

    def to_dict(self) -> dict[str, float | int | str | None]:
        """Return a JSON-ready representation."""

        payload = asdict(self)
        payload.pop("embedding", None)
        return payload


def _cascade(name: str) -> cv2.CascadeClassifier:
    path = str(Path(cv2.data.haarcascades) / name)
    classifier = cv2.CascadeClassifier(path)
    if classifier.empty():
        raise RuntimeError(f"Failed to load OpenCV cascade: {path}")
    return classifier


_INSIGHTFACE_APP = None
_INSIGHTFACE_FAILED = False


def _sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _image_arrays(image_path: Path) -> tuple[np.ndarray, np.ndarray]:
    image = Image.open(image_path).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    rgb = np.asarray(image, dtype=np.uint8)
    return rgb, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _get_insightface_app() -> object | None:
    global _INSIGHTFACE_APP, _INSIGHTFACE_FAILED
    if _INSIGHTFACE_FAILED:
        return None
    if _INSIGHTFACE_APP is not None:
        return _INSIGHTFACE_APP
    try:
        import onnxruntime
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(name="buffalo_l")
        providers = onnxruntime.get_available_providers()
        ctx_id = 0 if "CUDAExecutionProvider" in providers else -1
        app.prepare(ctx_id=ctx_id, det_size=(640, 640))
    except Exception:
        _INSIGHTFACE_FAILED = True
        return None
    _INSIGHTFACE_APP = app
    return _INSIGHTFACE_APP


def _landmark_symmetry(landmarks: np.ndarray, width: int = 256) -> float:
    if landmarks.shape[0] < 5:
        return 0.0
    left_eye, right_eye, nose, left_mouth, right_mouth = landmarks[:5]
    eye_y_diff = abs(float(left_eye[1] - right_eye[1])) / width
    mouth_y_diff = abs(float(left_mouth[1] - right_mouth[1])) / width
    nose_center = abs(float(nose[0] - (left_eye[0] + right_eye[0]) / 2.0)) / width
    penalty = min(eye_y_diff + mouth_y_diff + nose_center, 1.0)
    return float(1.0 - penalty)


def _score_with_insightface(image_path: Path) -> FaceQuality | None:
    app = _get_insightface_app()
    if app is None:
        return None

    rgb, gray = _image_arrays(image_path)
    sharpness = _sharpness(gray)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    faces = app.get(bgr)
    if not faces:
        return FaceQuality(
            quality_backend="insightface",
            score=0.0,
            face_count=0,
            eye_count=0,
            sharpness=sharpness,
            face_area=0.0,
            center_distance=1.0,
            face_confidence=0.0,
            landmark_symmetry=0.0,
        )

    face = max(
        faces,
        key=lambda item: float((item.bbox[2] - item.bbox[0]) * (item.bbox[3] - item.bbox[1])),
    )
    x1, y1, x2, y2 = [float(value) for value in face.bbox]
    width = max(x2 - x1, 1.0)
    height = max(y2 - y1, 1.0)
    face_area = float((width * height) / (256 * 256))
    center_x = (x1 + x2) / 2.0 / 256.0
    center_y = (y1 + y2) / 2.0 / 256.0
    center_distance = float(((center_x - 0.5) ** 2 + (center_y - 0.45) ** 2) ** 0.5)
    confidence = float(getattr(face, "det_score", 0.0))
    landmarks = np.asarray(getattr(face, "kps", np.empty((0, 2))), dtype=np.float32)
    symmetry = _landmark_symmetry(landmarks)
    embedding = getattr(face, "normed_embedding", None)
    if embedding is not None:
        embedding = np.asarray(embedding, dtype=np.float32)

    sharpness_score = min(sharpness / 120.0, 1.0)
    area_score = 1.0 - min(abs(face_area - 0.28) / 0.28, 1.0)
    center_score = 1.0 - min(center_distance / 0.35, 1.0)
    single_face_score = 1.0 if len(faces) == 1 else 0.75
    score = (
        0.25 * sharpness_score
        + 0.25 * confidence
        + 0.20 * symmetry
        + 0.15 * area_score
        + 0.10 * center_score
        + 0.05 * single_face_score
    )
    return FaceQuality(
        quality_backend="insightface",
        score=float(score),
        face_count=int(len(faces)),
        eye_count=2 if landmarks.shape[0] >= 2 else 0,
        sharpness=sharpness,
        face_area=face_area,
        center_distance=center_distance,
        face_confidence=confidence,
        landmark_symmetry=symmetry,
        embedding=embedding,
    )


def _score_with_opencv(image_path: Path) -> FaceQuality:
    rgb, gray = _image_arrays(image_path)
    sharpness = _sharpness(gray)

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
            quality_backend="opencv",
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
        quality_backend="opencv",
        score=float(score),
        face_count=int(len(faces)),
        eye_count=eye_count,
        sharpness=sharpness,
        face_area=face_area,
        center_distance=center_distance,
    )


def score_face_quality(image_path: Path) -> FaceQuality:
    """Score whether an image looks like a usable single face frame."""

    insightface_quality = _score_with_insightface(image_path)
    if insightface_quality is not None:
        return insightface_quality
    return _score_with_opencv(image_path)
