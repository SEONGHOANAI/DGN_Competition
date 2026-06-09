"""Bounding-box feature extraction and validation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BBoxFeatures:
    top: float
    bottom: float
    left: float
    right: float
    cx: float
    cy: float
    width: float
    height: float
    area: float
    aspect_ratio: float
    cropped_top: bool
    cropped_bottom: bool
    cropped_left: bool
    cropped_right: bool


def compute_bbox_features(bbox: dict[str, float]) -> BBoxFeatures:
    """Compute normalized bbox features from CelebV-HQ metadata."""

    top = float(bbox["top"])
    bottom = float(bbox["bottom"])
    left = float(bbox["left"])
    right = float(bbox["right"])
    width = right - left
    height = bottom - top
    aspect_ratio = width / height if height > 0 else 0.0
    return BBoxFeatures(
        top=top,
        bottom=bottom,
        left=left,
        right=right,
        cx=left + width / 2.0,
        cy=top + height / 2.0,
        width=width,
        height=height,
        area=width * height,
        aspect_ratio=aspect_ratio,
        cropped_top=top <= 0.001,
        cropped_bottom=bottom >= 0.999,
        cropped_left=left <= 0.001,
        cropped_right=right >= 0.999,
    )


def is_valid_bbox(features: BBoxFeatures) -> bool:
    """Return whether a bbox has valid normalized coordinates."""

    return (
        0.0 <= features.left < features.right <= 1.0
        and 0.0 <= features.top < features.bottom <= 1.0
        and features.width > 0.0
        and features.height > 0.0
    )


def bbox_bucket(features: BBoxFeatures, grid_size: int) -> str:
    """Bucket a bbox by coarse center location and area."""

    cx_bin = min(grid_size - 1, max(0, int(features.cx * grid_size)))
    cy_bin = min(grid_size - 1, max(0, int(features.cy * grid_size)))
    if features.area < 0.22:
        area_bin = "small"
    elif features.area < 0.42:
        area_bin = "medium"
    else:
        area_bin = "large"
    return f"x{cx_bin}_y{cy_bin}_{area_bin}"

