"""Torch dataset and condition vector construction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from deep_gen.bbox import BBoxFeatures, bbox_bucket
from deep_gen.condition_encoder import ConditionEncoderSpec
from deep_gen.utils import iter_jsonl


def prompt_from_condition(condition: dict[str, Any]) -> str:
    """Build a compact text prompt from sampled or real labels."""

    parts = [
        "high quality realistic celebrity face video frame",
        "natural skin texture",
        "symmetrical eyes",
        "normal face proportions",
        "sharp focus",
        "256x256",
    ]
    for key in ("appearance", "action", "emotion"):
        value = condition.get(key)
        if value and value != "none":
            parts.append(str(value).replace("_", " "))
    return ", ".join(parts)


class ConditionVectorizer:
    """Convert manifest rows or sampled conditions into flat numeric vectors."""

    def __init__(self, priors: dict[str, Any], prototype_bank: dict[str, np.ndarray]) -> None:
        self.appearances = list(priors["appearance_mapping"])
        self.actions = list(priors["action_mapping"])
        self.emotions = list(priors["emotions"])
        self.bbox_buckets = list(priors["bbox_buckets"])
        self.prototype_names = [str(name) for name in prototype_bank["prototype_names"]]
        self.prototype_vectors = np.asarray(prototype_bank["prototype_vectors"], dtype=np.float32)
        self.priors = priors

    @property
    def spec(self) -> ConditionEncoderSpec:
        """Return the matching condition encoder spec."""

        return ConditionEncoderSpec(
            num_actions=len(self.actions),
            num_appearances=len(self.appearances),
            num_emotions=len(self.emotions),
            num_bbox_buckets=len(self.bbox_buckets),
            num_prototypes=len(self.prototype_names),
        )

    def from_manifest_row(self, row: dict[str, Any]) -> np.ndarray:
        """Vectorize a preprocessed training row."""

        action_vec = np.asarray(row["action"], dtype=np.float32)
        appearance_vec = np.asarray(row["appearance"], dtype=np.float32)
        emotion_vec = self._one_hot(self.emotions, str(row["emotion"]))
        bucket = str(row.get("bbox_bucket") or self._bucket_from_row(row))
        bucket_vec = self._one_hot(self.bbox_buckets, bucket)
        bbox = row["bbox"]
        bbox_vec = np.asarray(
            [
                bbox["cx"],
                bbox["cy"],
                bbox["width"],
                bbox["height"],
                bbox["area"],
                bbox["aspect_ratio"],
            ],
            dtype=np.float32,
        )
        prior_vec = np.asarray(
            [
                self.priors["p_emotion"].get(str(row["emotion"]), 0.0),
                self.priors["p_bbox_bucket"].get(bucket, 0.0),
                float(sum(row["action"])),
                float(sum(row["appearance"])),
            ],
            dtype=np.float32,
        )
        prototype_scores = self._prototype_scores_from_row(row, bucket)
        return np.concatenate(
            [
                action_vec,
                appearance_vec,
                emotion_vec,
                bucket_vec,
                prototype_scores,
                bbox_vec,
                prior_vec,
            ]
        ).astype(np.float32)

    def from_sampled_condition(self, condition: dict[str, Any]) -> np.ndarray:
        """Vectorize a sampled generation condition."""

        action_vec = self._one_hot(self.actions, str(condition["action"]))
        appearance_vec = self._one_hot(self.appearances, str(condition["appearance"]))
        emotion_vec = self._one_hot(self.emotions, str(condition["emotion"]))
        bucket = str(condition["bbox_bucket"])
        bucket_vec = self._one_hot(self.bbox_buckets, bucket)
        bbox = condition["bbox"]
        bbox_vec = np.asarray(
            [
                bbox["cx"],
                bbox["cy"],
                bbox["width"],
                bbox["height"],
                bbox["area"],
                bbox["aspect_ratio"],
            ],
            dtype=np.float32,
        )
        prior_vec = np.asarray(
            [
                self.priors["p_emotion"].get(str(condition["emotion"]), 0.0),
                self.priors["p_bbox_bucket"].get(bucket, 0.0),
                float(action_vec.sum()),
                float(appearance_vec.sum()),
            ],
            dtype=np.float32,
        )
        prototype_scores = self._prototype_scores_from_condition(condition)
        return np.concatenate(
            [
                action_vec,
                appearance_vec,
                emotion_vec,
                bucket_vec,
                prototype_scores,
                bbox_vec,
                prior_vec,
            ]
        ).astype(np.float32)

    @staticmethod
    def _one_hot(names: list[str], value: str) -> np.ndarray:
        vector = np.zeros((len(names),), dtype=np.float32)
        if value in names:
            vector[names.index(value)] = 1.0
        return vector

    def _bucket_from_row(self, row: dict[str, Any]) -> str:
        bbox = row["bbox"]
        return bbox_bucket(
            BBoxFeatures(
                top=float(bbox["top"]),
                bottom=float(bbox["bottom"]),
                left=float(bbox["left"]),
                right=float(bbox["right"]),
                cx=float(bbox["cx"]),
                cy=float(bbox["cy"]),
                width=float(bbox["width"]),
                height=float(bbox["height"]),
                area=float(bbox["area"]),
                aspect_ratio=float(bbox["aspect_ratio"]),
                cropped_top=bool(bbox["cropped_top"]),
                cropped_bottom=bool(bbox["cropped_bottom"]),
                cropped_left=bool(bbox["cropped_left"]),
                cropped_right=bool(bbox["cropped_right"]),
            ),
            int(self.priors.get("bbox_grid_size", 4)),
        )

    def _prototype_scores_from_row(self, row: dict[str, Any], bucket: str) -> np.ndarray:
        active = {f"emotion:{row['emotion']}", f"bbox_bucket:{bucket}"}
        active.update(f"appearance:{index}" for index, value in enumerate(row["appearance"]) if value)
        active.update(f"action:{index}" for index, value in enumerate(row["action"]) if value)
        return np.asarray([1.0 if name in active else 0.0 for name in self.prototype_names], dtype=np.float32)

    def _prototype_scores_from_condition(self, condition: dict[str, Any]) -> np.ndarray:
        active = {f"emotion:{condition['emotion']}", f"bbox_bucket:{condition['bbox_bucket']}"}
        if condition["appearance"] in self.appearances:
            active.add(f"appearance:{self.appearances.index(condition['appearance'])}")
        if condition["action"] in self.actions:
            active.add(f"action:{self.actions.index(condition['action'])}")
        return np.asarray([1.0 if name in active else 0.0 for name in self.prototype_names], dtype=np.float32)


class CelebVHQConditionDataset:
    """Torch-compatible dataset for LoRA training."""

    def __init__(self, manifest_path: Path, vectorizer: ConditionVectorizer, image_size: int) -> None:
        self.rows = list(iter_jsonl(manifest_path))
        self.vectorizer = vectorizer
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        image = Image.open(row["image_path"]).convert("RGB").resize(
            (self.image_size, self.image_size),
            Image.Resampling.LANCZOS,
        )
        array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
        array = np.transpose(array, (2, 0, 1))
        condition = {
            "appearance": self._first_active(row["appearance"], self.vectorizer.appearances),
            "action": self._first_active(row["action"], self.vectorizer.actions),
            "emotion": row["emotion"],
        }
        return {
            "pixel_values": array.astype(np.float32),
            "condition_features": self.vectorizer.from_manifest_row(row),
            "prompt": prompt_from_condition(condition),
        }

    @staticmethod
    def _first_active(values: list[int], names: list[str]) -> str:
        for index, value in enumerate(values):
            if value and index < len(names):
                return names[index]
        return "none"
