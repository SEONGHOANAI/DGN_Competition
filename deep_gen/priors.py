"""Empirical label priors and deterministic condition sampling."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from deep_gen.bbox import BBoxFeatures, bbox_bucket
from deep_gen.utils import iter_jsonl


@dataclass(frozen=True)
class LabelMaps:
    appearances: list[str]
    actions: list[str]
    emotions: list[str]
    bbox_buckets: list[str]


def rare_class_confidence(count: int, tau: float) -> float:
    """Return the smoothing confidence for an empirical class estimate."""

    return float(count / (count + tau))


def _normalize(counter: Counter[str]) -> dict[str, float]:
    total = sum(counter.values())
    if total <= 0:
        return {}
    return {key: value / total for key, value in sorted(counter.items())}


def _active_names(values: list[int], names: list[str]) -> list[str]:
    return [names[index] for index, value in enumerate(values) if value and index < len(names)]


def _bbox_features_from_row(row: dict) -> BBoxFeatures:
    bbox = row["bbox"]
    return BBoxFeatures(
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
    )


def build_empirical_priors(
    manifest_path: Path,
    appearance_mapping: list[str],
    action_mapping: list[str],
    tau: float,
    bbox_grid_size: int,
) -> dict[str, Any]:
    """Build smoothed empirical priors from a preprocessed manifest."""

    action_counter: Counter[str] = Counter()
    appearance_given_action: dict[str, Counter[str]] = defaultdict(Counter)
    emotion_given_context: dict[str, Counter[str]] = defaultdict(Counter)
    bbox_given_context: dict[str, Counter[str]] = defaultdict(Counter)
    cooccurrence_counter: Counter[str] = Counter()
    bbox_stats: dict[str, list[list[float]]] = defaultdict(list)
    emotion_counter: Counter[str] = Counter()
    bbox_counter: Counter[str] = Counter()

    rows = list(iter_jsonl(manifest_path))
    for row in rows:
        active_actions = _active_names(row["action"], action_mapping) or ["none"]
        active_appearances = _active_names(row["appearance"], appearance_mapping) or ["none"]
        emotion = str(row["emotion"])
        bucket = bbox_bucket(_bbox_features_from_row(row), bbox_grid_size)
        emotion_counter[emotion] += 1
        bbox_counter[bucket] += 1
        bbox_stats[bucket].append(
            [
                float(row["bbox"]["cx"]),
                float(row["bbox"]["cy"]),
                float(row["bbox"]["width"]),
                float(row["bbox"]["height"]),
                float(row["bbox"]["area"]),
                float(row["bbox"]["aspect_ratio"]),
            ]
        )
        for action in active_actions:
            action_counter[action] += 1
            bbox_given_context[action][bucket] += 1
            for appearance in active_appearances:
                appearance_given_action[action][appearance] += 1
                emotion_given_context[f"{action}|{appearance}"][emotion] += 1
                cooccurrence_counter[f"{action}|{appearance}"] += 1

    parent_action = _normalize(action_counter)
    priors = {
        "num_rows": len(rows),
        "tau": tau,
        "bbox_grid_size": bbox_grid_size,
        "appearance_mapping": appearance_mapping,
        "action_mapping": action_mapping,
        "emotions": sorted(emotion_counter),
        "bbox_buckets": sorted(bbox_counter),
        "p_action": _normalize(action_counter),
        "p_emotion": _normalize(emotion_counter),
        "p_bbox_bucket": _normalize(bbox_counter),
        "p_appearance_given_action": {
            action: _normalize(counter) for action, counter in sorted(appearance_given_action.items())
        },
        "p_emotion_given_action_appearance": {
            context: _normalize(counter) for context, counter in sorted(emotion_given_context.items())
        },
        "p_bbox_given_action": {
            action: _normalize(counter) for action, counter in sorted(bbox_given_context.items())
        },
        "cooccurrence": _normalize(cooccurrence_counter),
        "rare_class_confidence": {
            key: rare_class_confidence(count, tau) for key, count in sorted(cooccurrence_counter.items())
        },
        "bbox_stats": {
            bucket: {
                "mean": np.asarray(values, dtype=np.float32).mean(axis=0).tolist(),
                "std": np.asarray(values, dtype=np.float32).std(axis=0).clip(1e-4).tolist(),
                "count": len(values),
            }
            for bucket, values in sorted(bbox_stats.items())
        },
        "parent_action_prior": parent_action,
    }
    return priors


def sample_from_distribution(distribution: dict[str, float], rng: np.random.Generator) -> str:
    """Sample one key from a normalized or unnormalized distribution."""

    if not distribution:
        raise ValueError("Cannot sample from an empty distribution")
    keys = list(distribution)
    weights = np.asarray([distribution[key] for key in keys], dtype=np.float64)
    weights = weights / weights.sum()
    return str(rng.choice(keys, p=weights))


def sample_condition(priors: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """Sample a generation condition from learned empirical priors."""

    action = sample_from_distribution(priors["p_action"], rng)
    appearance_dist = priors["p_appearance_given_action"].get(action) or {}
    appearance = sample_from_distribution(appearance_dist, rng) if appearance_dist else "none"
    context = f"{action}|{appearance}"
    emotion_dist = priors["p_emotion_given_action_appearance"].get(context) or priors["p_emotion"]
    emotion = sample_from_distribution(emotion_dist, rng)
    bbox_dist = priors["p_bbox_given_action"].get(action) or priors["p_bbox_bucket"]
    bucket = sample_from_distribution(bbox_dist, rng)
    stats = priors["bbox_stats"][bucket]
    bbox_values = rng.normal(np.asarray(stats["mean"]), np.asarray(stats["std"]) * 0.5)
    bbox_values = np.clip(bbox_values, 0.0, 1.0)
    return {
        "action": action,
        "appearance": appearance,
        "emotion": emotion,
        "bbox_bucket": bucket,
        "bbox": {
            "cx": float(bbox_values[0]),
            "cy": float(bbox_values[1]),
            "width": float(max(bbox_values[2], 1e-3)),
            "height": float(max(bbox_values[3], 1e-3)),
            "area": float(max(bbox_values[4], 1e-3)),
            "aspect_ratio": float(max(bbox_values[5], 1e-3)),
        },
    }

