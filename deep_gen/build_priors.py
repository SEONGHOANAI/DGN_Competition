"""Build empirical priors and prototype banks from preprocessed images."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from deep_gen.config import PriorConfig, load_config
from deep_gen.features import extract_features
from deep_gen.priors import build_empirical_priors
from deep_gen.utils import iter_jsonl, read_json, set_global_seed, write_json


def _centroid(features: np.ndarray, indices: list[int]) -> np.ndarray:
    if not indices:
        return np.zeros((features.shape[1],), dtype=np.float32)
    center = features[indices].mean(axis=0)
    return center / max(float(np.linalg.norm(center)), 1e-8)


def _build_prototype_bank(rows: list[dict], features: np.ndarray) -> dict[str, np.ndarray]:
    labels: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        labels.setdefault(f"emotion:{row['emotion']}", []).append(index)
        for label_index, value in enumerate(row["appearance"]):
            if value:
                labels.setdefault(f"appearance:{label_index}", []).append(index)
        for label_index, value in enumerate(row["action"]):
            if value:
                labels.setdefault(f"action:{label_index}", []).append(index)
        labels.setdefault(f"bbox_bucket:{row['bbox_bucket']}", []).append(index)
    names = sorted(labels)
    vectors = np.stack([_centroid(features, labels[name]) for name in names], axis=0)
    return {"prototype_names": np.asarray(names), "prototype_vectors": vectors.astype(np.float32)}


def build_priors(config: PriorConfig) -> dict[str, int]:
    """Build priors, feature arrays, and prototype centroids."""

    set_global_seed(config.seed)
    metadata = read_json(config.preprocessed_dir / "metadata.json")
    manifest_path = config.preprocessed_dir / "manifest.jsonl"
    priors = build_empirical_priors(
        manifest_path=manifest_path,
        appearance_mapping=metadata["appearance_mapping"],
        action_mapping=metadata["action_mapping"],
        tau=config.tau,
        bbox_grid_size=config.bbox_grid_size,
    )
    rows = list(iter_jsonl(manifest_path))
    for row in tqdm(rows, desc="Assigning bbox buckets"):
        from deep_gen.bbox import BBoxFeatures, bbox_bucket

        bbox = row["bbox"]
        features = BBoxFeatures(
            top=bbox["top"],
            bottom=bbox["bottom"],
            left=bbox["left"],
            right=bbox["right"],
            cx=bbox["cx"],
            cy=bbox["cy"],
            width=bbox["width"],
            height=bbox["height"],
            area=bbox["area"],
            aspect_ratio=bbox["aspect_ratio"],
            cropped_top=bbox["cropped_top"],
            cropped_bottom=bbox["cropped_bottom"],
            cropped_left=bbox["cropped_left"],
            cropped_right=bbox["cropped_right"],
        )
        row["bbox_bucket"] = bbox_bucket(features, config.bbox_grid_size)

    if config.max_prototype_images is not None:
        rows_for_features = rows[: config.max_prototype_images]
    else:
        rows_for_features = rows
    image_paths = [Path(row["image_path"]) for row in rows_for_features]
    features = extract_features(image_paths, config.feature_backend, config.clip_model_name)
    rows_for_bank = rows_for_features
    bank = _build_prototype_bank(rows_for_bank, features)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(config.output_dir / "priors.json", priors)
    write_json(config.output_dir / "config.json", asdict(config))
    np.save(config.output_dir / "real_features.npy", features)
    np.savez(config.output_dir / "prototype_bank.npz", **bank)
    return {"num_rows": len(rows), "num_feature_rows": len(rows_for_features)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--feature-backend", choices=["clip", "basic"], default=None)
    parser.add_argument("--max-prototype-images", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config).priors
    updates = asdict(config)
    if args.feature_backend is not None:
        updates["feature_backend"] = args.feature_backend
    if args.max_prototype_images is not None:
        updates["max_prototype_images"] = args.max_prototype_images
    summary = build_priors(PriorConfig(**updates))
    print(summary)


if __name__ == "__main__":
    main()

