"""Select final images from generated candidates by support and diversity."""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np

from deep_gen.config import SelectConfig, load_config
from deep_gen.features import extract_features
from deep_gen.quality import score_face_quality
from deep_gen.utils import iter_jsonl, set_global_seed, write_json


def _image_paths(directory: Path) -> list[Path]:
    return sorted(path for path in directory.iterdir() if path.suffix.lower() in {".png", ".jpg", ".jpeg"})


def _support_scores(real_features: np.ndarray, fake_features: np.ndarray) -> np.ndarray:
    if len(real_features) == 0 or len(fake_features) == 0:
        return np.zeros((len(fake_features),), dtype=np.float32)
    real = real_features / np.linalg.norm(real_features, axis=1, keepdims=True).clip(1e-8)
    fake = fake_features / np.linalg.norm(fake_features, axis=1, keepdims=True).clip(1e-8)
    return (fake @ real.T).max(axis=1).astype(np.float32)


def _extract_features_with_fallback(paths: list[Path], backend: str) -> tuple[np.ndarray, str]:
    try:
        return extract_features(paths, backend), backend
    except (AttributeError, RuntimeError, TypeError, ValueError):
        if backend == "basic":
            raise
        return extract_features(paths, "basic"), "basic"


def _select_diverse(
    features: np.ndarray,
    scores: np.ndarray,
    count: int,
    diversity_threshold: float,
    eligible: np.ndarray,
) -> list[int]:
    eligible_order = [int(index) for index in np.argsort(-scores) if eligible[int(index)]]
    fallback_order = [int(index) for index in np.argsort(-scores) if not eligible[int(index)]]
    order = eligible_order + fallback_order
    selected: list[int] = []
    selected_features: list[np.ndarray] = []
    normalized = features / np.linalg.norm(features, axis=1, keepdims=True).clip(1e-8)
    for index in order:
        feature = normalized[index]
        if selected_features:
            similarities = np.asarray(selected_features) @ feature
            if float(similarities.max()) > diversity_threshold:
                continue
        selected.append(int(index))
        selected_features.append(feature)
        if len(selected) == count:
            break
    if len(selected) < min(count, len(order)):
        for index in order:
            if int(index) not in selected:
                selected.append(int(index))
            if len(selected) == count:
                break
    return selected


def select_best(config: SelectConfig) -> dict[str, int | str]:
    """Copy selected images and write final manifest."""

    set_global_seed(config.seed)
    real_paths = _image_paths(config.real_dir)
    candidate_paths = _image_paths(config.candidate_dir)
    candidate_rows = list(iter_jsonl(config.candidate_manifest))
    real_features, used_backend = _extract_features_with_fallback(real_paths, config.feature_backend)
    candidate_features, used_candidate_backend = _extract_features_with_fallback(
        candidate_paths,
        config.feature_backend,
    )
    if used_backend != used_candidate_backend:
        real_features, used_backend = _extract_features_with_fallback(real_paths, "basic")
        candidate_features, _ = _extract_features_with_fallback(candidate_paths, "basic")
    support_scores = _support_scores(real_features, candidate_features)
    quality = [score_face_quality(path) for path in candidate_paths]
    quality_scores = np.asarray([item.score for item in quality], dtype=np.float32)
    scores = support_scores + config.face_quality_weight * quality_scores
    eligible = quality_scores >= config.min_face_quality
    selected_indices = _select_diverse(
        candidate_features,
        scores,
        min(config.num_select, len(candidate_paths)),
        config.diversity_threshold,
        eligible,
    )

    image_dir = config.output_dir / "images"
    if image_dir.exists():
        shutil.rmtree(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    selected_rows = []
    candidate_by_path = {Path(row["image_path"]).name: row for row in candidate_rows}
    for rank, candidate_index in enumerate(selected_indices):
        src = candidate_paths[candidate_index]
        dst = image_dir / f"{rank:06d}.png"
        shutil.copy2(src, dst)
        row = dict(candidate_by_path.get(src.name, {}))
        row.update(
            {
                "rank": rank,
                "selected_image_path": str(dst),
                "candidate_image_path": str(src),
                "support_score": float(support_scores[candidate_index]),
                "face_quality": quality[candidate_index].to_dict(),
                "final_score": float(scores[candidate_index]),
            }
        )
        selected_rows.append(row)
    write_json(
        config.output_dir / "manifest.json",
        {
            "num_selected": len(selected_rows),
            "feature_backend": used_backend,
            "diversity_threshold": config.diversity_threshold,
            "min_face_quality": config.min_face_quality,
            "face_quality_weight": config.face_quality_weight,
            "num_quality_eligible": int(eligible.sum()),
            "selected": selected_rows,
        },
    )
    with (config.output_dir / "scores.json").open("w", encoding="utf-8") as file:
        json.dump([float(score) for score in scores], file)
    return {"num_selected": len(selected_rows), "output_dir": str(config.output_dir)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--num-select", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config).select
    if args.num_select is not None:
        config = SelectConfig(**{**asdict(config), "num_select": args.num_select})
    print(select_best(config))


if __name__ == "__main__":
    main()
