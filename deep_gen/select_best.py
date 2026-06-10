"""Select final images from generated candidates by metric-aware quality."""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path

from tqdm import tqdm
import numpy as np
from PIL import Image

from deep_gen.config import SelectConfig, load_config
from deep_gen.features import extract_features
from deep_gen.quality import FaceQuality, score_face_quality
from deep_gen.utils import iter_jsonl, set_global_seed, write_json

KMEANS_ITERATIONS = 8
MMD_SHORTLIST_SIZE = 512
MMD_DIAGNOSTIC_MAX_SAMPLES = 2048


def _image_paths(directory: Path) -> list[Path]:
    return sorted(
        path for path in directory.iterdir() if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )


def _support_scores(real_features: np.ndarray, fake_features: np.ndarray) -> np.ndarray:
    if len(real_features) == 0 or len(fake_features) == 0:
        return np.zeros((len(fake_features),), dtype=np.float32)
    real = real_features / np.linalg.norm(real_features, axis=1, keepdims=True).clip(1e-8)
    fake = fake_features / np.linalg.norm(fake_features, axis=1, keepdims=True).clip(1e-8)
    return (fake @ real.T).max(axis=1).astype(np.float32)


def _normalize_features(features: np.ndarray) -> np.ndarray:
    """Return row-normalized features for cosine distance operations."""

    if len(features) == 0:
        return features.astype(np.float32)
    return (features / np.linalg.norm(features, axis=1, keepdims=True).clip(1e-8)).astype(
        np.float32
    )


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


def _moment_distance(real_features: np.ndarray, fake_features: np.ndarray) -> float:
    """Approximate KID/MMD drift with feature mean and variance mismatch."""

    if len(real_features) == 0 or len(fake_features) == 0:
        return float("inf")
    real = real_features.astype(np.float32)
    fake = fake_features.astype(np.float32)
    mean_distance = np.mean(np.square(real.mean(axis=0) - fake.mean(axis=0)))
    var_distance = np.mean(np.square(real.var(axis=0) - fake.var(axis=0)))
    return float(mean_distance + var_distance)


def _polynomial_mmd(real_features: np.ndarray, fake_features: np.ndarray) -> float:
    """Estimate a KID-like polynomial-kernel MMD on deterministic subsamples."""

    if len(real_features) < 2 or len(fake_features) < 2:
        return float("inf")
    real = _deterministic_sample(real_features, MMD_DIAGNOSTIC_MAX_SAMPLES)
    fake = _deterministic_sample(fake_features, MMD_DIAGNOSTIC_MAX_SAMPLES)
    dimension = max(1, real.shape[1])
    real_kernel = np.power((real @ real.T) / dimension + 1.0, 3)
    fake_kernel = np.power((fake @ fake.T) / dimension + 1.0, 3)
    cross_kernel = np.power((real @ fake.T) / dimension + 1.0, 3)
    real_term = (real_kernel.sum() - np.trace(real_kernel)) / (len(real) * (len(real) - 1))
    fake_term = (fake_kernel.sum() - np.trace(fake_kernel)) / (len(fake) * (len(fake) - 1))
    cross_term = 2.0 * cross_kernel.mean()
    return float(real_term + fake_term - cross_term)


def _deterministic_sample(features: np.ndarray, max_samples: int) -> np.ndarray:
    if len(features) <= max_samples:
        return features.astype(np.float32)
    indices = np.linspace(0, len(features) - 1, max_samples, dtype=np.int64)
    return features[indices].astype(np.float32)


def _fit_real_clusters(
    real_features: np.ndarray,
    num_clusters: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a small deterministic k-means model over real feature vectors."""

    if len(real_features) == 0:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    features = _normalize_features(real_features)
    cluster_count = min(max(1, num_clusters), len(features))
    rng = np.random.default_rng(seed)
    initial_indices = np.linspace(0, len(features) - 1, cluster_count, dtype=np.int64)
    centers = features[initial_indices].copy()

    for _ in range(KMEANS_ITERATIONS):
        labels = _assign_to_centers(features, centers)
        for cluster_id in range(cluster_count):
            members = features[labels == cluster_id]
            if len(members) == 0:
                centers[cluster_id] = features[int(rng.integers(0, len(features)))]
            else:
                centers[cluster_id] = members.mean(axis=0)
        centers = _normalize_features(centers)

    labels = _assign_to_centers(features, centers)
    return centers, np.bincount(labels, minlength=cluster_count).astype(np.int64)


def _assign_to_centers(features: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Assign each feature to its nearest real-data cluster center."""

    if len(features) == 0 or len(centers) == 0:
        return np.zeros((len(features),), dtype=np.int64)
    normalized = _normalize_features(features)
    normalized_centers = _normalize_features(centers)
    return np.argmax(normalized @ normalized_centers.T, axis=1).astype(np.int64)


def _coverage_score(selected_clusters: np.ndarray, real_cluster_counts: np.ndarray) -> float:
    """Measure how much of the real-data cluster support is covered."""

    if len(real_cluster_counts) == 0 or int(real_cluster_counts.sum()) == 0:
        return 0.0
    covered = np.zeros((len(real_cluster_counts),), dtype=bool)
    covered[selected_clusters.astype(np.int64)] = True
    return float(real_cluster_counts[covered].sum() / real_cluster_counts.sum())


def _cluster_cap(num_select: int, num_clusters: int, configured_cap: int) -> int:
    if configured_cap > 0:
        return configured_cap
    if num_clusters <= 0:
        return num_select
    return max(2, int(np.ceil(num_select / num_clusters * 2.5)))


def _mean_feature_distance(real_features: np.ndarray, selected_features: np.ndarray) -> float:
    if len(real_features) == 0 or len(selected_features) == 0:
        return 0.0
    real = _normalize_features(real_features)
    selected = _normalize_features(selected_features)
    similarities = selected @ real.T
    return float(np.mean(1.0 - similarities.max(axis=1)))


def _duplicate_similarity_mean(features: np.ndarray, selected_indices: list[int]) -> float:
    if len(selected_indices) <= 1:
        return 0.0
    normalized = _normalize_features(features[selected_indices])
    similarities = normalized @ normalized.T
    upper = similarities[np.triu_indices(len(selected_indices), k=1)]
    return float(upper.mean()) if len(upper) else 0.0


def _metric_aware_select(
    real_features: np.ndarray,
    candidate_features: np.ndarray,
    diversity_features: np.ndarray,
    support_scores: np.ndarray,
    quality_scores: np.ndarray,
    eligible: np.ndarray,
    count: int,
    config: SelectConfig,
) -> tuple[list[int], dict[str, float | int | str]]:
    """Select candidates for KID/TopPR proxies: support, coverage, diversity, moments."""

    if count <= 0 or len(candidate_features) == 0:
        return [], _selection_diagnostics(
            [],
            real_features,
            candidate_features,
            diversity_features,
            support_scores,
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            config.metric_objective,
        )

    real_normalized = _normalize_features(real_features)
    candidate_normalized = _normalize_features(candidate_features)
    diversity_normalized = _normalize_features(diversity_features)
    centers, real_cluster_counts = _fit_real_clusters(
        real_normalized,
        config.num_real_clusters,
        config.seed,
    )
    candidate_clusters = _assign_to_centers(candidate_normalized, centers)
    max_per_cluster = _cluster_cap(count, len(real_cluster_counts), config.max_per_real_cluster)

    selected: list[int] = []
    selected_features: list[np.ndarray] = []
    cluster_counts = np.zeros((len(real_cluster_counts),), dtype=np.int64)
    available = np.ones((len(candidate_features),), dtype=bool)
    selected_sum = np.zeros((candidate_normalized.shape[1],), dtype=np.float32)
    selected_sumsq = np.zeros((candidate_normalized.shape[1],), dtype=np.float32)
    real_mean = real_normalized.mean(axis=0) if len(real_normalized) else selected_sum
    real_var = real_normalized.var(axis=0) if len(real_normalized) else selected_sumsq
    base_scores = config.support_weight * support_scores + config.quality_weight * quality_scores

    while len(selected) < min(count, len(candidate_features)):
        active = available & eligible
        if not active.any():
            active = available.copy()
        if len(real_cluster_counts):
            capped = cluster_counts[candidate_clusters] >= max_per_cluster
            if (active & ~capped).any():
                active &= ~capped
        active_indices = np.flatnonzero(active)
        if len(active_indices) == 0:
            break

        coverage_bonus = np.zeros((len(active_indices),), dtype=np.float32)
        if len(real_cluster_counts):
            active_clusters = candidate_clusters[active_indices]
            coverage_bonus = config.coverage_weight / (1.0 + cluster_counts[active_clusters])
            coverage_bonus = coverage_bonus.astype(np.float32)

        coarse_scores = base_scores[active_indices] + coverage_bonus
        shortlist_count = min(MMD_SHORTLIST_SIZE, len(active_indices))
        shortlist_order = np.argpartition(-coarse_scores, shortlist_count - 1)[:shortlist_count]
        shortlist = active_indices[shortlist_order]

        best_index: int | None = None
        best_score = -float("inf")
        for candidate_index in shortlist:
            feature = diversity_normalized[candidate_index]
            if selected_features:
                duplicate_similarity = float((np.asarray(selected_features) @ feature).max())
                if duplicate_similarity > config.diversity_threshold:
                    continue
            new_count = len(selected) + 1
            new_sum = selected_sum + candidate_normalized[candidate_index]
            new_sumsq = selected_sumsq + np.square(candidate_normalized[candidate_index])
            new_mean = new_sum / new_count
            new_var = new_sumsq / new_count - np.square(new_mean)
            moment_penalty = float(
                np.mean(np.square(real_mean - new_mean))
                + np.mean(np.square(real_var - new_var))
            )
            if len(real_cluster_counts):
                candidate_coverage = config.coverage_weight / (
                    1.0 + cluster_counts[candidate_clusters[candidate_index]]
                )
            else:
                candidate_coverage = 0.0
            candidate_score = float(
                base_scores[candidate_index]
                + candidate_coverage
                - config.mmd_weight * moment_penalty
            )
            if candidate_score > best_score:
                best_score = candidate_score
                best_index = int(candidate_index)

        if best_index is None:
            available[active_indices] = False
            continue

        selected.append(best_index)
        selected_features.append(diversity_normalized[best_index])
        selected_sum += candidate_normalized[best_index]
        selected_sumsq += np.square(candidate_normalized[best_index])
        if len(real_cluster_counts):
            cluster_counts[candidate_clusters[best_index]] += 1
        available[best_index] = False

    if len(selected) < min(count, len(candidate_features)):
        fallback_scores = base_scores.copy()
        fallback_scores[selected] = -float("inf")
        for candidate_index in np.argsort(-fallback_scores):
            if int(candidate_index) not in selected:
                selected.append(int(candidate_index))
            if len(selected) == min(count, len(candidate_features)):
                break

    diagnostics = _selection_diagnostics(
        selected,
        real_normalized,
        candidate_normalized,
        diversity_normalized,
        support_scores,
        candidate_clusters,
        real_cluster_counts,
        config.metric_objective,
    )
    diagnostics["max_per_real_cluster"] = int(max_per_cluster)
    return selected, diagnostics


def _selection_diagnostics(
    selected_indices: list[int],
    real_features: np.ndarray,
    candidate_features: np.ndarray,
    diversity_features: np.ndarray,
    support_scores: np.ndarray,
    candidate_clusters: np.ndarray,
    real_cluster_counts: np.ndarray,
    objective: str,
) -> dict[str, float | int | str]:
    selected_features = (
        candidate_features[selected_indices]
        if selected_indices
        else np.zeros((0, 0), dtype=np.float32)
    )
    selected_clusters = (
        candidate_clusters[selected_indices]
        if selected_indices
        else np.zeros((0,), dtype=np.int64)
    )
    return {
        "selection_objective": objective,
        "estimated_mmd": _polynomial_mmd(real_features, selected_features),
        "feature_moment_distance": _moment_distance(real_features, selected_features),
        "real_cluster_coverage": _coverage_score(selected_clusters, real_cluster_counts),
        "mean_feature_distance": _mean_feature_distance(real_features, selected_features),
        "selected_support_mean": (
            float(support_scores[selected_indices].mean()) if selected_indices else 0.0
        ),
        "duplicate_similarity_mean": _duplicate_similarity_mean(
            diversity_features,
            selected_indices,
        ),
        "num_real_clusters": int(len(real_cluster_counts)),
        "num_selected_clusters": int(len(set(int(item) for item in selected_clusters))),
    }


def _duplicate_features(quality: list[FaceQuality], fallback_features: np.ndarray) -> np.ndarray:
    embeddings = [getattr(item, "embedding", None) for item in quality]
    if embeddings and all(embedding is not None for embedding in embeddings):
        return np.stack(
            [np.asarray(embedding, dtype=np.float32) for embedding in embeddings],
            axis=0,
        )
    return fallback_features


def _duplicate_similarity(
    features: np.ndarray,
    selected_indices: list[int],
    candidate_index: int,
) -> float:
    if not selected_indices:
        return 0.0
    normalized = features / np.linalg.norm(features, axis=1, keepdims=True).clip(1e-8)
    similarities = normalized[selected_indices] @ normalized[candidate_index]
    return float(similarities.max()) if len(similarities) else 0.0


def _save_final_image(src: Path, dst: Path, final_image_size: int) -> None:
    image = Image.open(src).convert("RGB")
    if image.size != (final_image_size, final_image_size):
        image = image.resize((final_image_size, final_image_size), Image.Resampling.LANCZOS)
    image.save(dst)


def select_best(config: SelectConfig) -> dict[str, int | str]:
    """Copy selected images and write final manifest."""

    set_global_seed(config.seed)
    real_paths = _image_paths(config.real_dir)
    candidate_paths = _image_paths(config.candidate_dir)
    candidate_rows = list(iter_jsonl(config.candidate_manifest))
    real_features, used_backend = _extract_features_with_fallback(
        real_paths,
        config.feature_backend,
    )
    candidate_features, used_candidate_backend = _extract_features_with_fallback(
        candidate_paths,
        config.feature_backend,
    )
    if used_backend != used_candidate_backend:
        real_features, used_backend = _extract_features_with_fallback(real_paths, "basic")
        candidate_features, _ = _extract_features_with_fallback(candidate_paths, "basic")
    support_scores = _support_scores(real_features, candidate_features)
    quality = []
    for path in tqdm(candidate_paths, desc="Scoring face quality"):
        quality.append(score_face_quality(path))
    quality_scores = np.asarray([item.score for item in quality], dtype=np.float32)
    legacy_scores = support_scores + config.face_quality_weight * quality_scores
    metric_scores = config.support_weight * support_scores + config.quality_weight * quality_scores
    scores = metric_scores if config.metric_objective == "kid_toppr" else legacy_scores
    eligible = quality_scores >= config.min_face_quality
    diversity_features = _duplicate_features(quality, candidate_features)
    if config.metric_objective == "kid_toppr":
        selected_indices, diagnostics = _metric_aware_select(
            real_features,
            candidate_features,
            diversity_features,
            support_scores,
            quality_scores,
            eligible,
            min(config.num_select, len(candidate_paths)),
            config,
        )
    else:
        selected_indices = _select_diverse(
            diversity_features,
            scores,
            min(config.num_select, len(candidate_paths)),
            config.diversity_threshold,
            eligible,
        )
        diagnostics = _selection_diagnostics(
            selected_indices,
            _normalize_features(real_features),
            _normalize_features(candidate_features),
            _normalize_features(diversity_features),
            support_scores,
            np.zeros((len(candidate_features),), dtype=np.int64),
            np.ones((1,), dtype=np.int64),
            config.metric_objective,
        )

    image_dir = config.output_dir / "images"
    if image_dir.exists():
        shutil.rmtree(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    selected_rows = []
    candidate_by_path = {Path(row["image_path"]).name: row for row in candidate_rows}
    previous_indices: list[int] = []
    for rank, candidate_index in enumerate(selected_indices):
        src = candidate_paths[candidate_index]
        dst = image_dir / f"{rank:06d}.png"
        duplicate_similarity = _duplicate_similarity(
            diversity_features,
            previous_indices,
            candidate_index,
        )
        _save_final_image(src, dst, config.final_image_size)
        row = dict(candidate_by_path.get(src.name, {}))
        row.update(
            {
                "rank": rank,
                "selected_image_path": str(dst),
                "candidate_image_path": str(src),
                "support_score": float(support_scores[candidate_index]),
                "face_quality": quality[candidate_index].to_dict(),
                "duplicate_similarity": duplicate_similarity,
                "final_score": float(scores[candidate_index]),
            }
        )
        selected_rows.append(row)
        previous_indices.append(candidate_index)
    write_json(
        config.output_dir / "manifest.json",
        {
            "num_selected": len(selected_rows),
            "final_image_size": config.final_image_size,
            "feature_backend": used_backend,
            "diversity_threshold": config.diversity_threshold,
            "min_face_quality": config.min_face_quality,
            "face_quality_weight": config.face_quality_weight,
            "metric_objective": config.metric_objective,
            "coverage_weight": config.coverage_weight,
            "mmd_weight": config.mmd_weight,
            "support_weight": config.support_weight,
            "quality_weight": config.quality_weight,
            "num_quality_eligible": int(eligible.sum()),
            "selection_objective": diagnostics["selection_objective"],
            "estimated_mmd": diagnostics["estimated_mmd"],
            "real_cluster_coverage": diagnostics["real_cluster_coverage"],
            "mean_feature_distance": diagnostics["mean_feature_distance"],
            "selected_support_mean": diagnostics["selected_support_mean"],
            "duplicate_similarity_mean": diagnostics["duplicate_similarity_mean"],
            "selection_report": diagnostics,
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
