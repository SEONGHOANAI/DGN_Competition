from pathlib import Path

import numpy as np
from PIL import Image

from deep_gen.config import SelectConfig
from deep_gen.select_best import (
    _coverage_score,
    _fit_real_clusters,
    _metric_aware_select,
    _moment_distance,
    _polynomial_mmd,
    _save_final_image,
)


def test_save_final_image_downsamples_to_target_size(tmp_path: Path) -> None:
    src = tmp_path / "candidate.png"
    dst = tmp_path / "final.png"
    Image.new("RGB", (512, 512), color=(12, 34, 56)).save(src)

    _save_final_image(src, dst, final_image_size=256)

    assert Image.open(dst).size == (256, 256)


def test_moment_distance_prefers_matching_distribution() -> None:
    real = np.asarray([[0.0, 0.0], [1.0, 1.0], [0.5, 0.25]], dtype=np.float32)
    close = real + 0.01
    shifted = real + 5.0

    assert _moment_distance(real, close) < _moment_distance(real, shifted)


def test_polynomial_mmd_prefers_matching_distribution() -> None:
    real = np.asarray(
        [[0.0, 0.0], [1.0, 1.0], [0.5, 0.25], [0.25, 0.5]],
        dtype=np.float32,
    )
    close = real + 0.01
    shifted = real + 3.0

    assert _polynomial_mmd(real, close) < _polynomial_mmd(real, shifted)


def test_coverage_score_increases_with_more_real_clusters() -> None:
    real_cluster_counts = np.asarray([5, 5, 5], dtype=np.int64)
    narrow = np.asarray([0, 0, 0], dtype=np.int64)
    broad = np.asarray([0, 1, 2], dtype=np.int64)

    assert _coverage_score(broad, real_cluster_counts) > _coverage_score(
        narrow,
        real_cluster_counts,
    )


def test_metric_aware_selection_respects_cluster_cap() -> None:
    real_features = np.asarray(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
            [0.1, 0.9],
        ],
        dtype=np.float32,
    )
    candidate_features = np.asarray(
        [
            [1.0, 0.0],
            [0.98, 0.02],
            [0.0, 1.0],
            [0.02, 0.98],
        ],
        dtype=np.float32,
    )
    support_scores = np.asarray([0.99, 0.98, 0.30, 0.29], dtype=np.float32)
    quality_scores = np.ones((4,), dtype=np.float32)
    eligible = np.ones((4,), dtype=bool)
    config = SelectConfig(
        num_select=2,
        num_real_clusters=2,
        max_per_real_cluster=1,
        diversity_threshold=1.01,
        coverage_weight=1.0,
        support_weight=0.1,
        quality_weight=0.0,
        mmd_weight=0.0,
    )

    selected, diagnostics = _metric_aware_select(
        real_features,
        candidate_features,
        candidate_features,
        support_scores,
        quality_scores,
        eligible,
        2,
        config,
    )
    centers, _ = _fit_real_clusters(real_features, 2, config.seed)
    selected_clusters = np.argmax(candidate_features[selected] @ centers.T, axis=1)

    assert len(set(selected_clusters.tolist())) == 2
    assert diagnostics["real_cluster_coverage"] == 1.0
