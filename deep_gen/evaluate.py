"""Evaluate generated images against preprocessed CelebV-HQ images."""

from __future__ import annotations

import argparse
import importlib.metadata
import platform
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from deep_gen.config import EvalConfig, load_config
from deep_gen.features import extract_features
from deep_gen.utils import iter_jsonl, read_json, set_global_seed, sha256_file, write_json


def _image_paths(directory: Path) -> list[Path]:
    return sorted(path for path in directory.iterdir() if path.suffix.lower() in {".png", ".jpg", ".jpeg"})


def _load_images_for_torchmetrics(paths: list[Path]) -> Any:
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("torchmetrics evaluation requires torch") from error
    arrays = []
    for path in paths:
        image = Image.open(path).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
        arrays.append(np.asarray(image, dtype=np.uint8))
    if not arrays:
        return torch.empty((0, 3, 256, 256), dtype=torch.uint8)
    tensor = torch.from_numpy(np.stack(arrays, axis=0)).permute(0, 3, 1, 2)
    return tensor


def _torchmetrics_scores(real_paths: list[Path], fake_paths: list[Path]) -> dict[str, float | None]:
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.image.inception import InceptionScore
        from torchmetrics.image.kid import KernelInceptionDistance
    except ImportError:
        return {"fid": None, "kid_mean": None, "kid_std": None, "is_mean": None, "is_std": None}

    real = _load_images_for_torchmetrics(real_paths)
    fake = _load_images_for_torchmetrics(fake_paths)
    fid = FrechetInceptionDistance(normalize=False)
    fid.update(real, real=True)
    fid.update(fake, real=False)
    subset_size = max(1, min(1000, len(real_paths), len(fake_paths)))
    kid = KernelInceptionDistance(
        normalize=False,
        subsets=min(100, max(1, len(fake_paths))),
        subset_size=subset_size,
    )
    kid.update(real, real=True)
    kid.update(fake, real=False)
    inception = InceptionScore(normalize=False)
    inception.update(fake)
    kid_mean, kid_std = kid.compute()
    is_mean, is_std = inception.compute()
    return {
        "fid": float(fid.compute()),
        "kid_mean": float(kid_mean),
        "kid_std": float(kid_std),
        "is_mean": float(is_mean),
        "is_std": float(is_std),
    }


def _toppr_scores(real_features: np.ndarray, fake_features: np.ndarray) -> dict[str, float | None]:
    try:
        from top_pr import compute_top_pr
    except ImportError:
        return {"top_fidelity": None, "top_diversity": None, "top_f1": None}
    result = compute_top_pr(
        real_features=real_features,
        fake_features=fake_features,
        alpha=0.1,
        kernel="cosine",
        random_proj=True,
        f1_score=True,
    )
    return {
        "top_fidelity": float(result.get("fidelity")),
        "top_diversity": float(result.get("diversity")),
        "top_f1": float(result.get("Top_F1")),
    }


def _duplicate_rate(features: np.ndarray, threshold: float = 0.995) -> float:
    if len(features) < 2:
        return 0.0
    normalized = features / np.linalg.norm(features, axis=1, keepdims=True).clip(1e-8)
    sim = normalized @ normalized.T
    upper = sim[np.triu_indices(len(features), k=1)]
    return float((upper > threshold).mean()) if len(upper) else 0.0


def _label_prior_match(real_manifest: Path, fake_manifest: Path) -> dict[str, float] | None:
    if not real_manifest.exists() or not fake_manifest.exists():
        return None
    real_rows = list(iter_jsonl(real_manifest))
    fake = read_json(fake_manifest)
    fake_rows = fake.get("selected", [])
    if not real_rows or not fake_rows:
        return None
    real_emotions: dict[str, int] = {}
    fake_emotions: dict[str, int] = {}
    for row in real_rows:
        real_emotions[str(row["emotion"])] = real_emotions.get(str(row["emotion"]), 0) + 1
    for row in fake_rows:
        condition = row.get("condition", {})
        emotion = str(condition.get("emotion", "unknown"))
        fake_emotions[emotion] = fake_emotions.get(emotion, 0) + 1
    keys = set(real_emotions) | set(fake_emotions)
    real_total = sum(real_emotions.values())
    fake_total = sum(fake_emotions.values())
    l1 = sum(abs(real_emotions.get(key, 0) / real_total - fake_emotions.get(key, 0) / fake_total) for key in keys)
    return {"emotion_l1": float(l1)}


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def evaluate(config: EvalConfig) -> dict[str, Any]:
    """Compute metrics and write a JSON report."""

    set_global_seed(config.seed)
    real_paths = _image_paths(config.real_dir)
    fake_paths = _image_paths(config.fake_dir)
    real_features = extract_features(real_paths, config.feature_backend)
    fake_features = extract_features(fake_paths, config.feature_backend)
    metrics: dict[str, Any] = {
        "num_real": len(real_paths),
        "num_fake": len(fake_paths),
        "seed": config.seed,
        "feature_backend": config.feature_backend,
        "python": platform.python_version(),
        "versions": {
            "torch": _package_version("torch"),
            "torchmetrics": _package_version("torchmetrics"),
            "diffusers": _package_version("diffusers"),
            "top-pr": _package_version("top-pr"),
        },
        "duplicate_rate": _duplicate_rate(fake_features),
        "label_prior_match": _label_prior_match(config.real_manifest, config.fake_manifest),
    }
    metrics.update(_torchmetrics_scores(real_paths, fake_paths))
    metrics.update(_toppr_scores(real_features, fake_features))
    if config.real_manifest.exists():
        metrics["preprocess_manifest_sha256"] = sha256_file(config.real_manifest)
    write_json(config.output_path, metrics)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(evaluate(load_config(args.config).evaluate))


if __name__ == "__main__":
    main()
