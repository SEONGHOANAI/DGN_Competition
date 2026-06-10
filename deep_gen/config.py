"""Configuration loading utilities for the generation pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from deep_gen import DEFAULT_SEED


@dataclass(frozen=True)
class PreprocessConfig:
    metadata_path: Path = Path("celebvhq_info.json")
    video_dir: Path = Path("datasets")
    output_dir: Path = Path("artifacts/preprocessed")
    image_size: int = 512
    frames_per_clip: int = 1
    min_duration: float = 0.5
    min_bbox_area: float = 0.12
    max_bbox_area: float = 0.70
    min_bbox_aspect: float = 0.50
    max_bbox_aspect: float = 0.80
    max_active_actions: int = 8
    max_active_appearances: int = 12
    min_sharpness: float = 20.0
    max_clips: int | None = None
    seed: int = DEFAULT_SEED


@dataclass(frozen=True)
class PriorConfig:
    preprocessed_dir: Path = Path("artifacts/preprocessed")
    output_dir: Path = Path("artifacts/priors")
    tau: float = 20.0
    bbox_grid_size: int = 4
    feature_backend: str = "clip"
    clip_model_name: str = "openai/clip-vit-base-patch32"
    max_prototype_images: int | None = None
    seed: int = DEFAULT_SEED


@dataclass(frozen=True)
class TrainConfig:
    preprocessed_dir: Path = Path("artifacts/preprocessed")
    prior_dir: Path = Path("artifacts/priors")
    output_dir: Path = Path("outputs/checkpoints")
    pretrained_model_name_or_path: str = "emilianJR/epiCRealism"
    image_size: int = 512
    train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    max_train_steps: int = 1000
    learning_rate: float = 1e-4
    condition_learning_rate: float = 1e-4
    mixed_precision: str = "fp16"
    lora_rank: int = 16
    num_condition_tokens: int = 8
    seed: int = DEFAULT_SEED


@dataclass(frozen=True)
class GenerateConfig:
    checkpoint_dir: Path = Path("outputs/checkpoints")
    prior_dir: Path = Path("artifacts/priors")
    output_dir: Path = Path("outputs/candidates")
    pretrained_model_name_or_path: str = "emilianJR/epiCRealism"
    num_images: int = 3000
    image_size: int = 512
    final_image_size: int = 256
    batch_size: int = 1
    num_inference_steps: int = 30
    guidance_scale: float = 7.0
    negative_prompt: str = (
        "deformed face, distorted face, malformed eyes, asymmetric eyes, bad anatomy, "
        "waxy skin, plastic skin, blurry, low quality, uncanny, duplicate face, extra teeth"
    )
    num_condition_tokens: int = 8
    seed: int = DEFAULT_SEED


@dataclass(frozen=True)
class SelectConfig:
    real_dir: Path = Path("artifacts/preprocessed/images")
    candidate_dir: Path = Path("outputs/candidates/images")
    candidate_manifest: Path = Path("outputs/candidates/manifest.jsonl")
    output_dir: Path = Path("outputs/final_1000")
    num_select: int = 1000
    final_image_size: int = 256
    feature_backend: str = "clip"
    diversity_threshold: float = 0.985
    min_face_quality: float = 0.35
    face_quality_weight: float = 0.35
    metric_objective: str = "kid_toppr"
    coverage_weight: float = 0.30
    mmd_weight: float = 0.25
    support_weight: float = 0.30
    quality_weight: float = 0.15
    max_per_real_cluster: int = 0
    num_real_clusters: int = 128
    seed: int = DEFAULT_SEED


@dataclass(frozen=True)
class EvalConfig:
    real_dir: Path = Path("artifacts/preprocessed/images")
    fake_dir: Path = Path("outputs/final_1000/images")
    real_manifest: Path = Path("artifacts/preprocessed/manifest.jsonl")
    fake_manifest: Path = Path("outputs/final_1000/manifest.json")
    output_path: Path = Path("outputs/final_1000/metrics.json")
    feature_backend: str = "basic"
    seed: int = DEFAULT_SEED


@dataclass(frozen=True)
class PipelineConfig:
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    priors: PriorConfig = field(default_factory=PriorConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    generate: GenerateConfig = field(default_factory=GenerateConfig)
    select: SelectConfig = field(default_factory=SelectConfig)
    evaluate: EvalConfig = field(default_factory=EvalConfig)


def _coerce_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _coerce_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_coerce_value(item) for item in value]
    return value


PATH_KEYS = {
    "metadata_path",
    "video_dir",
    "output_dir",
    "preprocessed_dir",
    "prior_dir",
    "checkpoint_dir",
    "real_dir",
    "candidate_dir",
    "candidate_manifest",
    "real_manifest",
    "fake_dir",
    "fake_manifest",
    "output_path",
}


def _build_dataclass(cls: type[Any], values: dict[str, Any]) -> Any:
    field_names = cls.__dataclass_fields__.keys()  # type: ignore[attr-defined]
    kwargs = {key: _coerce_value(value) for key, value in values.items() if key in field_names}
    for key, value in list(kwargs.items()):
        if key in PATH_KEYS and value is not None:
            kwargs[key] = Path(value)
    return cls(**kwargs)


def load_config(path: str | Path = "configs/default.yaml") -> PipelineConfig:
    """Load a YAML config file into strongly typed pipeline sections."""

    config_path = Path(path)
    if not config_path.exists():
        return PipelineConfig()
    with config_path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}
    return PipelineConfig(
        preprocess=_build_dataclass(PreprocessConfig, raw.get("preprocess", {})),
        priors=_build_dataclass(PriorConfig, raw.get("priors", {})),
        train=_build_dataclass(TrainConfig, raw.get("train", {})),
        generate=_build_dataclass(GenerateConfig, raw.get("generate", {})),
        select=_build_dataclass(SelectConfig, raw.get("select", {})),
        evaluate=_build_dataclass(EvalConfig, raw.get("evaluate", {})),
    )
