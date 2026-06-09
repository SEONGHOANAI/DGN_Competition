"""Feature extraction for prototype initialization, selection, and evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


def _as_feature_tensor(output: object) -> object:
    """Return a tensor from CLIP outputs across transformers versions."""

    if hasattr(output, "norm"):
        return output
    for attr_name in ("image_embeds", "pooler_output"):
        value = getattr(output, attr_name, None)
        if value is not None:
            return value
    last_hidden_state = getattr(output, "last_hidden_state", None)
    if last_hidden_state is not None:
        return last_hidden_state[:, 0]
    if isinstance(output, (tuple, list)) and output:
        return output[0]
    raise RuntimeError(f"Unsupported CLIP feature output type: {type(output).__name__}")


def extract_basic_features(image_paths: list[Path]) -> np.ndarray:
    """Extract deterministic lightweight color-stat features."""

    features: list[np.ndarray] = []
    for path in tqdm(image_paths, desc="Extracting basic features"):
        image = Image.open(path).convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
        means = array.mean(axis=(0, 1))
        stds = array.std(axis=(0, 1))
        hist_parts = [
            np.histogram(array[:, :, channel], bins=16, range=(0.0, 1.0), density=True)[0]
            for channel in range(3)
        ]
        feature = np.concatenate([means, stds, *hist_parts]).astype(np.float32)
        norm = np.linalg.norm(feature)
        features.append(feature / max(norm, 1e-8))
    if not features:
        return np.empty((0, 54), dtype=np.float32)
    return np.stack(features, axis=0)


def extract_clip_features(
    image_paths: list[Path],
    model_name: str,
    batch_size: int = 32,
) -> np.ndarray:
    """Extract CLIP image features with transformers."""

    try:
        import torch
        from transformers import CLIPImageProcessor, CLIPModel
    except ImportError as error:
        raise RuntimeError("CLIP features require torch and transformers") from error

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPImageProcessor.from_pretrained(model_name)
    model.eval()
    chunks: list[np.ndarray] = []
    for start in tqdm(range(0, len(image_paths), batch_size), desc="Extracting CLIP features"):
        batch_paths = image_paths[start : start + batch_size]
        images = [Image.open(path).convert("RGB") for path in batch_paths]
        inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.no_grad():
            features = _as_feature_tensor(model.get_image_features(**inputs))
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        chunks.append(features.cpu().numpy().astype(np.float32))
    if not chunks:
        return np.empty((0, 512), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def extract_features(
    image_paths: list[Path],
    backend: str,
    clip_model_name: str = "openai/clip-vit-base-patch32",
) -> np.ndarray:
    """Extract image features using the requested backend."""

    if backend == "basic":
        return extract_basic_features(image_paths)
    if backend == "clip":
        return extract_clip_features(image_paths, clip_model_name)
    raise ValueError(f"Unknown feature backend: {backend}")
