# CelebV-HQ Conditional LoRA Pipeline

This repository builds a reproducible 256x256 full-frame face generation pipeline from `datasets/*.mp4` and `celebvhq_info.json`.
The model is trained and sampled at 512x512 for better realism, then selected final images are downsampled to 256x256.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional stronger face quality filtering:

```bash
pip install insightface onnxruntime-gpu
```

If InsightFace is unavailable, selection automatically falls back to OpenCV face and eye checks.

The default seed is fixed to `42` in `configs/default.yaml`. Generated image `i` uses seed `42 + i`.
The default base model is `emilianJR/epiCRealism`; change `pretrained_model_name_or_path` in `configs/default.yaml` to swap in another SD1.5-compatible photorealistic checkpoint.

## End-to-End Commands

```bash
python -m deep_gen.preprocess --config configs/default.yaml
python -m deep_gen.build_priors --config configs/default.yaml
python -m deep_gen.train --config configs/default.yaml
python -m deep_gen.generate --config configs/default.yaml --num-images 5000
python -m deep_gen.select_best --config configs/default.yaml --num-select 1000
python -m deep_gen.evaluate --config configs/default.yaml
```

For multi-GPU generation on one node, use `torchrun`:

```bash
torchrun --nproc_per_node=4 -m deep_gen.generate --config configs/default.yaml --num-images 5000
```

`--num-images` is the global number of candidates, not the number per GPU. The generated index and seed mapping is stable across single-GPU and multi-GPU runs: image `i` is saved as `images/{i:06d}.png` and uses seed `42 + i`.
Candidate images are kept at 512x512 under `outputs/candidates/images`; selected final images are saved at 256x256 under `outputs/final_1000/images`.

Generation intentionally creates more candidates than the final target. `select_best` filters and ranks candidates with:

- dataset feature support,
- metric-aware KID/TopPR proxy optimization,
- real-cluster coverage balancing,
- feature moment matching against the real dataset,
- duplicate suppression,
- OpenCV face and eye detection,
- optional InsightFace detection, landmarks, and face embeddings,
- sharpness,
- face size and center-position checks.

The default `select.metric_objective: kid_toppr` tries to lower KID and raise TopPR F1 by choosing a subset that is close to the real feature distribution while covering more real-data clusters. For stronger results, generate a large candidate pool, usually `10000-20000+` candidates if time and storage allow.

The final manifest stores `support_score`, `face_quality`, `duplicate_similarity`, and `final_score` for every selected image. It also writes `selection_report` with `estimated_mmd`, `real_cluster_coverage`, `mean_feature_distance`, `selected_support_mean`, and `duplicate_similarity_mean`.

Current defaults:

- prior/prototype features use the lightweight `basic` backend;
- selection requests `clip` features, then falls back to `basic` if CLIP dependencies or weights are unavailable;
- selection uses InsightFace quality metadata when installed, otherwise OpenCV;
- generation uses a negative prompt against distorted faces, malformed eyes, blurry output, and waxy/plastic skin.

If malformed or waxy faces still appear, tighten selection in `configs/default.yaml`:

```yaml
select:
  min_face_quality: 0.55
  quality_weight: 0.25
```

To bias selection more strongly toward KID/TopPR proxies:

```yaml
select:
  coverage_weight: 0.45
  mmd_weight: 0.35
  support_weight: 0.25
  quality_weight: 0.20
  num_real_clusters: 128
  max_per_real_cluster: 0
```

`max_per_real_cluster: 0` enables an automatic cap. Set a positive value to make cluster diversity stricter when too many selected images look similar.

For a quick local smoke run:

```bash
python -m deep_gen.preprocess --config configs/default.yaml --max-clips 5
python -m deep_gen.build_priors --config configs/default.yaml --feature-backend basic --max-prototype-images 5
python -m deep_gen.train --config configs/default.yaml --max-train-steps 2
python -m deep_gen.generate --config configs/default.yaml --num-images 4
python -m deep_gen.select_best --config configs/default.yaml --num-select 4
```

Run full evaluation only when the real and generated image folders are ready; it reads all images under `artifacts/preprocessed/images` and `outputs/final_1000/images`.

## Troubleshooting

- If malformed faces remain, increase `select.min_face_quality` and `select.quality_weight`.
- If too many near-duplicate faces remain, lower `select.diversity_threshold`.
- If KID is weak, increase candidate count and raise `select.mmd_weight`.
- If TopPR recall/diversity is weak, raise `select.coverage_weight` or lower `select.max_per_real_cluster`.
- If generation is slow, use `torchrun` with more GPUs or increase `generate.batch_size` only when GPU memory allows.
- If full evaluation feels slow, that is expected: it reads every real and generated image.

The custom artifacts are saved under `outputs/checkpoints`:

- `adapter_model.safetensors`
- `condition_encoder.safetensors`
- `condition_encoder_spec.json`
- `training_config.json`

Only LoRA and condition encoder weights are saved, keeping the trained artifact size far below the 5GB limit. The base Stable Diffusion model is expected to come from the local Hugging Face cache or be downloaded separately.

## Quality Checks

```bash
black .
ruff check .
python -m pytest
```
