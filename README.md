# CelebV-HQ Conditional LoRA Pipeline

This repository builds a reproducible 256x256 full-frame face generation pipeline from `datasets/*.mp4` and `celebvhq_info.json`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The default seed is fixed to `42` in `configs/default.yaml`. Generated image `i` uses seed `42 + i`.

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

Generation intentionally creates more candidates than the final target. `select_best` filters and ranks candidates with:

- dataset feature support,
- diversity filtering,
- OpenCV face and eye detection,
- sharpness,
- face size and center-position checks.

The final manifest stores `support_score`, `face_quality`, and `final_score` for every selected image.

Current defaults:

- prior/prototype features use the lightweight `basic` backend;
- selection requests `clip` features, then falls back to `basic` if CLIP dependencies or weights are unavailable;
- generation uses a negative prompt against distorted faces, malformed eyes, blurry output, and waxy/plastic skin.

If malformed or waxy faces still appear, tighten selection in `configs/default.yaml`:

```yaml
select:
  min_face_quality: 0.55
  face_quality_weight: 0.6
```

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

- If malformed faces remain, increase `select.min_face_quality` and `select.face_quality_weight`.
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
