"""Generate deterministic candidate images from a trained conditional LoRA."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from deep_gen.condition_encoder import ConditionEncoderSpec, make_condition_encoder, require_torch
from deep_gen.config import GenerateConfig, load_config
from deep_gen.dataset import ConditionVectorizer, prompt_from_condition
from deep_gen.priors import sample_condition
from deep_gen.utils import read_json, set_global_seed, write_jsonl


def _distributed_info(torch: Any) -> tuple[int, int, int, bool]:
    """Initialize torchrun distributed state when WORLD_SIZE is greater than one."""

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed and not torch.distributed.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend=backend)
    return rank, local_rank, world_size, distributed


def _barrier(torch: Any, distributed: bool) -> None:
    if distributed:
        torch.distributed.barrier()


def _cleanup_distributed(torch: Any, distributed: bool) -> None:
    if distributed and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def _load_prototype_bank(path: Path) -> dict[str, np.ndarray]:
    bank = np.load(path, allow_pickle=True)
    return {
        "prototype_names": bank["prototype_names"],
        "prototype_vectors": bank["prototype_vectors"],
    }


def _load_condition_encoder(path: Path, spec_path: Path) -> object:
    torch = require_torch()
    from safetensors.torch import load_file

    spec = ConditionEncoderSpec(**read_json(spec_path))
    model = make_condition_encoder(spec)
    model.load_state_dict(load_file(path))
    return model


def _load_lora_state(unet: object, checkpoint_dir: Path) -> None:
    from peft import LoraConfig
    from safetensors.torch import load_file

    rank = int(read_json(checkpoint_dir / "training_config.json").get("lora_rank", 16))
    unet.add_adapter(
        LoraConfig(
            r=rank,
            lora_alpha=rank,
            target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        )
    )
    state = load_file(checkpoint_dir / "adapter_model.safetensors")
    missing, unexpected = unet.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected LoRA keys while loading: {unexpected[:5]}")
    if not missing:
        return


def _pil_from_latents(vae: object, latents: object) -> list[Image.Image]:
    torch = require_torch()
    latents = latents / vae.config.scaling_factor
    with torch.no_grad():
        images = vae.decode(latents).sample
    images = (images / 2 + 0.5).clamp(0, 1)
    images = images.detach().cpu().permute(0, 2, 3, 1).numpy()
    return [Image.fromarray((image * 255).round().astype("uint8")) for image in images]


def _sample_conditions_for_indices(
    priors: dict[str, Any],
    seed: int,
    num_images: int,
    indices: set[int],
) -> dict[int, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    conditions: dict[int, dict[str, Any]] = {}
    for index in range(num_images):
        condition = sample_condition(priors, rng)
        if index in indices:
            conditions[index] = condition
    return conditions


def _merge_rank_manifests(output_dir: Path, world_size: int) -> int:
    rows = []
    for rank in range(world_size):
        rows.extend(read_jsonl(output_dir / f"manifest_rank{rank}.jsonl"))
    rows.sort(key=lambda row: int(row["index"]))
    write_jsonl(output_dir / "manifest.jsonl", rows)
    return len(rows)


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def generate(config: GenerateConfig) -> dict[str, int | str]:
    """Generate candidate images and write a manifest."""

    torch = require_torch()
    try:
        from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer
    except ImportError as error:
        raise RuntimeError("Generation requires diffusers and transformers") from error

    rank, local_rank, world_size, distributed = _distributed_info(torch)
    try:
        set_global_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        priors = read_json(config.prior_dir / "priors.json")
        prototype_bank = _load_prototype_bank(config.prior_dir / "prototype_bank.npz")
        vectorizer = ConditionVectorizer(priors, prototype_bank)
        condition_encoder = _load_condition_encoder(
            config.checkpoint_dir / "condition_encoder.safetensors",
            config.checkpoint_dir / "condition_encoder_spec.json",
        ).to(device)
        condition_encoder.eval()

        tokenizer = CLIPTokenizer.from_pretrained(
            config.pretrained_model_name_or_path,
            subfolder="tokenizer",
        )
        text_encoder = CLIPTextModel.from_pretrained(
            config.pretrained_model_name_or_path,
            subfolder="text_encoder",
            torch_dtype=dtype,
        ).to(device)
        vae = AutoencoderKL.from_pretrained(
            config.pretrained_model_name_or_path,
            subfolder="vae",
            torch_dtype=dtype,
        ).to(device)
        unet = UNet2DConditionModel.from_pretrained(
            config.pretrained_model_name_or_path,
            subfolder="unet",
            torch_dtype=dtype,
        ).to(device)
        _load_lora_state(unet, config.checkpoint_dir)
        scheduler = DPMSolverMultistepScheduler.from_pretrained(
            config.pretrained_model_name_or_path,
            subfolder="scheduler",
        )
        text_encoder.eval()
        vae.eval()
        unet.eval()
        condition_encoder.to(dtype=torch.float32)

        image_dir = config.output_dir / "images"
        if rank == 0:
            if image_dir.exists():
                shutil.rmtree(image_dir)
            image_dir.mkdir(parents=True, exist_ok=True)
        _barrier(torch, distributed)

        local_indices = list(range(rank, config.num_images, world_size))
        local_index_set = set(local_indices)
        conditions_by_index = _sample_conditions_for_indices(
            priors,
            config.seed,
            config.num_images,
            local_index_set,
        )
        rows: list[dict] = []

        for start in range(0, len(local_indices), config.batch_size):
            batch_indices = local_indices[start : start + config.batch_size]
            conditions = [conditions_by_index[index] for index in batch_indices]
            prompts = [prompt_from_condition(condition) for condition in conditions]
            condition_vectors = np.stack(
                [vectorizer.from_sampled_condition(condition) for condition in conditions],
                axis=0,
            )
            tokens = tokenizer(
                prompts,
                padding="max_length",
                truncation=True,
                max_length=tokenizer.model_max_length,
                return_tensors="pt",
            ).input_ids.to(device)
            uncond_tokens = tokenizer(
                [config.negative_prompt] * len(batch_indices),
                padding="max_length",
                truncation=True,
                max_length=tokenizer.model_max_length,
                return_tensors="pt",
            ).input_ids.to(device)
            with torch.no_grad():
                text_hidden = text_encoder(tokens)[0]
                uncond_hidden = text_encoder(uncond_tokens)[0]
                condition_tensor = torch.from_numpy(condition_vectors).to(
                    device=device,
                    dtype=torch.float32,
                )
                cond_tokens = condition_encoder(condition_tensor).to(dtype=text_hidden.dtype)
                zeros = torch.zeros_like(cond_tokens)
                prompt_embeds = torch.cat([text_hidden, cond_tokens], dim=1)
                uncond_embeds = torch.cat([uncond_hidden, zeros], dim=1)

            seeds = [config.seed + index for index in batch_indices]
            latents = []
            for seed in seeds:
                generator = torch.Generator(device=device).manual_seed(seed)
                latents.append(
                    torch.randn(
                        (
                            1,
                            unet.config.in_channels,
                            config.image_size // 8,
                            config.image_size // 8,
                        ),
                        generator=generator,
                        device=device,
                        dtype=dtype,
                    )
                )
            latents_tensor = torch.cat(latents, dim=0) * scheduler.init_noise_sigma
            scheduler.set_timesteps(config.num_inference_steps, device=device)
            with torch.no_grad():
                for timestep in scheduler.timesteps:
                    latent_model_input = torch.cat([latents_tensor] * 2)
                    latent_model_input = scheduler.scale_model_input(latent_model_input, timestep)
                    hidden = torch.cat([uncond_embeds, prompt_embeds], dim=0)
                    noise_pred = unet(latent_model_input, timestep, encoder_hidden_states=hidden).sample
                    noise_uncond, noise_text = noise_pred.chunk(2)
                    noise_pred = noise_uncond + config.guidance_scale * (noise_text - noise_uncond)
                    latents_tensor = scheduler.step(noise_pred, timestep, latents_tensor).prev_sample
                images = _pil_from_latents(vae, latents_tensor)

            for offset, image in enumerate(images):
                index = batch_indices[offset]
                path = image_dir / f"{index:06d}.png"
                image.save(path)
                rows.append(
                    {
                        "index": index,
                        "seed": seeds[offset],
                        "image_path": str(path),
                        "prompt": prompts[offset],
                        "condition": conditions[offset],
                    }
                )

        rank_manifest = config.output_dir / f"manifest_rank{rank}.jsonl"
        write_jsonl(rank_manifest, rows)
        _barrier(torch, distributed)
        total_rows = len(rows)
        if rank == 0:
            total_rows = _merge_rank_manifests(config.output_dir, world_size)
        _barrier(torch, distributed)
        return {
            "rank": rank,
            "world_size": world_size,
            "local_images": len(rows),
            "num_images": total_rows if rank == 0 else config.num_images,
            "output_dir": str(config.output_dir),
        }
    finally:
        _cleanup_distributed(torch, distributed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--num-images", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config).generate
    if args.num_images is not None:
        config = GenerateConfig(**{**asdict(config), "num_images": args.num_images})
    print(generate(config))


if __name__ == "__main__":
    main()
