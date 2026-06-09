"""Train Stable Diffusion UNet LoRA and the structured condition encoder."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

import numpy as np
from tqdm import tqdm

from deep_gen.condition_encoder import make_condition_encoder, require_torch
from deep_gen.config import TrainConfig, load_config
from deep_gen.dataset import CelebVHQConditionDataset, ConditionVectorizer
from deep_gen.utils import read_json, set_global_seed, write_json


def _load_prototype_bank(path: str) -> dict[str, np.ndarray]:
    bank = np.load(path, allow_pickle=True)
    return {
        "prototype_names": bank["prototype_names"],
        "prototype_vectors": bank["prototype_vectors"],
    }


def train(config: TrainConfig) -> dict[str, int | str]:
    """Run LoRA fine-tuning with structured condition tokens."""

    torch = require_torch()
    try:
        from accelerate import Accelerator
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
        from peft import LoraConfig
        from safetensors.torch import save_file
        from torch.utils.data import DataLoader
        from transformers import CLIPTextModel, CLIPTokenizer
    except ImportError as error:
        raise RuntimeError("Training requires accelerate, diffusers, peft, safetensors, and transformers") from error

    set_global_seed(config.seed)
    accelerator = Accelerator(
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        mixed_precision=config.mixed_precision,
    )
    priors = read_json(config.prior_dir / "priors.json")
    prototype_bank = _load_prototype_bank(str(config.prior_dir / "prototype_bank.npz"))
    vectorizer = ConditionVectorizer(priors, prototype_bank)
    spec = vectorizer.spec

    tokenizer = CLIPTokenizer.from_pretrained(config.pretrained_model_name_or_path, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(config.pretrained_model_name_or_path, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(config.pretrained_model_name_or_path, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(config.pretrained_model_name_or_path, subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(config.pretrained_model_name_or_path, subfolder="scheduler")
    condition_encoder = make_condition_encoder(spec)

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    unet.add_adapter(
        LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_rank,
            target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        )
    )

    dataset = CelebVHQConditionDataset(
        manifest_path=config.preprocessed_dir / "manifest.jsonl",
        vectorizer=vectorizer,
        image_size=config.image_size,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=config.train_batch_size,
        shuffle=True,
        num_workers=2,
        drop_last=True,
    )
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [param for param in unet.parameters() if param.requires_grad],
                "lr": config.learning_rate,
            },
            {"params": condition_encoder.parameters(), "lr": config.condition_learning_rate},
        ]
    )

    unet, condition_encoder, optimizer, dataloader = accelerator.prepare(
        unet,
        condition_encoder,
        optimizer,
        dataloader,
    )
    vae.to(accelerator.device)
    text_encoder.to(accelerator.device)
    weight_dtype = torch.float16 if config.mixed_precision == "fp16" else torch.float32
    vae.to(dtype=weight_dtype)
    text_encoder.to(dtype=weight_dtype)

    global_step = 0
    while global_step < config.max_train_steps:
        for batch in tqdm(dataloader, desc=f"Epoch {global_step // len(dataloader) + 1}"):
            with accelerator.accumulate(unet):
                pixel_values = batch["pixel_values"].to(accelerator.device, dtype=weight_dtype)
                condition_features = batch["condition_features"].to(accelerator.device, dtype=torch.float32)
                with torch.no_grad():
                    latents = vae.encode(pixel_values).latent_dist.sample() * vae.config.scaling_factor
                    noise = torch.randn_like(latents)
                    timesteps = torch.randint(
                        0,
                        noise_scheduler.config.num_train_timesteps,
                        (latents.shape[0],),
                        device=latents.device,
                    ).long()
                    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                    tokens = tokenizer(
                        batch["prompt"],
                        padding="max_length",
                        truncation=True,
                        max_length=tokenizer.model_max_length,
                        return_tensors="pt",
                    ).input_ids.to(accelerator.device)
                    text_hidden = text_encoder(tokens)[0]
                cond_hidden = condition_encoder(condition_features).to(dtype=text_hidden.dtype)
                encoder_hidden_states = torch.cat([text_hidden, cond_hidden], dim=1)
                model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample
                loss = torch.nn.functional.mse_loss(model_pred.float(), noise.float(), reduction="mean")
                accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if accelerator.sync_gradients:
                global_step += 1
            if global_step >= config.max_train_steps:
                break

    accelerator.wait_for_everyone()
    output_dir = config.output_dir
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
        unwrapped_unet = accelerator.unwrap_model(unet)
        adapter_state = {
            name: param.detach().cpu()
            for name, param in unwrapped_unet.state_dict().items()
            if "lora" in name.lower()
        }
        save_file(adapter_state, output_dir / "adapter_model.safetensors")
        unwrapped_condition_encoder = accelerator.unwrap_model(condition_encoder)
        save_file(unwrapped_condition_encoder.state_dict(), output_dir / "condition_encoder.safetensors")
        write_json(output_dir / "condition_encoder_spec.json", asdict(spec))
        write_json(output_dir / "training_config.json", asdict(config))
        write_json(output_dir / "model_index.json", {"base_model": config.pretrained_model_name_or_path})
        with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
            json.dump({"global_step": global_step}, file, indent=2)
    return {"global_step": global_step, "output_dir": str(output_dir)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--max-train-steps", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config).train
    if args.max_train_steps is not None:
        config = TrainConfig(**{**asdict(config), "max_train_steps": args.max_train_steps})
    print(train(config))


if __name__ == "__main__":
    main()
