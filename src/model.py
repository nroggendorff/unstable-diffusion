from dataclasses import dataclass
from typing import Any

import torch

from diffusers import (
    AutoencoderKLQwenImage,
    CosmosTransformer3DModel,
    FlowMatchEulerDiscreteScheduler,
)
from diffusers.models import AnimaTextConditioner
from peft import LoraConfig

# pyrefly: ignore [missing-module-attribute]
from transformers import Qwen2Tokenizer, Qwen3Model, T5TokenizerFast

MODEL_ID = "circlestone-labs/Anima-Base-v1.0-Diffusers"
VAE_ID = f"{MODEL_ID}/vae"
DEVICE = "cuda"
DTYPE = torch.bfloat16
NUM_INFERENCE_STEPS = 30
FLOW_SHIFT = 3.0
LATENT_CHANNELS = 16
RECOMPILE_LIMIT = 64

EARLY_SEG = 10
MID_SEG = 10
LATE_SEG = 10

LR = 1e-4
LORA_RANK = 32
LORA_ALPHA = 32
LORA_TARGET_MODULES = ["to_k", "to_q", "to_v", "to_out.0"]

SEGMENT_TIMESTEP_RANGES = {
    "early": (595, 999),
    "mid": (265, 694),
    "late": (1, 364),
}

SINGLE_ADAPTER = "all"
SINGLE_ADAPTER_RANGE = (1, 999)


@dataclass
class TextStack:
    tokenizer: Any
    t5_tokenizer: Any
    encoder: Any
    conditioner: Any

    def to(self, device) -> "TextStack":
        self.encoder.to(device)
        self.conditioner.to(device)
        return self

    @property
    def device(self) -> torch.device:
        return next(self.encoder.parameters()).device


def get_lora_config(rank: int = LORA_RANK, alpha: int = LORA_ALPHA):
    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=LORA_TARGET_MODULES,
        inference_mode=False,
    )


def load_text_stack(device=DEVICE) -> TextStack:
    # pyrefly: ignore [missing-attribute]
    encoder = Qwen3Model.from_pretrained(
        MODEL_ID, subfolder="text_encoder", dtype=DTYPE
    )
    # pyrefly: ignore [missing-attribute]
    conditioner = AnimaTextConditioner.from_pretrained(
        MODEL_ID, subfolder="text_conditioner", torch_dtype=DTYPE
    )
    encoder.eval().requires_grad_(False)
    conditioner.eval().requires_grad_(False)
    return TextStack(
        tokenizer=Qwen2Tokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer"),
        t5_tokenizer=T5TokenizerFast.from_pretrained(
            MODEL_ID, subfolder="t5_tokenizer"
        ),
        encoder=encoder,
        conditioner=conditioner,
    ).to(device)


def load_vae(device=DEVICE) -> Any:
    # pyrefly: ignore [missing-attribute]
    vae: Any = AutoencoderKLQwenImage.from_pretrained(
        MODEL_ID, subfolder="vae", torch_dtype=DTYPE
    )
    vae.eval().requires_grad_(False)
    return vae.to(device)


def load_transformer() -> Any:
    # pyrefly: ignore [missing-attribute]
    return CosmosTransformer3DModel.from_pretrained(
        MODEL_ID, subfolder="transformer", torch_dtype=DTYPE
    )


def load_scheduler() -> Any:
    # pyrefly: ignore [missing-attribute]
    scheduler: Any = FlowMatchEulerDiscreteScheduler.from_pretrained(
        MODEL_ID, subfolder="scheduler"
    )
    shift = float(scheduler.config.shift)
    if shift != FLOW_SHIFT or scheduler.config.use_dynamic_shifting:
        raise RuntimeError(
            f"{MODEL_ID} ships shift {shift} (dynamic "
            f"{scheduler.config.use_dynamic_shifting}); FLOW_SHIFT is {FLOW_SHIFT}"
        )
    return scheduler


def unwrap_transformer(module):
    current = module
    for _ in range(4):
        if hasattr(current, "transformer_blocks"):
            return current
        current = getattr(getattr(current, "base_model", None), "model", None)
        if current is None:
            break
    raise RuntimeError(f"No transformer_blocks under {type(module).__name__}")


def share_processors(blocks) -> None:
    shared: dict = {}
    for block in blocks:
        for name in ("attn1", "attn2"):
            attn = getattr(block, name)
            key = (name, type(attn.processor))
            attn.processor = shared.setdefault(key, attn.processor)


def compile_blocks(module) -> int:
    # pyrefly: ignore [bad-assignment]
    torch._dynamo.config.recompile_limit = max(
        torch._dynamo.config.recompile_limit, RECOMPILE_LIMIT
    )
    blocks = unwrap_transformer(module).transformer_blocks
    share_processors(blocks)
    for block in blocks:
        block.compile(dynamic=False)
    return len(blocks)


def predict_velocity(model, latents, sigma, text_emb, attention_mask=None):
    batch, _, height, width = latents.shape
    padding_mask = latents.new_zeros((1, 1, height, width), dtype=DTYPE)
    if not torch.is_tensor(sigma):
        sigma = torch.tensor([float(sigma)], device=latents.device)
    timestep = sigma.reshape(-1).to(latents.device, DTYPE).expand(batch)
    with torch.autocast("cuda", dtype=DTYPE):
        out = model(
            hidden_states=latents.unsqueeze(2).to(DTYPE),
            timestep=timestep,
            encoder_hidden_states=text_emb.to(DTYPE),
            attention_mask=attention_mask,
            padding_mask=padding_mask,
            return_dict=False,
        )[0]
    return out.squeeze(2)


def _latent_norm(vae, device):
    channels = len(vae.config.latents_mean)
    mean = torch.tensor(vae.config.latents_mean, device=device)
    std = torch.tensor(vae.config.latents_std, device=device)
    return mean.view(1, channels, 1, 1), std.view(1, channels, 1, 1)


def encode_latents(vae, images: torch.Tensor) -> torch.Tensor:
    raw = vae.encode(images.to(vae.device, vae.dtype).unsqueeze(2)).latent_dist.mode()
    mean, std = _latent_norm(vae, raw.device)
    return (raw.squeeze(2).float() - mean) / std


def _checkpointed_decode(vae, z: torch.Tensor) -> torch.Tensor:
    decoder = vae.decoder

    def head(x):
        return decoder.conv_out(decoder.nonlinearity(decoder.norm_out(x)))

    stages = [decoder.conv_in, decoder.mid_block]
    for block in decoder.up_blocks:
        stages.extend(block.resnets)
        if block.upsamplers is not None:
            stages.append(block.upsamplers[0])
    stages.append(head)

    x = vae.post_quant_conv(z)
    for stage in stages:
        x = torch.utils.checkpoint.checkpoint(stage, x, use_reentrant=False)
    # pyrefly: ignore [missing-attribute]
    return x + (x.clamp(-1.0, 1.0) - x).detach()


def decode_latents(
    vae, latents: torch.Tensor, checkpoint: bool = False
) -> torch.Tensor:
    mean, std = _latent_norm(vae, latents.device)
    raw = latents.float() * std + mean
    frames = []
    for row in raw:
        z = row[None, :, None].to(vae.dtype)
        if checkpoint:
            decoded = _checkpointed_decode(vae, z)
        else:
            decoded = vae.decode(z, return_dict=False)[0]
        frames.append(decoded[:, :, 0].float())
    return torch.cat(frames)


@dataclass
class AnimaPipeline:
    transformer: Any
    vae: Any
    text: TextStack

    @property
    def device(self) -> torch.device:
        return next(self.transformer.parameters()).device

    def enable_lora(self):
        self.transformer.enable_lora()

    def disable_lora(self):
        if getattr(self.transformer, "peft_config", None):
            self.transformer.disable_lora()

    def set_adapters(self, names: list[str], weights: list[float]):
        self.transformer.set_adapters(names, weights)


def load_pipeline(device=DEVICE) -> AnimaPipeline:
    transformer = load_transformer().to(device)
    transformer.eval().requires_grad_(False)
    return AnimaPipeline(
        transformer=transformer,
        vae=load_vae(device),
        text=load_text_stack(device),
    )


def load_model(device=DEVICE):
    return {
        "vae": load_vae(device),
        "text": load_text_stack(device),
        "scheduler": load_scheduler(),
    }
