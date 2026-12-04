import re

import torch

from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    StableDiffusionXLPipeline,
    UNet2DConditionModel,
)
from peft import LoraConfig
from safetensors.torch import load_file

MODEL_ID = "glides/illustriousxl"
VAE_ID = "madebyollin/sdxl-vae-fp16-fix"
DEVICE = "cuda"
NUM_INFERENCE_STEPS = 30

EARLY_SEG = 10
MID_SEG = 10
LATE_SEG = 10

LR = 1e-4
LORA_RANK = 32
LORA_ALPHA = 32
LORA_TARGET_MODULES = ["to_k", "to_q", "to_v", "to_out.0"]
LORA_TARGETS = {
    "all": LORA_TARGET_MODULES,
    "down_mid": r"(down_blocks\.\d+|mid_block)\.attentions\.\d+\..*\.("
    + "|".join(map(re.escape, LORA_TARGET_MODULES))
    + ")",
}

SEGMENT_TIMESTEP_RANGES = {
    "early": (595, 999),
    "mid": (265, 694),
    "late": (1, 364),
}

SINGLE_ADAPTER = "all"
SINGLE_ADAPTER_RANGE = (1, 999)

RECOMPILE_LIMIT = 256
ACCUMULATED_RECOMPILE_LIMIT = 4096


def compile_blocks(unet) -> int:
    from diffusers.models.attention import BasicTransformerBlock
    from diffusers.models.resnet import ResnetBlock2D

    dynamo = torch._dynamo.config
    # pyrefly: ignore [bad-assignment]
    dynamo.skip_nnmodule_hook_guards = False
    # pyrefly: ignore [bad-assignment]
    dynamo.recompile_limit = max(dynamo.recompile_limit, RECOMPILE_LIMIT)
    # pyrefly: ignore [bad-assignment]
    dynamo.accumulated_recompile_limit = max(
        dynamo.accumulated_recompile_limit, ACCUMULATED_RECOMPILE_LIMIT
    )
    blocks = [
        module
        for module in unet.modules()
        if isinstance(module, (BasicTransformerBlock, ResnetBlock2D))
    ]
    for block in blocks:
        block.compile(dynamic=None)
    return len(blocks)


def keep_lora_input_dtype(model) -> int:
    from peft.tuners.tuners_utils import BaseTunerLayer

    layers = [m for m in model.modules() if isinstance(m, BaseTunerLayer)]
    for layer in layers:
        # pyrefly: ignore [missing-attribute]
        layer.cast_input_dtype_enabled = False
    return len(layers)


def get_lora_config(
    rank: int = LORA_RANK, alpha: int = LORA_ALPHA, targets: str = "all"
):
    if targets not in LORA_TARGETS:
        raise ValueError(
            f"lora targets must be one of {sorted(LORA_TARGETS)}, not {targets!r}"
        )
    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=LORA_TARGETS[targets],
        inference_mode=False,
    )


def load_vae(device=DEVICE):
    # pyrefly: ignore [missing-attribute]
    vae = AutoencoderKL.from_pretrained(VAE_ID, torch_dtype=torch.float16).to(device)
    vae.enable_slicing()
    return vae


@torch.no_grad()
def fuse_lora(unet, path: str) -> int:
    state = load_file(path)
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, value in state.items():
        name = key.removeprefix("unet.")
        for part in ("lora_A", "lora_B"):
            suffix = f".{part}.weight"
            if name.endswith(suffix):
                pairs.setdefault(name.removesuffix(suffix), {})[part] = value
                break
        else:
            raise ValueError(f"{path} holds a key that is not a LoRA weight: {key}")
    modules = dict(unet.named_modules())
    for name, pair in pairs.items():
        if set(pair) != {"lora_A", "lora_B"}:
            raise ValueError(f"{path} has only {sorted(pair)} for {name}")
        if name not in modules:
            raise ValueError(f"{path} names {name}, which the UNet does not have")
        weight = modules[name].weight
        delta = pair["lora_B"].to(weight.device, torch.float32) @ pair["lora_A"].to(
            weight.device, torch.float32
        )
        weight.copy_((weight.float() + delta).to(weight.dtype))
    return len(pairs)


def load_unet(base_adapter: str = ""):
    # pyrefly: ignore [missing-attribute]
    unet = UNet2DConditionModel.from_pretrained(
        MODEL_ID, subfolder="unet", torch_dtype=torch.float16
    )
    if base_adapter:
        print(f"Fused {fuse_lora(unet, base_adapter)} modules of {base_adapter}")
    return unet


def load_pipeline(device=DEVICE, base_adapter: str = ""):
    # pyrefly: ignore [missing-attribute]
    pipe = StableDiffusionXLPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        add_watermarker=False,
    ).to(device)
    if base_adapter:
        print(f"Fused {fuse_lora(pipe.unet, base_adapter)} modules of {base_adapter}")

    pipe.vae = load_vae(device)
    return pipe


def load_model(base_adapter: str = ""):
    pipe = load_pipeline(base_adapter=base_adapter)

    text_encoders = [
        pipe.text_encoder.to(dtype=torch.float16),
        pipe.text_encoder_2.to(dtype=torch.float16),
    ]
    tokenizers = [pipe.tokenizer, pipe.tokenizer_2]

    scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    # pyrefly: ignore [missing-attribute]
    scheduler.set_timesteps(NUM_INFERENCE_STEPS)

    return {
        "pipe": pipe,
        "vae": pipe.vae,
        "text_encoders": text_encoders,
        "tokenizers": tokenizers,
        "scheduler": scheduler,
        "zero_uncond": bool(getattr(pipe.config, "force_zeros_for_empty_prompt", True)),
    }
