import argparse
import os

import torch
import numpy as np

from diffusers import EulerDiscreteScheduler
from PIL import Image

from .encoding import encode_for_sampling
from .model import SINGLE_ADAPTER, load_pipeline
from .sampler import (
    ALL_SEGMENTS,
    NEGATIVE_PROMPT,
    AdapterSwitch,
    prior_latents,
    step_adapters,
)
from .scheduler import NOISE_LF_STRENGTH

ADAPTER_BASE_PATH = "./creative-lora"


def present_segments(adapter_path: str) -> list[str]:
    if not os.path.isdir(adapter_path):
        return list(ALL_SEGMENTS)
    return [
        segment
        for segment in ALL_SEGMENTS
        if os.path.isfile(os.path.join(adapter_path, f"{segment}.safetensors"))
    ]


@torch.no_grad()
def zero_adapter(unet, adapter_name: str) -> int:
    suffix = f".lora_B.{adapter_name}.weight"
    count = 0
    for name, param in unet.named_parameters():
        if name.endswith(suffix):
            param.zero_()
            count += 1
    return count


def load_pipe(adapter_path: str = ADAPTER_BASE_PATH, base_adapter: str = ""):
    pipe = load_pipeline(base_adapter=base_adapter)

    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)

    single = os.path.isfile(os.path.join(adapter_path, f"{SINGLE_ADAPTER}.safetensors"))
    present = list(ALL_SEGMENTS) if single else present_segments(adapter_path)
    if not present:
        raise FileNotFoundError(f"No segment adapters found in {adapter_path}")
    if single:
        print(
            f"Loading {SINGLE_ADAPTER}.safetensors from {adapter_path} "
            f"as every segment's adapter"
        )

    for segment in ALL_SEGMENTS:
        if single:
            source = SINGLE_ADAPTER
        else:
            source = segment if segment in present else present[0]
        pipe.load_lora_weights(
            adapter_path,
            weight_name=f"{source}.safetensors",
            adapter_name=segment,
        )
        if segment not in present:
            if not zero_adapter(pipe.unet, segment):
                raise RuntimeError(f"Could not zero the {segment} adapter")
            print(
                f"No {segment}.safetensors in {adapter_path}: "
                f"{segment} runs as the base model"
            )

    return pipe


def _encode_for_pipe(pipe, prompt):
    return encode_for_sampling(
        prompt,
        NEGATIVE_PROMPT,
        [pipe.text_encoder, pipe.text_encoder_2],
        [pipe.tokenizer, pipe.tokenizer_2],
        pipe.text_encoder.device,
    )


def _prior(
    pipe,
    generators,
    batch,
    width,
    height,
    num_inference_steps,
    latent_lf,
    prior_strength=NOISE_LF_STRENGTH,
):
    pipe.scheduler.set_timesteps(num_inference_steps, device=pipe.unet.device)
    scale = pipe.vae_scale_factor
    return prior_latents(
        (batch, pipe.unet.config.in_channels, height // scale, width // scale),
        generators,
        pipe.unet.device,
        pipe.unet.dtype,
        init_sigma=float(pipe.scheduler.init_noise_sigma),
        lf=latent_lf,
        strength=prior_strength,
    )


def start_adapters(pipe, use_lora, num_inference_steps, strength) -> AdapterSwitch:
    switch = AdapterSwitch(pipe)
    if use_lora:
        switch.apply(*step_adapters(0, num_inference_steps, strength))
    else:
        pipe.disable_lora()
    return switch


def make_segment_callback(switch, use_lora, num_inference_steps, strength):
    last_step = num_inference_steps - 1

    def callback(pipe, step_index, timestep, callback_kwargs):  # noqa: ARG001
        if use_lora and step_index < last_step:
            switch.apply(*step_adapters(step_index + 1, num_inference_steps, strength))
        return callback_kwargs

    return callback


def _decode_latents(pipe, latents: torch.Tensor) -> Image.Image:
    latents = latents.to(dtype=pipe.vae.dtype)
    with torch.no_grad():
        decoded = pipe.vae.decode(latents / pipe.vae.config.scaling_factor).sample
    decoded = (decoded.float() / 2 + 0.5).clamp(0, 1)
    arr = (decoded[0].cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


def infer_batch(
    pipe,
    prompt,
    use_lora=True,
    num_inference_steps=30,
    guidance_scale=7.0,
    seed=None,
    batch_size=3,
    strength=1.0,
    width=832,
    height=1216,
    latent_lf=1.0,
    prior_strength=NOISE_LF_STRENGTH,
):
    text_emb, text_pooled, neg_emb, neg_pooled = _encode_for_pipe(pipe, prompt)

    text_emb = text_emb.expand(batch_size, -1, -1)
    neg_emb = neg_emb.expand(batch_size, -1, -1)
    text_pooled = text_pooled.expand(batch_size, -1)
    neg_pooled = neg_pooled.expand(batch_size, -1)

    switch = start_adapters(pipe, use_lora, num_inference_steps, strength)

    # pyrefly: ignore [unsupported-operation]
    seeds = [seed + i for i in range(batch_size)]
    generators = [torch.Generator(device="cuda").manual_seed(s) for s in seeds]
    latents = _prior(
        pipe,
        generators,
        batch_size,
        width,
        height,
        num_inference_steps,
        latent_lf,
        prior_strength,
    )

    return pipe(
        prompt_embeds=text_emb,
        pooled_prompt_embeds=text_pooled,
        negative_prompt_embeds=neg_emb,
        negative_pooled_prompt_embeds=neg_pooled,
        width=width,
        height=height,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generators,
        latents=latents,
        callback_on_step_end=make_segment_callback(
            switch, use_lora, num_inference_steps, strength
        ),
        callback_on_step_end_tensor_inputs=["latents"],
    ).images


def infer_with_evolution(
    pipe,
    prompt,
    use_lora=True,
    num_inference_steps=30,
    guidance_scale=7.0,
    seed=None,
    strength=1.0,
    width=832,
    height=1216,
    latent_lf=1.0,
    prior_strength=NOISE_LF_STRENGTH,
):
    text_emb, text_pooled, neg_emb, neg_pooled = _encode_for_pipe(pipe, prompt)

    switch = start_adapters(pipe, use_lora, num_inference_steps, strength)

    captured_latents = []
    segment_cb = make_segment_callback(switch, use_lora, num_inference_steps, strength)

    def callback(p, step_index, timestep, callback_kwargs):
        result = segment_cb(p, step_index, timestep, callback_kwargs)
        if step_index % 2 == 0:
            captured_latents.append(callback_kwargs["latents"][:1].clone())
        return result

    # pyrefly: ignore [bad-argument-type]
    generator = torch.Generator(device="cuda").manual_seed(seed)
    latents = _prior(
        pipe,
        [generator],
        1,
        width,
        height,
        num_inference_steps,
        latent_lf,
        prior_strength,
    )

    result = pipe(
        prompt_embeds=text_emb,
        pooled_prompt_embeds=text_pooled,
        negative_prompt_embeds=neg_emb,
        negative_pooled_prompt_embeds=neg_pooled,
        width=width,
        height=height,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator,
        latents=latents,
        callback_on_step_end=callback,
        callback_on_step_end_tensor_inputs=["latents"],
    )

    final_image = result.images[0]
    evolution_frames = [_decode_latents(pipe, lat) for lat in captured_latents]

    return final_image, evolution_frames


def make_grid(images, rows=2, cols=3):
    w, h = images[0].size
    grid = Image.new("RGB", size=(cols * w, rows * h))
    for i, img in enumerate(images):
        row = i // cols
        col = i % cols
        grid.paste(img, (col * w, row * h))
    return grid


def make_two_row_grid(top: list[Image.Image], bottom: list[Image.Image]) -> Image.Image:
    cols = max(len(top), len(bottom))
    w, h = top[0].size

    def pad_row(frames, target_cols):
        blank = Image.new("RGB", (w, h), color=(0, 0, 0))
        return frames + [blank] * (target_cols - len(frames))

    top_row = pad_row(top, cols)
    bottom_row = pad_row(bottom, cols)

    grid = Image.new("RGB", size=(cols * w, 2 * h))
    for col, img in enumerate(top_row):
        grid.paste(img, (col * w, 0))
    for col, img in enumerate(bottom_row):
        grid.paste(img, (col * w, h))
    return grid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prompt",
        type=str,
        default="A woman with long, wavy pink hair is shown in profile",
    )
    parser.add_argument("--output", "-o", type=str, default="output.png")
    parser.add_argument("--evolution-output", "-e", type=str, default="evolution.png")
    parser.add_argument("--steps", "-s", type=int, default=30)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--guidance", "-g", type=float, default=7.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=1216)
    parser.add_argument("--latent_lf", type=float, default=1.0)
    parser.add_argument("--prior_strength", type=float, default=NOISE_LF_STRENGTH)
    parser.add_argument("--base_adapter", type=str, default="")
    args = parser.parse_args()

    print("Loading model...")
    pipe = load_pipe(base_adapter=args.base_adapter)

    print(f"Generating: {args.prompt}")

    shared = dict(
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        width=args.width,
        height=args.height,
        latent_lf=args.latent_lf,
        prior_strength=args.prior_strength,
    )

    lora_final, lora_frames = infer_with_evolution(
        pipe,
        args.prompt,
        use_lora=True,
        seed=args.seed,
        strength=args.strength,
        **shared,
    )
    base_final, base_frames = infer_with_evolution(
        pipe, args.prompt, use_lora=False, seed=args.seed, **shared
    )
    lora_rest = infer_batch(
        pipe,
        args.prompt,
        use_lora=True,
        seed=args.seed + 1,
        batch_size=2,
        strength=args.strength,
        **shared,
    )
    base_rest = infer_batch(
        pipe, args.prompt, use_lora=False, seed=args.seed + 1, batch_size=2, **shared
    )

    grid = make_grid(
        [lora_final] + lora_rest + [base_final] + base_rest, rows=2, cols=3
    )
    grid.save(args.output)
    print(f"Saved to {args.output}")

    evolution_grid = make_two_row_grid(lora_frames, base_frames)
    evolution_grid.save(args.evolution_output)
    print(f"Evolution saved to {args.evolution_output}")


if __name__ == "__main__":
    main()
