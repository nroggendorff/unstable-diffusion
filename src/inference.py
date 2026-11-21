import argparse
import os

import torch
from PIL import Image
from safetensors.torch import load_file

from .encoding import encode_for_sampling
from .io import LORA_PREFIX
from .model import SINGLE_ADAPTER, compile_blocks, decode_latents, load_pipeline
from .sampler import (
    ALL_SEGMENTS,
    NEGATIVE_PROMPT,
    DEFAULT_GUIDANCE,
    anchor_generate,
    to_images,
)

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
def zero_adapter(model, adapter_name: str) -> int:
    suffix = f".lora_B.{adapter_name}.weight"
    count = 0
    for name, param in model.named_parameters():
        if name.endswith(suffix):
            param.zero_()
            count += 1
    return count


def adapter_state(adapter_path: str, source: str) -> dict:
    if os.path.isdir(adapter_path):
        path = os.path.join(adapter_path, f"{source}.safetensors")
    else:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(adapter_path, f"{source}.safetensors")
    return load_file(path)


def load_pipe(adapter_path: str = ADAPTER_BASE_PATH, compile: bool = False):
    pipe = load_pipeline()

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
        pipe.transformer.load_lora_adapter(
            adapter_state(adapter_path, source),
            adapter_name=segment,
            prefix=LORA_PREFIX.rstrip("."),
        )
        if segment not in present:
            if not zero_adapter(pipe.transformer, segment):
                raise RuntimeError(f"Could not zero the {segment} adapter")
            print(
                f"No {segment}.safetensors in {adapter_path}: "
                f"{segment} runs as the base model"
            )

    pipe.transformer.requires_grad_(False)
    pipe.disable_lora()
    if compile:
        print(f"Compiling {compile_blocks(pipe.transformer)} transformer blocks")
    return pipe


def encode_for_pipe(pipe, prompt, negative_prompt=NEGATIVE_PROMPT):
    return encode_for_sampling(prompt, negative_prompt, pipe.text, pipe.device)


def generate(
    pipe,
    prompt,
    seeds,
    use_lora=True,
    trace=None,
    negative_prompt=NEGATIVE_PROMPT,
    **settings,
):
    positive, negative, valid, _ = encode_for_pipe(pipe, prompt, negative_prompt)

    def on_step(index, x):
        if trace is not None and index % 2 == 0:
            trace.append(x[:1].clone())

    return anchor_generate(
        pipe,
        positive,
        negative,
        seeds=seeds,
        use_lora=use_lora,
        valid=valid,
        on_step=on_step,
        **settings,
    )


@torch.no_grad()
def decode_frames(pipe, frames: list[torch.Tensor]) -> list[Image.Image]:
    return [to_images(decode_latents(pipe.vae, frame))[0] for frame in frames]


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
    parser.add_argument("--adapter_path", type=str, default=ADAPTER_BASE_PATH)
    parser.add_argument("--output", "-o", type=str, default="output.png")
    parser.add_argument("--evolution-output", "-e", type=str, default="evolution.png")
    parser.add_argument("--steps", "-s", type=int, default=30)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--guidance", "-g", type=float, default=DEFAULT_GUIDANCE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=1216)
    parser.add_argument("--compile", type=int, default=0)
    args = parser.parse_args()

    print("Loading model...")
    pipe = load_pipe(args.adapter_path, compile=bool(args.compile))

    print(f"Generating: {args.prompt}")
    shared = dict(
        num_inference_steps=args.steps,
        guidance=args.guidance,
        width=args.width,
        height=args.height,
        alpha=0.0,
        sigma=0.0,
    )
    seeds = [args.seed + i for i in range(3)]

    lora_trace: list = []
    base_trace: list = []
    lora = generate(
        pipe, args.prompt, seeds, True, lora_trace, strength=args.strength, **shared
    )
    base = generate(pipe, args.prompt, seeds, False, base_trace, **shared)

    make_grid(lora + base, rows=2, cols=3).save(args.output)
    print(f"Saved to {args.output}")

    evolution = make_two_row_grid(
        decode_frames(pipe, lora_trace), decode_frames(pipe, base_trace)
    )
    evolution.save(args.evolution_output)
    print(f"Evolution saved to {args.evolution_output}")


if __name__ == "__main__":
    main()
