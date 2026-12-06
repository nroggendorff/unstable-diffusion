import argparse
import contextlib
import functools
import json
import os
import random
import time

import torch
import torch.nn.functional as F
from datasets import load_dataset
from diffusers import EulerDiscreteScheduler
from tqdm import tqdm

from .chain import (
    ChainGuide,
    ChainRepel,
    install_repel,
    lora_parameters,
    Teacher,
    rollout_chain,
    sample_grad_window,
    save_chain_lora,
)
from .config import default_output_dir
from .dataset import DATASET_ID
from .encoding import encode_for_sampling_masked, subset_caption
from .features import VGG_BLOCKS, StyleStats, standardize
from .inference import ADAPTER_BASE_PATH, load_pipe
from .io import load_optim, prune_optim, save_optim
from .model import (
    DEVICE,
    LORA_RANK,
    NUM_INFERENCE_STEPS,
    compile_blocks,
    get_lora_config,
    keep_lora_input_dtype,
    load_pipeline,
)
from .sampler import (
    ALL_SEGMENTS,
    COND_HI,
    COND_LO,
    NEGATIVE_PROMPT,
    adapter_weights,
    anchor_plan,
    cond_noise_plan,
    lied_timestep,
    pg_embedder,
    prior_latents,
)
from .scheduler import NOISE_LF_STRENGTH
from .scorer import ImageScorer

REFERENCE_ADAPTERS = [f"{segment}_ref" for segment in ALL_SEGMENTS]

BUCKETS = [(1024, 1024), (1152, 896), (896, 1152), (1216, 832), (832, 1216)]

LAION_QUALITY_FLOOR = 5.0

PRESETS = [
    dict(
        guidance=6.0,
        alpha=0.0,
        sigma=0.0,
        cutover=0.8,
        sigma_cutover=0.8,
        strength=1.0,
        latent_lf=1.0,
        offset=0.0,
        gamma=1.0,
    ),
    dict(
        guidance=7.0,
        alpha=0.4,
        sigma=0.2,
        cutover=0.8,
        sigma_cutover=0.8,
        strength=0.8,
        latent_lf=1.0,
        offset=0.0,
        gamma=1.0,
    ),
    dict(
        guidance=5.0,
        alpha=0.2,
        sigma=0.2,
        cutover=0.4,
        sigma_cutover=0.8,
        strength=1.0,
        latent_lf=1.0,
        offset=0.0,
        gamma=1.0,
    ),
]

SUBJECTS = [
    "an old fisherman",
    "a robot tending a garden",
    "a sleeping dragon",
    "a bowl of ramen",
    "a crowded train platform",
    "two foxes",
    "a mountain shrine",
    "a girl playing the violin",
    "a pirate captain",
    "an astronaut",
    "a street food vendor",
    "a wolf",
    "a tea house",
    "a whale swimming through clouds",
    "a samurai",
    "a bakery window",
    "a grandmother and her grandson",
    "a group of students",
    "a black cat on a fence",
    "an abandoned amusement park",
    "a chef in a busy kitchen",
    "a knight on horseback",
    "a still life of fruit and a vase",
    "a boy flying a kite",
]

SETTINGS = [
    "",
    "",
    "at sunset",
    "in the rain",
    "under the sea",
    "in a neon city at night",
    "in a desert",
    "in a misty forest",
    "inside a library",
    "during a summer festival",
    "in deep winter",
    "in outer space",
]

STYLES = [
    "",
    "",
    "",
    "watercolor",
    "ink sketch",
    "oil painting",
    "pixel art",
    "flat colors",
    "monochrome manga panel with screentone",
    "cel shading",
    "pastel colors",
    "charcoal drawing",
    "ukiyo-e woodblock print",
    "children's book illustration",
    "dramatic chiaroscuro lighting",
    "thick impasto brushstrokes",
]


def random_settings(rng: random.Random) -> dict:
    return dict(
        guidance=rng.uniform(4.0, 8.0),
        alpha=rng.choice([0.0, 0.2, 0.4]),
        sigma=rng.uniform(0.0, 0.3),
        cutover=rng.uniform(0.4, 0.85),
        sigma_cutover=rng.uniform(0.7, 0.9),
        strength=rng.uniform(0.6, 1.2),
        latent_lf=rng.uniform(0.6, 1.3),
        offset=0.0 if rng.random() < 0.7 else rng.uniform(-0.1, 0.1),
        gamma=1.0 if rng.random() < 0.7 else rng.uniform(0.7, 1.5),
    )


APP_DEFAULTS = dict(
    cond_sigma=0.0,
    pg_strength=0.0,
    pg_space="latent",
    tr_delta=0.0,
    negative=False,
)


def app_settings(rng: random.Random) -> dict:
    semantic = rng.random() < 0.6
    pg_max = 1.0 if semantic else 0.5
    return dict(
        guidance=rng.uniform(3.0, 8.0),
        alpha=rng.uniform(0.0, 0.5),
        sigma=rng.uniform(0.0, 0.4),
        cutover=rng.uniform(0.3, 0.85),
        sigma_cutover=rng.uniform(0.65, 0.9),
        strength=rng.uniform(0.6, 1.3),
        latent_lf=rng.uniform(0.6, 1.4),
        offset=0.0 if rng.random() < 0.5 else rng.uniform(-0.1, 0.1),
        gamma=1.0 if rng.random() < 0.5 else rng.uniform(0.7, 1.5),
        cond_sigma=0.0 if rng.random() < 0.5 else rng.uniform(0.0, 0.5),
        pg_strength=0.0 if rng.random() < 0.25 else rng.uniform(0.0, pg_max),
        pg_space="semantic" if semantic else "latent",
        tr_delta=0.0 if rng.random() < 0.25 else rng.uniform(0.0, 30.0),
        negative=rng.random() < 0.5,
    )


SPACE_DEFAULTS = dict(
    guidance=3.5,
    alpha=0.4,
    sigma=0.2,
    cutover=0.4,
    sigma_cutover=0.8,
    strength=1.0,
    latent_lf=1.0,
    offset=0.0,
    gamma=1.0,
    cond_sigma=0.0,
    pg_strength=0.5,
    pg_space="semantic",
    tr_delta=10.0,
    negative=True,
)

SPACE_PRESETS = {
    "plain bagel": {
        **SPACE_DEFAULTS,
        "alpha": 0.0,
        "sigma": 0.0,
        "pg_strength": 0.0,
        "tr_delta": 0.0,
    },
    "everything bagel": {**SPACE_DEFAULTS, "strength": 0.3},
    "sane": dict(SPACE_DEFAULTS),
    "sensitive film": {**SPACE_DEFAULTS, "gamma": 0.6},
    "pop album cover": {**SPACE_DEFAULTS, "latent_lf": 1.5},
    "hyperpop album cover": {
        **SPACE_DEFAULTS,
        "sigma": 0.5,
        "sigma_cutover": 0.7,
        "pg_strength": 1.2,
        "tr_delta": 28.0,
    },
}


def near(rng: random.Random, centre: float, sd: float, lo: float, hi: float) -> float:
    for _ in range(64):
        value = rng.gauss(centre, sd)
        if lo <= value <= hi:
            return value
    return min(max(centre, lo), hi)


def space_settings(rng: random.Random) -> dict:
    semantic = rng.random() < 0.85
    return dict(
        guidance=near(rng, 3.5, 0.6, 2.5, 5.5),
        alpha=near(rng, 0.4, 0.06, 0.25, 0.5),
        sigma=near(rng, 0.2, 0.06, 0.05, 0.35),
        cutover=near(rng, 0.4, 0.06, 0.3, 0.55),
        sigma_cutover=near(rng, 0.8, 0.04, 0.7, 0.9),
        strength=near(rng, 1.0, 0.1, 0.75, 1.25),
        latent_lf=near(rng, 1.0, 0.1, 0.75, 1.25),
        offset=0.0 if rng.random() < 0.8 else near(rng, 0.0, 0.03, -0.08, 0.08),
        gamma=1.0 if rng.random() < 0.8 else near(rng, 1.0, 0.08, 0.85, 1.2),
        cond_sigma=0.0 if rng.random() < 0.8 else near(rng, 0.0, 0.1, 0.0, 0.3),
        pg_strength=(
            near(rng, 0.5, 0.12, 0.2, 0.8)
            if semantic
            else near(rng, 0.2, 0.08, 0.05, 0.35)
        ),
        pg_space="semantic" if semantic else "latent",
        tr_delta=near(rng, 10.0, 3.0, 4.0, 18.0),
        negative=rng.random() < 0.85,
    )


def draw_settings(rng: random.Random, preset_prob: float, mode: str = "rl") -> dict:
    if mode == "presets":
        name = rng.choice(sorted(SPACE_PRESETS))
        return {**SPACE_PRESETS[name], "preset": name}
    if rng.random() < preset_prob:
        return {**APP_DEFAULTS, **rng.choice(PRESETS)}
    if mode == "app":
        return app_settings(rng)
    if mode == "space":
        return space_settings(rng)
    return {**APP_DEFAULTS, **random_settings(rng)}


def composed_prompt(rng: random.Random) -> str:
    subject = rng.choice(SUBJECTS)
    setting = rng.choice(SETTINGS)
    style = rng.choice(STYLES)
    text = f"{subject} {setting}".strip()
    return f"{text}, {style}" if style else text


def caption_stream(seed: int, subset_prob: float, subset_min: float):
    rng = random.Random(seed)
    epoch = 0
    while True:
        dataset = load_dataset(
            DATASET_ID, split="train", streaming=True, columns=["text"]
        ).shuffle(seed=seed + epoch, buffer_size=1024)
        for row in dataset:
            text = row.get("text")
            if not text:
                continue
            if rng.random() < subset_prob:
                text = subset_caption(text, rng, subset_min)
            yield text
        epoch += 1


def floor_penalty(value: torch.Tensor, floor: float, temperature: float):
    temperature = max(temperature, 1e-6)
    return F.softplus((floor - value) / temperature) * temperature


def ceiling_penalty(value: torch.Tensor, ceiling: float, temperature: float):
    return floor_penalty(-value, -ceiling, temperature)


def fit_style_frame(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    raw = raw.float()
    return raw.mean(0), raw.std(0)


def style_gap(
    policy: torch.Tensor,
    reference: torch.Tensor,
    centre: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    a = standardize(policy, centre, scale, VGG_BLOCKS)
    b = standardize(reference, centre, scale, VGG_BLOCKS)
    return ((a - b).square().sum(-1) + 1e-8).sqrt()


def style_frame_path(path: str) -> str:
    return path if path.endswith(".pt") else os.path.join(path, "eval", "features.pt")


def load_style_frame(path: str) -> tuple[torch.Tensor, torch.Tensor]:
    data = torch.load(style_frame_path(path), map_location="cpu", weights_only=False)
    style = data["spaces"]["style"]
    return fit_style_frame(
        torch.cat([style["basin"].float()] + [f.float() for f in style["base"]])
    )


def unit_range(pixels: torch.Tensor) -> torch.Tensor:
    return (pixels + 1.0) / 2.0


def term_latent_grads(terms: dict, latents: torch.Tensor) -> dict:
    norms: dict[str, float | None] = {}
    for name, value in terms.items():
        if not value.requires_grad:
            continue
        (grad,) = torch.autograd.grad(
            value.mean(), latents, retain_graph=True, allow_unused=True
        )
        norms[name] = None if grad is None else float(grad.norm())
    return norms


def scaled_bucket(bucket: tuple[int, int], scale: float) -> tuple[int, int]:
    width, height = (max(256, int(round(side * scale / 32)) * 32) for side in bucket)
    return width, height


def adapter_exposure(grad_steps: set, strength: float, steps: int) -> list[float]:
    totals = [0.0] * len(ALL_SEGMENTS)
    for index in grad_steps:
        if index == steps - 1:
            continue
        for segment, weight in enumerate(adapter_weights(index, strength)):
            totals[segment] += weight
    return totals


RESUME_SEED_STRIDE = 7919
OPTIM_NAME = "rl"


def parse_steps(text: str) -> set[int]:
    return {int(part) for part in text.split(",") if part.strip()}


@torch.no_grad()
def group_norm(tensors: list) -> float | None:
    present = [t for t in tensors if t is not None]
    if not present:
        return None
    return float(torch.stack(torch._foreach_norm(present)).norm())


@torch.no_grad()
def clip_by_exposure(groups: dict, exposure: dict, clip: float) -> tuple[dict, dict]:
    before, after = {}, {}
    for segment, params in groups.items():
        grads = [param.grad for param in params if param.grad is not None]
        norm = group_norm(grads)
        before[segment] = after[segment] = norm
        if norm is None or clip <= 0.0:
            continue
        limit = clip * exposure.get(segment, 0.0)
        if norm > limit:
            torch._foreach_mul_(grads, limit / norm)
            after[segment] = limit
    return before, after


def decode_pixels(vae, latents: torch.Tensor) -> torch.Tensor:
    decoded = vae.decode(latents.to(dtype=vae.dtype) / vae.config.scaling_factor)
    decoded = decoded.sample.float()
    return decoded + (decoded.clamp(-1.0, 1.0) - decoded).detach()


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter_path", type=str, default=ADAPTER_BASE_PATH)
    parser.add_argument("--fresh", type=int, default=0)
    parser.add_argument("--base_adapter", type=str, default="")
    parser.add_argument("--prior_strength", type=float, default=NOISE_LF_STRENGTH)
    parser.add_argument("--resume_dir", type=str, default="")
    parser.add_argument("--resume_step", type=int, default=0)
    parser.add_argument("--lora_rank", type=int, default=LORA_RANK)
    parser.add_argument("--output_dir", type=str, default=default_output_dir())
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grad_clip_norm", type=float, default=1.0)
    parser.add_argument("--grad_window", type=int, default=10)
    parser.add_argument("--grad_target_rms", type=float, default=0.0)
    parser.add_argument("--num_inference_steps", type=int, default=NUM_INFERENCE_STEPS)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--preset_prob", type=float, default=0.5)
    parser.add_argument(
        "--settings", choices=["rl", "app", "space", "presets"], default="rl"
    )
    parser.add_argument("--candidates", type=int, default=1)
    parser.add_argument("--compile", type=int, default=0)
    parser.add_argument("--encoders_cpu", type=int, default=0)
    parser.add_argument("--dataset_prompt_prob", type=float, default=0.5)
    parser.add_argument("--caption_subset_prob", type=float, default=0.5)
    parser.add_argument("--caption_subset_min", type=float, default=0.15)
    parser.add_argument(
        "--scorer", type=str, default="laion", choices=["laion", "waifu"]
    )
    parser.add_argument("--scorer_views", type=int, default=3)
    parser.add_argument("--quality_floor", type=float, default=None)
    parser.add_argument("--quality_floor_pct", type=float, default=25.0)
    parser.add_argument("--quality_temp", type=float, default=0.25)
    parser.add_argument("--adherence_weight", type=float, default=15.0)
    parser.add_argument("--adherence_floor", type=float, default=None)
    parser.add_argument("--adherence_floor_pct", type=float, default=30.0)
    parser.add_argument("--adherence_temp", type=float, default=0.02)
    parser.add_argument("--tether_weight", type=float, default=10.0)
    parser.add_argument("--tether_floor", type=float, default=0.85)
    parser.add_argument("--tether_temp", type=float, default=0.02)
    parser.add_argument("--tether_negative", type=int, default=1)
    parser.add_argument("--distill_weight", type=float, default=0.0)
    parser.add_argument("--style_tether_weight", type=float, default=0.0)
    parser.add_argument("--style_tether_tolerance", type=float, default=1.0)
    parser.add_argument("--style_tether_pct", type=float, default=None)
    parser.add_argument("--style_tether_temp", type=float, default=0.1)
    parser.add_argument("--style_reference", choices=["own", "tether"], default="own")
    parser.add_argument("--style_frame", type=str, default="")
    parser.add_argument("--term_grads", type=int, default=0)
    parser.add_argument("--calibration_steps", type=int, default=8)
    parser.add_argument("--unet_checkpoint", type=int, default=1)
    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--save_steps", type=str, default="")
    args = parser.parse_args()
    if bool(args.resume_dir) != bool(args.resume_step):
        parser.error("--resume_dir and --resume_step go together")
    if args.resume_dir and args.fresh:
        parser.error(
            "--resume_dir needs --adapter_path as the tether reference, not --fresh"
        )
    if not 0 <= args.resume_step < args.steps:
        parser.error("--resume_step must be below --steps")
    if args.candidates < 1 or args.batch % args.candidates:
        parser.error("--candidates must divide --batch")
    if args.settings != "rl" and args.candidates != args.batch:
        parser.error(
            "the app's repulsion knobs act on the whole batch, so --settings "
            f"{args.settings} needs --candidates equal to --batch"
        )
    style_calibrates = not args.style_frame or args.style_tether_pct is not None
    if (
        args.style_tether_weight > 0.0
        and style_calibrates
        and args.calibration_steps * args.batch < 2
    ):
        parser.error(
            "without --style_frame, or with --style_tether_pct, the style tether "
            "calibrates on at least two samples (--calibration_steps x --batch)"
        )
    return args


class ParkedEncoders:
    def __init__(self, encoders, device):
        self.device = device
        self.tensors = []
        for encoder in encoders:
            for tensor in [*encoder.parameters(), *encoder.buffers()]:
                host = tensor.data.to("cpu")
                self.tensors.append((tensor, host))
                tensor.data = host
        torch.cuda.empty_cache()

    @contextlib.contextmanager
    def on_device(self):
        for tensor, host in self.tensors:
            tensor.data = host.to(self.device)
        try:
            yield
        finally:
            for tensor, host in self.tensors:
                tensor.data = host


class QualityRL:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        stream_seed = args.seed + RESUME_SEED_STRIDE * args.resume_step
        self.rng = random.Random(stream_seed)
        self.captions = caption_stream(
            stream_seed, args.caption_subset_prob, args.caption_subset_min
        )
        self.style_frame: tuple[torch.Tensor, torch.Tensor] | None = None
        if args.style_tether_weight > 0.0 and args.style_frame:
            centre, scale = load_style_frame(args.style_frame)
            self.style_frame = (centre.to(DEVICE), scale.to(DEVICE))
        self.style_tolerance = args.style_tether_tolerance

        if args.fresh:
            pipe = load_pipeline(base_adapter=args.base_adapter)
            pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
            for segment in ALL_SEGMENTS:
                pipe.unet.add_adapter(
                    get_lora_config(args.lora_rank, args.lora_rank),
                    adapter_name=segment,
                )
            self.reference_adapters = None
            print(
                f"Fresh rank-{args.lora_rank} adapters; "
                "the tether reference is the base model"
            )
        else:
            pipe = load_pipe(
                args.resume_dir or args.adapter_path, base_adapter=args.base_adapter
            )
            self.reference_adapters = REFERENCE_ADAPTERS
            if (
                args.tether_weight > 0.0
                or args.distill_weight > 0.0
                or args.style_tether_weight > 0.0
            ):
                for segment, name in zip(ALL_SEGMENTS, REFERENCE_ADAPTERS):
                    pipe.load_lora_weights(
                        args.adapter_path,
                        weight_name=f"{segment}.safetensors",
                        adapter_name=name,
                    )
        pipe.set_progress_bar_config(disable=True)
        pipe.unet.requires_grad_(False)
        pipe.vae.requires_grad_(False)
        self.params = lora_parameters(pipe.unet)
        keep_lora_input_dtype(pipe.unet)
        print(f"Trainable LoRA tensors: {len(self.params)}")

        def segment_params(segment: str, kinds=("lora_A", "lora_B")):
            return [
                param
                for name, param in pipe.unet.named_parameters()
                if any(f".{kind}.{segment}.weight" in name for kind in kinds)
            ]

        self.groups = {segment: segment_params(segment) for segment in ALL_SEGMENTS}
        self.b_groups = {
            segment: segment_params(segment, ("lora_B",)) for segment in ALL_SEGMENTS
        }
        self.log_path = ""

        if args.unet_checkpoint:
            pipe.unet.enable_gradient_checkpointing()
            pipe.vae.enable_gradient_checkpointing()
        if args.settings != "rl":
            install_repel(pipe.unet)
        if args.compile:
            print(f"Compiled {compile_blocks(pipe.unet)} UNet blocks")

        scheduler = pipe.scheduler
        scheduler.set_timesteps(args.num_inference_steps, device=DEVICE)
        self.sigmas = scheduler.sigmas.to(device=DEVICE, dtype=torch.float32)
        self.init_sigma = float(scheduler.init_noise_sigma)
        self.timesteps = scheduler.timesteps.to(DEVICE)

        self.pipe = pipe
        self.encoders = [pipe.text_encoder, pipe.text_encoder_2]
        self.tokenizers = [pipe.tokenizer, pipe.tokenizer_2]
        self.parked = (
            ParkedEncoders(self.encoders, DEVICE) if args.encoders_cpu else None
        )
        self.scorer = ImageScorer(args.scorer, views=args.scorer_views).to(DEVICE)
        self.style = StyleStats().to(DEVICE) if args.style_tether_weight > 0.0 else None

    def prompts(self, count: int) -> tuple[list[str], list[str]]:
        prompts, sources = [], []
        candidates = self.args.candidates
        for _ in range(count // candidates):
            if self.rng.random() < self.args.dataset_prompt_prob:
                prompt, source = next(self.captions), "dataset"
            else:
                prompt, source = composed_prompt(self.rng), "composed"
            prompts += [prompt] * candidates
            sources += [source] * candidates
        return prompts, sources

    def rollout(
        self,
        prompts: list[str],
        settings: dict,
        grad: bool,
        stack: contextlib.ExitStack,
        tether_reference: bool,
        style_reference: bool,
    ):
        args = self.args
        batch = len(prompts)
        steps = self.timesteps.shape[0]
        width, height = scaled_bucket(self.rng.choice(BUCKETS), args.scale)

        with self.parked.on_device() if self.parked else contextlib.nullcontext():
            positive, pooled, negative, negative_pooled, chunk_mask = (
                encode_for_sampling_masked(
                    prompts, NEGATIVE_PROMPT, self.encoders, self.tokenizers, DEVICE
                )
            )
        positive, pooled = positive.to(DEVICE), pooled.to(DEVICE)
        negative, negative_pooled = negative.to(DEVICE), negative_pooled.to(DEVICE)
        if chunk_mask is not None:
            chunk_mask = chunk_mask.to(DEVICE)
        jitter_seed = self.rng.randrange(1 << 30)

        def plan(neg, neg_pooled):
            return anchor_plan(
                positive,
                pooled,
                neg.expand(batch, -1, -1),
                neg_pooled.expand(batch, -1),
                steps,
                settings["guidance"],
                settings["alpha"],
                settings["sigma"],
                settings["cutover"],
                settings["sigma_cutover"],
                torch.Generator(device=DEVICE).manual_seed(jitter_seed),
            )

        negative_plan = plan(negative, negative_pooled)
        policy_plan = (
            negative_plan
            if settings["negative"]
            else plan(torch.zeros_like(negative), torch.zeros_like(negative_pooled))
        )
        reference_adapters = self.reference_adapters or ALL_SEGMENTS
        reference_lora = self.reference_adapters is not None
        time_ids = torch.tensor(
            [[height, width, 0, 0, height, width]] * (2 * batch),
            device=DEVICE,
            dtype=torch.float16,
        )

        scale = self.pipe.vae_scale_factor
        seeds = [self.rng.randrange(1 << 30) for _ in range(batch)]
        generators = [torch.Generator(device=DEVICE).manual_seed(s) for s in seeds]
        latents = prior_latents(
            (batch, 4, height // scale, width // scale),
            generators,
            DEVICE,
            torch.float32,
            init_sigma=self.init_sigma,
            lf=settings["latent_lf"],
            strength=self.args.prior_strength,
        )

        offset, gamma = settings["offset"], settings["gamma"]
        timestep_at = None
        if offset != 0.0 or gamma != 1.0:
            timestep_at = functools.partial(
                lied_timestep, self.timesteps, offset=offset, gamma=gamma
            )

        grad_steps = (
            sample_grad_window(self.rng, steps - 1, args.grad_window) if grad else set()
        )

        positive_at = cond_noise_plan(
            positive, pooled, seeds, steps, settings["cond_sigma"], COND_LO, COND_HI
        )
        guide = None
        if settings["pg_strength"] > 0.0 and batch > 1:
            space = settings["pg_space"]
            guide = ChainGuide(
                settings["pg_strength"], space, pg_embedder(space, DEVICE)
            )
        repel = stack.enter_context(
            ChainRepel(self.pipe.unet, batch, seeds[0], steps, settings["tr_delta"])
        )

        def run(adapters, steps_with_grad, anchor, use_lora=True, teacher=None):
            anchor_at, raw_guidance = anchor
            return rollout_chain(
                self.pipe,
                self.init_sigma,
                self.sigmas,
                self.timesteps,
                latents,
                positive,
                pooled,
                time_ids,
                anchor_at,
                raw_guidance,
                settings["strength"],
                use_lora,
                steps_with_grad,
                args.grad_target_rms,
                adapters,
                timestep_at,
                chunk_mask,
                teacher,
                positive_at,
                guide,
                repel,
            )

        teacher = None
        if grad and args.distill_weight > 0.0:
            teacher = Teacher(reference_adapters, reference_lora, *negative_plan)

        with torch.set_grad_enabled(grad):
            generated = run(ALL_SEGMENTS, grad_steps, policy_plan, teacher=teacher)

        tether_plan = negative_plan if args.tether_negative else policy_plan
        style_plan = tether_plan if args.style_reference == "tether" else policy_plan
        reference = style = None
        with torch.no_grad():
            if tether_reference:
                reference = run(
                    reference_adapters, set(), tether_plan, use_lora=reference_lora
                )
            if style_reference:
                style = (
                    reference
                    if reference is not None and style_plan is tether_plan
                    else run(
                        reference_adapters, set(), style_plan, use_lora=reference_lora
                    )
                )

        distill = None
        if teacher is not None and teacher.losses:
            distill = torch.stack(teacher.losses).mean(0)

        return generated, reference, style, distill, (width, height), grad_steps

    def score(self, pixels, prompts):
        embeds = self.scorer.image_embeds(pixels)
        text = self.scorer.text_embeds(prompts, DEVICE)
        return embeds, self.scorer.quality(embeds), self.scorer.adherence(embeds, text)

    def style_raw(self, pixels: torch.Tensor) -> torch.Tensor:
        assert self.style is not None
        return self.style(unit_range(pixels))

    @torch.no_grad()
    def calibrate(self) -> tuple[float, float]:
        args = self.args
        qualities, adherences = [], []
        style_policy, style_reference = [], []
        style_gaps = self.style is not None and args.style_tether_pct is not None
        for _ in tqdm(range(args.calibration_steps), desc="calibrate"):
            prompts, _ = self.prompts(args.batch)
            settings = draw_settings(self.rng, args.preset_prob, args.settings)
            with contextlib.ExitStack() as stack:
                generated, _, style, _, _, _ = self.rollout(
                    prompts, settings, False, stack, False, style_gaps
                )
            pixels = decode_pixels(self.pipe.vae, generated)
            _, quality, adherence = self.score(pixels, prompts)
            qualities.append(quality.float().cpu())
            adherences.append(adherence.float().cpu())
            if self.style is not None:
                style_policy.append(self.style_raw(pixels).float())
            if style is not None:
                style_reference.append(
                    self.style_raw(decode_pixels(self.pipe.vae, style)).float()
                )
            del generated, style, pixels

        quality = torch.cat(qualities) if qualities else torch.zeros(1)
        adherence = torch.cat(adherences) if adherences else torch.zeros(1)

        quality_floor = args.quality_floor
        if quality_floor is None:
            quality_floor = (
                LAION_QUALITY_FLOOR
                if args.scorer == "laion"
                else torch.quantile(quality, args.quality_floor_pct / 100).item()
            )
        adherence_floor = args.adherence_floor
        if adherence_floor is None:
            adherence_floor = torch.quantile(
                adherence, args.adherence_floor_pct / 100
            ).item()

        def summary(values):
            q = torch.quantile(values, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9]))
            return " / ".join(f"{v:.3f}" for v in q.tolist())

        print(
            f"Calibration over {quality.numel()} samples (p10/p25/p50/p75/p90):\n"
            f"  quality   {summary(quality)}  floor {quality_floor:.3f} "
            f"({(quality < quality_floor).float().mean().item():.0%} below)\n"
            f"  adherence {summary(adherence)}  floor {adherence_floor:.3f} "
            f"({(adherence < adherence_floor).float().mean().item():.0%} below)"
        )
        self.log(
            calibration=dict(
                quality=quality.tolist(),
                adherence=adherence.tolist(),
                quality_floor=quality_floor,
                adherence_floor=adherence_floor,
            )
        )
        if self.style is not None:
            self.calibrate_style(style_policy, style_reference)
        return quality_floor, adherence_floor

    def calibrate_style(self, policy: list, reference: list):
        args = self.args
        source = args.style_frame
        if self.style_frame is None:
            self.style_frame = fit_style_frame(torch.cat(policy + reference))
            source = f"{len(policy) + len(reference)} calibration images"
        centre, scale = self.style_frame
        record: dict = dict(frame=source)
        line = f"  style frame from {source}"
        if reference:
            gaps = style_gap(torch.cat(policy), torch.cat(reference), centre, scale)
            gaps = gaps.cpu()
            if args.style_tether_pct is not None:
                self.style_tolerance = torch.quantile(
                    gaps, args.style_tether_pct / 100
                ).item()
            q = torch.quantile(gaps, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9]))
            line += (
                f"; gap {' / '.join(f'{v:.3f}' for v in q.tolist())} "
                f"({(gaps > self.style_tolerance).float().mean().item():.0%} above)"
            )
            record["gaps"] = gaps.tolist()
        print(
            f"{line}; tolerance {self.style_tolerance:.3f} "
            f"(reference: {args.style_reference})"
        )
        record["tolerance"] = self.style_tolerance
        self.log(style_calibration=record)
        torch.save(
            dict(
                centre=centre.cpu(), scale=scale.cpu(), tolerance=self.style_tolerance
            ),
            os.path.join(args.output_dir, "style_frame.pt"),
        )

    def log(self, **record):
        if not self.log_path:
            return
        with open(self.log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def train(self):
        args = self.args
        os.makedirs(args.output_dir, exist_ok=True)
        self.log_path = os.path.join(args.output_dir, "rl_log.jsonl")
        if not args.resume_step:
            open(self.log_path, "w").close()
        self.log(args=vars(args))
        quality_floor, adherence_floor = self.calibrate()
        optimizer = torch.optim.AdamW(self.params, lr=args.lr)
        if args.resume_dir:
            state = load_optim(args.resume_dir, OPTIM_NAME, args.resume_step, "cpu")
            if state is None:
                print("No optimizer state in --resume_dir; it starts fresh")
            else:
                optimizer.load_state_dict(state["optimizer"])
                for group in optimizer.param_groups:
                    group["lr"] = args.lr
                print(f"Resumed the optimizer at step {args.resume_step}")
        save_steps = parse_steps(args.save_steps)
        steps = self.timesteps.shape[0]

        for step in (
            pbar := tqdm(
                range(args.resume_step, args.steps),
                desc="rl",
                initial=args.resume_step,
                total=args.steps,
            )
        ):
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()

            prompts, sources = self.prompts(args.batch)
            settings = draw_settings(self.rng, args.preset_prob, args.settings)
            with contextlib.ExitStack() as stack:
                generated, reference, style, distill, size, grad_steps = self.rollout(
                    prompts,
                    settings,
                    True,
                    stack,
                    args.tether_weight > 0.0,
                    self.style is not None,
                )
                exposure = adapter_exposure(grad_steps, settings["strength"], steps)

                pixels = decode_pixels(self.pipe.vae, generated)
                embeds, quality, adherence = self.score(pixels, prompts)
                terms = dict(
                    quality=floor_penalty(quality, quality_floor, args.quality_temp),
                    adherence=args.adherence_weight
                    * floor_penalty(adherence, adherence_floor, args.adherence_temp),
                )

                identity = torch.ones_like(quality)
                reference_pixels = None
                if reference is not None:
                    with torch.no_grad():
                        reference_pixels = decode_pixels(self.pipe.vae, reference)
                        reference_embeds = self.scorer.image_embeds(reference_pixels)
                    identity = self.scorer.identity(embeds, reference_embeds)
                    terms["tether"] = args.tether_weight * floor_penalty(
                        identity, args.tether_floor, args.tether_temp
                    )

                gap = None
                if style is not None and self.style_frame is not None:
                    with torch.no_grad():
                        style_pixels = (
                            reference_pixels
                            if style is reference and reference_pixels is not None
                            else decode_pixels(self.pipe.vae, style)
                        )
                        reference_style = self.style_raw(style_pixels)
                    gap = style_gap(
                        self.style_raw(pixels), reference_style, *self.style_frame
                    )
                    terms["style"] = args.style_tether_weight * ceiling_penalty(
                        gap, self.style_tolerance, args.style_tether_temp
                    )
                    del style_pixels
                del reference_pixels

                if distill is None:
                    distill = torch.zeros_like(quality)
                else:
                    terms["distill"] = args.distill_weight * distill

                penalty = torch.stack(list(terms.values())).sum(0)
                loss = penalty.mean()
                if not torch.isfinite(loss):
                    print(f"\nstep {step}: non-finite loss, skipped")
                    self.log(step=step, skipped="non-finite loss")
                    del generated, reference, style, pixels, terms, loss
                    continue

                term_grads = None
                if args.term_grads and step % args.term_grads == 0:
                    term_grads = term_latent_grads(
                        {k: v for k, v in terms.items() if k != "distill"}, generated
                    )

                loss.backward()
            exposed = dict(zip(ALL_SEGMENTS, exposure))
            segment_grads, clipped_grads = clip_by_exposure(
                self.groups, exposed, args.grad_clip_norm
            )
            grad_norm = sum(n**2 for n in segment_grads.values() if n) ** 0.5
            optimizer.step()

            record = dict(
                step=step,
                loss=loss.item(),
                quality=quality.tolist(),
                adherence=adherence.tolist(),
                identity=identity.tolist(),
                style=None if gap is None else gap.tolist(),
                distill=distill.tolist(),
                grad_norm=grad_norm,
                segment_grad_norm=segment_grads,
                clipped_grad_norm=clipped_grads,
                exposure=exposed,
                window=[min(grad_steps), max(grad_steps)],
                resolution=list(size),
                settings=settings,
                sources=sources,
                vram=torch.cuda.max_memory_allocated() / 2**30,
                seconds=time.perf_counter() - started,
                prompts=prompts,
            )
            if term_grads is not None:
                record["term_grads"] = term_grads
            if step % 10 == 0 or step + 1 == args.steps:
                record["b_norm"] = {
                    segment: group_norm(list(params))
                    for segment, params in self.b_groups.items()
                }
            self.log(**record)

            postfix = dict(
                loss=f"{loss.item():.3f}",
                q=f"{quality.mean().item():.2f}",
                qmin=f"{quality.min().item():.2f}",
                adh=f"{adherence.mean().item():.3f}",
                ident=f"{identity.mean().item():.3f}",
                dist=f"{distill.mean().item():.4f}",
            )
            if gap is not None:
                postfix["sty"] = f"{gap.mean().item():.2f}"
            pbar.set_postfix(
                **postfix,
                gnorm=f"{grad_norm:.2e}",
                win=f"{min(grad_steps)}-{max(grad_steps)}",
                res=f"{size[0]}x{size[1]}",
                vram=f"{torch.cuda.max_memory_allocated() / 2**30:.1f}G",
            )

            del generated, reference, style, distill, embeds, pixels, terms, gap
            del loss, penalty
            if step % 10 == 0:
                torch.cuda.empty_cache()

            done = step + 1
            if done < args.steps and (
                done in save_steps or (args.save_every and done % args.save_every == 0)
            ):
                checkpoint = os.path.join(args.output_dir, f"step{done}")
                kept = save_optim(
                    checkpoint, OPTIM_NAME, done, optimizer=optimizer.state_dict()
                )
                self.save(checkpoint)
                prune_optim(args.output_dir, OPTIM_NAME, kept)

        self.save(args.output_dir)

    def save(self, path: str):
        for segment in ALL_SEGMENTS:
            count = save_chain_lora(self.pipe.unet, path, segment)
            print(f"Saved {segment}: {count} tensors -> {path}")


def main():
    args = get_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"RL: {vars(args)}")
    QualityRL(args).train()


if __name__ == "__main__":
    main()
