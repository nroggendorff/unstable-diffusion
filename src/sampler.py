import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .encoding import rms_scaled_noise
from .model import (
    EARLY_SEG,
    LATENT_CHANNELS,
    MID_SEG,
    NUM_INFERENCE_STEPS,
    decode_latents,
    predict_velocity,
)
from .scheduler import sampling_sigmas

ALL_SEGMENTS = ["early", "mid", "late"]

NEGATIVE_PROMPT = (
    "nsfw, explicit, questionable, sensitive, suggestive, underwear, panties, "
    "lingerie, cleavage, nude, worst quality, low quality, score_1, score_2, score_3, "
    "blurry, jpeg artifacts, text, watermark, artist name, comic, speech bubble, "
    "4koma, multiple views, english text, logo"
)

DEFAULT_GUIDANCE = 4.0
VAE_SCALE = 8

_BOUNDARIES = [EARLY_SEG, EARLY_SEG + MID_SEG]
_BLEND_HALF = 2
_MAX_RAW_GUIDANCE = 30.0


def prior_latents(
    shape: tuple[int, int, int, int],
    generators: list[torch.Generator],
    device,
) -> torch.Tensor:
    batch, channels, height, width = shape
    return torch.cat(
        [
            torch.randn(
                (1, channels, height, width),
                generator=generators[index],
                device=device,
                dtype=torch.float32,
            )
            for index in range(batch)
        ]
    )


def adapter_weights(step_index: int, strength: float = 1.0) -> list[float]:
    for i, boundary in enumerate(_BOUNDARIES):
        dist = step_index - boundary
        if abs(dist) <= _BLEND_HALF:
            t = (dist + _BLEND_HALF) / (2 * _BLEND_HALF)
            weights = [0.0, 0.0, 0.0]
            weights[i] = (1.0 - t) * strength
            weights[i + 1] = t * strength
            return weights

    weights = [0.0, 0.0, 0.0]
    if step_index < _BOUNDARIES[0]:
        weights[0] = strength
    elif step_index < _BOUNDARIES[1]:
        weights[1] = strength
    else:
        weights[2] = strength
    return weights


def active_adapters(adapters, weights) -> tuple[list[str], list[float]]:
    pairs = [(name, weight) for name, weight in zip(adapters, weights) if weight != 0.0]
    return [name for name, _ in pairs], [weight for _, weight in pairs]


def step_adapter_weights(
    step_index: int, num_inference_steps: int, strength: float
) -> list[float]:
    if step_index == num_inference_steps - 1:
        return [0.0, 0.0, 0.0]
    return adapter_weights(step_index, strength)


def progress(step_index: int, num_inference_steps: int) -> float:
    return 1.0 - step_index / max(num_inference_steps - 1, 1)


def lied_timestep(
    schedule: torch.Tensor, step_index: int, offset: float, gamma: float
) -> torch.Tensor:
    last = len(schedule) - 1
    told = min(1.0, max(0.0, (1.0 - step_index / max(last, 1)) ** gamma + offset))
    position = (1.0 - told) * last
    low = int(position)
    return torch.lerp(
        schedule[low].float(),
        schedule[min(low + 1, last)].float(),
        position % 1.0,
    )


def timestep_plan(schedule: torch.Tensor, offset: float, gamma: float):
    if offset == 0.0 and gamma == 1.0:
        return lambda step_index: schedule[step_index]
    return lambda step_index: lied_timestep(schedule, step_index, offset, gamma)


def anchor_plan(
    positive: torch.Tensor,
    negative: torch.Tensor,
    num_inference_steps: int,
    guidance: float,
    alpha: float,
    sigma: float,
    cutover: float,
    sigma_cutover: float,
    generator: torch.Generator | None = None,
    valid: torch.Tensor | None = None,
):
    embed_noise = rms_scaled_noise(positive, sigma, generator, valid=valid)
    anchor = torch.lerp(negative, positive, alpha)

    def raw_guidance(step_index: int) -> float:
        if alpha == 0.0 or progress(step_index, num_inference_steps) <= cutover:
            return guidance
        return max(1.01, min(_MAX_RAW_GUIDANCE, (guidance - alpha) / (1.0 - alpha)))

    def anchor_at(step_index: int) -> torch.Tensor:
        step_progress = progress(step_index, num_inference_steps)
        if step_progress <= cutover:
            return negative
        if step_progress > sigma_cutover:
            return anchor + embed_noise
        return anchor

    return anchor_at, raw_guidance


COND_NOISE_SALT = 0xC0DE
COND_LO = 0.6
COND_HI = 0.9


def early_weight(
    step_index: int, num_inference_steps: int, lo: float, hi: float
) -> float:
    step_progress = progress(step_index, num_inference_steps)
    if step_progress >= hi:
        return 1.0
    if step_progress <= lo:
        return 0.0
    return (step_progress - lo) / (hi - lo)


def cond_noise_plan(
    positive: torch.Tensor,
    seeds: list[int],
    num_inference_steps: int,
    sigma: float,
    lo: float,
    hi: float,
    valid: torch.Tensor | None = None,
):
    if sigma <= 0.0:
        return lambda step_index: positive  # noqa: ARG005

    noise = []
    for row, seed in enumerate(seeds):
        generator = torch.Generator(device=positive.device).manual_seed(
            seed ^ COND_NOISE_SALT
        )
        row_valid = None if valid is None else valid[min(row, valid.shape[0] - 1)][None]
        noise.append(
            rms_scaled_noise(positive[row : row + 1], sigma, generator, valid=row_valid)
        )
    embed_noise = torch.cat(noise)

    def positive_at(step_index: int) -> torch.Tensor:
        weight = early_weight(step_index, num_inference_steps, lo, hi)
        if weight == 0.0:
            return positive
        return positive + weight * embed_noise

    return positive_at


PG_SPACES = ("latent",)
PG_LO = 0.5
PG_HI = 0.75
PG_POOL = 8


def pg_grid(height: int, width: int, space: str) -> tuple[int, int]:
    if space != "latent":
        raise ValueError(f"pg space must be one of {PG_SPACES}, not {space!r}")
    return max(1, height // PG_POOL), max(1, width // PG_POOL)


def _flat(coarse: torch.Tensor) -> torch.Tensor:
    return coarse.flatten(1)


def repulsion(x0: torch.Tensor, grid: tuple[int, int], embed=_flat) -> torch.Tensor:
    batch, _, height, width = x0.shape
    none = torch.zeros(x0.shape, dtype=torch.float32, device=x0.device)
    if batch < 2:
        return none

    coarse = F.adaptive_avg_pool2d(x0.detach().float(), grid)
    off_diagonal = ~torch.eye(batch, dtype=torch.bool, device=x0.device)
    with torch.enable_grad():
        coarse.requires_grad_(True)
        features = embed(coarse).float().flatten(1)
        diff = features[:, None, :] - features[None, :, :]
        dist2 = diff.pow(2).sum(-1)[off_diagonal]
        bandwidth = float(dist2.detach().median()) / math.log(batch)
        if bandwidth <= 0.0:
            return none
        potential = torch.exp(-dist2 / bandwidth).sum()
        (gradient,) = torch.autograd.grad(potential, coarse)

    field = F.interpolate(
        -gradient, size=(height, width), mode="bilinear", align_corners=False
    )
    rms = float(field.pow(2).mean().sqrt())
    if not math.isfinite(rms) or rms <= 0.0:
        return none
    return field / rms


def particle_shift(
    x: torch.Tensor,
    velocity: torch.Tensor,
    sigma: float,
    weight: float,
    strength: float,
    space: str = "latent",
) -> torch.Tensor:
    x0 = x.float() - sigma * velocity.float()
    grid = pg_grid(x0.shape[-2], x0.shape[-1], space)
    return (strength * weight / sigma) * repulsion(x0, grid)


class AdapterState:
    def __init__(self, pipe):
        self.pipe = pipe
        self.state = None

    def apply(self, names: list[str], scales: list[float]):
        state = (tuple(names), tuple(scales))
        if state == self.state:
            return
        if names:
            self.pipe.enable_lora()
            self.pipe.set_adapters(list(names), list(scales))
        else:
            self.pipe.disable_lora()
        self.state = state


def guided_velocity(transformer, x, timestep, uncond, cond, guidance):
    out = predict_velocity(
        transformer, torch.cat([x, x]), timestep, torch.cat([uncond, cond])
    ).float()
    v_uncond, v_cond = out.chunk(2)
    return v_uncond + guidance * (v_cond - v_uncond)


def to_images(pixels: torch.Tensor) -> list[Image.Image]:
    arrays = ((pixels.float() / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8)
    return [
        Image.fromarray(row.permute(1, 2, 0).cpu().numpy().astype(np.uint8))
        for row in arrays
    ]


@torch.no_grad()
def anchor_latents(
    pipe,
    positive: torch.Tensor,
    negative: torch.Tensor,
    seeds: list[int],
    use_lora: bool = True,
    strength: float = 0.8,
    guidance: float = DEFAULT_GUIDANCE,
    width: int = 832,
    height: int = 1216,
    num_inference_steps: int = NUM_INFERENCE_STEPS,
    alpha: float = 0.4,
    sigma: float = 0.2,
    cutover: float = 0.8,
    sigma_cutover: float = 0.8,
    offset: float = 0.0,
    gamma: float = 1.0,
    cond_sigma: float = 0.0,
    cond_lo: float = COND_LO,
    cond_hi: float = COND_HI,
    pg_strength: float = 0.0,
    pg_lo: float = PG_LO,
    pg_hi: float = PG_HI,
    pg_space: str = "latent",
    valid: torch.Tensor | None = None,
    on_step=None,
) -> torch.Tensor:
    if pg_strength > 0.0 and pg_space not in PG_SPACES:
        raise ValueError(f"pg space must be one of {PG_SPACES}, not {pg_space!r}")

    device = pipe.device
    batch = len(seeds)
    positive = positive.to(device).expand(batch, -1, -1)
    negative = negative.to(device).expand(batch, -1, -1)
    if valid is not None:
        valid = valid.to(device)

    jitter_generator = torch.Generator(device=device).manual_seed(seeds[0] ^ 0x5EED)
    anchor_at, raw_guidance = anchor_plan(
        positive,
        negative,
        num_inference_steps,
        guidance,
        alpha,
        sigma,
        cutover,
        sigma_cutover,
        jitter_generator,
        valid,
    )
    positive_at = cond_noise_plan(
        positive, seeds, num_inference_steps, cond_sigma, cond_lo, cond_hi, valid
    )

    sigmas = sampling_sigmas(num_inference_steps, device)
    schedule = sigmas[:num_inference_steps]
    timestep_at = timestep_plan(schedule, offset, gamma)
    sigma_values = sigmas.tolist()

    generators = [torch.Generator(device=device).manual_seed(s) for s in seeds]
    x = prior_latents(
        (batch, LATENT_CHANNELS, height // VAE_SCALE, width // VAE_SCALE),
        generators,
        device,
    )

    adapters = AdapterState(pipe)
    try:
        for index in range(num_inference_steps):
            weights = step_adapter_weights(index, num_inference_steps, strength)
            adapters.apply(*active_adapters(ALL_SEGMENTS, weights if use_lora else []))

            velocity = guided_velocity(
                pipe.transformer,
                x,
                timestep_at(index),
                anchor_at(index),
                positive_at(index),
                raw_guidance(index),
            )

            current, following = sigma_values[index], sigma_values[index + 1]
            weight = early_weight(index, num_inference_steps, pg_lo, pg_hi)
            if pg_strength > 0.0 and weight > 0.0:
                velocity = velocity - particle_shift(
                    x, velocity, current, weight, pg_strength, pg_space
                )

            x = x + velocity * (following - current)
            if on_step is not None:
                on_step(index, x)
        return x
    finally:
        pipe.disable_lora()
        torch.cuda.empty_cache()


@torch.no_grad()
def anchor_generate(pipe, positive, negative, seeds, **settings) -> list[Image.Image]:
    latents = anchor_latents(pipe, positive, negative, seeds, **settings)
    return to_images(decode_latents(pipe.vae, latents))
