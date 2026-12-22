import contextlib
import math
from typing import Any

import torch
import torch.nn.functional as F
from diffusers import EulerDiscreteScheduler
from torch.nn.attention import SDPBackend, sdpa_kernel

from .encoding import rms_scaled_noise, HIDDEN_SPLIT
from .model import EARLY_SEG, MID_SEG, NUM_INFERENCE_STEPS
from .scheduler import LATENT_MEAN, NOISE_LF_STRENGTH, TERMINAL_LEAK, lowfreq_field

ALL_SEGMENTS = ["early", "mid", "late"]

NEGATIVE_PROMPT = (
    "nsfw, explicit, questionable, sensitive, suggestive, underwear, panties, "
    "lingerie, cleavage, nude, ugly, low quality, lowres, worst quality, "
    "text, watermark, comic, speech bubble, 4koma, multiple views, english text, logo, "
    "bad anatomy, bad hands, extra arms, extra legs, missing limb, deformed, mutation"
)

_BOUNDARIES = [EARLY_SEG, EARLY_SEG + MID_SEG]
_BLEND_HALF = 2
_MAX_RAW_GUIDANCE = 30.0


def prior_deviation(init_sigma: float, strength: float = NOISE_LF_STRENGTH) -> float:
    sigma = max(init_sigma**2 - 1.0, 0.0) ** 0.5
    return (1.0 + strength * (TERMINAL_LEAK * sigma) ** 2) ** 0.5


def prior_latents(
    shape: tuple[int, int, int, int],
    generators: list[torch.Generator],
    device,
    dtype,
    init_sigma: float,
    lf: float = 1.0,
    strength: float = NOISE_LF_STRENGTH,
) -> torch.Tensor:
    batch, channels, height, width = shape
    deviation = prior_deviation(init_sigma, strength)
    mean = torch.tensor(LATENT_MEAN[:channels], device=device).view(1, channels, 1, 1)

    samples = []
    for index in range(batch):
        generator = generators[index]
        noise = torch.randn(
            (1, channels, height, width),
            generator=generator,
            device=device,
            dtype=torch.float32,
        )
        if lf > 0.0:
            field = lowfreq_field((1, channels, height, width), generator, device)
            noise = noise + lf * (mean + deviation * field) / init_sigma
        samples.append(noise)

    return torch.cat(samples).to(dtype)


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


def step_adapter_weights(
    step: int, num_inference_steps: int, strength: float
) -> list[float]:
    if step > 0 and step == num_inference_steps - 1:
        return [0.0, 0.0, 0.0]
    return adapter_weights(step, strength)


def active_adapters(adapters, weights) -> tuple[list[str], list[float]]:
    pairs = [(name, weight) for name, weight in zip(adapters, weights) if weight != 0.0]
    return [name for name, _ in pairs], [weight for _, weight in pairs]


def step_adapters(
    step: int, num_inference_steps: int, strength: float
) -> tuple[list[str], list[float]]:
    return active_adapters(
        ALL_SEGMENTS, step_adapter_weights(step, num_inference_steps, strength)
    )


_UNKNOWN = object()


class AdapterSwitch:
    def __init__(self, pipe):
        self.pipe = pipe
        self.state = _UNKNOWN

    def apply(self, names: list[str], scales: list[float]):
        state = (tuple(names), tuple(scales))
        if state == self.state:
            return
        if names:
            self.pipe.enable_lora()
            self.pipe.set_adapters(names, scales)
        else:
            self.pipe.disable_lora()
        self.state = state

    def forget(self):
        self.state = _UNKNOWN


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


@contextlib.contextmanager
def lie_about_noise(pipe, offset: float, gamma: float):
    if offset == 0.0 and gamma == 1.0:
        yield
        return

    original = pipe.unet.forward

    def forward(sample, timestep, *args, **kwargs):
        schedule = pipe.scheduler.timesteps
        index = int((schedule - timestep).abs().argmin().item())
        return original(
            sample,
            lied_timestep(schedule, index, offset, gamma).to(
                timestep.dtype if torch.is_tensor(timestep) else torch.float32
            ),
            *args,
            **kwargs,
        )

    pipe.unet.forward = forward
    try:
        yield
    finally:
        pipe.unet.forward = original


def anchor_plan(
    positive: torch.Tensor,
    positive_pooled: torch.Tensor,
    negative: torch.Tensor,
    negative_pooled: torch.Tensor,
    num_inference_steps: int,
    guidance: float,
    alpha: float,
    sigma: float,
    cutover: float,
    sigma_cutover: float,
    generator: torch.Generator | None = None,
):
    embed_noise = rms_scaled_noise(positive, sigma, generator, split=HIDDEN_SPLIT)
    pooled_noise = rms_scaled_noise(positive_pooled, sigma, generator)
    anchor = torch.lerp(negative, positive, alpha)
    anchor_pooled = torch.lerp(negative_pooled, positive_pooled, alpha)

    def raw_guidance(step_index: int) -> float:
        if alpha == 0.0 or progress(step_index, num_inference_steps) <= cutover:
            return guidance
        return max(1.01, min(_MAX_RAW_GUIDANCE, (guidance - alpha) / (1.0 - alpha)))

    def anchor_at(step_index: int):
        step_progress = progress(step_index, num_inference_steps)
        if step_progress <= cutover:
            return negative, negative_pooled
        if step_progress > sigma_cutover:
            return anchor + embed_noise, anchor_pooled + pooled_noise
        return anchor, anchor_pooled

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
    positive_pooled: torch.Tensor,
    seeds: list[int],
    num_inference_steps: int,
    sigma: float,
    lo: float,
    hi: float,
):
    if sigma <= 0.0:
        return lambda step_index: (positive, positive_pooled)  # noqa: ARG005

    noise, pooled_noise = [], []
    for row, seed in enumerate(seeds):
        generator = torch.Generator(device=positive.device).manual_seed(
            seed ^ COND_NOISE_SALT
        )
        noise.append(
            rms_scaled_noise(
                positive[row : row + 1], sigma, generator, split=HIDDEN_SPLIT
            )
        )
        pooled_noise.append(
            rms_scaled_noise(positive_pooled[row : row + 1], sigma, generator)
        )
    embed_noise = torch.cat(noise)
    pooled_offset = torch.cat(pooled_noise)

    def positive_at(step_index: int):
        weight = early_weight(step_index, num_inference_steps, lo, hi)
        if weight == 0.0:
            return positive, positive_pooled
        return positive + weight * embed_noise, positive_pooled + weight * pooled_offset

    return positive_at


PG_SPACES = ("latent", "semantic")
PG_LO = 0.5
PG_HI = 0.75
PG_POOL = 8
PG_SEMANTIC_SIDE = 28
TAESD_ID = "madebyollin/taesdxl"
DINO_ID = "facebook/dinov2-small"
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_DINO_PATCH = 14


def pg_grid(height: int, width: int, space: str) -> tuple[int, int]:
    if space == "latent":
        return max(1, height // PG_POOL), max(1, width // PG_POOL)
    scale = PG_SEMANTIC_SIDE / min(height, width)
    return max(1, round(height * scale)), max(1, round(width * scale))


class SemanticEmbedder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from diffusers import AutoencoderTiny
        from transformers import Dinov2Model

        taesd: Any = AutoencoderTiny.from_pretrained(TAESD_ID)
        self.decoder = taesd.decoder
        self.dino = Dinov2Model.from_pretrained(DINO_ID)
        self.eval().requires_grad_(False)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        images = self.decoder(latents.float())
        size = [
            _DINO_PATCH * max(1, round(side / _DINO_PATCH))
            for side in images.shape[-2:]
        ]
        images = F.interpolate(images, size=size, mode="bilinear", align_corners=False)
        mean = torch.tensor(_IMAGENET_MEAN, device=images.device).view(1, 3, 1, 1)
        std = torch.tensor(_IMAGENET_STD, device=images.device).view(1, 3, 1, 1)
        pixels = ((images + 1.0) / 2.0 - mean) / std
        return F.normalize(self.dino(pixel_values=pixels).pooler_output, dim=-1)


_EMBEDDERS: dict[str, SemanticEmbedder] = {}


def semantic_embedder(device) -> SemanticEmbedder:
    key = str(device)
    if key not in _EMBEDDERS:
        _EMBEDDERS[key] = SemanticEmbedder().to(device)
    return _EMBEDDERS[key]


def _flat(coarse: torch.Tensor) -> torch.Tensor:
    return coarse.flatten(1)


def pg_embedder(space: str, device):
    if space not in PG_SPACES:
        raise ValueError(f"pg space must be one of {PG_SPACES}, not {space!r}")
    return semantic_embedder(device) if space == "semantic" else _flat


@contextlib.contextmanager
def deterministic_grad():
    cudnn = torch.backends.cudnn
    saved = cudnn.deterministic, cudnn.benchmark
    cudnn.deterministic, cudnn.benchmark = True, False
    try:
        with sdpa_kernel(SDPBackend.MATH):
            yield
    finally:
        cudnn.deterministic, cudnn.benchmark = saved


def repulsion(x0: torch.Tensor, grid: tuple[int, int], embed=_flat) -> torch.Tensor:
    batch, _, height, width = x0.shape
    none = torch.zeros(x0.shape, dtype=torch.float32, device=x0.device)
    if batch < 2:
        return none

    coarse = F.adaptive_avg_pool2d(x0.detach().float(), grid)
    off_diagonal = ~torch.eye(batch, dtype=torch.bool, device=x0.device)
    with torch.enable_grad(), deterministic_grad():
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


def pg_eps(
    eps: torch.Tensor,
    sample: torch.Tensor,
    sigma: float,
    strength: float,
    weight: float,
    space: str,
    embed=_flat,
) -> torch.Tensor:
    x0 = sample.float() - sigma * eps.float()
    grid = pg_grid(x0.shape[-2], x0.shape[-1], space)
    return eps.float() - (strength * weight / sigma) * repulsion(x0, grid, embed)


def _epsilon_euler(scheduler) -> bool:
    prediction = getattr(getattr(scheduler, "config", None), "prediction_type", None)
    return isinstance(scheduler, EulerDiscreteScheduler) and prediction == "epsilon"


@contextlib.contextmanager
def particle_guidance(
    pipe,
    num_inference_steps: int,
    strength: float,
    lo: float,
    hi: float,
    space: str = "latent",
):
    if strength <= 0.0:
        yield
        return

    if space not in PG_SPACES:
        raise ValueError(f"pg space must be one of {PG_SPACES}, not {space!r}")
    scheduler = pipe.scheduler
    if not _epsilon_euler(scheduler):
        raise ValueError(
            "particle guidance reads x0 as sample - sigma * eps and needs the pinned "
            f"epsilon EulerDiscreteScheduler, not {type(scheduler).__name__}"
        )
    embed = pg_embedder(space, pipe.unet.device if space == "semantic" else None)
    original = scheduler.step

    def step(model_output, timestep, sample, *args, **kwargs):
        index = int((scheduler.timesteps - timestep).abs().argmin().item())
        weight = early_weight(index, num_inference_steps, lo, hi)
        if weight == 0.0:
            return original(model_output, timestep, sample, *args, **kwargs)
        sigma = float(scheduler.sigmas[index])
        guided = pg_eps(model_output, sample, sigma, strength, weight, space, embed)
        return original(
            guided.to(model_output.dtype), timestep, sample, *args, **kwargs
        )

    scheduler.step = step
    try:
        yield
    finally:
        scheduler.step = original


ANCESTRAL_SALT = 0xA2CE5


def ancestral_sigmas(
    sigma: float, sigma_next: float, eta: float
) -> tuple[float, float]:
    up = eta * sigma_next * (max(sigma**2 - sigma_next**2, 0.0) ** 0.5) / sigma
    up = min(up, sigma_next)
    return (sigma_next**2 - up**2) ** 0.5, up


@contextlib.contextmanager
def ancestral_noise(pipe, seeds: list[int], eta: float):
    if eta <= 0.0:
        yield
        return

    scheduler = pipe.scheduler
    if not _epsilon_euler(scheduler):
        raise ValueError(
            "ancestral noise splits an epsilon Euler step and needs the pinned "
            f"EulerDiscreteScheduler, not {type(scheduler).__name__}"
        )
    generators = [torch.Generator().manual_seed(s ^ ANCESTRAL_SALT) for s in seeds]
    original = scheduler.step

    def step(model_output, timestep, sample, *args, **kwargs):
        index = int((scheduler.timesteps - timestep).abs().argmin().item())
        sigma, sigma_next = scheduler.sigmas[index : index + 2].tolist()
        down, up = ancestral_sigmas(sigma, sigma_next, eta)
        result = original(model_output, timestep, sample, *args, **kwargs)
        if up == 0.0:
            return result
        noise = torch.cat(
            [torch.randn((1, *sample.shape[1:]), generator=g) for g in generators]
        ).to(sample.device)
        moved = sample.float() + (down - sigma) * model_output.float() + up * noise
        moved = moved.to(model_output.dtype)
        if isinstance(result, tuple):
            return (moved, *result[1:])
        result.prev_sample = moved
        return result

    scheduler.step = step
    try:
        yield
    finally:
        scheduler.step = original


TF_SITE = "up_blocks.0.upsamplers.0"
TF_DIRECTIONS = 8
TF_BAND = 2.0
TF_SAMPLES = 25
TF_SEED_OFFSET = 50
TF_ALPHA_SEED = 7_000_000


def tf_directions(
    samples: torch.Tensor, count: int = TF_DIRECTIONS
) -> tuple[torch.Tensor, torch.Tensor]:
    x = samples.flatten(1).float()
    x = x - x.mean(0, keepdim=True)
    _, eigvecs = torch.linalg.eigh((x @ x.T).double())
    top = eigvecs.flip(1)[:, :count].T.float()
    directions = F.normalize(top @ x, dim=-1)
    return directions, (x @ directions.T).std(0, unbiased=False)


def tf_alphas(seed: int, step: int, count: int, band: float = TF_BAND) -> torch.Tensor:
    generator = torch.Generator().manual_seed(TF_ALPHA_SEED + 1009 * seed + step)
    return (2.0 * torch.rand(count, generator=generator) - 1.0) * band


def _count_unet_calls(unet, state: dict, last: int | None = None):
    def hook(_module, _args):  # noqa: ARG001
        state["step"] += 1
        if last is not None and state["step"] > last:
            raise _TFCaptured

    return unet.register_forward_pre_hook(hook)


class _TFCaptured(Exception):
    pass


@contextlib.contextmanager
def rediverse_tf(
    pipe,
    directions: dict[int, tuple[torch.Tensor, torch.Tensor]] | None,
    seeds: list[int],
    band: float = TF_BAND,
    site: str = TF_SITE,
):
    if not directions:
        yield
        return

    state = {"step": -1}
    alphas = {
        step: torch.stack([tf_alphas(seed, step, len(s), band) for seed in seeds])
        for step, (_, s) in directions.items()
    }

    def add(_module, _args, output):  # noqa: ARG001
        if state["step"] not in directions:
            return None
        u, s = directions[state["step"]]
        if output.shape[0] != 2 * len(seeds):
            raise ValueError(
                f"{site} saw batch {output.shape[0]}, not 2 x {len(seeds)}"
            )
        alpha = alphas[state["step"]].to(u.device)
        offset = ((alpha * s.to(u.device)) @ u).view(len(seeds), *output.shape[1:])
        return output + torch.cat([offset, offset]).to(output.dtype)

    hooks = [
        _count_unet_calls(pipe.unet, state),
        pipe.unet.get_submodule(site).register_forward_hook(add),
    ]
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()


TR_THETA = 45.0
TR_LO = 0.9
TR_PARALLEL = 0.99
TR_SEARCH = 1 << 26
TR_SALT = 0x7E9E1
TR_SITES = {
    "all": ("down_blocks.", "mid_block.", "up_blocks."),
    "down_mid": ("down_blocks.", "mid_block."),
    "up": ("up_blocks.",),
}


def nearest_other(
    unit: torch.Tensor, owner: torch.Tensor, dtype, budget: int = TR_SEARCH
) -> torch.Tensor:
    total = unit.shape[0]
    keys = unit.to(dtype)
    rows = max(1, budget // total)
    nearest = torch.empty(total, dtype=torch.long, device=unit.device)
    for start in range(0, total, rows):
        stop = min(start + rows, total)
        similarity = keys[start:stop] @ keys.T
        similarity.masked_fill_(owner[start:stop, None] == owner[None, :], -math.inf)
        nearest[start:stop] = similarity.argmax(-1)
    return nearest


def token_push(
    tokens: torch.Tensor,
    delta: float,
    theta: float = TR_THETA,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    batch, count, dim = tokens.shape
    if batch < 2 or delta <= 0.0:
        return tokens

    flat = tokens.reshape(batch * count, dim).float()
    unit = F.normalize(flat, dim=-1)
    owner = torch.arange(batch, device=tokens.device).repeat_interleave(count)
    nearest = nearest_other(unit, owner, tokens.dtype)
    ref = unit[nearest]
    cos = (unit * ref).sum(-1, keepdim=True)
    away = F.normalize(cos * unit - ref, dim=-1)

    parallel = (cos.squeeze(-1) > TR_PARALLEL).nonzero().squeeze(-1)
    if parallel.numel():
        pair = torch.minimum(parallel, nearest[parallel])
        keys, slot = torch.unique(pair, return_inverse=True)
        draw = torch.randn(len(keys), dim, generator=generator, device=unit.device)[
            slot
        ]
        draw = torch.where((parallel == pair)[:, None], draw, -draw)
        here = unit[parallel]
        away[parallel] = F.normalize(
            draw - (draw * here).sum(-1, keepdim=True) * here, dim=-1
        )

    moved = unit + math.tan(math.radians(delta)) * away
    past = (moved * ref).sum(-1, keepdim=True) < 0
    moved = torch.where(past, unit - cos * ref, moved)
    pushed = F.normalize(moved, dim=-1) * flat.norm(dim=-1, keepdim=True)
    eligible = cos > math.cos(math.radians(theta))
    return torch.where(eligible, pushed, flat).view(tokens.shape).to(tokens.dtype)


def density_correct(rows: torch.Tensor, batch: int) -> torch.Tensor:
    uncond = rows[:batch].float()
    clean = rows[batch : 2 * batch].float()
    shift = rows[2 * batch :].float() - clean
    toward = F.normalize(clean - uncond, dim=1)
    along = (shift * toward).sum(1, keepdim=True)
    shift = torch.where(along < 0, shift - along * toward, shift)
    return torch.cat([rows[: 2 * batch], (clean + shift).to(rows.dtype)])


@contextlib.contextmanager
def token_repel(
    pipe,
    seeds: list[int],
    num_inference_steps: int,
    delta: float,
    theta: float = TR_THETA,
    lo: float = TR_LO,
    preserve: bool = False,
    sites: str = "all",
):
    if sites not in TR_SITES:
        raise ValueError(f"token repel sites must be one of {list(TR_SITES)}")
    batch = len(seeds)
    if delta <= 0.0 or batch < 2:
        yield
        return
    if delta >= 90.0:
        raise ValueError(f"token repel delta must be under 90 degrees, not {delta}")

    unet = pipe.unet
    state = {"step": -1}
    generator = torch.Generator(device=unet.device).manual_seed(TR_SALT ^ seeds[0])

    def on() -> bool:
        return progress(state["step"], num_inference_steps) >= lo

    def push(_module, _args, output):  # noqa: ARG001
        if not on():
            return None
        if output.shape[0] != (3 if preserve else 2) * batch:
            raise ValueError(f"attn1 saw batch {output.shape[0]} for {batch} seeds")
        return torch.cat(
            [output[:-batch], token_push(output[-batch:], delta, theta, generator)]
        )

    def correct(_module, _args, output):  # noqa: ARG001
        if not on():
            return None
        if isinstance(output, tuple):
            return (density_correct(output[0], batch), *output[1:])
        return density_correct(output, batch)

    hooks = [_count_unet_calls(unet, state)]
    hooks += [
        module.register_forward_hook(push)
        for name, module in unet.named_modules()
        if name.endswith(".attn1") and name.startswith(TR_SITES[sites])
    ]

    had_forward = "forward" in vars(unet)
    original = unet.forward
    if preserve:
        hooks += [
            block.register_forward_hook(correct)
            for block in [*unet.down_blocks, unet.mid_block]
        ]

        def widen(x: torch.Tensor) -> torch.Tensor:
            return torch.cat([x, x[batch:]])

        def narrow(x: torch.Tensor) -> torch.Tensor:
            return torch.cat([x[:batch], x[2 * batch :]])

        def forward(sample, timestep, *args, **kwargs):
            if not on():
                return original(sample, timestep, *args, **kwargs)
            if sample.shape[0] != 2 * batch:
                raise ValueError(f"unet saw batch {sample.shape[0]}, not 2 x {batch}")
            if args:
                args = (widen(args[0]), *args[1:])
            else:
                kwargs["encoder_hidden_states"] = widen(kwargs["encoder_hidden_states"])
            if kwargs.get("added_cond_kwargs"):
                kwargs["added_cond_kwargs"] = {
                    k: widen(v) for k, v in kwargs["added_cond_kwargs"].items()
                }
            if torch.is_tensor(timestep) and timestep.ndim and len(timestep) > 1:
                timestep = widen(timestep)
            out = original(widen(sample), timestep, *args, **kwargs)
            if isinstance(out, tuple):
                return (narrow(out[0]), *out[1:])
            return type(out)(sample=narrow(out.sample))

        unet.forward = forward

    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()
        if had_forward:
            unet.forward = original
        elif "forward" in vars(unet):
            del unet.forward


def anchor_generate(
    pipe,
    positive: torch.Tensor,
    positive_pooled: torch.Tensor,
    negative: torch.Tensor,
    negative_pooled: torch.Tensor,
    seeds: list[int],
    use_lora: bool = True,
    strength: float = 0.8,
    guidance: float = 7.0,
    width: int = 832,
    height: int = 1216,
    num_inference_steps: int = NUM_INFERENCE_STEPS,
    alpha: float = 0.4,
    sigma: float = 0.2,
    cutover: float = 0.8,
    sigma_cutover: float = 0.8,
    offset: float = 0.0,
    gamma: float = 1.0,
    latent_lf: float = 1.0,
    prior_strength: float = NOISE_LF_STRENGTH,
    cond_sigma: float = 0.0,
    cond_lo: float = COND_LO,
    cond_hi: float = COND_HI,
    pg_strength: float = 0.0,
    pg_lo: float = PG_LO,
    pg_hi: float = PG_HI,
    pg_space: str = "latent",
    tr_delta: float = 0.0,
    tr_theta: float = TR_THETA,
    tr_lo: float = TR_LO,
    tr_preserve: bool = False,
    tr_sites: str = "all",
    eta: float = 0.0,
):
    batch = len(seeds)
    last_step = num_inference_steps - 1

    positive = positive.expand(batch, -1, -1)
    negative = negative.expand(batch, -1, -1)
    positive_pooled = positive_pooled.expand(batch, -1)
    negative_pooled = negative_pooled.expand(batch, -1)

    switch = AdapterSwitch(pipe)
    if use_lora:
        switch.apply(*step_adapters(0, num_inference_steps, strength))
    else:
        pipe.disable_lora()

    jitter_generator = torch.Generator(device=positive.device).manual_seed(
        seeds[0] ^ 0x5EED
    )
    anchor_at, raw_guidance = anchor_plan(
        positive,
        positive_pooled,
        negative,
        negative_pooled,
        num_inference_steps,
        guidance,
        alpha,
        sigma,
        cutover,
        sigma_cutover,
        jitter_generator,
    )
    positive_at = cond_noise_plan(
        positive,
        positive_pooled,
        seeds,
        num_inference_steps,
        cond_sigma,
        cond_lo,
        cond_hi,
    )

    def callback(p, step_index, timestep, callback_kwargs):  # noqa: ARG001
        if use_lora and step_index < last_step:
            switch.apply(*step_adapters(step_index + 1, num_inference_steps, strength))

        p._guidance_scale = raw_guidance(min(step_index + 1, last_step))

        anchor, anchor_pooled = anchor_at(min(step_index + 1, last_step))
        step_positive, step_pooled = positive_at(min(step_index + 1, last_step))
        callback_kwargs["prompt_embeds"] = torch.cat([anchor, step_positive])
        callback_kwargs["add_text_embeds"] = torch.cat([anchor_pooled, step_pooled])
        return callback_kwargs

    pipe.scheduler.set_timesteps(num_inference_steps, device=pipe.unet.device)
    generators = [torch.Generator(device="cuda").manual_seed(s) for s in seeds]
    scale = pipe.vae_scale_factor
    latents = prior_latents(
        (batch, pipe.unet.config.in_channels, height // scale, width // scale),
        generators,
        pipe.unet.device,
        pipe.unet.dtype,
        init_sigma=float(pipe.scheduler.init_noise_sigma),
        lf=latent_lf,
        strength=prior_strength,
    )

    start_anchor, start_anchor_pooled = anchor_at(0)
    start_positive, start_positive_pooled = positive_at(0)

    try:
        with (
            lie_about_noise(pipe, offset, gamma),
            ancestral_noise(pipe, seeds, eta),
            particle_guidance(
                pipe, num_inference_steps, pg_strength, pg_lo, pg_hi, pg_space
            ),
            token_repel(
                pipe,
                seeds,
                num_inference_steps,
                tr_delta,
                tr_theta,
                tr_lo,
                tr_preserve,
                tr_sites,
            ),
        ):
            result = pipe(
                prompt_embeds=start_positive,
                pooled_prompt_embeds=start_positive_pooled,
                negative_prompt_embeds=start_anchor,
                negative_pooled_prompt_embeds=start_anchor_pooled,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                guidance_scale=raw_guidance(0),
                generator=generators,
                latents=latents,
                callback_on_step_end=callback,
                callback_on_step_end_tensor_inputs=[
                    "latents",
                    "prompt_embeds",
                    "add_text_embeds",
                ],
            )
        return result.images
    finally:
        pipe.disable_lora()
        torch.cuda.empty_cache()


@torch.no_grad()
def tf_estimate(
    pipe,
    positive: torch.Tensor,
    positive_pooled: torch.Tensor,
    negative: torch.Tensor,
    negative_pooled: torch.Tensor,
    seeds: list[int],
    steps: list[int],
    batch: int = 8,
    count: int = TF_DIRECTIONS,
    site: str = TF_SITE,
    **sampling,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    state = {"step": -1}
    captured: dict[int, list] = {step: [] for step in steps}

    def grab(_module, _args, output):  # noqa: ARG001
        if state["step"] in captured:
            captured[state["step"]].append(output[output.shape[0] // 2 :].clone())

    hooks = [
        _count_unet_calls(pipe.unet, state, max(steps)),
        pipe.unet.get_submodule(site).register_forward_hook(grab),
    ]
    try:
        for start in range(0, len(seeds), batch):
            state["step"] = -1
            try:
                anchor_generate(
                    pipe,
                    positive,
                    positive_pooled,
                    negative,
                    negative_pooled,
                    seeds=seeds[start : start + batch],
                    use_lora=False,
                    **sampling,
                )
            except _TFCaptured:
                pass
    finally:
        for hook in hooks:
            hook.remove()
    return {
        step: tf_directions(torch.cat(rows), count) for step, rows in captured.items()
    }
