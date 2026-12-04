import argparse
import contextlib
import math
import os
import random
import string
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

import torch
from PIL import Image
from torch.nn.attention import SDPBackend, sdpa_kernel

from .cache import (
    BucketSampler,
    blend_masks,
    compact_text,
    load_cache,
    pack_text,
    save_cache,
    stack_text,
)
from .chain import (
    AdapterSwitch,
    ChainGuide,
    ChainRepel,
    Teacher,
    _unet_eps,
    active_adapters,
    install_repel,
    normalize_grad,
    rollout_chain,
    sample_grad_window,
    save_chain_lora,
)
from .dataset import (
    build_time_ids,
    has_alpha,
    prepare_sample,
    shuffle_buffer_size,
)
from .encoder.mask_builder import (
    SubjectMaskBuilder,
    _gaussian_blur,
    normalize_mask,
    percentile_normalize,
    relative_normalize,
)
from .encoder.attn_mask import CrossAttentionCapture, _CapturingProcessor
from .encoding import (
    CHUNK_LENGTH,
    HIDDEN_SPLIT,
    MAX_CHUNKS,
    POOLED_DIM,
    active_chunks,
    encode_prompt,
    pack_chunks,
    rms_scaled_noise,
    sampling_chunk_mask,
    split_clauses,
    subset_caption,
)
from .model import (
    EARLY_SEG,
    NUM_INFERENCE_STEPS,
    SEGMENT_TIMESTEP_RANGES,
    fuse_lora,
    get_lora_config,
)
from .curate import basin_radius, select
from .eval import (
    PROMPTS,
    TEXTUAL_PROMPTS,
    TEXTUAL_THRESHOLD,
    _UNRECORDED_NEGATIVE,
    _base_row,
    adherence,
    angular_spread,
    first_prompts,
    mean_se,
    paired_deltas,
    radius,
    reusable_base,
    space_deltas,
    space_summary,
    textual_probability,
)
from .features import SPACES, VGG_BLOCKS, VGG_LAYERS, project, vgg_stats
from .inference import make_two_row_grid
from .io import load_lora, load_optim, prune_optim, save_lora, save_optim
from .loss import compute_diffusion_loss, min_snr_weight
from .rl import (
    APP_DEFAULTS,
    SPACE_DEFAULTS,
    SPACE_PRESETS,
    PRESETS,
    adapter_exposure,
    ceiling_penalty,
    clip_by_exposure,
    composed_prompt,
    decode_pixels,
    draw_settings,
    fit_style_frame,
    floor_penalty,
    load_style_frame,
    random_settings,
    scaled_bucket,
    style_gap,
    term_latent_grads,
    unit_range,
)
from .sampler import (
    ALL_SEGMENTS,
    COND_HI,
    COND_LO,
    COND_NOISE_SALT,
    PG_HI,
    PG_LO,
    PG_POOL,
    PG_SEMANTIC_SIDE,
    PG_SPACES,
    TF_BAND,
    TF_SITE,
    TR_PARALLEL,
    TR_SITES,
    adapter_weights,
    cond_noise_plan,
    density_correct,
    deterministic_grad,
    early_weight,
    lied_timestep,
    nearest_other,
    particle_guidance,
    pg_embedder,
    pg_eps,
    pg_grid,
    prior_deviation,
    prior_latents,
    repulsion,
    rediverse_tf,
    step_adapter_weights,
    step_adapters,
    tf_alphas,
    tf_directions,
    token_push,
    token_repel,
)
from .scheduler import (
    LATENT_DC_STD,
    LATENT_MEAN,
    NOISE_LF_STRENGTH,
    PRIOR_DC,
    PRIOR_LEVELS,
    TERMINAL_LEAK,
    SpatiallyVaryingDDPMScheduler,
    compute_spatial_noise_scale,
    lowfreq_field,
    lowfreq_noise,
)
from .scorer import square_views
from .timeline import record_steps, region_errors, shown_steps
from .train import (
    DISCREPANCY_MAX_T,
    apply_conditioning_augmentation,
    cache_path,
    check_resume,
    finite_stages,
    first_nonfinite,
    mask_and_noise,
    segment_plan,
    TIMESTEP_RANGES,
)

INIT_SIGMA = 11.5203

MEASURED_BLOCK_VARIANCE = {8: 0.5978, 16: 0.5075, 32: 0.3966, 64: 0.2995}
MEASURED_DC_VARIANCE = 0.2554

_failures: list[str] = []


def check(name: str, condition, detail: str = "") -> None:
    passed = bool(condition)
    print(("PASS  " if passed else "FAIL  ") + name + (f"  {detail}" if detail else ""))
    if not passed:
        _failures.append(name)


def make_scheduler():
    scheduler = SpatiallyVaryingDDPMScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        steps_offset=1,
        timestep_spacing="leading",
    )
    scheduler.set_timesteps(30)
    return scheduler


class _DummyUNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(4, 4, 3, padding=1)
        self.seen_added_cond = "unset"

    def forward(self, sample, t, encoder_hidden_states=None, **kwargs):  # noqa: ARG002
        self.seen_added_cond = kwargs.get("added_cond_kwargs", "missing")
        self.seen_mask = kwargs.get("encoder_attention_mask", "missing")
        return SimpleNamespace(sample=self.conv(sample.float()))


class _DummyTokenizer:
    bos_token_id = 49406
    eos_token_id = 49407

    def __init__(self, pad_token_id=49407):
        self.pad_token_id = pad_token_id
        self._ids: dict = {}
        self._words: dict = {}

    def __call__(
        self,
        text,
        add_special_tokens=False,  # noqa: ARG002
        truncation=True,  # noqa: ARG002
        max_length=150,  # noqa: ARG002
    ):
        ids = []
        for word in text.lower().split():
            if word not in self._ids:
                self._ids[word] = len(self._ids) + 1
                self._words[self._ids[word]] = word
            ids.append(self._ids[word])
        return {"input_ids": ids[:max_length]}

    def convert_ids_to_tokens(self, token_id):
        return self._words.get(int(token_id), "")


class _DummyTextEncoder(torch.nn.Module):
    def __init__(self, hidden, projection=None):
        super().__init__()
        self.embedding = torch.nn.Embedding(49408, hidden)
        self.projection = (
            None if projection is None else torch.nn.Linear(hidden, projection)
        )

    def forward(self, input_ids, output_hidden_states=False):  # noqa: ARG002
        self.seen_input_ids = input_ids
        hidden = self.embedding(input_ids)
        output = SimpleNamespace(
            hidden_states=[hidden, hidden, hidden], last_hidden_state=hidden
        )
        if self.projection is not None:
            output.text_embeds = self.projection(hidden.mean(1))
        return output


def _block_variance(x: torch.Tensor, stride: int) -> float:
    if stride >= min(x.shape[-2:]):
        return x.mean(dim=(2, 3)).pow(2).mean().item()
    return torch.nn.functional.avg_pool2d(x, stride).pow(2).mean().item()


def test_lowfreq_noise(scheduler):
    print("\n--- low-frequency noise prior ---")
    latents = torch.zeros(6, 4, 128, 128)
    noise = lowfreq_noise(latents)

    check("shape preserved", noise.shape == latents.shape, str(tuple(noise.shape)))
    check("dtype preserved", noise.dtype == latents.dtype)

    rms = noise.pow(2).flatten(1).mean(1).sqrt()
    check(
        "per-sample RMS is 1 (variance invariant held)",
        torch.allclose(rms, torch.ones_like(rms), atol=1e-4),
        f"rms={[round(v, 5) for v in rms.tolist()[:3]]}",
    )

    terminal = scheduler.alphas_cumprod[-1].item()
    check(
        "TERMINAL_LEAK is the t=999 signal/noise amplitude ratio",
        abs(TERMINAL_LEAK - (terminal / (1 - terminal)) ** 0.5) < 5e-4,
        f"{TERMINAL_LEAK} vs {(terminal / (1 - terminal)) ** 0.5:.5f}",
    )

    torch.manual_seed(0)
    std = torch.tensor(LATENT_DC_STD).view(1, 4, 1, 1)
    field = lowfreq_field((400, 4, 128, 128)) / std
    profile = {s: _block_variance(field, s) for s in (8, 16, 32, 64, 128)}
    targets = {s: v / MEASURED_DC_VARIANCE for s, v in MEASURED_BLOCK_VARIANCE.items()}
    targets[128] = 1.0
    worst = max(abs(profile[s] / targets[s] - 1.0) for s in targets)
    check(
        "the field reproduces the measured latent spectrum, stride 8 to DC",
        worst < 0.12,
        " ".join(f"s{s}:{profile[s]:.2f}/{targets[s]:.2f}" for s in targets),
    )

    for height, width in ((104, 152), (192, 80)):
        odd = lowfreq_field((300, 4, height, width)) / std
        dc = odd.mean(dim=(2, 3)).pow(2).mean().item()
        check(
            f"DC variance holds on a {width}x{height} latent",
            abs(dc - 1.0) < 0.2,
            f"{dc:.3f}",
        )

    bulk = torch.zeros(400, 4, 128, 128)
    torch.manual_seed(1)
    plain = lowfreq_noise(bulk, strength=0.0)
    torch.manual_seed(1)
    prior = lowfreq_noise(bulk)
    check(
        "strength=0 reduces to plain randn",
        abs(plain.mean(dim=(2, 3)).var().item() - 1.0 / (128 * 128)) < 1e-5,
    )

    leak_dc = terminal * MEASURED_DC_VARIANCE
    noise_dc = (1 - terminal) * (
        prior.mean(dim=(2, 3)).pow(2).mean().item()
        - plain.mean(dim=(2, 3)).pow(2).mean().item()
    )
    check(
        "strength=1 puts the added DC noise at parity with the terminal-SNR leak",
        0.7 < noise_dc / leak_dc < 1.4,
        f"added/leak {noise_dc / leak_dc:.2f}x",
    )

    leak_mid = terminal * MEASURED_BLOCK_VARIANCE[8]
    excess_mid = (1 - terminal) * (
        _block_variance(prior, 8) - _block_variance(plain, 8)
    )
    check(
        "mid frequencies stay near the leak too (the old pyramid put 35x)",
        excess_mid / leak_mid < 2.0,
        f"added/leak at stride 8 {excess_mid / leak_mid:.2f}x",
    )
    check(
        "survives latents smaller than every level",
        lowfreq_noise(torch.zeros(2, 4, 8, 6)).shape == (2, 4, 8, 6),
    )
    check(
        "the measured constants cover every SDXL latent channel",
        len(LATENT_MEAN) == len(LATENT_DC_STD) == 4,
    )


def test_min_snr(scheduler):
    print("\n--- min_snr_weight ---")
    t = torch.tensor([1, 100, 364, 628, 958])
    weight = min_snr_weight(scheduler.alphas_cumprod, t, 5.0)

    check(
        "batch mean is 1",
        abs(weight.mean().item() - 1.0) < 1e-5,
        f"mean={weight.mean():.6f}",
    )
    check(
        "high-SNR steps downweighted, low-SNR steps left flat",
        weight[0] < weight[1] < weight[2]
        and abs(weight[2].item() - weight[4].item()) < 1e-6,
        f"t=1:{weight[0]:.4f} t=100:{weight[1]:.4f} "
        f"t=364:{weight[2]:.4f} t=958:{weight[4]:.4f}",
    )

    late = min_snr_weight(scheduler.alphas_cumprod, torch.tensor([1, 364]), 5.0)
    check(
        "late segment 627x SNR span compressed",
        (late[1] / late[0]).item() > 50,
        f"ratio={(late[1] / late[0]).item():.1f}x",
    )


def test_loss_weighting(scheduler):
    print("\n--- loss weighting ---")
    unet = _DummyUNet()
    noisy = torch.randn(4, 4, 16, 16)
    noise = torch.randn(4, 4, 16, 16)
    embeddings = torch.randn(4, 154, 2048)
    added_cond = {"text_embeds": torch.randn(4, 1280), "time_ids": torch.zeros(4, 6)}
    t = torch.full((4,), 300, dtype=torch.long)

    def loss_for(mask_value):
        torch.manual_seed(1)
        return compute_diffusion_loss(
            unet,
            noisy,
            t,
            embeddings,
            noise,
            added_cond_kwargs=added_cond,
            mask=torch.full((4, 1, 16, 16), mask_value),
            bg_weight=0.25,
        ).item()

    sparse, dense = loss_for(0.05), loss_for(0.95)
    check(
        "added_cond_kwargs reaches the UNet",
        unet.seen_added_cond is added_cond,
        str(unet.seen_added_cond if isinstance(unet.seen_added_cond, str) else "dict"),
    )

    chunk_mask = torch.ones(4, 154)
    compute_diffusion_loss(
        unet,
        noisy,
        t,
        embeddings,
        noise,
        added_cond_kwargs=added_cond,
        encoder_attention_mask=chunk_mask,
    )
    check("encoder_attention_mask reaches the UNet", unet.seen_mask is chunk_mask)
    check(
        "loss scale no longer tracks mask coverage",
        abs(sparse - dense) < 1e-5,
        f"sparse={sparse:.6f} dense={dense:.6f}",
    )
    check(
        "unnormalized weighting would have differed 4x",
        abs((0.25 + 0.05) / (0.25 + 0.95) - 0.25) < 1e-9,
    )

    mask = torch.rand(4, 1, 16, 16)
    loss = compute_diffusion_loss(
        unet,
        noisy,
        t,
        embeddings,
        noise,
        mask=mask,
        bg_weight=0.25,
        alphas_cumprod=scheduler.alphas_cumprod,
        snr_gamma=5.0,
    )
    loss.backward()
    grad = unet.conv.weight.grad
    check(
        "loss backward reaches parameters",
        grad is not None and grad.abs().sum() > 0,
    )
    check(
        "snr_gamma=0 path still works",
        compute_diffusion_loss(
            unet, noisy, t, embeddings, noise, mask=mask, snr_gamma=0.0
        ).item()
        > 0,
    )

    scale = compute_spatial_noise_scale(mask, torch.tensor([0.9, 0.5, 0.2, 0.05]))
    scale_rms = scale.pow(2).flatten(1).mean(1).sqrt()
    check(
        "spatial noise scale still has E[scale^2]=1 per sample",
        torch.allclose(scale_rms, torch.ones_like(scale_rms), atol=1e-5),
    )


def test_bucket_sampler():
    print("\n--- BucketSampler ---")
    cached = [{"bucket": (1216, 832) if i < 100 else (832, 1216)} for i in range(140)]
    sampler = BucketSampler(cached, 2)

    check("buckets grouped", set(sampler.groups) == {(1216, 832), (832, 1216)})
    check("usable count", sampler.usable == 140)

    seen: dict[int, int] = {}
    duplicate_in_batch = False
    for _ in range(2000):
        batch = sampler.draw(2)
        ids = [id(item) for item in batch]
        duplicate_in_batch |= len(set(ids)) != len(ids)
        for key in ids:
            seen[key] = seen.get(key, 0) + 1

    check("no duplicates within a mini-batch", not duplicate_in_batch)
    check("every cached sample drawn", len(seen) == 140, f"{len(seen)}/140")

    counts = sorted(seen.values())
    check(
        "coverage near-uniform",
        counts[-1] / counts[0] <= 2.2,
        f"min={counts[0]} max={counts[-1]}",
    )


def test_conditioning_augmentation():
    print("\n--- conditioning augmentation ---")
    embeddings = torch.randn(8, 154, 2048)
    pooled = torch.randn(8, 1280)
    content = torch.ones(8, 154)
    empty = torch.zeros(1, 154, 2048)
    empty_pooled = torch.zeros(1, 1280)

    dropped, dropped_pooled, dropped_content = apply_conditioning_augmentation(
        embeddings,
        pooled,
        content,
        empty,
        empty_pooled,
        argparse.Namespace(
            cond_dropout_prob=1.0, cond_partial_prob=0.0, cond_partial_max=0.6
        ),
    )
    check("full dropout gives the empty embedding", dropped.abs().max() < 1e-6)
    check(
        "full dropout also empties the pooled embedding",
        dropped_pooled.abs().max() < 1e-6,
    )
    check("full dropout zeroes the content mask", dropped_content.abs().max() < 1e-6)

    torch.manual_seed(3)
    partial, partial_pooled, partial_content = apply_conditioning_augmentation(
        embeddings,
        pooled,
        content,
        empty,
        empty_pooled,
        argparse.Namespace(
            cond_dropout_prob=0.0, cond_partial_prob=1.0, cond_partial_max=0.6
        ),
    )
    scales = (partial / embeddings).flatten(1).mean(1)
    check(
        "partial conditioning lerps toward empty within cond_partial_max",
        bool(((scales > 0) & (scales <= 0.6001)).all()),
        f"scales={[round(v, 3) for v in scales.tolist()[:4]]}",
    )
    check(
        "content mask scaled by the same factor",
        torch.allclose(partial_content[:, 0], scales, atol=1e-3),
    )
    check(
        "pooled embedding is lerped by the same factor",
        torch.allclose((partial_pooled / pooled).flatten(1).mean(1), scales, atol=1e-2),
    )

    same, same_pooled, same_content = apply_conditioning_augmentation(
        embeddings,
        pooled,
        content,
        empty,
        empty_pooled,
        argparse.Namespace(
            cond_dropout_prob=0.0, cond_partial_prob=0.0, cond_partial_max=0.6
        ),
    )
    check(
        "both disabled is a no-op",
        torch.equal(same, embeddings)
        and torch.equal(same_pooled, pooled)
        and torch.equal(same_content, content),
    )


def test_predict_x0(scheduler):
    print("\n--- scheduler: predict_x0 inverts add_noise ---")
    grid = scheduler.timesteps
    reference = torch.randn(3, 4, 16, 16)
    noise = torch.randn(3, 4, 16, 16)
    t_end = grid[10].unsqueeze(0).expand(3)

    x_t = scheduler.add_noise(reference, noise, t_end)
    recovered = scheduler.predict_x0(x_t, noise, t_end)

    error_x0 = (recovered - reference).pow(2).mean().item()
    error_xt = (x_t - reference).pow(2).mean().item()
    check(
        "predict_x0 recovers the reference where raw x_t does not",
        error_x0 < 1e-8 < error_xt,
        f"err(x0_pred)={error_x0:.2e} err(x_t)={error_xt:.3f} t={int(t_end[0])}",
    )


def test_sampler_parity():
    print("\n--- sampler parity with reference copies ---")

    def ref_weights(step_index, strength):
        boundaries, half = [10, 20], 2
        for i, boundary in enumerate(boundaries):
            distance = step_index - boundary
            if abs(distance) <= half:
                t = (distance + half) / (2 * half)
                weights = [0.0, 0.0, 0.0]
                weights[i] = (1.0 - t) * strength
                weights[i + 1] = t * strength
                return weights
        weights = [0.0, 0.0, 0.0]
        if step_index < boundaries[0]:
            weights[0] = strength
        elif step_index < boundaries[1]:
            weights[1] = strength
        else:
            weights[2] = strength
        return weights

    check(
        "sampler.adapter_weights matches the reference copy across the schedule",
        all(adapter_weights(i, 0.8) == ref_weights(i, 0.8) for i in range(30)),
    )

    def ref_prior_latents(shape, generators, device, dtype, init_sigma, lf=1.0):
        def ref_field(shape, generator, device):
            batch, channels, height, width = shape
            field = PRIOR_DC * torch.randn(
                (batch, channels, 1, 1), generator=generator, device=device
            )
            field = field.expand(batch, channels, height, width)
            for stride, amplitude in PRIOR_LEVELS:
                low = torch.randn(
                    (batch, channels, -(-height // stride), -(-width // stride)),
                    generator=generator,
                    device=device,
                )
                field = field + amplitude * torch.nn.functional.interpolate(
                    low, size=(height, width), mode="bilinear", align_corners=False
                )
            std = torch.tensor(LATENT_DC_STD[:channels], device=device)
            return field * std.view(1, channels, 1, 1)

        batch, channels, height, width = shape
        sigma = max(init_sigma**2 - 1.0, 0.0) ** 0.5
        deviation = (1.0 + NOISE_LF_STRENGTH * (TERMINAL_LEAK * sigma) ** 2) ** 0.5
        mean = torch.tensor(LATENT_MEAN[:channels], device=device).view(
            1, channels, 1, 1
        )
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
                field = ref_field((1, channels, height, width), generator, device)
                noise = noise + lf * (mean + deviation * field) / init_sigma
            samples.append(noise)
        return torch.cat(samples).to(dtype)

    shape = (2, 4, 64, 48)
    matches = True
    for lf in (0.0, 0.5, 1.0):
        mine = prior_latents(
            shape,
            [torch.Generator().manual_seed(7 + i) for i in range(shape[0])],
            "cpu",
            torch.float32,
            init_sigma=INIT_SIGMA,
            lf=lf,
        )
        theirs = ref_prior_latents(
            shape,
            [torch.Generator().manual_seed(7 + i) for i in range(shape[0])],
            "cpu",
            torch.float32,
            init_sigma=INIT_SIGMA,
            lf=lf,
        )
        matches = matches and bool(torch.equal(mine, theirs))
    check("sampler.prior_latents matches the reference copy across lf", matches)

    plain = prior_latents(
        shape,
        [torch.Generator().manual_seed(3 + i) for i in range(shape[0])],
        "cpu",
        torch.float32,
        init_sigma=INIT_SIGMA,
        lf=0.0,
    )
    reference = torch.cat(
        [
            torch.randn((1, 4, 64, 48), generator=torch.Generator().manual_seed(3 + i))
            for i in range(2)
        ]
    )
    check("lf=0 is exactly the generator's plain randn", torch.equal(plain, reference))

    def original_lie(schedule, timestep, offset, gamma):
        last = len(schedule) - 1
        told = min(
            1.0,
            max(
                0.0,
                (1.0 - (schedule - timestep).abs().argmin().item() / max(last, 1))
                ** gamma
                + offset,
            ),
        )
        return torch.lerp(
            schedule[int((1.0 - told) * last)].float(),
            schedule[min(int((1.0 - told) * last) + 1, last)].float(),
            (1.0 - told) * last % 1.0,
        )

    schedule = make_scheduler().timesteps.float()
    same = all(
        torch.allclose(
            lied_timestep(schedule, index, offset, gamma),
            original_lie(schedule, schedule[index], offset, gamma),
        )
        for offset, gamma in ((0.0, 0.8), (0.1, 1.0), (-0.2, 1.5))
        for index in range(len(schedule))
    )
    check("lied_timestep reproduces the original lie_about_noise", same)

    def ref_early_weight(step_index, lo, hi):
        step_progress = 1.0 - step_index / (NUM_INFERENCE_STEPS - 1)
        if step_progress >= hi:
            return 1.0
        if step_progress <= lo:
            return 0.0
        return (step_progress - lo) / (hi - lo)

    check(
        "sampler.early_weight matches the reference copy for both windows",
        all(
            early_weight(i, NUM_INFERENCE_STEPS, lo, hi) == ref_early_weight(i, lo, hi)
            for lo, hi in ((COND_LO, COND_HI), (PG_LO, PG_HI))
            for i in range(NUM_INFERENCE_STEPS)
        ),
    )

    def ref_cond_noise_plan(positive, positive_pooled, seeds, sigma):
        if sigma <= 0.0:
            return lambda step_index: (positive, positive_pooled)  # noqa: ARG005
        noise, pooled_noise = [], []
        for row, row_seed in enumerate(seeds):
            generator = torch.Generator(device=positive.device).manual_seed(
                row_seed ^ COND_NOISE_SALT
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

        def positive_at(step_index):
            weight = ref_early_weight(step_index, COND_LO, COND_HI)
            if weight == 0.0:
                return positive, positive_pooled
            return (
                positive + weight * embed_noise,
                positive_pooled + weight * pooled_offset,
            )

        return positive_at

    torch.manual_seed(11)
    positive = torch.randn(1, 77, 2048).expand(3, -1, -1)
    pooled = torch.randn(1, POOLED_DIM).expand(3, -1)
    seeds = [47, 48, 49]
    mine = cond_noise_plan(
        positive, pooled, seeds, NUM_INFERENCE_STEPS, 0.4, COND_LO, COND_HI
    )
    theirs = ref_cond_noise_plan(positive, pooled, seeds, 0.4)
    check(
        "sampler.cond_noise_plan matches the reference copy at every step",
        all(
            torch.equal(mine(i)[0], theirs(i)[0])
            and torch.equal(mine(i)[1], theirs(i)[1])
            for i in range(NUM_INFERENCE_STEPS)
        ),
    )

    def ref_pg_grid(height, width, space):
        if space == "latent":
            return max(1, height // PG_POOL), max(1, width // PG_POOL)
        scale = PG_SEMANTIC_SIDE / min(height, width)
        return max(1, round(height * scale)), max(1, round(width * scale))

    def ref_flat(coarse):
        return coarse.flatten(1)

    @contextlib.contextmanager
    def ref_deterministic_grad():
        cudnn = torch.backends.cudnn
        saved = cudnn.deterministic, cudnn.benchmark
        cudnn.deterministic, cudnn.benchmark = True, False
        try:
            with sdpa_kernel(SDPBackend.MATH):
                yield
        finally:
            cudnn.deterministic, cudnn.benchmark = saved

    def ref_repulsion(x0, grid, embed=ref_flat):
        batch, _, height, width = x0.shape
        none = torch.zeros(x0.shape, dtype=torch.float32, device=x0.device)
        if batch < 2:
            return none
        coarse = torch.nn.functional.adaptive_avg_pool2d(x0.detach().float(), grid)
        off_diagonal = ~torch.eye(batch, dtype=torch.bool, device=x0.device)
        with torch.enable_grad(), ref_deterministic_grad():
            coarse.requires_grad_(True)
            features = embed(coarse).float().flatten(1)
            diff = features[:, None, :] - features[None, :, :]
            dist2 = diff.pow(2).sum(-1)[off_diagonal]
            bandwidth = float(dist2.detach().median()) / math.log(batch)
            if bandwidth <= 0.0:
                return none
            potential = torch.exp(-dist2 / bandwidth).sum()
            (gradient,) = torch.autograd.grad(potential, coarse)
        field = torch.nn.functional.interpolate(
            -gradient, size=(height, width), mode="bilinear", align_corners=False
        )
        rms = float(field.pow(2).mean().sqrt())
        if not math.isfinite(rms) or rms <= 0.0:
            return none
        return field / rms

    sizes = [(152, 104), (128, 128), (104, 152), (96, 168)]
    check(
        "sampler.pg_grid matches the reference copy in both spaces",
        all(
            pg_grid(h, w, space) == ref_pg_grid(h, w, space)
            for h, w in sizes
            for space in PG_SPACES
        ),
    )

    x0 = torch.randn(4, 4, 152, 104)
    latent_grid = pg_grid(152, 104, "latent")
    gap = (
        (repulsion(x0, latent_grid) - ref_repulsion(x0, latent_grid)).abs().max().item()
    )
    check(
        "sampler.repulsion (latent) matches the reference copy",
        gap < 1e-6 and not ref_repulsion(x0[:1], latent_grid).any(),
        f"max gap {gap:.2e}",
    )

    torch.manual_seed(11)
    projection = torch.randn(4 * 6 * 4, 16)

    def toy(coarse):
        return torch.nn.functional.normalize(
            torch.tanh(coarse.flatten(1) @ projection), dim=-1
        )

    toy_gap = (
        (repulsion(x0, (6, 4), toy) - ref_repulsion(x0, (6, 4), toy)).abs().max().item()
    )
    check(
        "sampler.repulsion through a nonlinear embedder matches the reference copy",
        toy_gap < 1e-6,
        f"max gap {toy_gap:.2e}",
    )

    def ref_nearest_other(unit, owner, dtype, budget=1 << 26):
        total = unit.shape[0]
        keys = unit.to(dtype)
        rows = max(1, budget // total)
        nearest = torch.empty(total, dtype=torch.long, device=unit.device)
        for start in range(0, total, rows):
            stop = min(start + rows, total)
            similarity = keys[start:stop] @ keys.T
            similarity.masked_fill_(
                owner[start:stop, None] == owner[None, :], -math.inf
            )
            nearest[start:stop] = similarity.argmax(-1)
        return nearest

    def ref_token_push(tokens, delta, theta=45.0, generator=None):
        normalize = torch.nn.functional.normalize
        batch, count, dim = tokens.shape
        if batch < 2 or delta <= 0.0:
            return tokens
        flat = tokens.reshape(batch * count, dim).float()
        unit = normalize(flat, dim=-1)
        owner = torch.arange(batch, device=tokens.device).repeat_interleave(count)
        nearest = ref_nearest_other(unit, owner, tokens.dtype)
        ref = unit[nearest]
        cos = (unit * ref).sum(-1, keepdim=True)
        away = normalize(cos * unit - ref, dim=-1)
        parallel = (cos.squeeze(-1) > 0.99).nonzero().squeeze(-1)
        if parallel.numel():
            pair = torch.minimum(parallel, nearest[parallel])
            keys, slot = torch.unique(pair, return_inverse=True)
            draw = torch.randn(len(keys), dim, generator=generator, device=unit.device)[
                slot
            ]
            draw = torch.where((parallel == pair)[:, None], draw, -draw)
            here = unit[parallel]
            away[parallel] = normalize(
                draw - (draw * here).sum(-1, keepdim=True) * here, dim=-1
            )
        moved = unit + math.tan(math.radians(delta)) * away
        past = (moved * ref).sum(-1, keepdim=True) < 0
        moved = torch.where(past, unit - cos * ref, moved)
        pushed = normalize(moved, dim=-1) * flat.norm(dim=-1, keepdim=True)
        eligible = cos > math.cos(math.radians(theta))
        return torch.where(eligible, pushed, flat).view(tokens.shape).to(tokens.dtype)

    tokens = torch.randn(1, 12, 16) + 0.6 * torch.randn(3, 12, 16)
    tokens[1, 3] = tokens[0, 3]
    pushes = [
        (
            token_push(tokens, delta, 45.0, torch.Generator().manual_seed(2)),
            ref_token_push(tokens, delta, 45.0, torch.Generator().manual_seed(2)),
        )
        for delta in (10.0, 30.0)
    ]
    push_gap = max((a - b).abs().max().item() for a, b in pushes)
    check(
        "sampler.token_push matches the reference copy, twins included",
        push_gap == 0.0 and not torch.equal(pushes[0][0], tokens),
        f"max gap {push_gap:.2e}",
    )


def test_eval_metrics():
    print("\n--- eval metrics ---")
    torch.manual_seed(5)
    clustered = torch.nn.functional.normalize(
        torch.randn(1, 64).repeat(8, 1) + 0.01 * torch.randn(8, 64), dim=-1
    )
    varied = torch.nn.functional.normalize(torch.randn(8, 64), dim=-1)

    check(
        "angular spread separates clustered from varied",
        angular_spread(clustered) < 0.05 < angular_spread(varied),
        f"clustered={angular_spread(clustered):.4f} varied={angular_spread(varied):.4f}",
    )

    basin = torch.nn.functional.normalize(torch.randn(64), dim=-1)
    near = torch.nn.functional.normalize(
        basin.unsqueeze(0) + 0.01 * torch.randn(4, 64), dim=-1
    )
    check(
        "radius is near zero at the basin and large away from it",
        radius(near, basin) < 0.01 < radius(varied, basin),
        f"near={radius(near, basin):.5f} far={radius(varied, basin):.4f}",
    )
    check("adherence is a cosine", -1.0 <= adherence(varied, basin) <= 1.0)
    check(
        "single-sample angular spread is defined", angular_spread(clustered[:1]) == 0.0
    )


def test_paired_deltas():
    print("\n--- eval: paired deltas ---")
    torch.manual_seed(11)
    normalize = torch.nn.functional.normalize
    mean, se = mean_se(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    check(
        "mean_se matches the textbook values",
        abs(mean - 2.5) < 1e-12 and abs(se - 0.6454972) < 1e-6,
        f"mean={mean} se={se:.7f}",
    )

    basin = normalize(torch.randn(64), dim=-1)
    text = normalize(torch.randn(5, 64), dim=-1)
    base = [normalize(torch.randn(6, 64), dim=-1) for _ in range(5)]
    same = paired_deltas(base, base, basin, text)
    check(
        "identical sets give zero deltas and zero displacement",
        all(abs(row["delta"]) < 1e-6 for row in same.values()),
        str({k: round(v["delta"], 8) for k, v in same.items()}),
    )

    toward = [normalize(f + 0.6 * basin, dim=-1) for f in base]
    moved = paired_deltas(toward, base, basin, text)
    check(
        "moving every image toward the basin gives a negative radius delta",
        moved["radius"]["delta"] < 0 and moved["displacement"]["delta"] > 0,
        f"radius={moved['radius']['delta']:+.4f} "
        f"displacement={moved['displacement']['delta']:.4f}",
    )

    nudged = [normalize(f + 0.05 * torch.randn_like(f), dim=-1) for f in base]
    deltas = paired_deltas(nudged, base, basin, text)
    radius_a = 1 - torch.stack(nudged) @ basin
    radius_b = 1 - torch.stack(base) @ basin
    unpaired = (mean_se(radius_a)[1] ** 2 + mean_se(radius_b)[1] ** 2) ** 0.5
    check(
        "pairing shrinks the radius SE when images move little per seed",
        deltas["radius"]["se"] < unpaired / 3,
        f"paired={deltas['radius']['se']:.5f} unpaired={unpaired:.5f}",
    )
    check(
        "radius delta equals the difference of the unpaired means",
        abs(
            deltas["radius"]["delta"]
            - (radius(torch.cat(nudged), basin) - radius(torch.cat(base), basin))
        )
        < 1e-6,
    )

    d_text, d_plain = normalize(torch.randn(2, 64), dim=-1)
    probe = torch.stack([d_text] * len(TEXTUAL_PROMPTS) + [d_plain] * 3)
    plain_set = [
        normalize(d_plain + 0.2 * torch.randn(6, 64), dim=-1) for _ in range(5)
    ]
    wordy = [normalize(d_text + 0.2 * torch.randn(6, 64), dim=-1) for _ in range(5)]
    wordy[0] = normalize(plain_set[0] + 0.05 * torch.randn(6, 64), dim=-1)
    textual = paired_deltas(wordy, plain_set, basin, text, (probe, 100.0))
    p_wordy = textual_probability(torch.cat(wordy), probe, 100.0)
    p_base = textual_probability(torch.cat(plain_set), probe, 100.0)
    plain = (p_wordy <= TEXTUAL_THRESHOLD) & (p_base <= TEXTUAL_THRESHOLD)
    radius_rows = (torch.cat(plain_set) @ basin) - (torch.cat(wordy) @ basin)
    check(
        "the textual delta is the paired mean of p_text differences",
        abs(textual["textual"]["delta"] - (p_wordy - p_base).mean().item()) < 1e-6
        and textual["textual"]["delta"] > 0.5,
        f"{textual['textual']['delta']:+.3f}",
    )
    check(
        "radius_plain averages only the pairs where neither image is textual",
        textual["radius_plain"]["n"] == int(plain.sum()) == 6
        and abs(textual["radius_plain"]["delta"] - radius_rows[plain].mean().item())
        < 1e-6,
        f"n={textual['radius_plain']['n']}",
    )
    check(
        "without a probe the deltas carry no textual rows",
        "textual" not in deltas and "radius_plain" not in deltas,
    )


def test_space_metrics():
    print("\n--- eval: content and style spaces ---")
    torch.manual_seed(12)
    normalize = torch.nn.functional.normalize
    dim = sum(VGG_BLOCKS)
    scales = torch.rand(dim) * 100 + 0.01
    offsets = torch.randn(dim) * 50
    reference = torch.randn(40, dim) * scales + offsets
    raw = torch.randn(6, dim) * scales + offsets
    projected = project("style", raw, reference)
    check(
        "a style projection is unit norm",
        torch.allclose(projected.norm(dim=-1), torch.ones(6), atol=1e-5),
    )
    rescale = torch.rand(dim) * 10 + 0.1
    shift = torch.randn(dim) * 20
    again = project("style", raw * rescale + shift, reference * rescale + shift)
    check(
        "a style projection ignores per-channel units and offsets",
        torch.allclose(projected, again, atol=1e-4),
        f"max diff {(projected - again).abs().max().item():.2e}",
    )

    unit = torch.randn(400, dim)
    unit = (unit - unit.mean(0)) / unit.std(0)
    both = torch.zeros(1, dim)
    both[0, : VGG_BLOCKS[0]] = 1.0
    both[0, -VGG_BLOCKS[-1] :] = 1.0
    weighted = project("style", both, unit)[0]
    first = weighted[: VGG_BLOCKS[0]].norm().item()
    last = weighted[-VGG_BLOCKS[-1] :].norm().item()
    check(
        "each VGG layer block carries equal weight regardless of its width",
        abs(first - last) < 1e-3 * max(first, last),
        f"64-channel block {first:.4f}, 512-channel block {last:.4f}",
    )

    content = normalize(torch.randn(6, 768), dim=-1)
    check(
        "the content projection is the normalized DINOv2 embedding",
        torch.allclose(project("content", 3.0 * content, unit), content, atol=1e-6),
    )

    basin = {
        "content": normalize(torch.randn(768) + 0.3 * torch.randn(8, 768), dim=-1),
        "style": torch.randn(8, dim) * 0.3 + 2.0,
    }
    base = {
        "content": [normalize(torch.randn(5, 768), dim=-1) for _ in range(3)],
        "style": [torch.randn(5, dim) for _ in range(3)],
    }
    spaces = {s: {"basin": basin[s], "base": base[s]} for s in SPACES}
    same = space_deltas(base, base, spaces)
    check(
        "identical sets give zero content and style deltas",
        set(same)
        == {f"{s}_{m}" for s in SPACES for m in ("spread", "radius")}
        | {"style_distance", "style_basin_distance"}
        and all(abs(row["delta"]) < 1e-6 for row in same.values()),
        str({k: round(v["delta"], 8) for k, v in same.items()}),
    )
    toward = {
        "content": [
            normalize(f + 2.0 * basin["content"].mean(0), dim=-1)
            for f in base["content"]
        ],
        "style": [f + 0.8 * (basin["style"].mean(0) - f) for f in base["style"]],
    }
    moved = space_deltas(toward, base, spaces)
    check(
        "moving every image toward the basin gives negative content and style radius "
        "and a smaller Euclidean distance from the basin",
        moved["content_radius"]["delta"] < 0
        and moved["style_radius"]["delta"] < 0
        and moved["style_basin_distance"]["delta"] < 0,
        f"content {moved['content_radius']['delta']:+.4f} "
        f"style {moved['style_radius']['delta']:+.4f} "
        f"basin distance {moved['style_basin_distance']['delta']:+.4f}",
    )
    summary_toward = space_summary(toward, spaces)
    summary_base = space_summary(base, spaces)
    check(
        "every paired delta equals the difference of the pass summaries",
        set(summary_base) == set(moved)
        and all(
            abs(moved[k]["delta"] - (summary_toward[k] - summary_base[k])) < 1e-5
            for k in moved
        ),
    )

    pool = torch.cat([basin["style"]] + base["style"])

    def whiten(features):
        z = (features - pool.mean(0)) / (pool.std(0) + 1e-6)
        parts = torch.split(z, list(VGG_BLOCKS), dim=-1)
        return torch.cat([b / b.shape[-1] ** 0.5 for b in parts], -1)

    def mean_pair_distance(features):
        d = torch.cdist(features, features)
        return d[torch.triu(torch.ones_like(d, dtype=torch.bool), diagonal=1)].mean()

    hand = sum(float(mean_pair_distance(whiten(f))) for f in base["style"]) / 3
    centre = whiten(basin["style"]).mean(0)
    hand_basin = float((whiten(torch.cat(base["style"])) - centre).norm(dim=-1).mean())
    check(
        "style_distance is styledist.py's measure and style_basin_distance is the "
        "distance to the basin's mean in the same space",
        abs(summary_base["style_distance"] - hand) < 1e-4
        and abs(summary_base["style_basin_distance"] - hand_basin) < 1e-4,
        f"{summary_base['style_distance']:.5f} vs {hand:.5f}, "
        f"{summary_base['style_basin_distance']:.5f} vs {hand_basin:.5f}",
    )
    offset = 3.0 * pool.std(0) * torch.randn(dim)
    shifted = {
        "content": base["content"],
        "style": [f + offset for f in base["style"]],
    }
    drifted = space_deltas(shifted, base, spaces)
    check(
        "a shift shared by every image leaves style_distance alone and moves "
        "style_spread",
        abs(drifted["style_distance"]["delta"]) < 1e-4
        and abs(drifted["style_spread"]["delta"]) > 0.05,
        f"distance {drifted['style_distance']['delta']:+.2e} "
        f"spread {drifted['style_spread']['delta']:+.4f}",
    )


def test_base_reuse():
    print("\n--- eval: reusing a prior base pass ---")
    prompts = ["a girl", "a boy"]
    seeds = [[1000, 1001], [1100, 1101]]
    args = {"guidance": 7.0, "strength": 0.8, "adapter_path": "a", "base_from": ""}
    prior = {"prompts": prompts, "seed_list": seeds, "args": dict(args)}

    candidate = dict(args, strength=1.0, adapter_path="b", base_from="x")
    check(
        "a prior differing only in adapter, strength and base_from is reusable",
        reusable_base(prior, candidate, prompts, seeds) is prior,
    )
    check(
        "a LoRA-only sampler knob (TokenRepel) does not block base reuse",
        reusable_base(prior, dict(args, tr_delta=10.0, tr_preserve=0), prompts, seeds)
        is prior,
    )
    refused = []
    for name, call in (
        (
            "guidance",
            lambda: reusable_base(prior, dict(args, guidance=6.0), prompts, seeds),
        ),
        ("seeds", lambda: reusable_base(prior, args, prompts, [[1, 2], [3, 4]])),
        ("prompts", lambda: reusable_base(prior, args, prompts[1:], seeds[1:])),
        (
            "more prompts",
            lambda: reusable_base(
                prior, args, prompts + ["a cat"], seeds + [[1200, 1201]]
            ),
        ),
    ):
        try:
            call()
        except ValueError:
            refused.append(name)
    check(
        "a prior differing in a base setting, seeds or prompts is refused",
        refused == ["guidance", "seeds", "prompts", "more prompts"],
        str(refused),
    )

    def rows(offset: float) -> list:
        return [torch.full((2, 3), offset + p) for p in range(2)]

    stored: dict = dict(
        prior,
        basin=torch.ones(4),
        text=torch.arange(2.0)[:, None].expand(2, 4),
        lora=rows(10.0),
        base=rows(20.0),
        spaces={
            space: {
                "basin": torch.arange(4.0)[:, None].expand(4, 3),
                "lora": rows(30.0),
                "base": rows(40.0),
            }
            for space in SPACES
        },
    )
    head = reusable_base(stored, dict(args, prompt_limit=1), prompts[:1], seeds[:1])
    check(
        "a prior's first prompts are reusable on their own, sliced prompt by prompt",
        head["prompts"] == prompts[:1]
        and head["seed_list"] == seeds[:1]
        and len(head["base"]) == 1
        and bool((head["base"][0] == 20.0).all())
        and head["text"].shape[0] == 1
        and torch.equal(head["basin"], stored["basin"])
        and all(
            head["spaces"][s]["basin"][:, 0].tolist() == [0.0, 1.0]
            and len(head["spaces"][s]["base"]) == 1
            and bool((head["spaces"][s]["base"][0] == 40.0).all())
            for s in SPACES
        ),
    )
    check(
        "slicing leaves the stored prior whole",
        len(stored["base"]) == 2
        and all(stored["spaces"][s]["basin"].shape[0] == 4 for s in SPACES),
    )
    check(
        "first_prompts returns a record unchanged at or past its own length",
        first_prompts(stored, 2) is stored and first_prompts(stored, 5) is stored,
    )
    try:
        reusable_base(prior, dict(args, base_adapter="fix.safetensors"), prompts, seeds)
        fused_refused = False
    except ValueError:
        fused_refused = True
    check("a prior made on another base (fused adapter) is refused", fused_refused)
    check(
        "a prior that predates a flag pairs with that flag's default",
        reusable_base(prior, dict(args, latent_lf=1.0), prompts, seeds) is prior,
    )
    try:
        reusable_base(prior, dict(args, latent_lf=0.5), prompts, seeds)
        late_flag_refused = False
    except ValueError:
        late_flag_refused = True
    check(
        "a prior that predates a flag is refused against a non-default value",
        late_flag_refused,
    )
    unrecorded = dict(args, negative_prompt=_UNRECORDED_NEGATIVE)
    check(
        "a prior with no recorded negative pairs with the pre-flag negative",
        reusable_base(prior, unrecorded, prompts, seeds) is prior,
    )
    try:
        reusable_base(prior, dict(args, negative_prompt="other"), prompts, seeds)
        negative_refused = False
    except ValueError:
        negative_refused = True
    check(
        "a prior with no recorded negative is refused against any other negative",
        negative_refused,
    )

    colours = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    top = [Image.new("RGB", (8, 12), (9, 9, 9)) for _ in colours]
    bottom = [Image.new("RGB", (8, 12), c) for c in colours]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "00.png")
        make_two_row_grid(top, bottom).save(path)
        row = _base_row(path, (8, 12), 3)
        missing = _base_row(os.path.join(tmp, "01.png"), (8, 12), 3)
    check(
        "_base_row recovers the bottom row of a saved sheet, tile for tile",
        [im.getpixel((4, 6)) for im in row] == colours and not missing,
        str([im.getpixel((4, 6)) for im in row]),
    )


def test_segment_plan():
    print("\n--- train: segment plan ---")
    full = segment_plan(["early", "mid", "late"], True)
    check(
        "default plan trains all three with cache seeds 0/1/2",
        full == [(0, "early", 0), (1, "mid", 1), (2, "late", 2)],
        str(full),
    )
    check(
        "without refresh every segment shares cache seed 0",
        [seed for _, _, seed in segment_plan(["early", "mid", "late"], False)]
        == [0, 0, 0],
    )
    check(
        "a single segment keeps the seed it has in a full run",
        segment_plan(["late"], True) == [(2, "late", 2)],
    )
    check(
        "segment order follows SEGMENTS, not the flag",
        [name for _, name, _ in segment_plan(["late", "early"], True)]
        == ["early", "late"],
    )
    check(
        "all trains one adapter on cache seed 0",
        segment_plan(["all"], True) == [(0, "all", 0)],
    )
    low, high = TIMESTEP_RANGES["all"]
    check(
        "all covers every segment's timesteps",
        all(low <= a and b <= high for a, b in SEGMENT_TIMESTEP_RANGES.values()),
        str(TIMESTEP_RANGES["all"]),
    )
    for bad in (["middle"], [], ["all", "early"]):
        try:
            segment_plan(bad, True)
            raised = False
        except ValueError:
            raised = True
        check(f"segment plan rejects {bad}", raised)


class _ToyAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q = torch.nn.Linear(8, 8)
        self.to_k = torch.nn.Linear(8, 8)


class _ToyUNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn1 = _ToyAttention()
        self.attn2 = _ToyAttention()


def _toy_peft(targets=("to_q", "to_k")):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(0)
    return get_peft_model(
        # pyrefly: ignore [bad-argument-type]
        _ToyUNet(),
        LoraConfig(r=2, lora_alpha=2, target_modules=list(targets)),
    )


def _lora_state(model) -> dict:
    return {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" in n}


def test_cond_noise():
    print("\n--- sampler: per-seed conditioning noise ---")
    torch.manual_seed(0)
    positive = torch.randn(1, 77, 2048).expand(3, -1, -1)
    pooled = torch.randn(1, POOLED_DIM).expand(3, -1)
    steps = NUM_INFERENCE_STEPS

    off = cond_noise_plan(positive, pooled, [1, 2, 3], steps, 0.0, 0.6, 0.9)
    emb, pool = off(0)
    check("sigma 0 returns the prompt unchanged", emb is positive and pool is pooled)

    weights = [early_weight(i, steps, 0.6, 0.9) for i in range(steps)]
    check(
        "weight is 1 at the start, 0 by mid-schedule, never rising",
        weights[0] == 1.0
        and weights[-1] == 0.0
        and all(a >= b for a, b in zip(weights, weights[1:])),
        str([round(w, 2) for w in weights[:14]]),
    )

    plan = cond_noise_plan(positive, pooled, [5, 7, 9], steps, 0.5, 0.6, 0.9)
    alone = cond_noise_plan(positive[:1], pooled[:1], [7], steps, 0.5, 0.6, 0.9)
    emb0, pool0 = plan(0)
    check(
        "a seed's noise does not depend on its batch partners",
        torch.equal(emb0[1:2], alone(0)[0]) and torch.equal(pool0[1:2], alone(0)[1]),
    )
    check(
        "different seeds get different noise",
        not torch.equal(emb0[0], emb0[2]),
    )
    check("the pooled embedding is perturbed with it", not torch.equal(pool0, pooled))
    rel = ((emb0 - positive).norm() / positive.norm()).item()
    check("noise RMS is sigma times the prompt's", abs(rel - 0.5) < 0.02, f"{rel:.3f}")
    emb_late, pool_late = plan(steps - 1)
    check(
        "the late steps see the clean prompt",
        emb_late is positive and pool_late is pooled,
    )
    mid = 8
    w = early_weight(mid, steps, 0.6, 0.9)
    check(
        "the ramp scales the same noise",
        torch.allclose(plan(mid)[0] - positive, w * (emb0 - positive), atol=1e-5),
        f"w={w:.3f}",
    )


def _euler_30() -> Any:
    from diffusers import EulerDiscreteScheduler

    scheduler: Any = EulerDiscreteScheduler(
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        timestep_spacing="leading",
        steps_offset=1,
        prediction_type="epsilon",
    )
    scheduler.set_timesteps(NUM_INFERENCE_STEPS)
    return scheduler


def test_particle_guidance():
    from diffusers import DDPMScheduler, EulerDiscreteScheduler

    print("\n--- sampler: particle guidance ---")
    cudnn = torch.backends.cudnn
    cuda = torch.backends.cuda
    before = cudnn.deterministic, cudnn.benchmark, cuda.flash_sdp_enabled()
    cudnn.benchmark = True
    seen = []

    def spy(coarse):
        seen.append(
            (
                cudnn.deterministic,
                cudnn.benchmark,
                cuda.flash_sdp_enabled(),
                cuda.mem_efficient_sdp_enabled(),
                cuda.math_sdp_enabled(),
            )
        )
        return coarse.flatten(1)

    repulsion(torch.randn(3, 4, 16, 16), (2, 2), spy)
    raised = False
    try:
        with deterministic_grad():
            raise RuntimeError
    except RuntimeError:
        raised = True
    after = cudnn.deterministic, cudnn.benchmark, cuda.flash_sdp_enabled()
    cudnn.benchmark = before[1]
    check(
        "the repulsion gradient runs with deterministic cuDNN and math attention, "
        "and every flag comes back after it, even after an exception",
        seen == [(True, False, False, False, True)]
        and raised
        and after == (before[0], True, before[2]),
        f"inside {seen}, after {after}",
    )
    torch.manual_seed(0)
    pool = torch.nn.functional.adaptive_avg_pool2d
    x0 = torch.randn(5, 4, 32, 48)
    push = repulsion(x0, (4, 6))

    check("a lone image gets no push", not repulsion(x0[:1], (4, 6)).any())
    rms = push.pow(2).mean().sqrt().item()
    check(
        "the push has the latent's shape and unit batch RMS",
        push.shape == x0.shape and abs(rms - 1.0) < 1e-4,
        f"{rms:.5f}",
    )
    drift = push.sum(0).abs().max().item()
    check("the push leaves the batch centroid in place", drift < 1e-4, f"{drift:.2e}")

    off = ~torch.eye(5, dtype=torch.bool)

    def pair_dist2(embedded):
        return (embedded[:, None] - embedded[None]).pow(2).sum(-1)[off]

    def potential(embed, latents, step):
        start = pair_dist2(embed(latents))
        bandwidth = start.median() / torch.log(torch.tensor(5.0))
        moved = pair_dist2(embed(latents + step))
        return (
            torch.exp(-start / bandwidth).sum().item(),
            torch.exp(-moved / bandwidth).sum().item(),
            start.sqrt().mean().item(),
            moved.sqrt().mean().item(),
        )

    def pooled(latents):
        return pool(latents, (4, 6)).flatten(1)

    k0, k1, d0, d1 = potential(pooled, x0, 0.05 * push)
    check(
        "a small step along the push lowers the kernel potential and spreads the batch",
        k1 < k0 and d1 > d0,
        f"kernel {k0:.4f} -> {k1:.4f}, distance {d0:.4f} -> {d1:.4f}",
    )

    rows = torch.arange(32).view(-1, 1)
    cols = torch.arange(48).view(1, -1)
    checker = ((rows + cols) % 2 * 2 - 1).float().expand(4, -1, -1)
    detailed = x0.clone()
    detailed[0] += checker
    gap = (repulsion(detailed, (4, 6)) - push).abs().max().item()
    check(
        "detail finer than the pooling window does not change the push",
        gap < 1e-4,
        f"{gap:.2e}",
    )

    features = pool(x0, (4, 6)).flatten(1)
    diff = features[:, None, :] - features[None, :, :]
    dist2 = diff.pow(2).sum(-1)
    kernel = torch.exp(-dist2 / (dist2[off].median() / torch.log(torch.tensor(5.0))))
    analytic = torch.nn.functional.interpolate(
        (kernel[:, :, None] * diff).sum(1).view(5, 4, 4, 6),
        size=(32, 48),
        mode="bilinear",
        align_corners=False,
    )
    analytic = analytic / analytic.pow(2).mean().sqrt()
    gap = (analytic - push).abs().max().item()
    check(
        "the autograd push equals the closed-form latent push sum_j K_ij (f_i - f_j)",
        gap < 1e-4,
        f"{gap:.2e}",
    )

    check(
        "the latent grid pools by 8 and the semantic grid keeps aspect at short side 28",
        pg_grid(152, 104, "latent") == (19, 13)
        and pg_grid(152, 104, "semantic") == (41, 28)
        and pg_grid(104, 152, "semantic") == (28, 41),
        f"{pg_grid(152, 104, 'latent')} {pg_grid(152, 104, 'semantic')}",
    )

    weight = torch.randn(16, 4, 3, 3)

    def toy(coarse):
        mapped = torch.tanh(torch.nn.functional.conv2d(coarse, weight, padding=1))
        return torch.nn.functional.normalize(mapped.mean((-2, -1)), dim=-1)

    def toy_pooled(latents):
        return toy(pool(latents, (4, 6)))

    toy_push = repulsion(x0, (4, 6), toy)
    k0, k1, d0, d1 = potential(toy_pooled, x0, 0.01 * toy_push)
    check(
        "through a nonlinear embedder the push still lowers the potential and spreads",
        k1 < k0 and d1 > d0 and toy_push.isfinite().all().item(),
        f"kernel {k0:.4f} -> {k1:.4f}, distance {d0:.4f} -> {d1:.4f}",
    )

    steps = NUM_INFERENCE_STEPS
    sample = 14.0 * torch.randn(3, 4, 16, 24)
    eps = torch.randn(3, 4, 16, 24)
    plain, guided = _euler_30(), _euler_30()
    first = plain.timesteps[0]
    with particle_guidance(SimpleNamespace(scheduler=guided), steps, 0.3, 0.5, 0.75):
        _, guided_x0 = guided.step(eps, first, sample, return_dict=False)
    _, plain_x0 = plain.step(eps, first, sample, return_dict=False)
    moved = guided_x0 - plain_x0
    expected = 0.3 * repulsion(plain_x0, pg_grid(16, 24, "latent"))
    check(
        "the first step moves the x0 estimate by strength times the push",
        torch.allclose(moved, expected, atol=1e-4),
        f"max err {(moved - expected).abs().max().item():.2e}",
    )
    check(
        "the scheduler's own step is back after the block",
        getattr(guided.step, "__func__", None) is EulerDiscreteScheduler.step,
    )

    plain, guided = _euler_30(), _euler_30()
    late = plain.timesteps[steps - 5]
    with particle_guidance(SimpleNamespace(scheduler=guided), steps, 0.3, 0.5, 0.75):
        guided_prev, _ = guided.step(eps, late, sample, return_dict=False)
    plain_prev, _ = plain.step(eps, late, sample, return_dict=False)
    check("late steps are untouched", torch.equal(guided_prev, plain_prev))

    untouched = _euler_30()
    with particle_guidance(SimpleNamespace(scheduler=untouched), steps, 0.0, 0.5, 0.75):
        check("strength 0 leaves the scheduler alone", "step" not in vars(untouched))

    try:
        with particle_guidance(
            SimpleNamespace(scheduler=DDPMScheduler()), steps, 0.3, 0.5, 0.75
        ):
            pass
        refused = False
    except ValueError:
        refused = True
    check("a scheduler that is not epsilon Euler is refused", refused)

    try:
        with particle_guidance(
            SimpleNamespace(scheduler=_euler_30()), steps, 0.3, 0.5, 0.75, "pixel"
        ):
            pass
        refused = False
    except ValueError:
        refused = True
    check("an unknown feature space is refused", refused)


def test_lora_resume():
    print("\n--- train: resume from a saved adapter ---")
    trained = _toy_peft()
    with torch.no_grad():
        for name, param in trained.named_parameters():
            if "lora_" in name:
                param.copy_(torch.randn_like(param))
    want = _lora_state(trained)

    with tempfile.TemporaryDirectory() as tmp:
        save_lora(trained, tmp, "early")
        fresh = _toy_peft()
        before = _lora_state(fresh)
        count = load_lora(fresh, tmp, "early")
        got = _lora_state(fresh)
        check(
            "every LoRA tensor is loaded",
            count == len(want) and set(got) == set(want),
            f"{count} of {len(want)}",
        )
        check(
            "loaded tensors equal the saved ones",
            all(torch.equal(got[n], want[n]) for n in want),
        )
        check(
            "the load changed the fresh adapter",
            any(not torch.equal(before[n], got[n]) for n in want),
        )

        narrow = _toy_peft(("to_q",))
        save_lora(narrow, tmp, "mid")
        try:
            load_lora(_toy_peft(), tmp, "mid")
            raised = False
        except RuntimeError:
            raised = True
        check("an adapter missing LoRA keys is refused", raised)

        cfg = argparse.Namespace(resume_dir=tmp, resume_step=500, train_steps=1000)
        check_resume(cfg, ["early"])
        for bad, segments in (
            (dict(resume_step=0), ["early"]),
            (dict(resume_step=1000), ["early"]),
            ({}, ["early", "late"]),
            (dict(resume_dir="", resume_step=500), ["early"]),
        ):
            try:
                check_resume(argparse.Namespace(**{**vars(cfg), **bad}), segments)
                raised = False
            except (ValueError, FileNotFoundError):
                raised = True
            check(f"resume check rejects {bad or 'a missing segment'}", raised)


def test_fuse_lora():
    print("\n--- model: fusing a base adapter into the UNet ---")
    import copy

    from peft import get_peft_model
    from safetensors.torch import load_file, save_file

    torch.manual_seed(5)
    base = _tiny_sdxl_unet()
    fused = copy.deepcopy(base)
    plain = copy.deepcopy(base)
    adapted: Any = get_peft_model(base, get_lora_config(2, 2))
    with torch.no_grad():
        for name, param in adapted.named_parameters():
            if "lora_" in name:
                param.copy_(0.3 * torch.randn_like(param))

    latents = torch.randn(2, 4, 16, 16)
    kwargs = dict(
        encoder_hidden_states=torch.randn(2, 5, 16),
        added_cond_kwargs={
            "text_embeds": torch.randn(2, 8),
            "time_ids": torch.tensor([[16.0, 16.0, 0.0, 0.0, 16.0, 16.0]] * 2),
        },
        return_dict=False,
    )
    t = torch.tensor(500.0)
    with tempfile.TemporaryDirectory() as tmp:
        save_lora(adapted, tmp, "all")
        path = os.path.join(tmp, "all.safetensors")
        count = fuse_lora(fused, path)
        want = adapted(latents, t, **kwargs)[0]
        got = fused(latents, t, **kwargs)[0]
        before = plain(latents, t, **kwargs)[0]
        gap = (got - want).abs().max().item()
        moved = (want - before).abs().max().item()
        check(
            "the fused UNet equals the PEFT adapter's output",
            gap < 1e-5 * max(moved, 1.0) and moved > 1e-3,
            f"gap {gap:.2e}, adapter effect {moved:.2e}",
        )
        wrapped = sum(1 for n, _ in adapted.named_parameters() if "lora_A" in n)
        check("every adapted module is fused", count == wrapped, f"{count}/{wrapped}")
        check(
            "fusing adds no modules or parameters",
            sum(p.numel() for p in fused.parameters())
            == sum(p.numel() for p in plain.parameters()),
        )

        state = {k: v.clone() for k, v in load_file(path).items()}
        bad = os.path.join(tmp, "bad.safetensors")
        refused = []
        for label, broken in (
            ("a non-LoRA key", {**state, "unet.conv_in.weight": torch.zeros(1)}),
            (
                "an unknown module",
                {
                    "unet.nowhere.to_q.lora_A.weight": torch.zeros(2, 4),
                    "unet.nowhere.to_q.lora_B.weight": torch.zeros(4, 2),
                },
            ),
            (
                "a half pair",
                {k: v for k, v in state.items() if not k.endswith("lora_B.weight")},
            ),
        ):
            save_file(broken, bad)
            try:
                fuse_lora(copy.deepcopy(plain), bad)
            except ValueError:
                refused.append(label)
        check(
            "a file with a non-LoRA key, an unknown module or a half pair is refused",
            len(refused) == 3,
            str(refused),
        )


def test_optim_resume():
    print("\n--- train/rl: optimizer state across a resume ---")
    torch.manual_seed(0)
    grads = [torch.randn(4, 4) for _ in range(6)]

    def run(param, optimizer, steps):
        for grad in steps:
            optimizer.zero_grad(set_to_none=True)
            param.grad = grad.clone()
            optimizer.step()

    start = torch.randn(4, 4)
    whole = torch.nn.Parameter(start.clone())
    whole_opt = torch.optim.AdamW([whole], lr=1e-2)
    run(whole, whole_opt, grads[:3])
    at_three = whole.detach().clone()

    with tempfile.TemporaryDirectory() as tmp:
        kept = save_optim(
            os.path.join(tmp, "step3"),
            "early",
            3,
            optimizer=whole_opt.state_dict(),
            scaler={"scale": 512.0},
        )
        run(whole, whole_opt, grads[3:])

        resumed = torch.nn.Parameter(at_three.clone())
        resumed_opt = torch.optim.AdamW([resumed], lr=1e-2)
        state = load_optim(os.path.join(tmp, "step3"), "early", 3, "cpu")
        check("a saved optimizer state is found", state is not None)
        assert state is not None
        resumed_opt.load_state_dict(state["optimizer"])
        run(resumed, resumed_opt, grads[3:])
        check(
            "a resumed optimizer continues bit for bit",
            torch.equal(resumed.detach(), whole.detach()),
        )
        check("extra state round-trips", state["scaler"] == {"scale": 512.0})

        fresh = torch.nn.Parameter(at_three.clone())
        run(fresh, torch.optim.AdamW([fresh], lr=1e-2), grads[3:])
        check(
            "a fresh optimizer does not",
            not torch.equal(fresh.detach(), whole.detach()),
        )

        check(
            "the write leaves no staging file",
            not os.path.exists(kept + ".tmp"),
        )
        check(
            "a checkpoint without optimizer state reads as None",
            load_optim(os.path.join(tmp, "step9"), "early", 9, "cpu") is None,
        )
        try:
            load_optim(os.path.join(tmp, "step3"), "early", 4, "cpu")
            raised = False
        except ValueError:
            raised = True
        check("a state from another step is refused", raised)

        older = save_optim(os.path.join(tmp, "step1"), "early", 1, optimizer={})
        other = save_optim(os.path.join(tmp, "step1"), "mid", 1, optimizer={})
        newest = save_optim(os.path.join(tmp, "step5"), "early", 5, optimizer={})
        removed = prune_optim(tmp, "early", newest)
        check(
            "pruning keeps only the newest state of that name",
            sorted(os.path.abspath(path) for path in removed)
            == sorted(os.path.abspath(path) for path in (kept, older))
            and os.path.exists(newest)
            and os.path.exists(other),
            f"removed {removed}",
        )


def _module_tree(names) -> torch.nn.Module:
    root = torch.nn.Module()
    for name in names:
        parent = root
        *path, leaf = name.split(".")
        for part in path:
            if not hasattr(parent, part):
                parent.add_module(part, torch.nn.Module())
            parent = parent.get_submodule(part)
        parent.add_module(leaf, torch.nn.Linear(4, 4))
    return root


def test_lora_targets():
    print("\n--- model: LoRA target sets ---")
    from peft import get_peft_model

    attention = [
        f"{block}.attentions.{i}.transformer_blocks.{j}.attn{a}.{leaf}"
        for block, i, j in (
            ("down_blocks.1", 0, 0),
            ("down_blocks.2", 1, 9),
            ("mid_block", 0, 4),
            ("up_blocks.0", 0, 0),
            ("up_blocks.1", 2, 1),
        )
        for a in (1, 2)
        for leaf in ("to_q", "to_k", "to_v", "to_out.0")
    ]
    others = [
        "down_blocks.1.attentions.0.proj_in",
        "down_blocks.0.resnets.0.time_emb_proj",
        "up_blocks.0.attentions.0.proj_out",
        "time_embedding.linear_1",
    ]
    down_mid = {n for n in attention if not n.startswith("up_blocks")}

    def wrapped(targets: str) -> set:
        model = get_peft_model(
            # pyrefly: ignore [bad-argument-type]
            _module_tree(attention + others),
            get_lora_config(2, 2, targets),
        )
        suffix = ".lora_A.default.weight"
        return {
            n.removeprefix("base_model.model.").removesuffix(suffix)
            for n, _ in model.named_parameters()
            if n.endswith(suffix)
        }

    got = wrapped("all")
    check("all wraps every attention linear and nothing else", got == set(attention))
    got = wrapped("down_mid")
    check(
        "down_mid wraps the down and mid attention linears only",
        got == down_mid,
        f"{len(got)} of {len(down_mid)}",
    )
    try:
        get_lora_config(2, 2, "up")
        raised = False
    except ValueError:
        raised = True
    check("unknown LoRA targets are refused", raised)


def test_latent_cache_persistence():
    print("\n--- cache: persistence ---")
    cfg = argparse.Namespace(
        cache_dir="/tmp/cache",
        cache_size=128,
        shuffle_buffer=1024,
        caption_subset_prob=0.5,
        caption_subset_min=0.15,
    )
    base_path = cache_path(cfg, 0)
    check("cache path is stable", base_path == cache_path(cfg, 0), base_path)
    for field, value in (
        ("seed", None),
        ("cache_size", 256),
        ("shuffle_buffer", 512),
        ("caption_subset_prob", 0.0),
        ("caption_subset_min", 0.3),
    ):
        changed = argparse.Namespace(**vars(cfg))
        seed = 1 if field == "seed" else 0
        if value is not None:
            setattr(changed, field, value)
        check(
            f"cache path changes with {field}", cache_path(changed, seed) != base_path
        )

    cached: list[dict] = [
        {
            "latents": torch.randn(1, 4, 8, 6).half(),
            "text_emb": torch.randn(1, 154, 16).half(),
            "pooled": torch.randn(1, 8).half(),
            "time_ids": torch.tensor([512.0, 384.0, 0.0, 16.0, 1216.0, 832.0]),
            "token_content_mask": torch.rand(1, 154) > 0.5,
            "token_valid": torch.ones(1, 154, dtype=torch.bool),
            "bucket": (832, 1216),
        }
        for _ in range(3)
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "nested", "latents.pt")
        save_cache(cached, path)
        loaded = load_cache(path)
        check("no partial file is left behind", not os.path.exists(path + ".partial"))
    check(
        "a saved cache round-trips exactly",
        len(loaded) == len(cached)
        and all(
            torch.equal(a[k], b[k])
            for a, b in zip(cached, loaded)
            for k in a
            if k != "bucket"
        ),
    )
    check(
        "buckets come back as hashable tuples",
        all(isinstance(item["bucket"], tuple) for item in loaded)
        and BucketSampler(loaded, 1).buckets == [(832, 1216)],
    )


def test_cache_chunk_trim():
    print("\n--- cache: unused chunks are not stored ---")
    full = MAX_CHUNKS * CHUNK_LENGTH

    def encoded(two_chunk: bool):
        valid = torch.zeros(1, full, dtype=torch.bool)
        valid[:, : full if two_chunk else CHUNK_LENGTH] = True
        content = (torch.rand(1, full) > 0.5).float() * valid.float()
        return torch.randn(1, full, 16).half(), content, valid

    short_emb, short_content, short_valid = encoded(False)
    long_emb, long_content, long_valid = encoded(True)
    short = compact_text(short_emb, short_content, short_valid)
    long = compact_text(long_emb, long_content, long_valid)

    check(
        "a one-chunk caption is stored at one chunk",
        all(short[k].shape[1] == CHUNK_LENGTH for k in short),
        str({k: tuple(v.shape) for k, v in short.items()}),
    )
    check(
        "a two-chunk caption is stored whole",
        all(long[k].shape[1] == full for k in long),
    )
    check(
        "a stored chunk owns only its own bytes",
        short["text_emb"].untyped_storage().nbytes() == CHUNK_LENGTH * 16 * 2,
        str(short["text_emb"].untyped_storage().nbytes()),
    )

    stored_full = {
        "text_emb": short_emb,
        "token_content_mask": short_content,
        "token_valid": short_valid,
    }
    trimmed_pack = pack_text(*_reorder(stack_text([short, short], "cpu")))
    full_pack = pack_text(*_reorder(stack_text([stored_full, stored_full], "cpu")))
    check(
        "a one-chunk batch packs identically trimmed or full",
        trimmed_pack[1] is None
        and full_pack[1] is None
        and torch.equal(trimmed_pack[0], full_pack[0])
        and torch.equal(trimmed_pack[2], full_pack[2]),
    )

    text_emb, content, valid = stack_text([short, long], "cpu")
    check(
        "a mixed batch stacks to the full token length",
        text_emb.shape == (2, full, 16)
        and content.shape == (2, full)
        and valid.shape == (2, full),
    )
    check(
        "the padded chunk is invalid, non-content and zero",
        not bool(valid[0, CHUNK_LENGTH:].any())
        and not bool(content[0, CHUNK_LENGTH:].any())
        and not bool(text_emb[0, CHUNK_LENGTH:].any()),
    )
    _, mask, _ = pack_text(text_emb, valid, content)
    full_valid = torch.cat([short_valid, long_valid])
    check(
        "a mixed batch masks exactly the short row's missing chunk",
        mask is not None and torch.equal(mask.bool(), full_valid),
    )


def _reorder(stacked: tuple) -> tuple:
    text_emb, content, valid = stacked
    return text_emb, valid, content


def test_curation():
    print("\n--- curate: off-basin selection ---")
    generator = torch.Generator().manual_seed(0)

    def unit(vector):
        return vector / vector.norm()

    basin = unit(torch.randn(16, generator=generator))
    features = torch.stack(
        [unit(torch.randn(16, generator=generator)) for _ in range(8)]
    )
    features[2] = -basin
    features[0] = unit(-basin + 0.3 * unit(torch.randn(16, generator=generator)))
    features[1] = unit(features[0] + 0.02 * torch.randn(16, generator=generator))
    quality = torch.full((8,), 6.0)
    quality[2] = 4.0

    radius = basin_radius(features, basin)
    check(
        "radius is one minus the cosine to the basin",
        torch.allclose(radius, 1.0 - features @ basin),
    )
    chosen, examined = select(radius, quality, features, 4, 5.0, 0.97)
    picks = chosen.tolist()
    check("nothing below the quality floor is selected", 2 not in picks, str(picks))
    check(
        "the selection runs in descending radius",
        all(radius[a] >= radius[b] for a, b in zip(picks, picks[1:])),
    )
    check(
        "a near-duplicate of a higher-radius pick is skipped",
        len({0, 1} & set(picks)) == 1 and examined == 5,
        f"picks {picks}, examined {examined}",
    )
    check("the count is respected", len(picks) == 4)
    undeduped, _ = select(radius, quality, features, 4, 5.0, 1.0)
    check(
        "dedup 1.0 keeps both near-duplicates",
        {0, 1} <= set(undeduped.tolist()),
        str(undeduped.tolist()),
    )
    textual = torch.zeros(8)
    textual[0] = 0.9
    plain_only, _ = select(radius, quality, features, 4, 5.0, 0.97, textual, 0.3)
    check(
        "an image over text_max is excluded and its near-duplicate takes its place",
        0 not in plain_only.tolist() and 1 in plain_only.tolist(),
        str(plain_only.tolist()),
    )
    prompts = torch.stack([features[0], features[3], features[4]])
    probability = textual_probability(features, prompts, 100.0, 1)
    check(
        "p_text is the softmax mass on the textual prompts",
        torch.allclose(probability, (100.0 * features @ prompts.T).softmax(-1)[:, 0])
        and probability[0] > 0.99,
        f"{probability[0]:.4f}",
    )


class _DummyVAE:
    dtype = torch.float32
    config = SimpleNamespace(scaling_factor=1.0)

    def decode(self, latents):
        return SimpleNamespace(sample=latents.expand(-1, 3, -1, -1))


def test_straight_through_clamp():
    print("\n--- RL: straight-through clamp in decode_pixels ---")
    vae = _DummyVAE()

    saturated = torch.full((1, 1, 8, 8), 3.0, requires_grad=True)
    saturated.clamp(-1.0, 1.0).sum().backward()
    hard_grad = saturated.grad.abs().sum().item()

    saturated_st = torch.full((1, 1, 8, 8), 3.0, requires_grad=True)
    decode_pixels(vae, saturated_st).sum().backward()
    st_grad = saturated_st.grad.abs().sum().item()

    check("hard clamp kills gradient where the decoder saturates", hard_grad == 0.0)
    check("straight-through preserves it", st_grad > 0.0, f"{st_grad:.3f}")

    values = torch.linspace(-3.0, 3.0, 64).view(1, 1, 8, 8)
    expected = values.expand(-1, 3, -1, -1).clamp(-1.0, 1.0)
    check(
        "forward value equals the hard clamp",
        torch.equal(decode_pixels(vae, values), expected),
    )


def test_normalize_grad():
    print("\n--- chain: gradient normalizer ---")
    x = torch.randn(3, 4, 8, 8, requires_grad=True)
    upstream = torch.randn(3, 4, 8, 8) * torch.tensor([1e-6, 1.0, 1e6]).view(3, 1, 1, 1)

    normalize_grad(x, 1.0).backward(upstream)
    rms = x.grad.pow(2).flatten(1).mean(1).sqrt()

    check(
        "per-sample gradient RMS is driven to the target",
        torch.allclose(rms, torch.ones(3), atol=1e-4),
        f"rms={[round(v, 4) for v in rms.tolist()]}",
    )

    cos = torch.nn.functional.cosine_similarity(
        x.grad.flatten(1), upstream.flatten(1), dim=1
    )
    check(
        "direction is preserved (magnitude only)",
        torch.allclose(cos, torch.ones(3), atol=1e-5),
    )

    y = torch.randn(2, 4, 8, 8, requires_grad=True)
    up = torch.randn(2, 4, 8, 8)
    normalize_grad(y, 0.0).backward(up)
    check("target_rms=0 disables the normalizer", torch.equal(y.grad, up))


def test_chain_lora_keys():
    print("\n--- chain: adapter key rewrite ---")
    named = [
        ("down_blocks.0.attentions.0.attn1.to_q.lora_A.early.weight", torch.zeros(2)),
        ("down_blocks.0.attentions.0.attn1.to_q.lora_B.early.weight", torch.zeros(2)),
        ("down_blocks.0.attentions.0.attn1.to_q.lora_A.late.weight", torch.zeros(2)),
        ("down_blocks.0.attentions.0.attn1.to_q.base_layer.weight", torch.zeros(2)),
    ]
    unet = SimpleNamespace(named_parameters=lambda: iter(named))

    with tempfile.TemporaryDirectory() as tmp:
        count = save_chain_lora(unet, tmp, "early")
        from safetensors.torch import load_file

        keys = set(load_file(os.path.join(tmp, "early.safetensors")))

    check("only the requested adapter is written", count == 2, f"{count} tensors")
    check(
        "keys match the flat adapter layout",
        keys
        == {
            "unet.down_blocks.0.attentions.0.attn1.to_q.lora_A.weight",
            "unet.down_blocks.0.attentions.0.attn1.to_q.lora_B.weight",
        },
        str(sorted(keys)[0]),
    )


_CAPTION = (
    "A young woman with long blonde hair, wearing a purple and white dress "
    "with a red bow, stands on a glowing blue platform. She holds a small "
    "object near her mouth. The background features a surreal, dreamlike "
    "landscape with a large, stylized eye floating above her."
)


def test_caption_subsetting():
    print("\n--- caption subsetting ---")

    clauses = split_clauses(_CAPTION)
    check("caption splits into clauses", len(clauses) == 7, str(len(clauses)))

    single = "A young woman standing"
    check(
        "single-clause captions pass through",
        subset_caption(single, random.Random(0)) == single,
    )
    check(
        "min_keep=1.0 keeps the whole caption",
        subset_caption(_CAPTION, random.Random(0), min_keep=1.0) == _CAPTION,
    )
    check(
        "subsetting is deterministic per seeded rng",
        subset_caption(_CAPTION, random.Random(7))
        == subset_caption(_CAPTION, random.Random(7)),
    )

    rng = random.Random(0)
    draws = [subset_caption(_CAPTION, rng) for _ in range(200)]
    full_words = _CAPTION.split()

    check("no draw is empty", all(d.strip() for d in draws))
    check(
        "no draw is longer than the caption",
        all(len(d.split()) <= len(full_words) for d in draws),
    )

    prefix_ok = True
    for draw in draws:
        for index, word in enumerate(draw.split()):
            if word.strip(string.punctuation) != full_words[index].strip(
                string.punctuation
            ):
                prefix_ok = False
    check("every draw is a word-prefix of the caption", prefix_ok)

    lengths = [len(d.split()) for d in draws]
    mean_length = sum(lengths) / len(lengths)
    check(
        "the draw distribution shortens captions",
        mean_length < 0.75 * len(full_words),
        f"{mean_length:.1f} of {len(full_words)}",
    )
    check(
        "the draw distribution reaches short prompts",
        min(lengths) <= 8,
        f"min {min(lengths)}",
    )
    check(
        "the draw distribution still includes the full caption",
        max(lengths) == len(full_words),
        f"max {max(lengths)}",
    )


def test_shuffle_buffer_size():
    print("\n--- shuffle buffer sizing ---")

    check(
        "config value caps the buffer on a large cache",
        shuffle_buffer_size(6000, 1000) == 1000,
        str(shuffle_buffer_size(6000, 1000)),
    )
    check(
        "smoke-sized runs keep the 256 floor",
        shuffle_buffer_size(96, 1000) == 256,
        str(shuffle_buffer_size(96, 1000)),
    )
    check(
        "the buffer never exceeds the cache it feeds, above the floor",
        shuffle_buffer_size(400, 3000) == 400,
        str(shuffle_buffer_size(400, 3000)),
    )
    check(
        "peak RAM is bounded by the buffer, not cache_size",
        shuffle_buffer_size(20000, 1000) == shuffle_buffer_size(6000, 1000),
    )


def test_mask_normalization():
    print("\n--- mask normalization ---")

    flat = torch.full((4, 1, 16, 16), 0.37)
    noisy_flat = flat + torch.randn_like(flat) * 1e-6

    stretched = percentile_normalize(noisy_flat)
    check(
        "percentile_normalize manufactures full contrast from noise",
        stretched.flatten(1).std(1).mean() > 0.2,
        f"std {stretched.flatten(1).std(1).mean():.3f}",
    )

    relative = relative_normalize(noisy_flat, gain=1.5)
    check(
        "relative_normalize leaves a flat map flat",
        relative.flatten(1).std(1).max() < 1e-3,
        f"std {relative.flatten(1).std(1).max():.2e}",
    )
    check(
        "a flat map normalizes to the neutral 0.5",
        (relative - 0.5).abs().max() < 1e-3,
    )

    pattern = torch.randn(4, 1, 16, 16)
    pattern = pattern - pattern.flatten(1).median(dim=1).values.view(-1, 1, 1, 1)
    pattern = pattern / pattern.flatten(1).abs().max(dim=1).values.view(-1, 1, 1, 1)

    weak = relative_normalize(1.0 + 0.05 * pattern, gain=1.5)
    strong = relative_normalize(1.0 + 0.10 * pattern, gain=1.5)

    weak_std = weak.flatten(1).std(1)
    strong_std = strong.flatten(1).std(1)
    ratio = (strong_std / weak_std.clamp(min=1e-8)).mean()
    check(
        "mask contrast is proportional to signal contrast",
        abs(float(ratio) - 2.0) < 0.05,
        f"ratio {float(ratio):.3f}",
    )

    scaled = relative_normalize(7.5 * (1.0 + 0.05 * pattern), gain=1.5)
    check(
        "normalization is invariant to the map's absolute scale",
        torch.allclose(weak, scaled, atol=1e-5),
    )
    check(
        "output stays inside [0, 1]",
        float(strong.min()) >= 0.0 and float(strong.max()) <= 1.0,
    )
    check(
        "gain=0 falls back to the percentile stretch",
        torch.equal(normalize_mask(noisy_flat, 0.0), percentile_normalize(noisy_flat)),
    )

    constant = torch.full((2, 1, 32, 48), 0.5)
    blurred = _gaussian_blur(constant, 43, 7.0)
    check(
        "blur preserves shape",
        blurred.shape == constant.shape,
        str(tuple(blurred.shape)),
    )
    check(
        "blur does not darken the edges of a constant map",
        (blurred - 0.5).abs().max() < 1e-5,
        f"max drift {float((blurred - 0.5).abs().max()):.2e}",
    )


def test_noise_prior_match():
    print("\n--- noise prior: trainer and sampler agree ---")
    shape = (256, 4, 64, 64)
    torch.manual_seed(2)

    sigma = (INIT_SIGMA**2 - 1.0) ** 0.5
    data = torch.tensor(LATENT_MEAN).view(1, 4, 1, 1) + lowfreq_field(shape)
    training = data + sigma * lowfreq_noise(torch.zeros(shape))
    inference = INIT_SIGMA * prior_latents(
        shape,
        [torch.Generator().manual_seed(500 + i) for i in range(shape[0])],
        "cpu",
        torch.float32,
        init_sigma=INIT_SIGMA,
    )

    dc_train = training.mean(dim=(2, 3))
    dc_infer = inference.mean(dim=(2, 3))
    mean_gap = (dc_train.mean(0) - dc_infer.mean(0)).abs().max().item()
    var_ratio = (dc_infer.var(0) / dc_train.var(0)).tolist()
    check(
        "inference x_T has the per-channel DC mean training x_T has",
        mean_gap < 0.12,
        f"max gap {mean_gap:.3f}",
    )
    check(
        "inference x_T has the per-channel DC spread training x_T has",
        all(0.7 < r < 1.4 for r in var_ratio),
        f"ratios {[round(r, 2) for r in var_ratio]}",
    )
    check(
        "deviation gain at the 30-step start sigma",
        abs(prior_deviation(INIT_SIGMA) - 1.272) < 0.01,
        f"{prior_deviation(INIT_SIGMA):.3f}",
    )

    strong = 4.0
    training = data + sigma * lowfreq_noise(torch.zeros(shape), strong)
    inference = INIT_SIGMA * prior_latents(
        shape,
        [torch.Generator().manual_seed(500 + i) for i in range(shape[0])],
        "cpu",
        torch.float32,
        init_sigma=INIT_SIGMA,
        strength=strong,
    )
    var_ratio = (
        inference.mean(dim=(2, 3)).var(0) / training.mean(dim=(2, 3)).var(0)
    ).tolist()
    check(
        f"at prior strength {strong:g} the DC spreads still match",
        all(0.7 < r < 1.4 for r in var_ratio),
        f"ratios {[round(r, 2) for r in var_ratio]}",
    )
    check(
        f"prior strength {strong:g} widens the start's DC spread over strength 1",
        all(
            v > 1.3 * w
            for v, w in zip(
                inference.mean(dim=(2, 3)).var(0).tolist(),
                dc_infer.var(0).tolist(),
            )
        ),
    )


def test_dual_encoder_encoding():
    print("\n--- SDXL prompt encoding ---")
    torch.manual_seed(0)
    tokenizers = [_DummyTokenizer(49407), _DummyTokenizer(0)]
    encoders = [_DummyTextEncoder(768), _DummyTextEncoder(1280, projection=1280)]

    prompts = ["a girl with long pink hair", "a quiet room"]
    embeddings, pooled, content, valid = encode_prompt(
        prompts, encoders, tokenizers, "cpu"
    )

    check(
        "both encoders concatenate to cross_attention_dim 2048",
        tuple(embeddings.shape) == (2, 154, 2048),
        str(tuple(embeddings.shape)),
    )
    check(
        "the split point separates the two encoders",
        HIDDEN_SPLIT == 768 and embeddings.shape[-1] - HIDDEN_SPLIT == 1280,
    )
    check(
        "pooled embedding is one 1280-vector per prompt",
        tuple(pooled.shape) == (2, 1280),
        str(tuple(pooled.shape)),
    )
    check(
        "content mask still indexes the 154-token sequence",
        tuple(content.shape) == (2, 154),
        str(tuple(content.shape)),
    )

    check(
        "BOS and EOS are excluded from the content mask",
        content[0, 0] == 0 and content[0, 76] == 0 and content[0, 77] == 0,
    )
    check(
        "stopwords are excluded and content words are kept",
        content[0, 1:7].tolist() == [0.0, 1.0, 0.0, 1.0, 1.0, 1.0],
        str(content[0, 1:7].tolist()),
    )
    check(
        "padding and the unused second chunk contribute nothing",
        content[0, 7:76].sum() == 0 and content[0, 77:].sum() == 0,
    )

    ids = encoders[1].seen_input_ids
    check(
        "EOS closes the content, before the padding",
        ids[0, 0] == 49406
        and ids[0, 7] == 49407
        and (ids[0, 1:7] != 49407).all()
        and (ids[0, 8:] == 0).all(),
        str(ids[0, :10].tolist()),
    )
    check(
        "an empty chunk is BOS, EOS, then padding only",
        ids[1, 0] == 49406 and ids[1, 1] == 49407 and (ids[1, 2:] == 0).all(),
        str(ids[1, :4].tolist()),
    )

    words = [f"word{i}" for i in range(75)]
    short = " ".join(words)
    long = " ".join(words + ["extra"] * 5)
    _, pooled_short, _, _ = encode_prompt([short], encoders, tokenizers, "cpu")
    _, pooled_long, _, _ = encode_prompt([long], encoders, tokenizers, "cpu")
    check(
        "pooled comes from the first chunk only",
        torch.allclose(pooled_short, pooled_long, atol=1e-5),
    )

    check(
        "a short prompt marks only its first chunk valid",
        bool(valid[:, :CHUNK_LENGTH].all()) and not bool(valid[:, CHUNK_LENGTH:].any()),
    )
    check("a short batch packs to one chunk", active_chunks(valid) == 1)

    mixed_emb, _, mixed_content, mixed_valid = encode_prompt(
        [prompts[0], long], encoders, tokenizers, "cpu"
    )
    check(
        "an 80-token prompt spills into the second chunk",
        active_chunks(mixed_valid[1:]) == 2,
    )

    packed, mask, (packed_content,) = pack_chunks(embeddings, valid, content)
    check(
        "a one-chunk batch trims to 77 tokens and needs no mask",
        packed.shape[1] == CHUNK_LENGTH and mask is None,
        str(tuple(packed.shape)),
    )
    check(
        "the content mask is trimmed alongside",
        packed_content.shape[1] == CHUNK_LENGTH,
    )

    packed, mask, _ = pack_chunks(mixed_emb, mixed_valid, mixed_content)
    check(
        "a mixed batch keeps both chunks and masks the short row's empty one",
        packed.shape[1] == 2 * CHUNK_LENGTH
        and mask is not None
        and float(mask[0, CHUNK_LENGTH:].sum()) == 0.0
        and float(mask[1].sum()) == 2 * CHUNK_LENGTH,
    )


def test_capture_mask():
    print("\n--- masked cross-attention equals trimmed cross-attention ---")
    from diffusers.models.attention_processor import Attention

    torch.manual_seed(4)
    attn = Attention(query_dim=8, cross_attention_dim=6, heads=2, dim_head=4)
    hidden = torch.randn(2, 5, 8)
    context = torch.randn(2, 6, 6)
    keep = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.float32)
    bias = ((1 - keep) * -10000.0).unsqueeze(1)

    seen: list = []
    processor = _CapturingProcessor(SimpleNamespace(absorb=seen.append))
    with torch.no_grad():
        masked = processor(
            attn, hidden, encoder_hidden_states=context, attention_mask=bias
        )
        trimmed = processor(attn, hidden[:1], encoder_hidden_states=context[:1, :3])
        full = processor(attn, hidden[1:], encoder_hidden_states=context[1:])
    weights = seen[0].view(2, 2, 5, 6)

    check(
        "masked tokens receive no attention",
        float(weights[0, :, :, 3:].abs().max()) < 1e-6,
    )
    check(
        "masking the empty chunk is the same as removing it",
        torch.allclose(masked[:1], trimmed, atol=1e-5),
        f"max diff {float((masked[:1] - trimmed).abs().max()):.2e}",
    )
    check("unmasked rows are untouched", torch.allclose(masked[1:], full, atol=1e-5))


def test_nan_guards():
    print("\n--- NaN guards: capture scores, discrepancy gate, stage report ---")
    from diffusers.models.attention_processor import Attention

    attn = Attention(query_dim=8, cross_attention_dim=6, heads=1, dim_head=64).half()
    with torch.no_grad():
        attn.to_q.weight.fill_(5.7)
        attn.to_k.weight.fill_(5.7)
    hidden = torch.ones(1, 4, 8, dtype=torch.float16)
    context = torch.ones(1, 3, 6, dtype=torch.float16)
    seen: list = []
    processor = _CapturingProcessor(SimpleNamespace(absorb=seen.append))
    with torch.no_grad():
        q, k = attn.to_q(hidden), attn.to_k(context)
        unscaled = torch.bmm(q, k.transpose(-1, -2))
        processor(attn, hidden, encoder_hidden_states=context)
    check(
        "capture scores stay finite where the unscaled fp16 product overflows",
        bool(torch.isinf(unscaled).any())
        and bool(torch.isfinite(seen[0]).all())
        and torch.allclose(seen[0].sum(-1), torch.ones(1, 4)),
        f"unscaled max {float(unscaled.float().max()):.0f}",
    )

    attn_mask = torch.rand(2, 1, 4, 4)
    diff = torch.full((2, 1, 4, 4), float("nan"))
    blended = blend_masks(
        attn_mask, diff, (4, 4), torch.tensor([0.0, 0.5]).view(2, 1, 1, 1), gain=1.5
    )
    check(
        "a gated-off discrepancy cannot leak NaN into the mask",
        torch.equal(blended[0], attn_mask[0]) and bool(torch.isnan(blended[1]).all()),
    )

    bad = finite_stages(
        base_pred=torch.ones(2),
        attn_mask=torch.tensor([1.0, float("inf")]),
        noise_scale=torch.tensor([float("nan")]),
    )
    check(
        "the stage report names the first non-finite stage, else the LoRA forward",
        first_nonfinite(bad) == "attn_mask"
        and first_nonfinite(finite_stages(x=torch.ones(3))) == "the LoRA forward",
    )


def test_chain_window():
    print("\n--- chain: a grad window anywhere in the chain reaches the LoRA ---")
    steps = 8
    sigmas = torch.linspace(10.0, 0.0, steps + 1)
    timesteps = torch.linspace(900.0, 20.0, steps)
    embeds = torch.randn(2, 5, 16)
    pooled = torch.randn(2, 12)

    def anchor_at(index):  # noqa: ARG001
        return embeds, pooled

    def run(window):
        unet = _DummyUNet()
        pipe = SimpleNamespace(
            unet=unet,
            enable_lora=lambda: None,
            disable_lora=lambda: None,
            set_adapters=lambda *args, **kwargs: None,  # noqa: ARG005
        )
        out = rollout_chain(
            pipe,
            10.05,
            sigmas,
            timesteps,
            torch.randn(2, 4, 8, 8),
            embeds,
            pooled,
            torch.zeros(4, 6),
            anchor_at,
            lambda index: 5.0,  # noqa: ARG005
            1.0,
            True,
            window,
            0.0,
        )
        if not out.requires_grad:
            return 0.0
        out.pow(2).mean().backward()
        grad = unet.conv.weight.grad
        return 0.0 if grad is None else float(grad.abs().sum())

    middle, start, end = run({3, 4}), run({0, 1}), run({6, 7})
    check(
        "windows at the start, middle and end all produce gradient",
        middle > 0 and start > 0 and end > 0,
        f"start {start:.2e} middle {middle:.2e} end {end:.2e}",
    )
    check("an empty window produces none", run(set()) == 0.0)


class _BlendUNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(4, 4, 3, padding=1)
        self.lora = torch.nn.ParameterDict(
            {
                name: torch.nn.Parameter(torch.full((1, 4, 1, 1), 0.1))
                for name in ALL_SEGMENTS
            }
        )
        self.active: dict = {}
        self.calls: list = []
        self.seen: list = []

    def forward(self, sample, t, encoder_hidden_states=None, **kwargs):  # noqa: ARG002
        self.seen.append(dict(self.active))
        out = self.conv(sample.float())
        for name, weight in self.active.items():
            out = out + weight * self.lora[name] * sample.float()
        return SimpleNamespace(sample=out)


def _blend_pipe(unet):
    def set_adapters(names, weights):
        unet.active = dict(zip(names, weights))
        unet.calls.append(dict(unet.active))

    def disable_lora():
        unet.active = {}
        unet.calls.append({})

    return SimpleNamespace(
        unet=unet,
        enable_lora=lambda: None,
        disable_lora=disable_lora,
        set_adapters=set_adapters,
    )


def test_sampler_adapters():
    print("\n--- sampler: only adapters with weight run, switched only on change ---")
    steps, strength = NUM_INFERENCE_STEPS, 0.8
    legacy = [adapter_weights(0, strength)] + [
        [0.0, 0.0, 0.0] if i + 1 == steps - 1 else adapter_weights(i + 1, strength)
        for i in range(steps - 1)
    ]
    expected = [
        {name: w for name, w in zip(ALL_SEGMENTS, weights) if w != 0.0}
        for weights in legacy
    ]
    unet = _BlendUNet()
    switch = AdapterSwitch(_blend_pipe(unet))
    seen = []
    for step in range(steps):
        switch.apply(*step_adapters(step, steps, strength))
        seen.append(dict(unet.active))
    check(
        "each step runs exactly the non-zero adapters of the old all-three callback",
        seen == expected,
    )
    check("the final step runs with LoRA off", seen[-1] == {})
    changes = 1 + sum(expected[i] != expected[i - 1] for i in range(1, steps))
    check(
        "the switch calls set_adapters or disable_lora only when the blend changes",
        len(unet.calls) == changes and changes < steps // 2,
        f"{len(unet.calls)} switches over {steps} steps",
    )


def test_chain_blend_weights():
    print("\n--- chain: each adapter's gradient is weighted by its blend weight ---")
    steps = NUM_INFERENCE_STEPS
    sigmas = torch.linspace(10.0, 0.0, steps + 1)
    timesteps = torch.linspace(958.0, 1.0, steps)
    embeds = torch.randn(1, 5, 16)
    pooled = torch.randn(1, 12)

    def anchor_at(index):  # noqa: ARG001
        return embeds, pooled

    def run(window, strength=1.0):
        torch.manual_seed(0)
        unet = _BlendUNet()
        out = rollout_chain(
            _blend_pipe(unet),
            10.05,
            sigmas,
            timesteps,
            torch.randn(1, 4, 8, 8),
            embeds,
            pooled,
            torch.zeros(2, 6),
            anchor_at,
            lambda index: 5.0,  # noqa: ARG005
            strength,
            True,
            window,
            0.0,
        )
        out.pow(2).mean().backward()
        grads = {name: unet.lora[name].grad for name in ALL_SEGMENTS}
        return grads, unet.calls, unet.seen

    def blend(index):
        if index == steps - 1:
            return {}
        return dict(zip(*active_adapters(ALL_SEGMENTS, adapter_weights(index, 1.0))))

    check(
        "active_adapters drops zero-weight adapters",
        active_adapters(ALL_SEGMENTS, [0.75, 0.25, 0.0])
        == (["early", "mid"], [0.75, 0.25])
        and active_adapters(ALL_SEGMENTS, [0.0, 0.0, 0.0]) == ([], []),
    )

    blend_step = EARLY_SEG - 1
    weights = adapter_weights(blend_step, 1.0)
    grads, calls, seen = run({blend_step})
    early, mid = grads["early"], grads["mid"]
    assert early is not None and mid is not None
    ratio = float(mid.abs().sum() / early.abs().sum())
    check(
        "at a blend step the gradient ratio equals the weight ratio",
        abs(ratio - weights[1] / weights[0]) < 1e-4,
        f"step {blend_step} weights {weights[:2]} grad ratio {ratio:.5f}",
    )
    check(
        "an adapter with zero weight at every grad step gets no gradient at all",
        grads["late"] is None,
    )
    check(
        "the final step runs with every adapter off",
        seen[steps - 1] == {},
        str(seen[steps - 1]),
    )
    check(
        "every step runs its own blend",
        seen[:steps] == [blend(index) for index in range(steps)],
    )
    check(
        "the backward recompute re-applies the grad step's blend, not the last step's",
        len(seen) == steps + 1 and seen[-1] == {"early": weights[0], "mid": weights[1]},
        str(seen[-1]),
    )
    changes = 1 + sum(seen[i] != seen[i - 1] for i in range(1, steps))
    check(
        "adapters switch only when the blend changes",
        len(calls) == changes + 1 and changes < steps // 2,
        f"{len(calls)} switches over {steps} steps and one recompute",
    )

    window = set(range(blend_step - 2, blend_step + 3))
    across, _, seen = run(window)
    check(
        "recomputes across a blend zone each see their own step's blend",
        seen[steps:] == [blend(index) for index in sorted(window, reverse=True)]
        and across["early"] is not None
        and across["mid"] is not None,
        f"window {sorted(window)}",
    )

    pipe = _blend_pipe(_BlendUNet())
    switch = AdapterSwitch(pipe)
    switch.apply(["early"], [1.0])
    switch.apply(["early"], [1.0])
    pipe.disable_lora()
    switch.forget()
    switch.apply(["early"], [1.0])
    check(
        "a forgotten switch re-applies after an outside change",
        pipe.unet.calls == [{"early": 1.0}, {}, {"early": 1.0}],
        str(pipe.unet.calls),
    )

    only_early, _, _ = run({0, 1, 2})
    check(
        "a window inside one segment trains only that adapter",
        only_early["early"] is not None
        and only_early["mid"] is None
        and only_early["late"] is None,
    )


def test_chain_teacher():
    print("\n--- chain: the per-step teacher reads the student's latent ---")
    steps = NUM_INFERENCE_STEPS
    sigmas = torch.linspace(10.0, 0.0, steps + 1)
    timesteps = torch.linspace(958.0, 1.0, steps)
    embeds = torch.randn(2, 5, 16)
    pooled = torch.randn(2, 12)

    def anchor_at(index):  # noqa: ARG001
        return embeds, pooled

    def guidance(index):  # noqa: ARG001
        return 5.0

    def run(window, teacher):
        torch.manual_seed(0)
        unet = _BlendUNet()
        out = rollout_chain(
            _blend_pipe(unet),
            10.05,
            sigmas,
            timesteps,
            torch.randn(2, 4, 8, 8),
            embeds,
            pooled,
            torch.zeros(4, 6),
            anchor_at,
            guidance,
            1.0,
            True,
            window,
            0.0,
            teacher=teacher,
        )
        return out, unet

    def blend(index):
        if index == steps - 1:
            return {}
        return dict(zip(*active_adapters(ALL_SEGMENTS, adapter_weights(index, 1.0))))

    window = set(range(EARLY_SEG - 3, EARLY_SEG + 2))
    plain, _ = run(window, None)
    teacher = Teacher(ALL_SEGMENTS, False, anchor_at, guidance)
    out, unet = run(window, teacher)
    check(
        "one loss per grad step, one value per sample",
        len(teacher.losses) == len(window)
        and all(loss.shape == (2,) for loss in teacher.losses),
        f"{len(teacher.losses)} losses for a {len(window)}-step window",
    )
    check(
        "the teacher does not change the rollout",
        torch.equal(out.detach(), plain.detach()),
    )
    forward = []
    for index in range(steps):
        forward.append(blend(index))
        if index in window:
            forward.append({})
    check(
        "each policy step re-applies its own blend after a teacher call",
        unet.seen[: len(forward)] == forward,
    )
    check(
        "a LoRA-off teacher disagrees with a LoRA-on student",
        all(float(loss.min()) > 0.0 for loss in teacher.losses),
    )
    torch.stack(teacher.losses).mean().backward()
    early, late = unet.lora["early"].grad, unet.lora["late"].grad
    check(
        "the distillation loss reaches the window's adapters and no others",
        early is not None and float(early.abs().sum()) > 0.0 and late is None,
    )
    check(
        "the backward recompute sees the policy blend, never the teacher's",
        unet.seen[len(forward) :]
        == [blend(index) for index in sorted(window, reverse=True)],
        str(unet.seen[len(forward) :]),
    )

    same = Teacher(ALL_SEGMENTS, True, anchor_at, guidance)
    run(window, same)
    check(
        "a teacher identical to the student gives zero loss",
        all(float(loss.abs().max()) == 0.0 for loss in same.losses),
    )


class _RecordingUNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(4, 4, 3, padding=1)
        self.embeds: list = []

    def forward(
        self,
        sample,
        t,  # noqa: ARG002
        encoder_hidden_states: torch.Tensor,
        **kwargs,  # noqa: ARG002
    ):
        self.embeds.append(encoder_hidden_states.detach().clone())
        return SimpleNamespace(sample=self.conv(sample.float()))


class _FloatUNet(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(
        self,
        sample,
        t,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask=None,  # noqa: ARG002
        added_cond_kwargs=None,
    ):
        added = {k: v.float() for k, v in (added_cond_kwargs or {}).items()}
        return self.inner(
            sample.float(),
            t,
            encoder_hidden_states=encoder_hidden_states.float(),
            added_cond_kwargs=added,
        )


def _idle_pipe(unet):
    return SimpleNamespace(
        unet=unet,
        enable_lora=lambda: None,
        disable_lora=lambda: None,
        set_adapters=lambda *args, **kwargs: None,  # noqa: ARG005
    )


def test_chain_app_knobs():
    print("\n--- chain: the app's prompt noise, repulsion and TokenRepel ---")
    steps = NUM_INFERENCE_STEPS
    sigmas = torch.linspace(10.0, 0.0, steps + 1)
    timesteps = torch.linspace(958.0, 1.0, steps)
    generator = torch.Generator().manual_seed(11)
    embeds = torch.randn(2, 5, 16, generator=generator)
    pooled = torch.randn(2, 12, generator=generator)
    anchor = torch.randn(2, 5, 16, generator=generator)
    latents = torch.randn(2, 4, 16, 16, generator=generator)

    def anchor_at(index):  # noqa: ARG001
        return anchor, pooled

    def guidance(index):  # noqa: ARG001
        return 5.0

    def chain(unet, window=frozenset(), **kwargs):
        pipe = kwargs.pop("pipe", None) or _idle_pipe(unet)
        return rollout_chain(
            pipe,
            10.05,
            sigmas,
            timesteps,
            latents,
            embeds,
            pooled,
            torch.zeros(4, 6),
            anchor_at,
            guidance,
            1.0,
            True,
            set(window),
            0.0,
            **kwargs,
        )

    positive_at = cond_noise_plan(embeds, pooled, [3, 5], steps, 0.5, COND_LO, COND_HI)
    torch.manual_seed(0)
    recorder = _RecordingUNet()
    teacher = Teacher(ALL_SEGMENTS, False, anchor_at, guidance)
    window = {1, 2}
    chain(recorder, window, positive_at=positive_at, teacher=teacher)
    order = [
        i for index in range(steps) for i in [index] * (2 if index in window else 1)
    ]
    check(
        "with prompt noise every UNet call, teacher included, sees its step's positive",
        len(recorder.embeds) == len(order)
        and all(
            torch.equal(seen[2:], positive_at(index)[0])
            and torch.equal(seen[:2], anchor)
            for seen, index in zip(recorder.embeds, order)
        )
        and not torch.equal(positive_at(0)[0], embeds)
        and torch.equal(positive_at(steps - 1)[0], embeds),
    )
    torch.manual_seed(0)
    plain = chain(_RecordingUNet())
    torch.manual_seed(0)
    constant = chain(
        _RecordingUNet(),
        positive_at=lambda index: (embeds, pooled),  # noqa: ARG005
    )
    check(
        "a constant positive_at reproduces the plain chain bit for bit",
        torch.equal(plain, constant),
    )

    strength = 0.5
    guide = ChainGuide(strength, "latent", pg_embedder("latent", None))
    sigma_values = sigmas[:steps].tolist()
    deltas = (sigmas[1:] - sigmas[:-1]).tolist()

    def by_hand(with_guide):
        torch.manual_seed(0)
        pipe = _blend_pipe(_BlendUNet())
        x = latents.float() * 10.05
        for index in range(steps):
            weights = [0.0] * 3 if index == steps - 1 else adapter_weights(index, 1.0)
            eps = _unet_eps(
                pipe,
                x,
                timesteps[index],
                torch.cat([anchor, embeds]),
                torch.cat([pooled, pooled]),
                torch.zeros(4, 6),
                sigma_values[index],
                5.0,
                weights,
                True,
                False,
            )
            weight = early_weight(index, steps, PG_LO, PG_HI)
            if with_guide and weight > 0.0:
                eps = pg_eps(eps, x, sigma_values[index], strength, weight, "latent")
            x = x + eps * deltas[index]
        return x

    def blend_chain(**kwargs):
        torch.manual_seed(0)
        unet = _BlendUNet()
        return chain(unet, pipe=_blend_pipe(unet), **kwargs), unet

    guided, _ = blend_chain(guide=guide)
    unguided, _ = blend_chain()
    off, _ = blend_chain(guide=ChainGuide(0.0, "latent", pg_embedder("latent", None)))
    reference = by_hand(True).detach()
    check(
        "chain repulsion applies sampler.pg_eps on exactly the early_weight steps",
        torch.allclose(guided, reference, atol=1e-5)
        and torch.allclose(unguided, by_hand(False).detach(), atol=1e-5)
        and not torch.allclose(guided, unguided, atol=1e-3),
        f"gap {float((guided - reference).abs().max()):.2e}",
    )
    check("repulsion at strength 0 is the plain chain", torch.equal(off, unguided))
    out, unet = blend_chain(window={3, 4}, guide=guide)
    out.pow(2).mean().backward()
    early = unet.lora["early"].grad
    check(
        "a grad window on repelled steps still reaches the adapter",
        early is not None
        and bool(torch.isfinite(early).all())
        and early.abs().sum() > 0,
    )

    tiny = _tiny_sdxl_unet()
    attn_name = next(n for n, _ in tiny.named_modules() if n.endswith(".attn1"))
    attn = tiny.get_submodule(attn_name)
    with ChainRepel(tiny, 2, 7, 4, 0.0), ChainRepel(tiny, 1, 7, 4, 30.0):
        idle = all(not m._forward_hooks for m in tiny.modules())
    check("chain TokenRepel at delta 0 or one seed installs nothing", idle)
    try:
        ChainRepel(tiny, 2, 7, 4, 90.0)
        refused = False
    except ValueError:
        refused = True
    check("a chain push of 90 degrees or more is refused", refused)

    width = attn.to_q.in_features
    hidden = torch.randn(4, 64, width, generator=generator)
    hidden[3] = hidden[2]
    base = attn.forward(hidden)
    with ChainRepel(tiny, 2, 7, 4, 30.0, 80.0, 0.5) as repel:
        repel.at(0)
        first, again = attn(hidden), attn(hidden)
        repel.at(1)
        later = attn(hidden)
        repel.at(2)
        outside = attn(hidden)
        repel.at(0)
        leaf = hidden.clone().requires_grad_(True)
        cotangent = torch.randn(4, 64, width, generator=generator)
        (attn(leaf) * cotangent).sum().backward()
        hooked_grad = leaf.grad
    seeded = torch.Generator().manual_seed(repel.layer_seed(0, 0))
    expected = torch.cat([base[:2], token_push(base[2:], 30.0, 80.0, seeded)])
    leaf = hidden.clone().requires_grad_(True)
    (attn.forward(leaf) * cotangent).sum().backward()
    check(
        "chain TokenRepel pushes the conditional rows by token_push with a per-step seed",
        torch.equal(first, expected)
        and torch.equal(first, again)
        and not torch.equal(first[2:], later[2:])
        and torch.equal(first[:2], base[:2]),
    )
    check(
        "outside the window the attention output is untouched",
        torch.equal(outside, base),
    )
    check(
        "the push is straight-through: the gradient equals the unpushed one",
        hooked_grad is not None
        and leaf.grad is not None
        and torch.allclose(hooked_grad, leaf.grad, atol=1e-6),
    )
    with ChainRepel(tiny, 2, 9, 4, 30.0, 80.0, 0.5) as second:
        second.at(0)
        try:
            with ChainRepel(tiny, 2, 9, 4, 30.0):
                pass
            nested = False
        except RuntimeError:
            nested = True
        pushed_again = attn(hidden)
    check(
        "the hooks are installed once, persist inert after exit, and refuse a second repel",
        len(attn._forward_hooks) == 1
        and install_repel(tiny).current is None
        and torch.equal(attn(hidden), base)
        and not torch.equal(pushed_again, base)
        and nested,
    )

    tiny.requires_grad_(True)
    wrapped = _FloatUNet(tiny)
    twin_latents = latents[:1].repeat(2, 1, 1, 1)
    twin_embeds = embeds[:1].repeat(2, 1, 1)
    twin_pooled = torch.randn(1, 8, generator=generator).repeat(2, 1)
    time_ids = torch.tensor([[16.0, 16.0, 0.0, 0.0, 16.0, 16.0]]).repeat(4, 1)
    short_sigmas = torch.linspace(10.0, 0.0, 5)
    short_steps = torch.linspace(900.0, 100.0, 4)

    def tiny_chain(repel):
        return rollout_chain(
            _idle_pipe(wrapped),
            10.05,
            short_sigmas,
            short_steps,
            twin_latents,
            twin_embeds,
            twin_pooled,
            time_ids,
            lambda index: (twin_embeds * 0.5, twin_pooled * 0.0),  # noqa: ARG005
            lambda index: 3.0,  # noqa: ARG005
            1.0,
            True,
            {0, 1},
            0.0,
            repel=repel,
        )

    def tiny_grads(checkpointed, backward_inside=True, delta=30.0):
        tiny.zero_grad(set_to_none=True)
        original = torch.utils.checkpoint.checkpoint
        if not checkpointed:
            # pyrefly: ignore [bad-assignment]
            torch.utils.checkpoint.checkpoint = lambda fn, *a, **k: fn(  # noqa: ARG005
                *a
            )
        try:
            with ChainRepel(wrapped, 2, 7, 4, delta, 80.0, 0.5) as repel:
                out = tiny_chain(repel)
                if backward_inside:
                    out.pow(2).mean().backward()
            if not backward_inside:
                out.pow(2).mean().backward()
        finally:
            torch.utils.checkpoint.checkpoint = original
        weight = tiny.conv_in.weight.grad
        assert weight is not None
        return out.detach(), weight.clone()

    eager_out, eager_grad = tiny_grads(False)
    ckpt_out, ckpt_grad = tiny_grads(True)
    try:
        _, stale_grad = tiny_grads(True, backward_inside=False)
        stale = not torch.allclose(stale_grad, ckpt_grad, rtol=1e-3)
        stale_detail = f"gap {float((stale_grad - ckpt_grad).abs().max()):.2e}"
    except torch.utils.checkpoint.CheckpointError as error:
        stale, stale_detail = True, f"checkpoint refused: {str(error)[:60]}"
    calm_out, _ = tiny_grads(True, delta=0.0)
    check(
        "the backward recompute replays the push, twins' random tangents included",
        torch.equal(eager_out, ckpt_out)
        and torch.allclose(eager_grad, ckpt_grad, rtol=1e-5, atol=1e-8)
        and not torch.allclose(ckpt_out, calm_out, atol=1e-4),
        f"grad gap {float((eager_grad - ckpt_grad).abs().max()):.2e}",
    )
    check(
        "hooks removed before backward would recompute a different chain",
        stale,
        stale_detail,
    )
    tiny.requires_grad_(False)

    a, b = random.Random(5), random.Random(5)
    same = True
    for _ in range(200):
        new = draw_settings(a, 0.5)
        old = dict(b.choice(PRESETS)) if b.random() < 0.5 else random_settings(b)
        same = same and {k: new[k] for k in old} == old
        same = same and all(new[k] == v for k, v in APP_DEFAULTS.items())
    check("the default RL settings stream is unchanged, with the app knobs off", same)

    rng = random.Random(0)
    near_draws = [draw_settings(rng, 0.0, "space") for _ in range(4000)]

    def near_mean(key):
        return sum(float(d[key]) for d in near_draws) / len(near_draws)

    check(
        "space settings carry every knob and centre on the Space defaults",
        all(set(d) == set(SPACE_DEFAULTS) for d in near_draws)
        and all(
            abs(near_mean(k) - SPACE_DEFAULTS[k]) < 0.05 * max(1.0, SPACE_DEFAULTS[k])
            for k in (
                "guidance",
                "alpha",
                "sigma",
                "cutover",
                "sigma_cutover",
                "strength",
                "latent_lf",
                "offset",
                "gamma",
            )
        )
        and abs(near_mean("tr_delta") - 10.0) < 0.5
        and all(
            4.0 <= d["tr_delta"] <= 18.0 and 2.5 <= d["guidance"] <= 5.5
            for d in near_draws
        )
        and 0.8 < near_mean("negative") < 0.9
        and 0.75 < sum(d["cond_sigma"] == 0.0 for d in near_draws) / 4000 < 0.85,
    )

    rng = random.Random(0)
    drawn = [draw_settings(rng, 0.0, "app") for _ in range(4000)]
    keys = set(PRESETS[0]) | set(APP_DEFAULTS)

    def share(test):
        return sum(1 for s in drawn if test(s)) / len(drawn)

    check(
        "app settings carry every knob, inside the app's own slider ranges",
        all(set(s) == keys for s in drawn)
        and all(
            1.0 <= s["guidance"] <= 15.0 and 0.0 <= s["alpha"] <= 0.5 for s in drawn
        )
        and all(
            0.0 <= s["strength"] <= 1.5 and 0.0 <= s["latent_lf"] <= 2.0 for s in drawn
        )
        and all(
            0.0 <= s["cond_sigma"] <= 0.5 and 0.0 <= s["tr_delta"] <= 30.0
            for s in drawn
        )
        and all(s["pg_space"] in PG_SPACES and s["pg_strength"] <= 1.0 for s in drawn),
    )
    check(
        "each optional knob is off on part of the draws and on for the rest",
        0.45 < share(lambda s: s["cond_sigma"] == 0.0) < 0.55
        and 0.2 < share(lambda s: s["tr_delta"] == 0.0) < 0.3
        and 0.2 < share(lambda s: s["pg_strength"] == 0.0) < 0.3
        and 0.45 < share(lambda s: s["negative"]) < 0.55
        and 0.55 < share(lambda s: s["pg_space"] == "semantic") < 0.65,
        f"prompt noise off {share(lambda s: s['cond_sigma'] == 0.0):.2f}, "
        f"TokenRepel off {share(lambda s: s['tr_delta'] == 0.0):.2f}",
    )

    rng, other = random.Random(0), random.Random(0)
    picks = [draw_settings(rng, 0.0, "presets") for _ in range(6000)]
    counts = {
        name: sum(1 for s in picks if s["preset"] == name) for name in SPACE_PRESETS
    }
    check(
        "preset settings draw a named preset whole, uniformly, with the negative on",
        all(
            {k: v for k, v in s.items() if k != "preset"} == SPACE_PRESETS[s["preset"]]
            for s in picks
        )
        and all(
            set(p) == set(SPACE_DEFAULTS) and p["negative"]
            for p in SPACE_PRESETS.values()
        )
        and SPACE_PRESETS["sane"] == SPACE_DEFAULTS
        and all(
            abs(c / len(picks) - 1 / len(SPACE_PRESETS)) < 0.02 for c in counts.values()
        )
        and picks[:50] == [draw_settings(other, 1.0, "presets") for _ in range(50)],
        f"counts {counts}",
    )


def test_grad_window_coverage():
    print("\n--- RL: grad windows cover every trainable step equally ---")
    trainable, window, draws = NUM_INFERENCE_STEPS - 1, 10, 40000
    rng = random.Random(0)
    counts = [0] * NUM_INFERENCE_STEPS
    contiguous = True
    for _ in range(draws):
        steps = sample_grad_window(rng, trainable, window)
        contiguous = contiguous and steps == set(range(min(steps), max(steps) + 1))
        for index in steps:
            counts[index] += 1
    expected = draws * window / (trainable + window - 1)
    worst = max(abs(c - expected) / expected for c in counts[:trainable])
    check(
        "per-step coverage is uniform within 3%",
        worst < 0.03,
        f"worst {worst:.3f}, ends {counts[0]}/{counts[trainable - 1]}, mid {counts[14]}",
    )
    check("the final, adapter-free step is never in a window", counts[trainable] == 0)
    check("windows are contiguous and non-empty", contiguous)
    check(
        "window >= trainable steps covers everything",
        sample_grad_window(rng, trainable, 40) == set(range(trainable))
        and sample_grad_window(rng, trainable, 0) == set(range(trainable)),
    )
    exposure = [0.0, 0.0, 0.0]
    for index in range(trainable):
        for segment, value in enumerate(
            adapter_exposure({index}, 1.0, NUM_INFERENCE_STEPS)
        ):
            exposure[segment] += value
    check(
        "under uniform coverage no adapter gets more than 1.25x another's exposure",
        max(exposure) / min(exposure) < 1.25,
        " / ".join(f"{e:.2f}" for e in exposure),
    )


def test_clip_by_exposure():
    print("\n--- RL: per-adapter clipping scales with blend exposure ---")
    big = torch.nn.Parameter(torch.zeros(4))
    small = torch.nn.Parameter(torch.zeros(4))
    idle = torch.nn.Parameter(torch.zeros(4))
    big.grad = torch.tensor([6.0, 8.0, 0.0, 0.0])
    small.grad = torch.tensor([0.06, 0.08, 0.0, 0.0])
    direction = big.grad / big.grad.norm()
    before, after = clip_by_exposure(
        {"early": [big], "mid": [small], "late": [idle]},
        {"early": 2.0, "mid": 0.5, "late": 0.0},
        1.0,
    )
    check(
        "an adapter over its limit is scaled to clip x exposure, direction kept",
        abs(float(big.grad.norm()) - 2.0) < 1e-6
        and torch.allclose(big.grad / big.grad.norm(), direction)
        and before["early"] == 10.0
        and after["early"] == 2.0,
        f"{before['early']} -> {float(big.grad.norm()):.4f}",
    )
    check(
        "an adapter under its limit is untouched",
        abs(float(small.grad.norm()) - 0.1) < 1e-6,
    )
    check(
        "an adapter with no gradient stays None",
        idle.grad is None and before["late"] is None,
    )


def test_sampling_chunk_mask():
    print("\n--- sampling: per-row chunk mask for mixed-length batches ---")

    def valid(*chunks):
        rows = []
        for count in chunks:
            rows.append(
                [1] * (count * CHUNK_LENGTH)
                + [0] * ((MAX_CHUNKS - count) * CHUNK_LENGTH)
            )
        return torch.tensor(rows, dtype=torch.bool)

    check(
        "a single prompt needs no mask",
        sampling_chunk_mask(valid(1), valid(1), 1) is None
        and sampling_chunk_mask(valid(2), valid(1), 2) is None,
    )
    mixed = sampling_chunk_mask(valid(1, 2), valid(1), 2)
    assert mixed is not None
    check(
        "a short row in a long batch masks only its own empty chunk",
        tuple(mixed.shape) == (2, 2 * CHUNK_LENGTH)
        and bool(mixed[0, :CHUNK_LENGTH].all())
        and not bool(mixed[0, CHUNK_LENGTH:].any())
        and bool(mixed[1].all()),
    )
    check(
        "a two-chunk negative keeps both chunks for every row, as unbatched sampling does",
        sampling_chunk_mask(valid(1, 2), valid(2), 2) is None,
    )


def test_rl_reward():
    print("\n--- RL: floor reward and sampling helpers ---")
    floor, temperature = 5.0, 0.25
    values = torch.tensor([3.0, 4.5, 5.0, 6.0, 8.0], requires_grad=True)
    penalty = floor_penalty(values, floor, temperature)
    penalty.sum().backward()
    grad = values.grad
    assert grad is not None

    check(
        "far below the floor the penalty is linear (slope -1)",
        abs(grad[0].item() + 1.0) < 1e-3 and abs(penalty[0].item() - 2.0) < 1e-3,
        f"grad {grad[0].item():.4f} penalty {penalty[0].item():.4f}",
    )
    check(
        "well above the floor there is effectively no push",
        abs(grad[4].item()) < 1e-4 and penalty[4].item() < 1e-4,
        f"grad {grad[4].item():.2e}",
    )
    check(
        "the push fades monotonically across the floor",
        bool((grad[:-1].abs() >= grad[1:].abs()).all()),
    )

    check(
        "scaled buckets stay multiples of 32",
        all(
            side % 32 == 0
            for bucket in ((832, 1216), (1024, 1024), (1344, 768))
            for scale in (1.0, 0.75, 0.5)
            for side in scaled_bucket(bucket, scale)
        ),
    )
    check("scale 1 keeps the bucket", scaled_bucket((832, 1216), 1.0) == (832, 1216))

    rng = random.Random(0)
    composed = {composed_prompt(rng) for _ in range(300)}
    check(
        "composed RL prompts never reuse an eval prompt",
        not composed & set(PROMPTS),
        f"{len(composed)} distinct",
    )

    portrait = torch.randn(1, 3, 600, 400, requires_grad=True)
    views = square_views(portrait, views=3)
    check(
        "portrait views are 224 squares",
        tuple(views.shape) == (1, 3, 3, 224, 224),
        str(tuple(views.shape)),
    )
    views.sum().backward()
    view_grad = portrait.grad
    assert view_grad is not None
    check(
        "views cover both ends of the long axis",
        float(view_grad[..., :20, :].abs().sum()) > 0
        and float(view_grad[..., -20:, :].abs().sum()) > 0,
    )
    check(
        "a square image is a single view",
        square_views(torch.randn(2, 3, 300, 300)).shape[1] == 1,
    )


def test_rms_split():
    print("\n--- embedding jitter across two encoder blocks ---")
    reference = torch.cat(
        [torch.full((1, 154, 768), 0.1), torch.full((1, 154, 1280), 10.0)], dim=-1
    )

    torch.manual_seed(0)
    split_noise = rms_scaled_noise(reference, 1.0, split=HIDDEN_SPLIT)
    head = split_noise[..., :HIDDEN_SPLIT].float().std().item()
    tail = split_noise[..., HIDDEN_SPLIT:].float().std().item()

    check(
        "each encoder block is jittered by its own RMS",
        abs(head / 0.1 - 1.0) < 0.05 and abs(tail / 10.0 - 1.0) < 0.05,
        f"head={head:.4f} (want 0.1) tail={tail:.3f} (want 10.0)",
    )

    global_noise = rms_scaled_noise(reference, 1.0)
    global_head = global_noise[..., :HIDDEN_SPLIT].float().std().item()
    check(
        "a single global RMS would swamp the smaller block",
        global_head > 10.0 * head,
        f"{global_head:.3f} vs {head:.4f}",
    )
    check(
        "split=None keeps the original single-RMS behaviour",
        abs(global_head / (10.0 * (1280 / 2048) ** 0.5) - 1.0) < 0.1,
        f"{global_head:.3f}",
    )


def test_size_conditioning():
    print("\n--- SDXL size micro-conditioning ---")

    ids = build_time_ids((512, 384), (12, 0), (1216, 832))
    check(
        "time ids are original, crop, target in that order",
        ids == (512.0, 384.0, 12.0, 0.0, 1216.0, 832.0),
        str(ids),
    )
    check("six values feed the 6 x 256 time embedding", len(ids) == 6)

    tensor, _, bucket, sample_ids = prepare_sample(
        {"image": Image.new("RGB", (400, 300)), "text": "a girl"}, "cpu"
    )
    assert tensor is not None and sample_ids is not None
    check(
        "a 4:3 source lands in the nearest SDXL bucket",
        bucket == (1152, 896),
        str(bucket),
    )
    check(
        "the tensor matches the bucket",
        tuple(tensor.shape) == (1, 3, 896, 1152),
        str(tuple(tensor.shape)),
    )
    check(
        "original_size reports the true pre-upscale size, not the bucket",
        sample_ids[0] == 300.0 and sample_ids[1] == 400.0,
        str(sample_ids[:2]),
    )
    check(
        "the discarded centre-crop offset is carried through",
        sample_ids[2] == 0.0 and sample_ids[3] == 21.0,
        str(sample_ids[2:4]),
    )
    check(
        "target_size is the bucket in (height, width) order",
        sample_ids[4] == 896.0 and sample_ids[5] == 1152.0,
        str(sample_ids[4:]),
    )


def test_alpha_skip():
    print("\n--- Images with alpha are skipped ---")

    palette = Image.new("P", (2, 1))
    palette.info["transparency"] = 0
    keyed = Image.new("RGB", (2, 1))
    keyed.info["transparency"] = (0, 0, 0)
    alpha = {
        "RGBA": Image.new("RGBA", (4, 4)),
        "LA": Image.new("LA", (4, 4)),
        "P with a transparent index": palette,
        "RGB with a transparent colour key": keyed,
    }
    for name, image in alpha.items():
        check(f"{name} is detected", has_alpha(image))
        result = prepare_sample({"image": image, "text": "a girl"}, "cpu")
        check(f"{name} is skipped", result == (None, None, None, None))

    for mode in ("RGB", "L", "P", "CMYK"):
        image = Image.new(mode, (4, 4))
        check(f"plain {mode} is not alpha", not has_alpha(image))
        tensor, _, _, _ = prepare_sample({"image": image, "text": "a girl"}, "cpu")
        check(f"plain {mode} is kept", tensor is not None)


def _tiny_sdxl_unet() -> Any:
    from diffusers import UNet2DConditionModel

    unet: Any = UNet2DConditionModel(
        sample_size=16,
        in_channels=4,
        out_channels=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        block_out_channels=(8, 16),
        layers_per_block=1,
        cross_attention_dim=16,
        attention_head_dim=(2, 4),
        norm_num_groups=4,
        addition_embed_type="text_time",
        addition_time_embed_dim=4,
        projection_class_embeddings_input_dim=8 + 6 * 4,
    )
    return unet.eval().requires_grad_(False)


def _sdxl_loop(unet, latents, positive, negative, pooled, steps, guidance=3.0):
    batch = latents.shape[0]
    time_ids = torch.tensor([[16.0, 16.0, 0.0, 0.0, 16.0, 16.0]]).repeat(2 * batch, 1)
    embeds = torch.cat([negative, positive])
    added = {"text_embeds": torch.cat([pooled * 0.0, pooled]), "time_ids": time_ids}
    x = latents
    for i in range(steps):
        t = torch.tensor(900.0 - 100.0 * i)
        out = unet(
            torch.cat([x] * 2) * 0.5,
            t,
            encoder_hidden_states=embeds,
            added_cond_kwargs=added,
            return_dict=False,
        )[0]
        uncond, cond = out.chunk(2)
        x = x - 0.1 * (uncond + guidance * (cond - uncond))
    return x


def test_rediverse_tf():
    import types

    generator = torch.Generator().manual_seed(0)
    axes = torch.linalg.qr(torch.randn(64, 3, generator=generator))[0].T
    coords = torch.randn(25, 3, generator=generator) * torch.tensor([5.0, 3.0, 1.0])
    noise = 0.01 * torch.randn(25, 64, generator=generator)
    samples = (coords @ axes + noise + 2.0).view(25, 4, 4, 4)
    directions, spread = tf_directions(samples, 3)
    centred = samples.flatten(1) - samples.flatten(1).mean(0)
    eigvals, eigvecs = torch.linalg.eigh((centred @ centred.T).double())
    reference = torch.stack(
        [
            (eigvals[-1 - k].sqrt() * eigvecs[:, -1 - k]).std(unbiased=False)
            for k in range(3)
        ]
    ).float()
    check(
        "TF directions are orthonormal",
        torch.allclose(directions @ directions.T, torch.eye(3), atol=1e-5),
    )
    check(
        "TF spread is ReDiverse's std(sqrt(lambda_k) v_k)",
        torch.allclose(spread, reference, rtol=1e-4),
        f"{spread.tolist()} vs {reference.tolist()}",
    )
    check(
        "TF directions lie in the planted span, largest spread first",
        (directions @ axes.T).norm(dim=1).min().item() > 0.999
        and bool((spread[:-1] > spread[1:]).all()),
    )

    alphas = tf_alphas(1003, 0, 8)
    check(
        "TF coefficients are fixed by seed and step and stay in the band",
        torch.equal(alphas, tf_alphas(1003, 0, 8))
        and not torch.equal(alphas, tf_alphas(1004, 0, 8))
        and not torch.equal(alphas, tf_alphas(1003, 4, 8))
        and alphas.abs().max().item() <= TF_BAND,
    )

    unet = _tiny_sdxl_unet()
    pipe = types.SimpleNamespace(unet=unet)
    site = unet.get_submodule(TF_SITE)
    seeds = [7, 9]
    latents = torch.randn(2, 4, 16, 16, generator=generator)
    positive = torch.randn(1, 5, 16, generator=generator).expand(2, -1, -1)
    negative = torch.randn(1, 5, 16, generator=generator).expand(2, -1, -1)
    pooled = torch.randn(1, 8, generator=generator).expand(2, -1)

    def run(steer):
        seen = []
        with rediverse_tf(pipe, steer, seeds):
            hook = site.register_forward_hook(lambda _m, _a, out: seen.append(out))
            final = _sdxl_loop(unet, latents, positive, negative, pooled, 3)
            hook.remove()
        return seen, final

    plain, plain_final = run(None)
    width = plain[0][0].numel()
    u = torch.nn.functional.normalize(
        torch.randn(2, width, generator=generator), dim=-1
    )
    s = torch.tensor([1.0, 0.5])
    steered, steered_final = run({1: (u, s)})
    alpha = torch.stack([tf_alphas(seed, 1, 2) for seed in seeds])
    offset = ((alpha * s) @ u).view(2, *plain[1].shape[1:])
    check(
        "TF leaves the steps before its own untouched",
        torch.equal(steered[0], plain[0]),
    )
    check(
        "TF adds sum_k alpha_k s_k u_k per seed to both CFG halves at its step",
        torch.allclose(steered[1] - plain[1], torch.cat([offset, offset]), atol=1e-5),
    )
    check(
        "TF changes the sample and removes its hooks on exit",
        not torch.allclose(steered_final, plain_final)
        and not unet._forward_pre_hooks
        and not site._forward_hooks,
    )


def _degrees(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    normalize = torch.nn.functional.normalize
    cos = (normalize(a.double(), dim=-1) * normalize(b.double(), dim=-1)).sum(-1)
    return torch.rad2deg(torch.acos(cos.clamp(-1.0, 1.0)))


def test_token_repel():
    print("\n--- sampler: TokenRepel ---")
    normalize = torch.nn.functional.normalize
    generator = torch.Generator().manual_seed(0)
    centre = torch.randn(8, generator=generator)
    tokens = centre + 0.9 * torch.randn(3, 6, 8, generator=generator)
    tokens[0, 5] = tokens[0, 4]
    tokens[2, 4:] = -2.0 * centre + 0.1 * torch.randn(2, 8, generator=generator)
    flat = tokens.reshape(-1, 8)
    unit = normalize(flat, dim=-1)
    owner = torch.arange(3).repeat_interleave(6)
    similarity = unit @ unit.T
    similarity[owner[:, None] == owner[None, :]] = -math.inf
    best_cos, best = similarity.max(-1)
    nearest = nearest_other(unit, owner, torch.float32)
    check(
        "TokenRepel's neighbour is the nearest token of another image",
        torch.equal(nearest, best) and owner[nearest[4]].item() != 0,
        f"token (0,4)'s twin is in its own image; picked image {owner[nearest[4]]}",
    )
    check(
        "the chunked neighbour search equals the full one",
        torch.equal(nearest_other(unit, owner, torch.float32, budget=1), nearest),
    )

    delta, theta = 15.0, 60.0
    out = token_push(tokens, delta, theta).reshape(-1, 8)
    eligible = best_cos > math.cos(math.radians(theta))
    ref = unit[best]
    turned = _degrees(out, ref) - _degrees(flat, ref)
    check(
        "an eligible token turns exactly delta further from its neighbour, norm kept",
        bool(eligible.any())
        and best_cos.max().item() < TR_PARALLEL
        and torch.allclose(
            turned[eligible], torch.full_like(turned[eligible], delta), atol=1e-3
        )
        and torch.allclose(
            _degrees(out, flat)[eligible],
            torch.full_like(turned[eligible], delta),
            atol=1e-3,
        )
        and torch.allclose(out.norm(dim=-1), flat.norm(dim=-1), rtol=1e-5),
        f"{int(eligible.sum())} of {len(eligible)} eligible, turned "
        f"{turned[eligible].min():.4f}-{turned[eligible].max():.4f}",
    )
    check(
        "a token with no neighbour inside theta is untouched",
        bool((~eligible).any()) and torch.equal(out[~eligible], flat[~eligible]),
        f"{int((~eligible).sum())} ineligible",
    )
    check(
        "a lone image gets no push",
        torch.equal(token_push(tokens[:1], delta, theta), tokens[:1]),
    )

    pair = torch.tensor([[[1.0, 0.0, 0.0]], [[0.75**0.5, 0.5, 0.0]]])
    capped = token_push(pair, 80.0, 89.0)
    check(
        "a push past 90 degrees stops at 90 from the neighbour",
        abs(_degrees(capped[0, 0], pair[1, 0]).item() - 90.0) < 1e-3
        and abs(_degrees(capped[1, 0], pair[0, 0]).item() - 90.0) < 1e-3,
    )

    twins = torch.tensor([1.0, 2.0, 3.0, 0.5]).view(1, 1, 4).repeat(2, 1, 1)
    split = token_push(twins, 10.0, 45.0, torch.Generator().manual_seed(3))
    again = token_push(twins, 10.0, 45.0, torch.Generator().manual_seed(3))
    other = token_push(twins, 10.0, 45.0, torch.Generator().manual_seed(4))
    check(
        "identical tokens split along one random tangent, mirrored, fixed by the generator",
        abs(_degrees(split[0, 0], split[1, 0]).item() - 20.0) < 1e-3
        and abs(_degrees(split[0, 0], twins[0, 0]).item() - 10.0) < 1e-3
        and torch.equal(split, again)
        and not torch.allclose(split, other),
    )

    rows = torch.randn(9, 4, 3, 3, generator=generator)
    fixed = density_correct(rows, 3)
    toward = rows[3:6] - rows[:3]
    before = ((rows[6:] - rows[3:6]) * toward).sum(1)
    after = ((fixed[6:] - fixed[3:6]) * toward).sum(1)
    keep = (before >= 0)[:, None].expand_as(rows[6:])
    check(
        "the density guard removes only a shift against the guidance direction",
        torch.equal(fixed[:6], rows[:6])
        and bool((before < 0).any())
        and after[before < 0].abs().max().item() < 1e-5
        and torch.allclose(fixed[6:][keep], rows[6:][keep], atol=1e-6),
        f"{int((before < 0).sum())} of {before.numel()} positions corrected",
    )

    unet = _tiny_sdxl_unet()
    pipe = SimpleNamespace(unet=unet)
    seeds = [7, 9]
    latents = torch.randn(2, 4, 16, 16, generator=generator)
    positive = torch.randn(1, 5, 16, generator=generator).expand(2, -1, -1)
    negative = torch.randn(1, 5, 16, generator=generator).expand(2, -1, -1)
    pooled = torch.randn(1, 8, generator=generator).expand(2, -1)
    attn_name = next(n for n, _ in unet.named_modules() if n.endswith(".attn1"))
    first_attn = unet.get_submodule(attn_name)

    def run(delta, preserve=True, lo=0.5):
        seen: dict[str, list] = {k: [] for k in ("rows", "attn", "out", "raw", "fixed")}

        def keep(key, pick=lambda o: o):
            return lambda _m, _a, o: seen[key].append(pick(o).clone())

        outer = [
            unet.conv_in.register_forward_pre_hook(
                lambda _m, a: seen["rows"].append(a[0].shape[0])
            ),
            unet.mid_block.register_forward_hook(keep("raw")),
            unet.register_forward_hook(keep("out", lambda o: o[0])),
        ]
        with token_repel(pipe, seeds, 4, delta, 80.0, lo, preserve):
            inner = [
                first_attn.register_forward_hook(keep("attn")),
                unet.mid_block.register_forward_hook(keep("fixed")),
            ]
            final = _sdxl_loop(unet, latents, positive, negative, pooled, 3)
            for hook in inner:
                hook.remove()
        for hook in outer:
            hook.remove()
        return seen, final

    plain, plain_final = run(0.0)
    with token_repel(pipe, seeds, 4, 0.0):
        idle = not unet._forward_pre_hooks and "forward" not in vars(unet)
    with token_repel(pipe, seeds[:1], 4, 30.0):
        idle = idle and not unet._forward_pre_hooks and "forward" not in vars(unet)
    check("TokenRepel at delta 0 or with one seed installs nothing", idle)
    try:
        with token_repel(pipe, seeds, 4, 90.0):
            pass
        refused = False
    except ValueError:
        refused = True
    check("a push of 90 degrees or more is refused", refused)

    attn_names = [n for n, _ in unet.named_modules() if n.endswith(".attn1")]
    hooked = {}
    for sites, prefixes in TR_SITES.items():
        with token_repel(pipe, seeds, 4, 30.0, sites=sites):
            hooked[sites] = {
                n for n in attn_names if unet.get_submodule(n)._forward_hooks
            }
    after = {n for n in attn_names if unet.get_submodule(n)._forward_hooks}
    try:
        with token_repel(pipe, seeds, 4, 30.0, sites="nowhere"):
            pass
        refused = False
    except ValueError:
        refused = True
    check(
        "TokenRepel sites pick the attn1 modules by block, and unknown sites are refused",
        hooked["all"] == set(attn_names)
        and hooked["down_mid"]
        == {n for n in attn_names if n.startswith(("down_blocks.", "mid_block."))}
        and hooked["up"] == {n for n in attn_names if n.startswith("up_blocks.")}
        and bool(hooked["down_mid"])
        and bool(hooked["up"])
        and not after
        and refused,
        ", ".join(f"{k} {len(v)}" for k, v in hooked.items()),
    )

    _, never_final = run(30.0, lo=1.5)
    check(
        "TokenRepel outside its window leaves the sample bit-identical",
        torch.equal(never_final, plain_final),
    )

    guarded, guarded_final = run(30.0)

    def gap(x: torch.Tensor) -> torch.Tensor:
        return ((x[4:] - x[2:4]) * (x[2:4] - x[:2])).sum(1)

    check(
        "the guard runs a clean conditional branch on the window steps only",
        plain["rows"] == [4, 4, 4]
        and guarded["rows"] == [6, 6, 4]
        and [o.shape[0] for o in guarded["out"]] == [4, 4, 4],
        f"{guarded['rows']}",
    )
    check(
        "the push reaches the pushed rows only; uncond and clean cond match plain",
        torch.allclose(guarded["attn"][0][:4], plain["attn"][0], atol=1e-5)
        and not torch.allclose(guarded["attn"][0][4:], plain["attn"][0][2:], atol=1e-3)
        and torch.allclose(guarded["out"][0][:2], plain["out"][0][:2], atol=1e-5)
        and not torch.allclose(guarded["out"][0][2:], plain["out"][0][2:], atol=1e-4),
    )
    raw_gap = torch.stack([gap(x) for x in guarded["raw"][:2]])
    fixed_gap = torch.stack([gap(x) for x in guarded["fixed"][:2]])
    check(
        "after a preserved block no pushed position points against the guidance",
        bool((raw_gap < 0).any()) and fixed_gap.min().item() > -1e-4,
        f"raw min {raw_gap.min():.2e}, fixed min {fixed_gap.min():.2e}",
    )

    unguarded, unguarded_final = run(30.0, preserve=False)
    check(
        "without the guard the batch stays 2B and only the conditional half is pushed",
        unguarded["rows"] == [4, 4, 4]
        and torch.allclose(unguarded["attn"][0][:2], plain["attn"][0][:2], atol=1e-5)
        and not torch.allclose(
            unguarded["attn"][0][2:], plain["attn"][0][2:], atol=1e-3
        )
        and not torch.allclose(guarded_final, plain_final)
        and not torch.allclose(unguarded_final, guarded_final),
    )
    check(
        "TokenRepel removes every hook and the forward wrapper on exit",
        not unet._forward_pre_hooks
        and "forward" not in vars(unet)
        and all(not m._forward_hooks for m in unet.modules()),
    )


def test_style_tether():
    print("\n--- RL: style tether ---")
    torch.manual_seed(31)
    layers: list[torch.nn.Module] = []
    channels, widths = 3, []
    for index in range(VGG_LAYERS[-1] + 1):
        if index % 2 == 0:
            layers.append(torch.nn.Conv2d(channels, 4, 3, padding=1))
            channels = 4
        else:
            layers.append(torch.nn.ReLU())
        if index in (4, 9, 18, 27):
            layers[-1] = torch.nn.MaxPool2d(2)
        if index in VGG_LAYERS:
            widths.append(channels)
    vgg = torch.nn.Sequential(*layers).requires_grad_(False)
    pixels = (torch.rand(2, 3, 96, 64) * 2 - 1).requires_grad_(True)
    stats = vgg_stats(vgg, unit_range(pixels))
    check(
        "VGG style stats are a mean and a std per channel at each tapped layer",
        tuple(stats.shape) == (2, 2 * sum(widths)),
        str(tuple(stats.shape)),
    )
    stats[0].sum().backward()
    stats_grad = pixels.grad
    assert stats_grad is not None
    check(
        "the style stats do not detach: gradient reaches the pixels",
        float(stats_grad[0].abs().sum()) > 0 and float(stats_grad[1].abs().sum()) == 0,
    )

    dim = sum(VGG_BLOCKS)
    units = torch.rand(dim) * 100 + 0.01
    offsets = torch.randn(dim) * 50
    pool = torch.randn(64, dim) * units + offsets
    centre, scale = fit_style_frame(pool)
    policy, reference = pool[:32], pool[32:]
    gap = style_gap(policy, reference, centre, scale)
    rescale = torch.rand(dim) * 10 + 0.1
    shift = torch.randn(dim) * 20
    moved = pool * rescale + shift
    again = style_gap(moved[:32], moved[32:], *fit_style_frame(moved))
    check(
        "the style gap ignores per-channel units and offsets",
        torch.allclose(gap, again, rtol=1e-3, atol=1e-3),
        f"max diff {(gap - again).abs().max().item():.2e}",
    )
    check(
        "a sample has no style gap to itself",
        float(style_gap(policy, policy, centre, scale).max()) < 1e-3,
    )
    independent = gap.median().item()
    check(
        "two independent samples sit about sqrt(2 x blocks) apart",
        abs(independent / (2 * len(VGG_BLOCKS)) ** 0.5 - 1.0) < 0.1,
        f"median {independent:.3f} vs {(2 * len(VGG_BLOCKS)) ** 0.5:.3f}",
    )

    values = torch.tensor([0.0, 1.0, 2.0, 3.0, 8.0], requires_grad=True)
    penalty = ceiling_penalty(values, 2.0, 0.1)
    penalty.sum().backward()
    values_grad = values.grad
    assert values_grad is not None
    check(
        "below the tolerance the style tether gives no push",
        abs(values_grad[0].item()) < 1e-4 and penalty[0].item() < 1e-4,
        f"grad {values_grad[0].item():.2e}",
    )
    check(
        "far above the tolerance the style tether is linear (slope +1)",
        abs(values_grad[4].item() - 1.0) < 1e-3 and abs(penalty[4].item() - 6.0) < 1e-3,
        f"grad {values_grad[4].item():.4f} penalty {penalty[4].item():.4f}",
    )

    latents = torch.randn(2, 4, requires_grad=True)
    terms = dict(
        double=(2 * latents).sum(-1),
        frozen=torch.ones(2),
    )
    norms = term_latent_grads(terms, latents)
    check(
        "term gradients are measured at the latent, skipping terms without one",
        set(norms) == {"double"} and abs((norms["double"] or 0.0) - 8**0.5) < 1e-5,
        str(norms),
    )

    basin = torch.randn(10, dim) * units + offsets
    base = [torch.randn(6, dim) * units + offsets for _ in range(3)]
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "eval"))
        torch.save(
            {"spaces": {"style": {"basin": basin.half(), "base": base}}},
            os.path.join(tmp, "eval", "features.pt"),
        )
        loaded = load_style_frame(tmp)
    expected = fit_style_frame(torch.cat([basin.half().float()] + base))
    check(
        "an eval's style frame is its basin and base rows, as the eval pools them",
        all(torch.allclose(a, b) for a, b in zip(loaded, expected)),
    )


def test_probe():
    from .probe import (
        _cond_half,
        block_output,
        block_profile,
        block_stats,
        capture_unet_inputs,
        centred_gram,
        hook_points,
        paired_ratios,
        plan_groups,
        relative_error,
    )

    print("\n--- probe: block variance and participation ratio ---")
    torch.manual_seed(0)
    n, d, k, scale = 8, 40, 3, 2.0
    basis, _ = torch.linalg.qr(torch.randn(d, k, dtype=torch.float64))
    coords = torch.randn(n, k, dtype=torch.float64)
    coords, _ = torch.linalg.qr(coords - coords.mean(0, keepdim=True))
    offset = torch.randn(1, d, dtype=torch.float64) * 10.0
    x = scale * coords @ basis.T + offset
    stats = block_stats(centred_gram(x), d)
    check(
        "k equal orthogonal directions give PR = k",
        abs(stats["pr"] - k) < 1e-9,
        f"{stats['pr']:.6f}",
    )
    check(
        "TV is the per-direction variance times k, after centring",
        abs(stats["tv"] - k * scale**2 / n) < 1e-9
        and abs(stats["conc"] - scale**2 / n) < 1e-9,
        f"tv={stats['tv']:.6f}",
    )
    check("PC1 holds 1/k of the variance", abs(stats["pc1_share"] - 1 / k) < 1e-9)
    rank1 = torch.randn(n, 1, dtype=torch.float64) @ torch.randn(
        1, d, dtype=torch.float64
    )
    check(
        "a rank-one spread gives PR = 1",
        abs(block_stats(centred_gram(rank1 + offset), d)["pr"] - 1.0) < 1e-9,
    )
    general = torch.randn(n, d, dtype=torch.float64) * torch.linspace(0.1, 3.0, d)
    centred = general - general.mean(0, keepdim=True)
    eigs = torch.linalg.eigvalsh(centred.T @ centred / n).clamp_min(0.0)
    want_pr = float(eigs.sum() ** 2 / eigs.pow(2).sum())
    got = block_stats(centred_gram(general), d)
    check(
        "PR and TV match the covariance spectrum taken directly",
        abs(got["pr"] - want_pr) < 1e-9 and abs(got["tv"] - float(eigs.sum())) < 1e-9,
        f"pr {got['pr']:.4f} vs {want_pr:.4f}",
    )
    scaled = block_stats(centred_gram(5.0 * general), d)
    check(
        "scaling activations scales TV by its square and leaves PR alone",
        abs(scaled["tv"] / got["tv"] - 25.0) < 1e-9
        and abs(scaled["pr"] - got["pr"]) < 1e-9,
    )
    chunked = centred_gram(general.float(), chunk_bytes=8 * n * 3)
    check(
        "the chunked Gram equals the direct centred Gram",
        torch.allclose(chunked, centred @ centred.T, atol=1e-4),
    )

    dims = [("a", 10), ("b", 30), ("c", 5), ("d", 100), ("e", 1)]
    groups = plan_groups(dims, 2, 2, 2 * 2 * 40)
    flat = [entry for group in groups for entry in group]
    check(
        "block groups keep every block once, in order, within budget",
        flat == dims
        and all(
            len(g) == 1 or sum(size for _, size in g) * 2 * 2 <= 2 * 2 * 40
            for g in groups
        ),
        str([[name for name, _ in g] for g in groups]),
    )

    steps, strength = NUM_INFERENCE_STEPS, 0.8
    sampler_weights = {0: adapter_weights(0, strength)}
    for i in range(steps):
        sampler_weights[i + 1] = (
            [0.0, 0.0, 0.0] if i + 1 == steps - 1 else adapter_weights(i + 1, strength)
        )
    check(
        "the probe sets each step's adapters as anchor_generate's callback does",
        all(
            step_adapter_weights(i, steps, strength) == sampler_weights[i]
            for i in range(steps)
        ),
    )

    unet = _tiny_sdxl_unet()
    points = hook_points(unet)
    names = [name for name, _ in points]
    check(
        "hook points are unique modules with unique names",
        len(set(names)) == len(names)
        and len({id(m) for _, m in points}) == len(points),
        f"{len(points)} points",
    )

    batch = 3
    latents = torch.randn(batch, 4, 16, 16)
    positive = torch.randn(1, 5, 16).expand(batch, -1, -1)
    negative = torch.randn(1, 5, 16).expand(batch, -1, -1)
    pooled = torch.randn(1, 8).expand(batch, -1)
    calls = []
    counter = unet.register_forward_pre_hook(lambda *_: calls.append(1))
    captured = capture_unet_inputs(
        unet,
        [0, 2],
        batch,
        lambda: _sdxl_loop(unet, latents, positive, negative, pooled, 5),
    )
    counter.remove()
    check("capture stops the sampler after the last probed step", len(calls) == 3)
    first = captured[0]
    check(
        "the captured inputs are the conditional half of the CFG batch",
        torch.equal(first["args"][0], latents * 0.5)
        and torch.equal(first["kwargs"]["encoder_hidden_states"], positive)
        and torch.equal(first["kwargs"]["added_cond_kwargs"]["text_embeds"], pooled)
        and first["kwargs"]["added_cond_kwargs"]["time_ids"].shape == (batch, 6),
    )
    with torch.no_grad():
        replayed = unet(*captured[2]["args"], **captured[2]["kwargs"])[0]
    check(
        "replaying a captured step reproduces the sampler's conditional output",
        relative_error(replayed, captured[2]["output"]) < 1e-5,
        f"{relative_error(replayed, captured[2]['output']):.1e}",
    )
    whole = torch.randn(batch, 4)
    kept = _cond_half(whole, batch)
    check(
        "without CFG the inputs are kept whole",
        isinstance(kept, torch.Tensor) and torch.equal(kept, whole),
    )

    second = capture_unet_inputs(
        unet,
        [2],
        2,
        lambda: _sdxl_loop(
            unet,
            torch.randn(2, 4, 16, 16),
            positive[:2],
            negative[:2],
            pooled[:2],
            5,
        ),
    )
    batches = [captured[2], second[2]]
    roomy, error = block_profile(unet, batches, points, 1e12)
    tight, _ = block_profile(unet, batches, points, 1.0)
    check(
        "every hook point gets a profile, in execution order",
        list(roomy) == names,
        f"replay error {error:.1e}",
    )
    check(
        "splitting blocks into groups does not change the values",
        all(
            roomy[name]["pr"] == tight[name]["pr"]
            and roomy[name]["tv"] == tight[name]["tv"]
            for name in names
        ),
    )
    staged: dict[str, list] = {name: [] for name in names}
    hooks = [
        module.register_forward_hook(
            lambda m, a, out, name=name: staged[name].append(  # noqa: ARG005
                block_output(out).flatten(1)
            )
        )
        for name, module in points
    ]
    with torch.no_grad():
        for inputs in batches:
            unet(*inputs["args"], **inputs["kwargs"])
    for hook in hooks:
        hook.remove()
    worst = 0.0
    for name in names:
        acts = torch.cat(staged[name]).double()
        acts = acts - acts.mean(0, keepdim=True)
        spectrum = torch.linalg.eigvalsh(acts @ acts.T / acts.shape[0]).clamp_min(0.0)
        pr = float(spectrum.sum() ** 2 / spectrum.pow(2).sum())
        worst = max(worst, abs(roomy[name]["pr"] - pr) / pr)
    check(
        "profiles equal the spectrum of activations hooked from a plain forward",
        worst < 1e-5,
        f"max relative PR gap {worst:.1e}",
    )

    baseline = [{"x": {"pr": 4.0, "tv": 1.0}}, {"x": {"pr": 6.0, "tv": 2.0}}]
    doubled = [{"x": {"pr": 8.0, "tv": 1.0}}, {"x": {"pr": 12.0, "tv": 2.0}}]
    same, _ = paired_ratios(baseline, baseline, "pr")["x"]
    ratio, _ = paired_ratios(doubled, baseline, "pr")["x"]
    check(
        "paired ratios read 1 for identical arms and 2 for doubled PR",
        same == 0.0 and abs(math.exp(ratio) - 2.0) < 1e-12,
    )


def test_timeline():
    from diffusers import EulerDiscreteScheduler

    print("\n--- timeline: recorded sampler steps and the shared training noise ---")
    torch.manual_seed(0)
    check(
        "every other step of 30 is 0..28", shown_steps(30, 2) == list(range(0, 30, 2))
    )

    sample = 14.0 * torch.randn(2, 4, 16, 24)
    eps = torch.randn(2, 4, 16, 24)
    plain, traced = _euler_30(), _euler_30()
    first, second = plain.timesteps[0], plain.timesteps[1]
    sigma = float(plain.sigmas[0])
    frames: dict = {}
    with record_steps(traced, {0}, frames):
        traced_prev, traced_x0 = traced.step(eps, first, sample, return_dict=False)
        traced.step(eps, second, traced_prev, return_dict=False)
    plain_prev, plain_x0 = plain.step(eps, first, sample, return_dict=False)
    check(
        "recording leaves the scheduler's output unchanged",
        torch.equal(traced_prev, plain_prev) and torch.equal(traced_x0, plain_x0),
    )
    check("only the kept steps are recorded", sorted(frames) == [0])
    model_input, x0 = frames[0]
    check(
        "the recorded input is the UNet's scaled input sample / sqrt(sigma^2 + 1)",
        torch.allclose(model_input.float(), sample / (sigma**2 + 1) ** 0.5, atol=2e-3),
    )
    check(
        "the recorded x0 is Euler's own sample - sigma * eps, stored in fp16",
        torch.equal(x0, plain_x0.half())
        and torch.allclose(plain_x0, sample - sigma * eps, atol=1e-4),
        f"max err {(plain_x0 - (sample - sigma * eps)).abs().max().item():.1e}",
    )
    check(
        "the scheduler's own step is back after the block", "step" not in vars(traced)
    )

    traced = _euler_30()
    frames = {}
    with record_steps(traced, {0}, frames):
        out = traced.step(eps, first, sample)
    check(
        "the return_dict path records pred_original_sample",
        torch.equal(frames[0][1], out.pred_original_sample.half()),
    )

    traced = _euler_30()
    frames = {}
    with record_steps(traced, {0}, frames):
        with particle_guidance(
            SimpleNamespace(scheduler=traced), NUM_INFERENCE_STEPS, 0.3, 0.5, 0.75
        ):
            _, guided_x0 = traced.step(eps, first, sample, return_dict=False)
    check(
        "under particle guidance the recorded x0 is the pushed one the sampler uses",
        torch.equal(frames[0][1], guided_x0.half())
        and not torch.allclose(guided_x0, plain_x0),
    )
    check(
        "both wrappers are gone after the blocks",
        "step" not in vars(traced)
        and getattr(traced.step, "__func__", None) is EulerDiscreteScheduler.step,
    )

    clean = torch.zeros(1, 4, 8, 8)
    off = clean.clone()
    off[..., :, 4:] = 1.0
    half_mask = torch.zeros(1, 1, 8, 8)
    half_mask[..., :, :4] = 1.0
    errors = region_errors(off, clean, half_mask)
    check(
        "region errors split by the mask: subject 0, background 1, all sqrt(0.5)",
        abs(errors["subj"]) < 1e-6
        and abs(errors["bg"] - 1.0) < 1e-6
        and abs(errors["all"] - 0.5**0.5) < 1e-6,
        f"{errors}",
    )

    unet = _tiny_sdxl_unet()

    def forward(x, t, **kwargs):
        return unet(x.float(), t, **kwargs)

    entered = []

    @contextlib.contextmanager
    def base_off():
        entered.append(1)
        yield

    scheduler = make_scheduler()
    capture = CrossAttentionCapture(unet, gain=1.5)
    builder = SubjectMaskBuilder(7.0, 1.0, 0.0, gain=1.5)
    cfg = argparse.Namespace(mask_gain=1.5, noise_bg_boost=1.5, noise_t_ramp=0.3)
    latents = torch.randn(2, 4, 16, 16)
    noise = torch.randn(2, 4, 16, 16)
    t: Any = torch.tensor([300, 900])
    check(
        "the batch straddles the discrepancy gate",
        int(t[0]) < DISCREPANCY_MAX_T <= int(t[1]),
    )
    text_emb = torch.randn(2, 5, 16)
    content = torch.tensor([[0.0, 1.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0, 0.0]])
    added = {
        "text_embeds": torch.randn(2, 8),
        "time_ids": torch.tensor([[16.0, 16.0, 0.0, 0.0, 16.0, 16.0]]).repeat(2, 1),
    }
    processors = dict(unet.attn_processors)

    def run(alpha, boost=1.5):
        knobs = argparse.Namespace(**{**vars(cfg), "noise_bg_boost": boost})
        return mask_and_noise(
            forward,
            base_off,
            capture,
            scheduler,
            builder,
            latents,
            noise,
            t,
            text_emb,
            added,
            None,
            content,
            alpha,
            1.0,
            knobs,
        )

    noised = run(0.2)
    check("the base pass runs once, inside base_off", len(entered) == 1)
    check(
        "the capture puts every attention processor back",
        all(unet.attn_processors[k] is v for k, v in processors.items()),
    )
    check(
        "the uniform input is the scheduler's own add_noise",
        torch.equal(noised.uniform_noisy, scheduler.add_noise(latents, noise, t)),
    )
    check(
        "the training input is add_noise with the returned noise scale",
        torch.equal(
            noised.noisy_latents,
            scheduler.add_noise(latents, noise, t, noise_scale=noised.noise_scale),
        ),
    )
    check(
        "base_x0 inverts the base prediction on the uniform input",
        torch.equal(
            noised.base_x0,
            scheduler.predict_x0(noised.uniform_noisy.float(), noised.base_pred, t),
        ),
    )
    with torch.no_grad():
        plain_pred = unet(
            noised.uniform_noisy.half().float(),
            t,
            encoder_hidden_states=text_emb,
            added_cond_kwargs=added,
        ).sample
    gap = (noised.base_pred - plain_pred).abs().max().item()
    check("the captured base pass equals a plain forward", gap < 1e-4, f"{gap:.1e}")
    rms = noised.noise_scale.pow(2).flatten(1).mean(1).sqrt()
    check(
        "the noise scale has per-sample RMS 1 and real contrast",
        torch.allclose(rms, torch.ones(2), atol=1e-5)
        and bool((noised.noise_scale.flatten(1).std(1) > 1e-3).all()),
        f"rms {rms.tolist()}",
    )
    check("every stage is finite", all(bool(ok) for ok in noised.finite.values()))

    unblended = run(0.0)
    check(
        "the discrepancy blends in below the gate only",
        torch.equal(unblended.mask[1], noised.mask[1])
        and not torch.equal(unblended.mask[0], noised.mask[0]),
    )
    flat = run(0.2, boost=1.0)
    check(
        "noise_bg_boost 1.0 makes the training input exactly the uniform one",
        torch.allclose(flat.noise_scale, torch.ones_like(flat.noise_scale))
        and torch.allclose(flat.noisy_latents, flat.uniform_noisy, atol=1e-6),
    )


def main() -> int:
    torch.manual_seed(0)
    random.seed(0)
    scheduler = make_scheduler()

    test_lowfreq_noise(scheduler)
    test_noise_prior_match()
    test_dual_encoder_encoding()
    test_capture_mask()
    test_nan_guards()
    test_rms_split()
    test_size_conditioning()
    test_alpha_skip()
    test_min_snr(scheduler)
    test_loss_weighting(scheduler)
    test_bucket_sampler()
    test_conditioning_augmentation()
    test_caption_subsetting()
    test_shuffle_buffer_size()
    test_mask_normalization()
    test_predict_x0(scheduler)
    test_sampler_parity()
    test_cond_noise()
    test_particle_guidance()
    test_rediverse_tf()
    test_token_repel()
    test_eval_metrics()
    test_paired_deltas()
    test_space_metrics()
    test_base_reuse()
    test_segment_plan()
    test_lora_resume()
    test_fuse_lora()
    test_optim_resume()
    test_lora_targets()
    test_latent_cache_persistence()
    test_curation()
    test_cache_chunk_trim()
    test_straight_through_clamp()
    test_normalize_grad()
    test_chain_lora_keys()
    test_chain_window()
    test_sampler_adapters()
    test_chain_blend_weights()
    test_chain_teacher()
    test_chain_app_knobs()
    test_grad_window_coverage()
    test_sampling_chunk_mask()
    test_clip_by_exposure()
    test_rl_reward()
    test_style_tether()
    test_probe()
    test_timeline()

    print()
    if _failures:
        print(f"{len(_failures)} FAILED: {_failures}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
