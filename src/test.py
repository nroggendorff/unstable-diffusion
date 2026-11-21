import argparse
import math
import os
import random
import string
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from PIL import Image

from .cache import (
    BucketSampler,
    blend_masks,
    compact_text,
    load_cache,
    save_cache,
    stack_text,
)
from .chain import (
    AdapterSwitch,
    Teacher,
    active_adapters,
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
    _gaussian_blur,
    normalize_mask,
    percentile_normalize,
    relative_normalize,
)
from .encoder.attn_mask import CrossAttentionCapture
from .encoding import (
    MAX_TOKENS,
    _token_text,
    active_tokens,
    encode_prompt,
    rms_scaled_noise,
    split_clauses,
    subset_caption,
)
from .model import (
    EARLY_SEG,
    FLOW_SHIFT,
    MODEL_ID,
    NUM_INFERENCE_STEPS,
    SEGMENT_TIMESTEP_RANGES,
    TextStack,
    decode_latents,
    share_processors,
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
    mean_se,
    paired_deltas,
    radius,
    reusable_base,
    space_deltas,
    space_summary,
    textual_probability,
)
from .features import SPACES, VGG_BLOCKS, project
from .inference import make_two_row_grid
from .io import load_lora, save_lora
from .loss import compute_diffusion_loss, min_snr_weight
from .rl import (
    adapter_exposure,
    clip_by_exposure,
    composed_prompt,
    floor_penalty,
    scaled_bucket,
)
from .sampler import (
    ALL_SEGMENTS,
    COND_HI,
    COND_LO,
    COND_NOISE_SALT,
    PG_HI,
    PG_LO,
    PG_POOL,
    PG_SPACES,
    adapter_weights,
    anchor_latents,
    cond_noise_plan,
    early_weight,
    lied_timestep,
    particle_shift,
    pg_grid,
    prior_latents,
    repulsion,
    step_adapter_weights,
)
from .scheduler import (
    add_noise,
    compute_spatial_noise_scale,
    flow_target,
    predict_x0,
    sampling_sigmas,
    shift_sigma,
    sigma_for_t,
)
from .scorer import square_views
from .train import (
    apply_conditioning_augmentation,
    cache_path,
    check_resume,
    finite_stages,
    first_nonfinite,
    segment_plan,
    TIMESTEP_RANGES,
)

CHANNELS = 16

_failures: list[str] = []


def check(name: str, condition, detail: str = "") -> None:
    passed = bool(condition)
    print(("PASS  " if passed else "FAIL  ") + name + (f"  {detail}" if detail else ""))
    if not passed:
        _failures.append(name)


class _DummyTransformer(torch.nn.Module):
    def __init__(self, oracle=None):
        super().__init__()
        self.conv = torch.nn.Conv2d(CHANNELS, CHANNELS, 3, padding=1)
        self.oracle = oracle
        self.seen: dict = {}

    def forward(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states=None,
        attention_mask=None,
        padding_mask=None,
        return_dict=True,
    ):
        self.seen = dict(
            hidden_states=hidden_states,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
            padding_mask=padding_mask,
            return_dict=return_dict,
        )
        if self.oracle is not None:
            return (self.oracle.unsqueeze(2),)
        return (self.conv(hidden_states.squeeze(2).float()).unsqueeze(2),)


class _Batch(SimpleNamespace):
    def __getitem__(self, key):
        return getattr(self, key)


class _DummyQwenTokenizer:
    pad_token_id = 99

    def __init__(self):
        self.vocab: dict = {}

    def __call__(
        self,
        prompts,
        padding="longest",  # noqa: ARG002
        max_length=MAX_TOKENS,
        truncation=True,  # noqa: ARG002
        return_tensors="pt",  # noqa: ARG002
    ):
        rows = [
            [self.vocab.setdefault(w, len(self.vocab) + 100) for w in p.split()]
            for p in prompts
        ]
        rows = [row[:max_length] for row in rows]
        longest = max(len(row) for row in rows)
        ids = [row + [self.pad_token_id] * (longest - len(row)) for row in rows]
        mask = [[1] * len(row) + [0] * (longest - len(row)) for row in rows]
        return _Batch(
            input_ids=torch.tensor(ids, dtype=torch.long).view(len(rows), longest),
            attention_mask=torch.tensor(mask, dtype=torch.long).view(
                len(rows), longest
            ),
        )


class _DummyT5Tokenizer:
    pad_token_id = 0
    eos_token_id = 1
    all_special_ids = [0, 1, 2]

    def __init__(self):
        self.pieces = {0: "<pad>", 1: "</s>", 2: "<unk>"}
        self.ids: dict = {}

    def _piece(self, piece: str) -> int:
        if piece not in self.ids:
            self.ids[piece] = len(self.pieces)
            self.pieces[self.ids[piece]] = piece
        return self.ids[piece]

    def _encode(self, text: str) -> list[int]:
        ids = []
        for word in text.split():
            bare = word.rstrip(string.punctuation)
            ids.append(self._piece("\u2581" + bare) if bare else self._piece("\u2581"))
            if bare != word:
                ids.append(self._piece(word[len(bare) :]))
        return ids

    def __call__(
        self,
        prompts,
        padding="longest",  # noqa: ARG002
        max_length=MAX_TOKENS,
        truncation=True,  # noqa: ARG002
        return_tensors=None,
        add_special_tokens=True,
    ):
        single = isinstance(prompts, str)
        rows = [self._encode(p) for p in ([prompts] if single else prompts)]
        if add_special_tokens:
            rows = [row + [self.eos_token_id] for row in rows]
        rows = [row[:max_length] for row in rows]
        if return_tensors is None:
            return {"input_ids": rows[0] if single else rows}
        longest = max(len(row) for row in rows)
        ids = [row + [self.pad_token_id] * (longest - len(row)) for row in rows]
        mask = [[1] * len(row) + [0] * (longest - len(row)) for row in rows]
        return _Batch(
            input_ids=torch.tensor(ids, dtype=torch.long),
            attention_mask=torch.tensor(mask, dtype=torch.long),
        )

    def convert_ids_to_tokens(self, token_id):
        return self.pieces.get(int(token_id))


class _DummyQwen(torch.nn.Module):
    def __init__(self, hidden=8):
        super().__init__()
        self.embedding = torch.nn.Embedding(512, hidden)
        self.seen: dict = {}

    def forward(
        self, input_ids, attention_mask=None, output_hidden_states=False  # noqa: ARG002
    ):
        self.seen = dict(input_ids=input_ids, attention_mask=attention_mask)
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids) + 1.0)


class _DummyConditioner(torch.nn.Module):
    def __init__(self, hidden=8, dim=12):
        super().__init__()
        self.embed = torch.nn.Embedding(64, dim)
        self.proj = torch.nn.Linear(hidden, dim)
        self.seen: dict = {}

    def forward(
        self,
        source_hidden_states,
        target_input_ids,
        target_attention_mask=None,
        source_attention_mask=None,
    ):
        self.seen = dict(
            source_hidden_states=source_hidden_states,
            source_attention_mask=source_attention_mask,
            target_input_ids=target_input_ids,
        )
        context = self.proj(source_hidden_states).mean(1, keepdim=True)
        out = self.embed(target_input_ids) + context
        if target_attention_mask is not None:
            out = out * target_attention_mask.unsqueeze(-1).to(out.dtype)
        return torch.nn.functional.pad(out, (0, 0, 0, MAX_TOKENS - out.shape[1]))


def _text_stack() -> TextStack:
    torch.manual_seed(0)
    return TextStack(
        tokenizer=_DummyQwenTokenizer(),
        t5_tokenizer=_DummyT5Tokenizer(),
        encoder=_DummyQwen(),
        conditioner=_DummyConditioner(),
    )


def test_min_snr():
    print("\n--- min_snr_weight ---")
    sigma = torch.tensor([0.003, 0.05, 0.2, 0.31, 0.6, 0.99])
    weight = min_snr_weight(sigma, 5.0)
    snr = ((1 - sigma) / sigma) ** 2
    raw = (5.0 / snr).clamp(max=1.0)

    check(
        "batch mean is 1",
        abs(weight.mean().item() - 1.0) < 1e-5,
        f"mean={weight.mean():.6f}",
    )
    check(
        "the weight is min(SNR, gamma) / SNR on the velocity loss",
        torch.allclose(weight, raw / raw.mean(), atol=1e-6),
    )
    check(
        "high-SNR steps downweighted, low-SNR steps left flat",
        weight[0] < weight[1] < weight[2] < weight[3]
        and abs(weight[3].item() - weight[5].item()) < 1e-6,
        " ".join(f"{s:.3f}:{w:.4f}" for s, w in zip(sigma.tolist(), weight.tolist())),
    )
    late = min_snr_weight(sigma_for_t(torch.tensor([1.0, 364.0])), 5.0)
    check(
        "the late segment's SNR span is compressed",
        (late[1] / late[0]).item() > 50,
        f"ratio={(late[1] / late[0]).item():.1f}x",
    )


def test_loss_weighting():
    print("\n--- loss weighting ---")
    model = _DummyTransformer()
    torch.manual_seed(1)
    latents = torch.randn(4, CHANNELS, 16, 16)
    noise = torch.randn(4, CHANNELS, 16, 16)
    sigma = torch.tensor([0.9, 0.7, 0.5, 0.3])
    noisy = add_noise(latents, noise, sigma)
    embeddings = torch.randn(4, MAX_TOKENS, 24)

    def loss_for(mask_value):
        return compute_diffusion_loss(
            model,
            noisy,
            sigma,
            embeddings,
            noise,
            latents,
            mask=torch.full((4, 1, 16, 16), mask_value),
            bg_weight=0.25,
        ).item()

    sparse, dense = loss_for(0.05), loss_for(0.95)
    seen = model.seen
    check(
        "the transformer gets 5D latents, per-sample sigma, the text and a zero mask",
        tuple(seen["hidden_states"].shape) == (4, CHANNELS, 1, 16, 16)
        and torch.allclose(seen["timestep"].float(), sigma, atol=4e-3)
        and seen["encoder_hidden_states"].shape == embeddings.shape
        and tuple(seen["padding_mask"].shape) == (1, 1, 16, 16)
        and not bool(seen["padding_mask"].any())
        and seen["return_dict"] is False,
    )
    check(
        "loss scale no longer tracks mask coverage",
        abs(sparse - dense) < 1e-5,
        f"sparse={sparse:.6f} dense={dense:.6f}",
    )

    scale = compute_spatial_noise_scale(torch.rand(4, 1, 16, 16), sigma)
    target = noise * scale - latents
    oracle = _DummyTransformer(oracle=target)
    exact = compute_diffusion_loss(
        oracle, noisy, sigma, embeddings, noise, latents, noise_scale=scale
    ).item()
    unscaled = compute_diffusion_loss(
        oracle, noisy, sigma, embeddings, noise, latents
    ).item()
    check(
        "the target is the velocity noise * noise_scale - latents",
        exact < 1e-10 < unscaled,
        f"{exact:.2e} vs {unscaled:.2e}",
    )

    mask = torch.rand(4, 1, 16, 16)
    loss = compute_diffusion_loss(
        model,
        noisy,
        sigma,
        embeddings,
        noise,
        latents,
        mask=mask,
        bg_weight=0.25,
        snr_gamma=5.0,
    )
    loss.backward()
    grad = model.conv.weight.grad
    check(
        "loss backward reaches parameters",
        grad is not None and grad.abs().sum() > 0,
    )
    check(
        "snr_gamma=0 path still works",
        compute_diffusion_loss(
            model, noisy, sigma, embeddings, noise, latents, mask=mask, snr_gamma=0.0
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
    embeddings = torch.randn(8, MAX_TOKENS, 32)
    content = torch.ones(8, MAX_TOKENS)
    empty = torch.zeros(1, MAX_TOKENS, 32)

    dropped, dropped_content = apply_conditioning_augmentation(
        embeddings,
        content,
        empty,
        argparse.Namespace(
            cond_dropout_prob=1.0, cond_partial_prob=0.0, cond_partial_max=0.6
        ),
    )
    check("full dropout gives the empty embedding", dropped.abs().max() < 1e-6)
    check("full dropout zeroes the content mask", dropped_content.abs().max() < 1e-6)

    torch.manual_seed(3)
    partial, partial_content = apply_conditioning_augmentation(
        embeddings,
        content,
        empty,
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

    same, same_content = apply_conditioning_augmentation(
        embeddings,
        content,
        empty,
        argparse.Namespace(
            cond_dropout_prob=0.0, cond_partial_prob=0.0, cond_partial_max=0.6
        ),
    )
    check(
        "both disabled is a no-op",
        torch.equal(same, embeddings) and torch.equal(same_content, content),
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
    check(
        "the final step runs with every adapter off",
        step_adapter_weights(NUM_INFERENCE_STEPS - 1, NUM_INFERENCE_STEPS, 1.0)
        == [0.0, 0.0, 0.0]
        and step_adapter_weights(5, NUM_INFERENCE_STEPS, 1.0) == adapter_weights(5),
    )

    shape = (2, CHANNELS, 64, 48)
    plain = prior_latents(
        shape, [torch.Generator().manual_seed(3 + i) for i in range(2)], "cpu"
    )
    reference = torch.cat(
        [
            torch.randn(
                (1, CHANNELS, 64, 48), generator=torch.Generator().manual_seed(3 + i)
            )
            for i in range(2)
        ]
    )
    check("prior_latents is each seed's plain randn", torch.equal(plain, reference))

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

    schedule = sampling_sigmas(NUM_INFERENCE_STEPS)[:NUM_INFERENCE_STEPS]
    same = all(
        torch.allclose(
            lied_timestep(schedule, index, offset, gamma),
            original_lie(schedule, schedule[index], offset, gamma),
        )
        for offset, gamma in ((0.0, 0.8), (0.1, 1.0), (-0.2, 1.5))
        for index in range(len(schedule))
    )
    check("lied_timestep reproduces the original lie_about_noise on sigmas", same)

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

    def ref_cond_noise_plan(positive, seeds, sigma, valid):
        if sigma <= 0.0:
            return lambda step_index: positive  # noqa: ARG005
        noise = []
        for row, row_seed in enumerate(seeds):
            generator = torch.Generator(device=positive.device).manual_seed(
                row_seed ^ COND_NOISE_SALT
            )
            noise.append(
                rms_scaled_noise(
                    positive[row : row + 1], sigma, generator, valid=valid[row][None]
                )
            )
        embed_noise = torch.cat(noise)

        def positive_at(step_index):
            weight = ref_early_weight(step_index, COND_LO, COND_HI)
            if weight == 0.0:
                return positive
            return positive + weight * embed_noise

        return positive_at

    torch.manual_seed(11)
    positive = torch.randn(1, MAX_TOKENS, 32).expand(3, -1, -1)
    valid = torch.zeros(3, MAX_TOKENS, dtype=torch.bool)
    valid[:, :30] = True
    seeds = [47, 48, 49]
    mine = cond_noise_plan(
        positive, seeds, NUM_INFERENCE_STEPS, 0.4, COND_LO, COND_HI, valid
    )
    theirs = ref_cond_noise_plan(positive, seeds, 0.4, valid)
    check(
        "sampler.cond_noise_plan matches the reference copy at every step",
        all(torch.equal(mine(i), theirs(i)) for i in range(NUM_INFERENCE_STEPS)),
    )

    def ref_pg_grid(height, width):
        return max(1, height // PG_POOL), max(1, width // PG_POOL)

    def ref_flat(coarse):
        return coarse.flatten(1)

    def ref_repulsion(x0, grid, embed=ref_flat):
        batch, _, height, width = x0.shape
        none = torch.zeros(x0.shape, dtype=torch.float32, device=x0.device)
        if batch < 2:
            return none
        coarse = torch.nn.functional.adaptive_avg_pool2d(x0.detach().float(), grid)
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
        field = torch.nn.functional.interpolate(
            -gradient, size=(height, width), mode="bilinear", align_corners=False
        )
        rms = float(field.pow(2).mean().sqrt())
        if not math.isfinite(rms) or rms <= 0.0:
            return none
        return field / rms

    sizes = [(152, 104), (128, 128), (104, 152), (96, 168)]
    check(
        "sampler.pg_grid matches the reference copy",
        all(pg_grid(h, w, "latent") == ref_pg_grid(h, w) for h, w in sizes),
    )

    x0 = torch.randn(4, CHANNELS, 152, 104)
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
    projection = torch.randn(CHANNELS * 6 * 4, 16)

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
        set(same) == {f"{s}_{m}" for s in SPACES for m in ("spread", "radius")}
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
        "moving every image toward the basin gives negative content and style radius",
        moved["content_radius"]["delta"] < 0 and moved["style_radius"]["delta"] < 0,
        f"content {moved['content_radius']['delta']:+.4f} "
        f"style {moved['style_radius']['delta']:+.4f}",
    )
    summary_toward = space_summary(toward, spaces)
    summary_base = space_summary(base, spaces)
    check(
        "a paired radius delta equals the difference of the pass summaries",
        all(
            abs(
                moved[f"{s}_radius"]["delta"]
                - (summary_toward[f"{s}_radius"] - summary_base[f"{s}_radius"])
            )
            < 1e-5
            for s in SPACES
        ),
    )


def test_base_reuse():
    print("\n--- eval: reusing a prior base pass ---")
    prompts = ["a girl", "a boy"]
    seeds = [[1000, 1001], [1100, 1101]]
    args = {"guidance": 4.0, "strength": 0.8, "adapter_path": "a", "base_from": ""}
    prior = {"prompts": prompts, "seed_list": seeds, "args": dict(args)}

    candidate = dict(args, strength=1.0, adapter_path="b", base_from="x")
    check(
        "a prior differing only in adapter, strength and base_from is reusable",
        reusable_base(prior, candidate, prompts, seeds) is prior,
    )
    refused = []
    for name, call in (
        (
            "guidance",
            lambda: reusable_base(prior, dict(args, guidance=6.0), prompts, seeds),
        ),
        ("seeds", lambda: reusable_base(prior, args, prompts, [[1, 2], [3, 4]])),
        ("prompts", lambda: reusable_base(prior, args, prompts[:1], seeds[:1])),
    ):
        try:
            call()
        except ValueError:
            refused.append(name)
    check(
        "a prior differing in a base setting, seeds or prompts is refused",
        refused == ["guidance", "seeds", "prompts"],
        str(refused),
    )
    check(
        "a prior that predates a flag pairs with that flag's default",
        reusable_base(prior, dict(args, cond_sigma=0.0), prompts, seeds) is prior,
    )
    try:
        reusable_base(prior, dict(args, cond_sigma=0.5), prompts, seeds)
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
    try:
        reusable_base(prior, dict(args, base_model=MODEL_ID), prompts, seeds)
        model_refused = False
    except ValueError:
        model_refused = True
    check("an SDXL-era prior is refused as an Anima base row", model_refused)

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
    positive = torch.zeros(1, MAX_TOKENS, 32)
    positive[:, :40] = torch.randn(1, 40, 32)
    positive = positive.expand(3, -1, -1)
    valid = torch.zeros(3, MAX_TOKENS, dtype=torch.bool)
    valid[:, :40] = True
    steps = NUM_INFERENCE_STEPS

    off = cond_noise_plan(positive, [1, 2, 3], steps, 0.0, 0.6, 0.9, valid)
    check("sigma 0 returns the prompt unchanged", off(0) is positive)

    weights = [early_weight(i, steps, 0.6, 0.9) for i in range(steps)]
    check(
        "weight is 1 at the start, 0 by mid-schedule, never rising",
        weights[0] == 1.0
        and weights[-1] == 0.0
        and all(a >= b for a, b in zip(weights, weights[1:])),
        str([round(w, 2) for w in weights[:14]]),
    )

    plan = cond_noise_plan(positive, [5, 7, 9], steps, 0.5, 0.6, 0.9, valid)
    alone = cond_noise_plan(positive[:1], [7], steps, 0.5, 0.6, 0.9, valid[:1])
    emb0 = plan(0)
    check(
        "a seed's noise does not depend on its batch partners",
        torch.equal(emb0[1:2], alone(0)),
    )
    check("different seeds get different noise", not torch.equal(emb0[0], emb0[2]))
    check(
        "padding tokens are never perturbed",
        torch.equal(emb0[:, 40:], positive[:, 40:]),
    )
    rel = ((emb0[:, :40] - positive[:, :40]).norm() / positive[:, :40].norm()).item()
    check(
        "noise RMS is sigma times the prompt's over its valid tokens",
        abs(rel - 0.5) < 0.02,
        f"{rel:.3f}",
    )
    check("the late steps see the clean prompt", plan(steps - 1) is positive)
    mid = 8
    w = early_weight(mid, steps, 0.6, 0.9)
    check(
        "the ramp scales the same noise",
        torch.allclose(plan(mid) - positive, w * (emb0 - positive), atol=1e-5),
        f"w={w:.3f}",
    )


def test_particle_guidance():
    print("\n--- sampler: particle guidance ---")
    torch.manual_seed(0)
    pool = torch.nn.functional.adaptive_avg_pool2d
    x0 = torch.randn(5, CHANNELS, 32, 48)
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
    checker = ((rows + cols) % 2 * 2 - 1).float().expand(CHANNELS, -1, -1)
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
        (kernel[:, :, None] * diff).sum(1).view(5, CHANNELS, 4, 6),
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
        "the latent grid pools by 8",
        pg_grid(152, 104, "latent") == (19, 13) and PG_SPACES == ("latent",),
        str(pg_grid(152, 104, "latent")),
    )

    x = 3.0 * torch.randn(3, CHANNELS, 16, 24)
    velocity = torch.randn(3, CHANNELS, 16, 24)
    sigma = 0.9
    shift = particle_shift(x, velocity, sigma, 1.0, 0.3)
    plain_x0 = x - sigma * velocity
    guided_x0 = x - sigma * (velocity - shift)
    expected = 0.3 * repulsion(plain_x0, pg_grid(16, 24, "latent"))
    check(
        "a guided step moves the x0 estimate by exactly strength times the push",
        torch.allclose(guided_x0 - plain_x0, expected, atol=1e-4),
        f"max err {(guided_x0 - plain_x0 - expected).abs().max().item():.2e}",
    )
    check(
        "a zero window weight leaves the velocity alone",
        not particle_shift(x, velocity, sigma, 0.0, 0.3).any(),
    )
    try:
        pg_grid(16, 24, "semantic")
        refused = False
    except ValueError:
        refused = True
    check("a feature space that is not ported is refused", refused)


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
            "latents": torch.randn(1, CHANNELS, 8, 6).half(),
            "text_emb": torch.randn(1, 20, 16).bfloat16(),
            "token_content_mask": (torch.rand(1, 20) > 0.5).float(),
            "token_valid": torch.ones(1, 20, dtype=torch.bool),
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


def _tiny_qwen_vae():
    from diffusers import AutoencoderKLQwenImage

    torch.manual_seed(0)
    return AutoencoderKLQwenImage(
        base_dim=8,
        z_dim=CHANNELS,
        dim_mult=[1, 2, 2],
        num_res_blocks=1,
        temperal_downsample=[False, True],
        latents_mean=[0.1] * CHANNELS,
        latents_std=[1.5] * CHANNELS,
    )


def test_straight_through_clamp():
    print("\n--- RL: straight-through clamp in the checkpointed decode ---")
    vae = _tiny_qwen_vae()
    with torch.no_grad():
        vae.decoder.conv_out.weight.mul_(4.0)
    start = torch.randn(2, CHANNELS, 6, 5)

    decoded, latents = {}, {}
    for checkpoint in (False, True):
        latents[checkpoint] = start.clone().requires_grad_(True)
        decoded[checkpoint] = decode_latents(
            vae, latents[checkpoint], checkpoint=checkpoint
        )
    saturated = decoded[False].detach().abs() >= 1.0
    fraction = saturated.float().mean().item()
    check(
        "vae.decode clamps, and the stand-in saturates part of the image",
        decoded[False].abs().max().item() <= 1.0 and 0.05 < fraction < 0.95,
        f"{fraction:.0%} saturated",
    )
    check(
        "forward value equals vae.decode's clamp",
        torch.allclose(decoded[True].detach(), decoded[False].detach(), atol=1e-6),
        f"max diff {(decoded[True] - decoded[False]).abs().max().item():.2e}",
    )

    grads = {}
    for checkpoint in (False, True):
        (decoded[checkpoint] * saturated).sum().backward()
        grads[checkpoint] = latents[checkpoint].grad
    plain_grad, st_grad = grads[False], grads[True]
    check(
        "vae.decode's clamp kills gradient on saturated pixels",
        plain_grad is not None and plain_grad.abs().sum().item() == 0.0,
    )
    check(
        "the checkpointed decode passes it through",
        st_grad is not None and st_grad.abs().sum().item() > 0.0,
        f"{st_grad.abs().sum().item() if st_grad is not None else 0.0:.3f}",
    )


def test_checkpointed_decode():
    print("\n--- RL: checkpointed VAE decode ---")
    vae = _tiny_qwen_vae()
    start = torch.randn(2, CHANNELS, 6, 5)

    results = []
    for checkpoint in (False, True):
        latents = start.clone().requires_grad_(True)
        decoded = decode_latents(vae, latents, checkpoint=checkpoint)
        (
            decoded * torch.linspace(-1.0, 1.0, decoded.numel()).view_as(decoded)
        ).sum().backward()
        results.append((decoded.detach(), latents.grad))

    (plain, plain_grad), (ckpt, ckpt_grad) = results
    check(
        "output keeps the 4x upsampled shape",
        ckpt.shape == (2, 3, 24, 20),
        f"{tuple(ckpt.shape)}",
    )
    check(
        "checkpointed decode equals vae.decode",
        torch.allclose(plain, ckpt, atol=1e-6),
        f"max diff {(plain - ckpt).abs().max().item():.2e}",
    )
    check(
        "latent gradients match where nothing saturates",
        plain.abs().max().item() < 1.0
        and plain_grad is not None
        and ckpt_grad is not None
        and plain_grad.abs().sum() > 0
        and torch.allclose(plain_grad, ckpt_grad, atol=1e-6),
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
        ("transformer_blocks.0.attn1.to_q.lora_A.early.weight", torch.zeros(2)),
        ("transformer_blocks.0.attn1.to_q.lora_B.early.weight", torch.zeros(2)),
        ("transformer_blocks.0.attn1.to_q.lora_A.late.weight", torch.zeros(2)),
        ("transformer_blocks.0.attn1.to_q.base_layer.weight", torch.zeros(2)),
    ]
    model = SimpleNamespace(named_parameters=lambda: iter(named))

    with tempfile.TemporaryDirectory() as tmp:
        count = save_chain_lora(model, tmp, "early")
        from safetensors.torch import load_file

        keys = set(load_file(os.path.join(tmp, "early.safetensors")))

    check("only the requested adapter is written", count == 2, f"{count} tensors")
    check(
        "keys match the flat adapter layout save_lora writes",
        keys
        == {
            "transformer.transformer_blocks.0.attn1.to_q.lora_A.weight",
            "transformer.transformer_blocks.0.attn1.to_q.lora_B.weight",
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


def test_capture_mask():
    print("\n--- cross-attention capture on a Cosmos attention ---")
    from diffusers.models.attention_processor import Attention
    from diffusers.models.transformers.transformer_cosmos import CosmosAttnProcessor2_0

    torch.manual_seed(4)
    original: Any = CosmosAttnProcessor2_0()
    attn = Attention(
        query_dim=8,
        cross_attention_dim=6,
        heads=2,
        dim_head=4,
        qk_norm="rms_norm",
        elementwise_affine=True,
        processor=original,
    )
    toy = torch.nn.Module()
    toy.attn2 = attn
    hidden = torch.randn(2, 12, 8)
    context = torch.randn(2, 5, 6)
    content = torch.tensor([[1, 0, 1, 1, 0], [0, 1, 0, 0, 0]], dtype=torch.float32)

    capture = CrossAttentionCapture(toy, gain=1.5)
    capture.set_context(content, (6, 8))
    with torch.no_grad():
        reference = attn(hidden, encoder_hidden_states=context)
        with capture:
            captured = attn(hidden, encoder_hidden_states=context)
    check(
        "the capturing processor returns the Cosmos processor's output",
        torch.allclose(captured, reference, atol=1e-6),
        f"max diff {(captured - reference).abs().max().item():.2e}",
    )
    check("the original processor is restored on exit", attn.processor is original)

    norm_q: Any = attn.norm_q
    norm_k: Any = attn.norm_k
    with torch.no_grad():
        q = norm_q(attn.to_q(hidden).unflatten(2, (2, -1)).transpose(1, 2))
        k = norm_k(attn.to_k(context).unflatten(2, (2, -1)).transpose(1, 2))
        weights = torch.softmax(q @ k.transpose(-1, -2) / 2.0, dim=-1)
        expected = (weights @ content[:, None, :, None]).squeeze(-1).mean(1)
    stored = capture.store[0]
    check(
        "the reduction is the head-mean attention mass on content tokens",
        tuple(stored.shape) == (2, 1, 3, 4)
        and torch.allclose(stored.flatten(1), expected, atol=1e-5),
        f"max diff {(stored.flatten(1) - expected).abs().max().item():.2e}",
    )

    keep = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    masked_content = (~keep).float()
    capture.set_context(masked_content, (6, 8))
    with torch.no_grad(), capture:
        attn(hidden, encoder_hidden_states=context, attention_mask=keep)
    check(
        "masked tokens receive no attention mass",
        float(capture.store[0][0].abs().max()) < 1e-6,
    )

    blocks = [
        SimpleNamespace(
            attn1=Attention(8, heads=2, dim_head=4),
            attn2=Attention(8, 6, heads=2, dim_head=4),
        )
        for _ in range(3)
    ]
    share_processors(blocks)
    check(
        "compiled blocks share one processor per attention type",
        len({id(b.attn1.processor) for b in blocks}) == 1
        and len({id(b.attn2.processor) for b in blocks}) == 1,
    )


def test_nan_guards():
    print("\n--- NaN guards: discrepancy gate, stage report ---")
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
    sigmas = torch.linspace(1.0, 0.0, steps + 1)
    embeds = torch.randn(2, 5, 16)

    def anchor_at(index):  # noqa: ARG001
        return embeds

    def run(window):
        model = _DummyTransformer()
        pipe = SimpleNamespace(
            transformer=model,
            enable_lora=lambda: None,
            disable_lora=lambda: None,
            set_adapters=lambda *args, **kwargs: None,  # noqa: ARG005
        )
        out = rollout_chain(
            pipe,
            sigmas,
            torch.randn(2, CHANNELS, 8, 8),
            embeds,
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
        grad = model.conv.weight.grad
        return 0.0 if grad is None else float(grad.abs().sum())

    middle, start, end = run({3, 4}), run({0, 1}), run({6, 7})
    check(
        "windows at the start, middle and end all produce gradient",
        middle > 0 and start > 0 and end > 0,
        f"start {start:.2e} middle {middle:.2e} end {end:.2e}",
    )
    check("an empty window produces none", run(set()) == 0.0)


class _BlendTransformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(CHANNELS, CHANNELS, 3, padding=1)
        self.lora = torch.nn.ParameterDict(
            {
                name: torch.nn.Parameter(torch.full((1, CHANNELS, 1, 1), 0.1))
                for name in ALL_SEGMENTS
            }
        )
        self.active: dict = {}
        self.calls: list = []
        self.seen: list = []

    def forward(
        self,
        hidden_states,
        timestep,  # noqa: ARG002
        encoder_hidden_states=None,  # noqa: ARG002
        attention_mask=None,  # noqa: ARG002
        padding_mask=None,  # noqa: ARG002
        return_dict=True,  # noqa: ARG002
    ):
        self.seen.append(dict(self.active))
        sample = hidden_states.squeeze(2).float()
        out = self.conv(sample)
        for name, weight in self.active.items():
            out = out + weight * self.lora[name] * sample
        return (out.unsqueeze(2),)


def _blend_pipe(model):
    def set_adapters(names, weights):
        model.active = dict(zip(names, weights))
        model.calls.append(dict(model.active))

    def disable_lora():
        model.active = {}
        model.calls.append({})

    return SimpleNamespace(
        transformer=model,
        unet=model,
        enable_lora=lambda: None,
        disable_lora=disable_lora,
        set_adapters=set_adapters,
    )


def test_chain_blend_weights():
    print("\n--- chain: each adapter's gradient is weighted by its blend weight ---")
    steps = NUM_INFERENCE_STEPS
    sigmas = sampling_sigmas(steps)
    embeds = torch.randn(1, 5, 16)

    def anchor_at(index):  # noqa: ARG001
        return embeds

    def run(window, strength=1.0):
        torch.manual_seed(0)
        model = _BlendTransformer()
        out = rollout_chain(
            _blend_pipe(model),
            sigmas,
            torch.randn(1, CHANNELS, 8, 8),
            embeds,
            anchor_at,
            lambda index: 5.0,  # noqa: ARG005
            strength,
            True,
            window,
            0.0,
        )
        out.pow(2).mean().backward()
        grads = {name: model.lora[name].grad for name in ALL_SEGMENTS}
        return grads, model.calls, model.seen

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

    pipe = _blend_pipe(_BlendTransformer())
    switch = AdapterSwitch(pipe)
    switch.apply(["early"], [1.0])
    switch.apply(["early"], [1.0])
    pipe.disable_lora()
    switch.forget()
    switch.apply(["early"], [1.0])
    check(
        "a forgotten switch re-applies after an outside change",
        pipe.transformer.calls == [{"early": 1.0}, {}, {"early": 1.0}],
        str(pipe.transformer.calls),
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
    sigmas = sampling_sigmas(steps)
    embeds = torch.randn(2, 5, 16)

    def anchor_at(index):  # noqa: ARG001
        return embeds

    def guidance(index):  # noqa: ARG001
        return 5.0

    def run(window, teacher):
        torch.manual_seed(0)
        model = _BlendTransformer()
        out = rollout_chain(
            _blend_pipe(model),
            sigmas,
            torch.randn(2, CHANNELS, 8, 8),
            embeds,
            anchor_at,
            guidance,
            1.0,
            True,
            window,
            0.0,
            teacher=teacher,
        )
        return out, model

    def blend(index):
        if index == steps - 1:
            return {}
        return dict(zip(*active_adapters(ALL_SEGMENTS, adapter_weights(index, 1.0))))

    window = set(range(EARLY_SEG - 3, EARLY_SEG + 2))
    plain, _ = run(window, None)
    teacher = Teacher(ALL_SEGMENTS, False, anchor_at, guidance)
    out, model = run(window, teacher)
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
        model.seen[: len(forward)] == forward,
    )
    check(
        "a LoRA-off teacher disagrees with a LoRA-on student",
        all(float(loss.min()) > 0.0 for loss in teacher.losses),
    )
    torch.stack(teacher.losses).mean().backward()
    early, late = model.lora["early"].grad, model.lora["late"].grad
    check(
        "the distillation loss reaches the window's adapters and no others",
        early is not None and float(early.abs().sum()) > 0.0 and late is None,
    )
    check(
        "the backward recompute sees the policy blend, never the teacher's",
        model.seen[len(forward) :]
        == [blend(index) for index in sorted(window, reverse=True)],
        str(model.seen[len(forward) :]),
    )

    same = Teacher(ALL_SEGMENTS, True, anchor_at, guidance)
    run(window, same)
    check(
        "a teacher identical to the student gives zero loss",
        all(float(loss.abs().max()) == 0.0 for loss in same.losses),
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


def test_anima_encoding():
    print("\n--- Anima prompt encoding ---")
    text = _text_stack()
    prompts = ["a girl with long pink hair, in snow.", "a quiet room"]
    embeddings, content, valid = encode_prompt(prompts, text, "cpu")

    check(
        "embeddings, content and valid all span the 512-token conditioning",
        tuple(embeddings.shape) == (2, MAX_TOKENS, 12)
        and tuple(content.shape) == (2, MAX_TOKENS)
        and tuple(valid.shape) == (2, MAX_TOKENS),
        str(tuple(embeddings.shape)),
    )
    pieces = text.t5_tokenizer(prompts[0], add_special_tokens=False)["input_ids"]
    length = len(pieces) + 1
    check(
        "valid marks the T5 tokens through EOS and nothing after",
        bool(valid[0, :length].all()) and not bool(valid[0, length:].any()),
        f"{int(valid[0].sum())} valid of {length}",
    )
    words = [text.t5_tokenizer.convert_ids_to_tokens(i) for i in pieces]
    expected = [
        float(w.strip("\u2581") not in ("a", "with", "in", ",", ".", "")) for w in words
    ]
    check(
        "stopwords, punctuation and EOS are excluded and content words kept",
        content[0, : len(pieces)].tolist() == expected and content[0, len(pieces)] == 0,
        str([w.strip("▁") for w, c in zip(words, content[0].tolist()) if c]),
    )
    check(
        "padding carries no content and no embedding",
        content[0, length:].sum() == 0 and embeddings[0, length:].abs().sum() == 0,
    )
    source = text.conditioner.seen["source_hidden_states"]
    qwen_mask = text.conditioner.seen["source_attention_mask"]
    check(
        "the conditioner sees Qwen states with padding zeroed",
        bool((source[1, qwen_mask[1] == 0] == 0).all())
        and bool((source[1, qwen_mask[1] == 1] != 0).any()),
    )
    check(
        "active_tokens is the longest prompt's valid length",
        active_tokens(valid) == length and active_tokens(valid[1:]) < length,
        str(active_tokens(valid)),
    )

    empty, empty_content, empty_valid = encode_prompt("", text, "cpu")
    seen = text.encoder.seen
    check(
        "an empty prompt reaches Qwen as one zero id with a zero mask",
        seen["input_ids"].tolist() == [[0]]
        and seen["attention_mask"].tolist() == [[0]],
        str(seen["input_ids"].tolist()),
    )
    check(
        "the empty prompt is EOS alone: one valid token, no content",
        int(empty_valid.sum()) == 1 and empty_content.sum() == 0,
    )

    try:
        # pyrefly: ignore [missing-module-attribute]
        from transformers import T5TokenizerFast

        real = T5TokenizerFast.from_pretrained(
            MODEL_ID, subfolder="t5_tokenizer", local_files_only=True
        )
    except Exception as exc:  # noqa: BLE001
        print(f"SKIP  real T5 tokenizer not in the local cache ({type(exc).__name__})")
        return
    ids = real("a girl, holding an umbrella.").input_ids
    texts = [_token_text(real, i) for i in ids]
    check(
        "the real T5 word marker is stripped before the stopword check",
        "girl" in texts and "umbrella" in texts,
        str(texts),
    )
    cache: dict = {}
    from .encoding import _is_content

    flags = {t: _is_content(real, i, cache) for t, i in zip(texts, ids)}
    check(
        "a lone word marker, EOS and stopwords are not content on the real tokenizer",
        flags.get("girl")
        and not flags.get("")
        and not flags.get("an")
        and not _is_content(real, real.eos_token_id, cache),
        str(flags),
    )


def test_rms_valid():
    print("\n--- embedding jitter over valid tokens only ---")
    torch.manual_seed(0)
    reference = torch.zeros(2, MAX_TOKENS, 32)
    reference[:, :40] = 3.0 * torch.randn(2, 40, 32)
    valid = torch.zeros(2, MAX_TOKENS, dtype=torch.bool)
    valid[:, :40] = True
    rms = reference[0, :40].pow(2).mean().sqrt().item()

    noise = rms_scaled_noise(reference, 0.5, valid=valid)
    check("padding tokens get no jitter", noise[:, 40:].abs().sum() == 0)
    std = noise[:, :40].std().item()
    check(
        "valid tokens are jittered by sigma times their own RMS",
        abs(std / (0.5 * rms) - 1.0) < 0.05,
        f"std {std:.3f}, want {0.5 * rms:.3f}",
    )
    plain = rms_scaled_noise(reference, 0.5)
    global_rms = reference[0].pow(2).mean().sqrt().item()
    check(
        "valid=None keeps the single global RMS over every position",
        abs(plain.std().item() / (0.5 * global_rms) - 1.0) < 0.05
        and plain[:, 40:].abs().sum() > 0,
    )


def test_flow_schedule():
    from diffusers import FlowMatchEulerDiscreteScheduler

    print("\n--- flow-matching schedule ---")
    sigmas = sampling_sigmas(NUM_INFERENCE_STEPS)
    check(
        "the grid runs from sigma 1 to 0 in 30 decreasing steps",
        sigmas.shape == (NUM_INFERENCE_STEPS + 1,)
        and sigmas[0] == 1.0
        and sigmas[-1] == 0.0
        and bool((sigmas[1:] < sigmas[:-1]).all()),
        f"{sigmas[:3].tolist()} ... {sigmas[-3:].tolist()}",
    )
    official: Any = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000, shift=FLOW_SHIFT
    )
    official.set_timesteps(
        sigmas=np.linspace(1.0, 1.0 / NUM_INFERENCE_STEPS, NUM_INFERENCE_STEPS).tolist()
    )
    check(
        "the grid equals the shipped FlowMatchEulerDiscreteScheduler's",
        torch.allclose(official.sigmas.float(), sigmas, atol=1e-6),
        f"max gap {(official.sigmas.float() - sigmas).abs().max().item():.1e}",
    )
    check(
        "the scheduler's timesteps are sigma x 1000, so the transformer reads sigma",
        torch.allclose(official.timesteps.float() / 1000.0, sigmas[:-1], atol=1e-5),
    )
    check(
        "shift maps u to shift u / (1 + (shift - 1) u)",
        abs(shift_sigma(0.5) - 0.75) < 1e-9
        and torch.allclose(sigma_for_t(torch.tensor([500.0])), torch.tensor([0.75])),
    )

    torch.manual_seed(1)
    x0 = torch.randn(3, CHANNELS, 8, 8)
    noise = torch.randn(3, CHANNELS, 8, 8)
    sigma = torch.tensor([0.9, 0.5, 0.1])
    x_t = add_noise(x0, noise, sigma)
    velocity = flow_target(x0, noise)
    recovered = predict_x0(x_t, velocity, sigma)
    check(
        "predict_x0 inverts add_noise along the true velocity",
        (recovered - x0).abs().max() < 1e-5 < (x_t - x0).abs().max(),
    )
    check(
        "sigma 1 is pure noise and sigma 0 the latent",
        torch.equal(add_noise(x0, noise, torch.ones(3)), noise)
        and torch.equal(add_noise(x0, noise, torch.zeros(3)), x0),
    )
    landed = x_t + velocity * (0.0 - sigma.view(-1, 1, 1, 1))
    check(
        "one Euler step along the true velocity lands on the latent",
        (landed - x0).abs().max() < 1e-5,
    )

    mask = torch.rand(400, 1, 8, 8)
    scale = compute_spatial_noise_scale(mask, torch.full((400,), 0.9))
    big = torch.randn(400, CHANNELS, 8, 8)
    noisy = add_noise(torch.zeros_like(big), big, torch.full((400,), 0.6), scale)
    target = flow_target(torch.zeros_like(big), big, scale)
    check(
        "the spatial noise scale keeps the noise variance and enters the target",
        abs(noisy.var().item() / 0.36 - 1.0) < 0.03
        and torch.allclose(target, big * scale),
        f"{noisy.var().item():.4f} vs 0.36",
    )

    misses = []
    for index, name in enumerate(ALL_SEGMENTS):
        low, high = SEGMENT_TIMESTEP_RANGES[name]
        for step in range(NUM_INFERENCE_STEPS):
            if step_adapter_weights(step, NUM_INFERENCE_STEPS, 1.0)[index] <= 0.0:
                continue
            u = 1.0 - step / NUM_INFERENCE_STEPS
            if not low / 1000.0 - 0.01 <= u <= high / 1000.0 + 0.01:
                misses.append((name, step, round(u, 3)))
    check(
        "each segment's training range covers every step its adapter runs on",
        not misses,
        str(misses),
    )


class _ConstantTransformer(torch.nn.Module):
    def __init__(self, uncond: float, cond: float):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.values = (uncond, cond)
        self.calls: list = []

    def forward(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states=None,
        attention_mask=None,  # noqa: ARG002
        padding_mask=None,  # noqa: ARG002
        return_dict=True,  # noqa: ARG002
    ):
        self.calls.append(
            dict(timestep=timestep.float().clone(), text=encoder_hidden_states)
        )
        half = hidden_states.shape[0] // 2
        out = torch.ones_like(hidden_states, dtype=torch.float32)
        out[:half] *= self.values[0]
        out[half:] *= self.values[1]
        return (out,)


def _sampling_pipe(transformer):
    states: list = []

    def set_adapters(names, weights):
        states.append(dict(zip(names, weights)))

    def disable_lora():
        states.append({})

    pipe = SimpleNamespace(
        transformer=transformer,
        vae=None,
        device=torch.device("cpu"),
        enable_lora=lambda: None,
        disable_lora=disable_lora,
        set_adapters=set_adapters,
    )
    return pipe, states


def test_anchor_generate():
    print("\n--- sampler: the flow-Euler loop ---")
    steps = NUM_INFERENCE_STEPS
    positive = torch.full((1, MAX_TOKENS, 4), 2.0)
    negative = torch.full((1, MAX_TOKENS, 4), -1.0)
    model = _ConstantTransformer(0.5, 1.5)
    pipe, states = _sampling_pipe(model)
    seeds = [3, 4]
    final = anchor_latents(
        pipe,
        positive,
        negative,
        seeds,
        guidance=4.0,
        width=64,
        height=48,
        alpha=0.0,
        sigma=0.0,
    )
    start = prior_latents(
        (2, CHANNELS, 6, 8), [torch.Generator().manual_seed(s) for s in seeds], "cpu"
    )
    velocity = 0.5 + 4.0 * (1.5 - 0.5)
    check(
        "CFG combines the halves and Euler integrates from sigma 1 to 0",
        torch.allclose(final, start - velocity, atol=1e-5),
        f"max err {(final - (start - velocity)).abs().max().item():.2e}",
    )
    check(
        "the unconditional half carries the negative and the other the prompt",
        torch.equal(model.calls[0]["text"][:2], negative.expand(2, -1, -1))
        and torch.equal(model.calls[0]["text"][2:], positive.expand(2, -1, -1)),
    )
    sigmas = sampling_sigmas(steps)
    check(
        "the transformer is told each step's sigma",
        all(
            torch.allclose(call["timestep"], sigmas[i].expand(4), atol=4e-3)
            for i, call in enumerate(model.calls)
        )
        and len(model.calls) == steps,
    )
    applied = [s for s in states[:-1]]
    expected = []
    for index in range(steps):
        weights = step_adapter_weights(index, steps, 0.8)
        blend = dict(zip(*active_adapters(ALL_SEGMENTS, weights)))
        if not expected or expected[-1] != blend:
            expected.append(blend)
    check(
        "each step runs only its non-zero adapters, switched once per change",
        applied == expected and expected[-1] == {} and len(applied[0]) == 1,
        f"{len(applied)} switches",
    )
    check("LoRA is turned off when the call returns", states[-1] == {})

    lied = _ConstantTransformer(0.5, 1.5)
    anchor_latents(
        _sampling_pipe(lied)[0],
        positive,
        negative,
        seeds,
        width=64,
        height=48,
        offset=0.1,
    )
    check(
        "a timestep lie changes what the transformer is told, not the grid",
        not torch.allclose(lied.calls[5]["timestep"], model.calls[5]["timestep"]),
    )


def test_cache_token_trim():
    print("\n--- cache: padding tokens are not stored ---")

    def encoded(length: int):
        valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
        valid[:, :length] = True
        content = (torch.rand(1, MAX_TOKENS) > 0.5).float() * valid.float()
        emb = torch.randn(1, MAX_TOKENS, 16) * valid.unsqueeze(-1).float()
        return emb.bfloat16(), content, valid

    short = compact_text(*encoded(20))
    long = compact_text(*encoded(90))
    check(
        "a caption is stored at its own token length",
        all(short[k].shape[1] == 20 for k in short)
        and all(long[k].shape[1] == 90 for k in long),
        str({k: tuple(v.shape) for k, v in short.items()}),
    )
    check(
        "stored text owns only its own bytes, in bf16",
        short["text_emb"].untyped_storage().nbytes() == 20 * 16 * 2
        and short["text_emb"].dtype == torch.bfloat16,
        str(short["text_emb"].untyped_storage().nbytes()),
    )
    empty = compact_text(
        torch.zeros(1, MAX_TOKENS, 16),
        torch.zeros(1, MAX_TOKENS),
        torch.zeros(1, MAX_TOKENS, dtype=torch.bool),
    )
    check("a row with no valid token keeps one", empty["text_emb"].shape[1] == 1)

    text_emb, content, valid = stack_text([short, long], "cpu")
    check(
        "a batch stacks to the conditioner's full 512 tokens",
        text_emb.shape == (2, MAX_TOKENS, 16)
        and content.shape == (2, MAX_TOKENS)
        and valid.shape == (2, MAX_TOKENS),
    )
    check(
        "the padding is invalid, non-content and zero, as the conditioner leaves it",
        not bool(valid[0, 20:].any())
        and not bool(content[0, 20:].any())
        and not bool(text_emb[0, 20:].any()),
    )


def main() -> int:
    torch.manual_seed(0)
    random.seed(0)

    test_flow_schedule()
    test_anima_encoding()
    test_capture_mask()
    test_nan_guards()
    test_rms_valid()
    test_size_conditioning()
    test_alpha_skip()
    test_min_snr()
    test_loss_weighting()
    test_bucket_sampler()
    test_conditioning_augmentation()
    test_caption_subsetting()
    test_shuffle_buffer_size()
    test_mask_normalization()
    test_sampler_parity()
    test_anchor_generate()
    test_cond_noise()
    test_particle_guidance()
    test_eval_metrics()
    test_paired_deltas()
    test_space_metrics()
    test_base_reuse()
    test_segment_plan()
    test_lora_resume()
    test_latent_cache_persistence()
    test_curation()
    test_cache_token_trim()
    test_straight_through_clamp()
    test_checkpointed_decode()
    test_normalize_grad()
    test_chain_lora_keys()
    test_chain_window()
    test_chain_blend_weights()
    test_chain_teacher()
    test_grad_window_coverage()
    test_clip_by_exposure()
    test_rl_reward()

    print()
    if _failures:
        print(f"{len(_failures)} FAILED: {_failures}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
