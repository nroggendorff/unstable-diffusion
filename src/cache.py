import hashlib
import json
import os
import random

import torch
import torch.nn.functional as F
from tqdm import tqdm

from .dataset import CACHE_WORKERS, prepared_samples
from .encoding import (
    MAX_TOKENS,
    _pad_tokens,
    active_tokens,
    encode_prompt,
    subset_caption,
)
from .encoder.mask_builder import normalize_mask
from .model import DTYPE, encode_latents

MASK_BLEND_ALPHA_MAX = 0.2


def blend_alpha(step: int, total_steps: int) -> float:
    return MASK_BLEND_ALPHA_MAX * (step / max(total_steps - 1, 1))


def blend_masks(
    attn_mask: torch.Tensor,
    latent_diff: torch.Tensor,
    spatial_size: tuple,
    alpha: float | torch.Tensor,
    gain: float = 0.0,
) -> torch.Tensor:
    if isinstance(alpha, float) and alpha <= 0.0:
        return attn_mask

    diff_resized = F.interpolate(
        latent_diff, size=spatial_size, mode="bilinear", align_corners=False
    )
    blended = (1.0 - alpha) * attn_mask + alpha * normalize_mask(diff_resized, gain)
    if isinstance(alpha, torch.Tensor):
        return torch.where(alpha > 0.0, blended, attn_mask)
    return blended


def compact_text(text_emb, content, valid) -> dict:
    tokens = active_tokens(valid)
    return {
        "text_emb": text_emb[:, :tokens].to("cpu", DTYPE, copy=True),
        "token_content_mask": content[:, :tokens].to("cpu", torch.float32, copy=True),
        "token_valid": valid[:, :tokens].to("cpu", copy=True),
    }


def stack_text(items: list, device, dtype=DTYPE) -> tuple:
    text_emb = torch.cat([_pad_tokens(x["text_emb"], MAX_TOKENS) for x in items])
    content = torch.cat(
        [_pad_tokens(x["token_content_mask"], MAX_TOKENS) for x in items]
    )
    valid = torch.cat([_pad_tokens(x["token_valid"], MAX_TOKENS) for x in items])
    return text_emb.to(device, dtype=dtype), content.to(device), valid.to(device)


class LatentStats:
    def __init__(self):
        self.sum_sq: torch.Tensor | None = None
        self.max_abs: torch.Tensor | None = None
        self.dc_sum: torch.Tensor | None = None
        self.dc_sq: torch.Tensor | None = None
        self.count = 0
        self.images = 0

    def absorb(self, latents: torch.Tensor) -> None:
        values = latents.detach().float()

        sum_sq = values.pow(2).sum().double()
        max_abs = values.abs().max()
        dc = values.mean(dim=(2, 3)).double()

        if (
            self.sum_sq is None
            or self.max_abs is None
            or self.dc_sum is None
            or self.dc_sq is None
        ):
            self.sum_sq, self.max_abs = sum_sq, max_abs
            self.dc_sum, self.dc_sq = dc.sum(0), dc.pow(2).sum(0)
        else:
            self.sum_sq = self.sum_sq + sum_sq
            self.max_abs = torch.maximum(self.max_abs, max_abs)
            self.dc_sum = self.dc_sum + dc.sum(0)
            self.dc_sq = self.dc_sq + dc.pow(2).sum(0)

        self.count += values.numel()
        self.images += values.shape[0]

    def report(self) -> None:
        if (
            self.sum_sq is None
            or self.max_abs is None
            or self.dc_sum is None
            or self.dc_sq is None
            or not self.count
        ):
            return

        rms = (self.sum_sq / self.count).sqrt().item()
        mean = self.dc_sum / self.images
        std = (self.dc_sq / self.images - mean.pow(2)).clamp(min=0).sqrt()
        print(
            f"Latent stats: rms {rms:.3f}, max|x| {self.max_abs.item():.2f}, "
            f"channel mean {[round(v, 3) for v in mean.tolist()]}, "
            f"DC std {[round(v, 3) for v in std.tolist()]}"
        )


def build_cache(
    samples,
    vae,
    text,
    device,
    total=None,
    subset_prob=0.0,
    subset_min=0.15,
    seed=0,
    workers=CACHE_WORKERS,
):
    cached = []
    content_cache: dict = {}
    rng = random.Random(seed)
    subset_count = 0
    words_before = 0
    words_after = 0
    stats = LatentStats()
    skipped = 0

    prepared = prepared_samples(samples, workers)
    for image, prompt, bucket, _ in tqdm(prepared, desc="Caching", total=total):
        if image is None or prompt is None:
            skipped += 1
            continue

        conditioning = prompt
        if subset_prob > 0.0 and rng.random() < subset_prob:
            conditioning = subset_caption(prompt, rng, subset_min)
            subset_count += int(conditioning != prompt)

        words_before += len(prompt.split())
        words_after += len(conditioning.split())

        with torch.no_grad():
            latents = encode_latents(vae, image.to(device))
            text_emb, content, valid = encode_prompt(
                conditioning, text, device, content_cache
            )

        stats.absorb(latents)
        cached.append(
            {
                "latents": latents.cpu().half(),
                **compact_text(text_emb, content, valid),
                "bucket": bucket,
            }
        )

    stats.report()

    if skipped:
        print(f"Skipped {skipped} samples with alpha or no image")

    if cached:
        lengths = sorted(int(item["token_valid"].sum()) for item in cached)
        print(
            f"Caption tokens: median {lengths[len(lengths) // 2]}, "
            f"max {lengths[-1]} of {MAX_TOKENS}"
        )

    if subset_prob > 0.0 and cached:
        print(
            f"Caption subsetting: {subset_count}/{len(cached)} truncated, "
            f"mean words {words_before / len(cached):.1f} -> "
            f"{words_after / len(cached):.1f}"
        )

    return cached


def cache_key(**fields) -> str:
    blob = json.dumps(fields, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


def save_cache(cached: list, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    partial = path + ".partial"
    torch.save(cached, partial)
    os.replace(partial, path)


def load_cache(path: str) -> list:
    return torch.load(path, weights_only=True)


def group_by_bucket(cached: list, min_size: int) -> dict:
    groups: dict = {}
    for index, item in enumerate(cached):
        groups.setdefault(item["bucket"], []).append(index)
    return {b: idxs for b, idxs in groups.items() if len(idxs) >= min_size}


class BucketSampler:
    def __init__(self, cached: list, min_size: int):
        self.cached = cached
        self.groups = group_by_bucket(cached, min_size)
        self.buckets = list(self.groups)
        self.weights = [len(self.groups[b]) for b in self.buckets]
        self._order = {b: list(idxs) for b, idxs in self.groups.items()}
        self._cursor = dict.fromkeys(self.buckets, 0)
        for bucket in self.buckets:
            self._reshuffle(bucket)

    def __bool__(self) -> bool:
        return bool(self.buckets)

    @property
    def usable(self) -> int:
        return sum(self.weights)

    def _reshuffle(self, bucket) -> None:
        random.shuffle(self._order[bucket])
        self._cursor[bucket] = 0

    def draw(self, mini_batch_size: int) -> list:
        bucket = random.choices(self.buckets, weights=self.weights, k=1)[0]
        order = self._order[bucket]

        if self._cursor[bucket] + mini_batch_size > len(order):
            self._reshuffle(bucket)

        start = self._cursor[bucket]
        self._cursor[bucket] = start + mini_batch_size
        return [self.cached[i] for i in order[start : start + mini_batch_size]]
