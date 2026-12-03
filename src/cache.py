import hashlib
import json
import os
import random

import torch
import torch.nn.functional as F
from tqdm import tqdm

from .dataset import CACHE_WORKERS, prepared_samples
from .encoding import (
    CHUNK_LENGTH,
    MAX_CHUNKS,
    active_chunks,
    encode_prompt,
    pack_chunks,
    subset_caption,
    trim_chunks,
)
from .encoder.mask_builder import normalize_mask
from .scheduler import LATENT_DC_STD, LATENT_MEAN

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


def stack_added_cond(items: list, device, dtype=torch.float16) -> tuple:
    pooled = torch.cat([x["pooled"] for x in items]).to(device, dtype=dtype)
    time_ids = torch.stack([x["time_ids"] for x in items]).to(device, dtype=dtype)
    return pooled, time_ids


def compact_text(text_emb, content, valid) -> dict:
    chunks = active_chunks(valid)
    return {
        "text_emb": trim_chunks(text_emb, chunks).to("cpu", torch.float16, copy=True),
        "token_content_mask": trim_chunks(content, chunks).to("cpu", copy=True),
        "token_valid": trim_chunks(valid, chunks).to("cpu", copy=True),
    }


def _pad_tokens(tensor: torch.Tensor, length: int) -> torch.Tensor:
    if tensor.shape[1] == length:
        return tensor
    padded = tensor.new_zeros((tensor.shape[0], length, *tensor.shape[2:]))
    padded[:, : tensor.shape[1]] = tensor
    return padded


def stack_text(items: list, device, dtype=torch.float16) -> tuple:
    length = MAX_CHUNKS * CHUNK_LENGTH
    text_emb = torch.cat([_pad_tokens(x["text_emb"], length) for x in items])
    content = torch.cat([_pad_tokens(x["token_content_mask"], length) for x in items])
    valid = torch.cat([_pad_tokens(x["token_valid"], length) for x in items])
    return text_emb.to(device, dtype=dtype), content.to(device), valid.to(device)


def pack_text(text_emb, valid, content) -> tuple:
    text_emb, mask, (content,) = pack_chunks(text_emb, valid, content)
    return text_emb, mask, content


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
            f"channel mean {[round(v, 3) for v in mean.tolist()]} "
            f"(LATENT_MEAN {list(LATENT_MEAN)}), "
            f"DC std {[round(v, 3) for v in std.tolist()]} "
            f"(LATENT_DC_STD {list(LATENT_DC_STD)})"
        )


def build_cache(
    samples,
    vae,
    text_encoders,
    tokenizers,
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
    for image, prompt, bucket, time_ids in tqdm(prepared, desc="Caching", total=total):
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
            latents = (
                vae.encode(image.to(device)).latent_dist.sample()
                * vae.config.scaling_factor
            )
            text_emb, pooled, content, valid = encode_prompt(
                conditioning, text_encoders, tokenizers, device, content_cache
            )

        stats.absorb(latents)
        cached.append(
            {
                "latents": latents.cpu().half(),
                **compact_text(text_emb, content, valid),
                "pooled": pooled.cpu().half(),
                "time_ids": torch.tensor(time_ids, dtype=torch.float32),
                "bucket": bucket,
            }
        )

    stats.report()

    if skipped:
        print(f"Skipped {skipped} samples with alpha or no image")

    if cached:
        two_chunk = sum(active_chunks(item["token_valid"]) > 1 for item in cached)
        print(f"Two-chunk captions: {two_chunk}/{len(cached)}")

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


def load_cache(path: str, mmap: bool = False) -> list:
    return torch.load(path, weights_only=True, mmap=mmap)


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
