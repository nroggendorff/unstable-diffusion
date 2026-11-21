import argparse
import gc
import math
import os
import random

import torch
import bitsandbytes as bnb
from tqdm import tqdm

from peft import get_peft_model

from .config import get_config
from .model import (
    compile_blocks,
    load_model,
    load_transformer,
    get_lora_config,
    predict_velocity,
    DEVICE,
    MODEL_ID,
    SEGMENT_TIMESTEP_RANGES,
    SINGLE_ADAPTER,
    SINGLE_ADAPTER_RANGE,
    VAE_ID,
)
from .dataset import BUCKETS, DATASET_ID, get_samples
from .encoder import (
    compute_perceptual_discrepancy,
    SubjectMaskBuilder,
    CrossAttentionCapture,
)
from .encoding import MAX_TOKENS, encode_prompt, rms_scaled_noise
from .scheduler import (
    T_SCALE,
    add_noise,
    compute_spatial_noise_scale,
    predict_x0,
    sample_t,
    sigma_for_t,
)
from .loss import compute_diffusion_loss
from .cache import (
    build_cache,
    blend_alpha,
    blend_masks,
    cache_key,
    load_cache,
    save_cache,
    stack_text,
    BucketSampler,
)
from .io import load_lora, save_lora

SEGMENTS = ["early", "mid", "late"]
TIMESTEP_RANGES = {**SEGMENT_TIMESTEP_RANGES, SINGLE_ADAPTER: SINGLE_ADAPTER_RANGE}

DISCREPANCY_MAX_T = 600


def segment_plan(segments: list[str], refresh: bool) -> list[tuple[int, str, int]]:
    if segments == [SINGLE_ADAPTER]:
        return [(0, SINGLE_ADAPTER, 0)]
    unknown = [s for s in segments if s not in SEGMENTS]
    if unknown or not segments:
        raise ValueError(
            f"--segments must be {SINGLE_ADAPTER} alone or a non-empty subset of "
            f"{SEGMENTS}, got {segments}"
        )
    return [
        (index, name, index if refresh else 0)
        for index, name in enumerate(SEGMENTS)
        if name in segments
    ]


def cache_path(cfg: argparse.Namespace, seed: int) -> str:
    key = cache_key(
        dataset=DATASET_ID,
        model=MODEL_ID,
        vae=VAE_ID,
        buckets=BUCKETS,
        max_tokens=MAX_TOKENS,
        seed=seed,
        cache_size=cfg.cache_size,
        shuffle_buffer=cfg.shuffle_buffer,
        caption_subset_prob=cfg.caption_subset_prob,
        caption_subset_min=cfg.caption_subset_min,
    )
    name = f"latents-seed{seed}-n{cfg.cache_size}-{key}.pt"
    return os.path.join(cfg.cache_dir, name)


def check_resume(cfg: argparse.Namespace, segments: list[str]):
    if not cfg.resume_dir:
        if cfg.resume_step:
            raise ValueError("--resume_step needs --resume_dir")
        return
    if not 0 < cfg.resume_step < cfg.train_steps:
        raise ValueError(
            f"--resume_step must be in (0, {cfg.train_steps}), got {cfg.resume_step}"
        )
    missing = [
        s
        for s in segments
        if not os.path.isfile(os.path.join(cfg.resume_dir, f"{s}.safetensors"))
    ]
    if missing:
        raise FileNotFoundError(
            f"--resume_dir {cfg.resume_dir} has no adapter for {', '.join(missing)}"
        )


def apply_conditioning_augmentation(
    text_emb: torch.Tensor,
    token_content: torch.Tensor,
    empty_emb: torch.Tensor,
    cfg: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch = text_emb.shape[0]
    if cfg.cond_dropout_prob <= 0.0 and cfg.cond_partial_prob <= 0.0:
        return text_emb, token_content

    roll = torch.rand(batch, device=text_emb.device)
    drop = roll < cfg.cond_dropout_prob
    partial = (roll >= cfg.cond_dropout_prob) & (
        roll < cfg.cond_dropout_prob + cfg.cond_partial_prob
    )

    if not bool((drop | partial).any()):
        return text_emb, token_content

    scale = torch.ones(batch, device=text_emb.device)
    scale = torch.where(drop, torch.zeros_like(scale), scale)
    scale = torch.where(
        partial,
        torch.rand(batch, device=text_emb.device) * cfg.cond_partial_max,
        scale,
    )

    empty = empty_emb.expand(batch, -1, -1).to(text_emb.dtype)
    blended = torch.lerp(empty.float(), text_emb.float(), scale.view(-1, 1, 1))

    return blended.to(text_emb.dtype), token_content * scale.view(-1, 1)


def finite_stages(**tensors: torch.Tensor) -> dict:
    return {name: torch.isfinite(x).all() for name, x in tensors.items()}


def first_nonfinite(finite: dict) -> str:
    for name, ok in finite.items():
        if not bool(ok):
            return name
    return "the LoRA forward"


def grads_finite(params) -> bool:
    return all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in params)


def train_segment(
    segment_name,
    mask_builder,
    sampler,
    empty_emb,
    empty_valid,
    cfg: argparse.Namespace,
):
    print(f"\nTraining segment: {segment_name}")
    t_low, t_high = TIMESTEP_RANGES[segment_name]

    transformer = load_transformer()
    transformer.enable_gradient_checkpointing()
    # pyrefly: ignore [bad-argument-type]
    model = get_peft_model(transformer, get_lora_config(cfg.lora_rank, cfg.lora_alpha))
    if cfg.resume_dir:
        loaded = load_lora(model, cfg.resume_dir, segment_name)
        print(
            f"Resumed {segment_name} from {cfg.resume_dir} at step {cfg.resume_step} "
            f"({loaded} tensors; optimizer state starts fresh)"
        )
    model.to(DEVICE)
    torch.cuda.empty_cache()
    if cfg.compile:
        print(f"Compiling {compile_blocks(model)} transformer blocks")
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.AdamW8bit(trainable, lr=cfg.lr)

    capture = CrossAttentionCapture(model, gain=cfg.mask_gain)

    steps = range(cfg.resume_step, cfg.train_steps)
    for step in (pbar := tqdm(steps, initial=cfg.resume_step, total=cfg.train_steps)):
        optimizer.zero_grad(set_to_none=True)

        accum_loss = 0.0
        alpha = blend_alpha(step, cfg.train_steps)

        for _ in range(cfg.grad_accum_steps):
            items = sampler.draw(cfg.mini_batch_size)

            latents = torch.cat([x["latents"] for x in items]).float().to(DEVICE)
            text_emb, token_content, token_valid = stack_text(items, DEVICE)

            batch = latents.shape[0]
            spatial_size = (latents.shape[2], latents.shape[3])

            text_emb, token_content = apply_conditioning_augmentation(
                text_emb, token_content, empty_emb, cfg
            )

            if cfg.embed_jitter_max > 0.0:
                jitter = random.uniform(0.0, cfg.embed_jitter_max)
                text_emb = text_emb + rms_scaled_noise(
                    text_emb, jitter, valid=token_valid | empty_valid
                )

            noise = torch.randn_like(latents)
            t = sample_t(t_low, t_high, batch, DEVICE)
            sigma = sigma_for_t(t)

            with torch.no_grad():
                uniform_noisy = add_noise(latents, noise, sigma)

                capture.set_context(token_content, spatial_size)
                with capture, model.disable_adapter():
                    base_pred = predict_velocity(
                        model, uniform_noisy, sigma, text_emb
                    ).float()

                attn_mask = capture.build_mask(spatial_size)

                denoised_latents = predict_x0(uniform_noisy, base_pred, sigma)
                raw_diff = compute_perceptual_discrepancy([denoised_latents], [latents])
                del denoised_latents

                gate = (t < DISCREPANCY_MAX_T).float().view(-1, 1, 1, 1)
                mask = blend_masks(
                    attn_mask, raw_diff, spatial_size, alpha * gate, gain=cfg.mask_gain
                )
                finite = finite_stages(
                    base_pred=base_pred,
                    attn_mask=attn_mask,
                    discrepancy=torch.where(gate > 0, raw_diff, 0.0),
                    blended_mask=mask,
                )
                del attn_mask, raw_diff

            blur_sigma = mask_builder.blur_sigma_for_step(step, cfg.train_steps)
            mask = mask_builder.build_mask(mask, blur_sigma)

            noise_scale = compute_spatial_noise_scale(
                mask,
                t / T_SCALE,
                bg_boost=cfg.noise_bg_boost,
                t_ramp=cfg.noise_t_ramp,
            )
            finite.update(finite_stages(noise_scale=noise_scale))
            noisy_latents = add_noise(latents, noise, sigma, noise_scale=noise_scale)

            loss = compute_diffusion_loss(
                model,
                noisy_latents,
                sigma,
                text_emb,
                noise,
                latents,
                noise_scale=noise_scale,
                mask=mask,
                bg_weight=cfg.loss_bg_weight,
                snr_gamma=cfg.snr_gamma,
            )

            (loss / cfg.grad_accum_steps).backward()
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                print(
                    f"\nNon-finite loss at step {step}: "
                    f"{first_nonfinite(finite)} went non-finite first; "
                    f"t={[round(v, 1) for v in t.tolist()]}, "
                    f"latent {tuple(latents.shape[2:])}"
                )
            accum_loss += loss_value

            del noisy_latents, noise_scale, mask, base_pred, uniform_noisy

        if cfg.grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip_norm)

        if grads_finite(trainable):
            optimizer.step()
        else:
            print(f"\nSkipped the update at step {step}: non-finite gradient")

        pbar.set_postfix(loss=f"{accum_loss / cfg.grad_accum_steps:.4f}")

        done = step + 1
        if cfg.save_every and done % cfg.save_every == 0 and done < cfg.train_steps:
            save_lora(model, os.path.join(cfg.output_dir, f"step{done}"), segment_name)

        if step % 20 == 0:
            torch.cuda.empty_cache()

    del optimizer
    torch.cuda.empty_cache()

    return model


def build_sampler(vae, text, min_size, seed, cfg):
    text.to(DEVICE)

    path = cfg.cache_file or (cache_path(cfg, seed) if cfg.cache_dir else "")
    if cfg.cache_file and not os.path.exists(path):
        raise FileNotFoundError(f"--cache_file {path} does not exist")
    if path and os.path.exists(path):
        print(f"Loading latent cache (seed={seed}) from {path}...")
        cached = load_cache(path)
    else:
        print(f"Building latent cache (seed={seed})...")
        vae.to(DEVICE)
        cached = build_cache(
            get_samples(
                cfg.cache_size,
                seed=seed,
                shuffle_buffer=cfg.shuffle_buffer,
                skip=seed * cfg.cache_size,
            ),
            vae,
            text,
            DEVICE,
            total=cfg.cache_size,
            subset_prob=cfg.caption_subset_prob,
            subset_min=cfg.caption_subset_min,
            seed=seed,
            workers=cfg.cache_workers,
        )
        vae.to("cpu")
        if path:
            save_cache(cached, path)
            print(f"Saved latent cache to {path}")

    empty_emb, _, empty_valid = encode_prompt("", text, DEVICE)
    empty_emb = empty_emb.detach()

    text.to("cpu")
    torch.cuda.empty_cache()

    sampler = BucketSampler(cached, min_size)
    if not sampler:
        raise RuntimeError(
            f"No aspect bucket holds at least {min_size} samples. "
            f"Raise --cache_size, or lower --mini_batch_size."
        )

    print(
        f"Cached {len(cached)} samples; {sampler.usable} usable "
        f"across {len(sampler.buckets)} buckets:"
    )
    for bucket, idxs in sorted(sampler.groups.items(), key=lambda kv: -len(kv[1])):
        print(f"  {bucket[0]:>4}x{bucket[1]:<4}  {len(idxs)}")

    return sampler, empty_emb, empty_valid


def train(cfg: argparse.Namespace):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    plan = segment_plan(cfg.segments, cfg.refresh_cache_per_segment)
    if cfg.cache_only and not cfg.cache_dir:
        raise ValueError("--cache_only 1 needs --cache_dir to save the cache into")
    check_resume(cfg, [name for _, name, _ in plan])

    print(
        f"Config: segments={cfg.segments}, cache_dir={cfg.cache_dir or None}, "
        f"cache_file={cfg.cache_file or None}, "
        f"steps={cfg.steps}, mini_batch={cfg.mini_batch_size}, "
        f"grad_accum={cfg.grad_accum_steps}, train_steps={cfg.train_steps}, "
        f"cache_size={cfg.cache_size}, shuffle_buffer={cfg.shuffle_buffer}, "
        f"refresh_per_segment="
        f"{cfg.refresh_cache_per_segment}, lr={cfg.lr}, lora_rank={cfg.lora_rank}, "
        f"lora_alpha={cfg.lora_alpha}, bg_boost={cfg.noise_bg_boost}, "
        f"snr_gamma={cfg.snr_gamma}, cond_partial={cfg.cond_partial_prob}, "
        f"mask_gain={cfg.mask_gain}, compile={cfg.compile}, "
        f"caption_subset={cfg.caption_subset_prob}/{cfg.caption_subset_min}, "
        f"save_every={cfg.save_every}, cache_only={cfg.cache_only}, "
        f"resume={cfg.resume_dir or None}@{cfg.resume_step}, "
        f"output_dir={cfg.output_dir}"
    )

    models = load_model(device="cpu")
    vae = models["vae"]
    text = models["text"]

    mask_builder = SubjectMaskBuilder(
        blur_sigma_start=cfg.mask_blur_sigma_start,
        blur_sigma_end=cfg.mask_blur_sigma_end,
        min_mask_value=cfg.mask_min_value,
        gain=cfg.mask_gain,
    )

    min_size = cfg.mini_batch_size

    if cfg.cache_only:
        for cache_seed in dict.fromkeys(seed for _, _, seed in plan):
            build_sampler(vae, text, min_size, cache_seed, cfg)
            gc.collect()
        return

    built = None
    for _, segment_name, cache_seed in plan:
        if built is None or built[0] != cache_seed:
            built = sampler = None
            gc.collect()
            torch.cuda.empty_cache()
            built = (cache_seed, *build_sampler(vae, text, min_size, cache_seed, cfg))
        _, sampler, empty_emb, empty_valid = built

        model = train_segment(
            segment_name=segment_name,
            mask_builder=mask_builder,
            sampler=sampler,
            empty_emb=empty_emb,
            empty_valid=empty_valid,
            cfg=cfg,
        )

        save_lora(model, cfg.output_dir, segment_name)

        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    train(get_config())
