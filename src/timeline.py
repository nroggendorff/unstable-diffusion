import argparse
import contextlib
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from .cache import (
    blend_alpha,
    compact_text,
    load_cache,
    pack_text,
    stack_added_cond,
    stack_text,
)
from .config import default_output_dir, get_config
from .dataset import prepare_sample
from .encoder import CrossAttentionCapture, SubjectMaskBuilder
from .encoding import encode_for_sampling, encode_prompt
from .eval import PROMPTS
from .inference import ADAPTER_BASE_PATH, load_pipe
from .model import NUM_INFERENCE_STEPS, load_vae
from .sampler import (
    COND_HI,
    COND_LO,
    NEGATIVE_PROMPT,
    PG_SPACES,
    TR_SITES,
    AdapterSwitch,
    anchor_generate,
    step_adapters,
)
from .scheduler import SpatiallyVaryingDDPMScheduler, lowfreq_noise
from .train import DISCREPANCY_MAX_T, mask_and_noise

LABEL_WIDTH = 150
HEADER_HEIGHT = 58
TITLE_HEIGHT = 26
DECODE_CHUNK = 8
RAMP_STEPS = 1001
NEG_COLOUR = (0.15, 0.35, 1.0)
POS_COLOUR = (1.0, 0.25, 0.1)


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def tile_size(width: int, height: int, tile: int) -> tuple[int, int]:
    return tile, max(1, round(tile * height / width))


@torch.no_grad()
def decode(vae, latents: torch.Tensor, size: tuple[int, int]) -> list[Image.Image]:
    images = []
    for start in range(0, latents.shape[0], DECODE_CHUNK):
        part = latents[start : start + DECODE_CHUNK].to(vae.device, vae.dtype)
        pixels = vae.decode(part / vae.config.scaling_factor).sample.float()
        pixels = torch.nan_to_num(pixels / 2 + 0.5, nan=0.0).clamp(0.0, 1.0)
        pixels = F.interpolate(pixels, size=(size[1], size[0]), mode="area")
        array = (pixels.permute(0, 2, 3, 1).cpu().numpy() * 255).round()
        images += [Image.fromarray(a) for a in array.astype(np.uint8)]
    return images


def heat(base: Image.Image, values: torch.Tensor, centre: float, half: float):
    width, height = base.size
    field = F.interpolate(
        values.float().cpu().view(1, 1, *values.shape[-2:]),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    v = ((field - centre) / half).clamp(-1.0, 1.0).unsqueeze(-1)
    white = torch.ones(3)
    colour = torch.where(
        v < 0,
        white + (-v) * (torch.tensor(NEG_COLOUR) - white),
        white + v * (torch.tensor(POS_COLOUR) - white),
    )
    gray = torch.from_numpy(np.asarray(base.convert("L"), dtype=np.float32) / 255.0)
    out = colour * (0.3 + 0.7 * gray.unsqueeze(-1))
    return Image.fromarray((out.numpy() * 255).round().astype(np.uint8))


def make_sheet(
    title: str,
    headers: list[str],
    rows: list[tuple[str, list]],
    notes: dict[tuple[int, int], str],
    tile: tuple[int, int],
) -> Image.Image:
    width, height = tile
    top = TITLE_HEIGHT + HEADER_HEIGHT
    sheet = Image.new(
        "RGB",
        (LABEL_WIDTH + len(headers) * width, top + len(rows) * height),
        (24, 24, 24),
    )
    draw = ImageDraw.Draw(sheet)
    font = _font(14)
    small = _font(12)
    draw.text((8, 5), title, fill=(240, 240, 240), font=font)
    for col, header in enumerate(headers):
        draw.multiline_text(
            (LABEL_WIDTH + col * width + 6, TITLE_HEIGHT + 4),
            header,
            fill=(220, 220, 220),
            font=small,
            spacing=2,
        )
    for row, (label, tiles) in enumerate(rows):
        y = top + row * height
        draw.multiline_text(
            (8, y + 8), label, fill=(220, 220, 220), font=font, spacing=3
        )
        for col, image in enumerate(tiles):
            if image is not None:
                sheet.paste(image, (LABEL_WIDTH + col * width, y))
    for (row, col), text in notes.items():
        left, upper, right, lower = draw.multiline_textbbox((0, 0), text, font=small)
        x = LABEL_WIDTH + col * width + 4
        y = top + (row + 1) * height - (lower - upper) - 8
        draw.rectangle(
            (x - 2, y - 2 + upper, x + right - left + 2, y + lower + 2), fill=(0, 0, 0)
        )
        draw.multiline_text((x, y), text, fill=(255, 255, 255), font=small, spacing=2)
    return sheet


def adapter_label(step: int, steps: int, strength: float) -> str:
    names, weights = step_adapters(step, steps, strength)
    if not names:
        return "lora off"
    return "+".join(
        name if weight == strength else f"{name} {weight / strength:.2f}"
        for name, weight in zip(names, weights)
    )


@contextlib.contextmanager
def record_steps(scheduler, keep: set[int], frames: dict):
    had = "step" in vars(scheduler)
    original = scheduler.step

    def step(model_output, timestep, sample, *args, **kwargs):
        out = original(model_output, timestep, sample, *args, **kwargs)
        index = int((scheduler.timesteps - timestep).abs().argmin().item())
        if index in keep:
            sigma = float(scheduler.sigmas[index])
            x0 = out[1] if isinstance(out, tuple) else out.pred_original_sample
            frames[index] = (
                (sample.float() / (sigma**2 + 1.0) ** 0.5).half(),
                x0.detach().half(),
            )
        return out

    scheduler.step = step
    try:
        yield frames
    finally:
        if had:
            scheduler.step = original
        else:
            del scheduler.step


def shown_steps(steps: int, every: int) -> list[int]:
    return list(range(0, steps, max(1, every)))


def _prompts(args) -> list[tuple[int, str]]:
    if args.prompt:
        return list(enumerate(args.prompt))
    ids = [int(i) for i in args.prompt_ids.split(",") if i.strip()]
    return [(i, PROMPTS[i]) for i in ids]


def _sampling(args) -> dict:
    return dict(
        strength=args.strength,
        guidance=args.guidance,
        width=args.width,
        height=args.height,
        num_inference_steps=args.steps,
        alpha=args.alpha,
        sigma=args.sigma,
        cutover=args.cutover,
        sigma_cutover=args.sigma_cutover,
        offset=args.offset,
        gamma=args.gamma,
        latent_lf=args.latent_lf,
        cond_sigma=args.cond_sigma,
        cond_lo=args.cond_lo,
        cond_hi=args.cond_hi,
        pg_strength=args.pg_strength,
        pg_space=args.pg_space,
        tr_delta=args.tr_delta,
        tr_sites=args.tr_sites,
        eta=args.eta,
    )


def run_sample(args, out_dir: str) -> None:
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not arms or any(a not in ("lora", "base") for a in arms):
        raise ValueError(f"--arms takes lora and/or base, not {args.arms!r}")

    pipe = load_pipe(args.adapter_path)
    device = pipe.unet.device
    encoders = [pipe.text_encoder, pipe.text_encoder_2]
    tokenizers = [pipe.tokenizer, pipe.tokenizer_2]
    keep = set(shown_steps(args.steps, args.every))
    steps = sorted(keep)
    size = tile_size(args.width, args.height, args.tile)
    sampling = _sampling(args)

    pipe.scheduler.set_timesteps(args.steps)
    timesteps = [round(float(t)) for t in pipe.scheduler.timesteps]
    headers = [
        f"step {i}\nt {timesteps[i]}\n{adapter_label(i, args.steps, args.strength)}"
        for i in steps
    ] + ["final"]

    for index, prompt in _prompts(args):
        positive, pooled, negative, negative_pooled = encode_for_sampling(
            prompt, args.negative_prompt, encoders, tokenizers, device
        )
        seeds = [args.seed_base + index * 100 + s for s in range(args.seeds)]
        runs = {}
        for arm in arms:
            frames: dict = {}
            with record_steps(pipe.scheduler, keep, frames):
                finals = anchor_generate(
                    pipe,
                    positive,
                    pooled,
                    negative,
                    negative_pooled,
                    seeds=seeds,
                    use_lora=arm == "lora",
                    **sampling,
                )
            runs[arm] = (frames, finals)

        for row, seed in enumerate(seeds):
            sheet_rows: list[tuple[str, list]] = []
            for arm in arms:
                frames, finals = runs[arm]
                inputs = torch.stack([frames[i][0][row] for i in steps])
                x0 = torch.stack([frames[i][1][row] for i in steps])
                images = decode(pipe.vae, torch.cat([inputs, x0]), size)
                final = (
                    finals[row].convert("RGB").resize(size, Image.Resampling.LANCZOS)
                )
                sheet_rows.append((f"{arm}\ninput x_t", images[: len(steps)] + [None]))
                sheet_rows.append((f"{arm}\nx0", images[len(steps) :] + [final]))
            title = (
                f'"{prompt}"  seed {seed}  guidance {args.guidance}  strength '
                f"{args.strength}  {args.adapter_path}"
            )
            sheet = make_sheet(title, headers, sheet_rows, {}, size)
            path = os.path.join(out_dir, f"sample_p{index:02d}_s{seed}.jpg")
            sheet.save(path, quality=92)
            print(f"Wrote {path}")
        del runs
        torch.cuda.empty_cache()


def _image_item(args, pipe, device) -> dict:
    with Image.open(args.image) as opened:
        image = opened.copy()
    tensor, _, bucket, time_ids = prepare_sample(
        {"image": image, "text": args.caption}, "cpu"
    )
    if tensor is None:
        raise ValueError(
            f"{args.image} has an alpha channel, which training skips; "
            "convert it to RGB first"
        )
    with torch.no_grad():
        latents = (
            pipe.vae.encode(tensor.to(device)).latent_dist.mode()
            * pipe.vae.config.scaling_factor
        )
        text_emb, pooled, content, valid = encode_prompt(
            args.caption,
            [pipe.text_encoder, pipe.text_encoder_2],
            [pipe.tokenizer, pipe.tokenizer_2],
            device,
        )
    return {
        "latents": latents.cpu().half(),
        **compact_text(text_emb, content, valid),
        "pooled": pooled.cpu().half(),
        "time_ids": torch.tensor(time_ids, dtype=torch.float32),
        "bucket": bucket,
    }


def _items(args, pipe, device) -> list[tuple[str, dict]]:
    if args.image:
        if not args.caption:
            raise ValueError("--image needs --caption")
        name = os.path.splitext(os.path.basename(args.image))[0]
        return [(name, _image_item(args, pipe, device))]
    if not args.cache_file:
        raise ValueError(
            "train needs --cache_file with --rows, or --image with --caption"
        )
    cached = load_cache(args.cache_file, mmap=True)
    rows = [int(r) for r in args.rows.split(",") if r.strip()]
    if not rows:
        raise ValueError("--rows is empty")
    return [(f"row{r}", cached[r]) for r in rows]


def _predict(unet, x, t, text_emb, added, encoder_mask) -> torch.Tensor:
    n = x.shape[0]
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        return unet(
            x.to(torch.float16),
            t.expand(n),
            encoder_hidden_states=text_emb.expand(n, -1, -1),
            added_cond_kwargs={k: v.expand(n, -1) for k, v in added.items()},
            encoder_attention_mask=(
                None if encoder_mask is None else encoder_mask.expand(n, -1)
            ),
        ).sample.float()


def subject_split(mask: torch.Tensor) -> torch.Tensor:
    mask = mask.float()
    return (mask > mask.flatten().median()).float()


def _region_mean(values: torch.Tensor, weight: torch.Tensor) -> float:
    total = weight.sum()
    if total <= 0:
        return float("nan")
    return float((values * weight).sum() / total)


def region_errors(x0: torch.Tensor, clean: torch.Tensor, mask: torch.Tensor) -> dict:
    err = (x0.float() - clean.float()).pow(2).mean(1, keepdim=True)
    subject = subject_split(mask).view_as(err)
    return {
        "all": float(err.mean().sqrt()),
        "subj": _region_mean(err, subject) ** 0.5,
        "bg": _region_mean(err, 1.0 - subject) ** 0.5,
    }


def heat_row(clean: Image.Image, fields: list[torch.Tensor], centre: float):
    half = max(max(float((f - centre).abs().max()) for f in fields), 1e-3)
    return [heat(clean, f, centre, half) for f in fields], half


def run_train(args, cfg: argparse.Namespace, out_dir: str) -> None:
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not arms or any(a not in ("lora", "base") for a in arms):
        raise ValueError(f"--arms takes lora and/or base, not {args.arms!r}")
    if not 0.0 <= args.progress <= 1.0:
        raise ValueError(f"--progress must be in [0, 1], not {args.progress}")

    pipe = load_pipe(args.adapter_path)
    device = pipe.unet.device
    unet = pipe.unet
    scheduler = SpatiallyVaryingDDPMScheduler.from_config(pipe.scheduler.config)
    mask_builder = SubjectMaskBuilder(
        blur_sigma_start=cfg.mask_blur_sigma_start,
        blur_sigma_end=cfg.mask_blur_sigma_end,
        min_mask_value=cfg.mask_min_value,
        gain=cfg.mask_gain,
    )
    capture = CrossAttentionCapture(unet, gain=cfg.mask_gain)
    switch = AdapterSwitch(pipe)

    ramp = round(args.progress * (RAMP_STEPS - 1))
    alpha = blend_alpha(ramp, RAMP_STEPS)
    blur = mask_builder.blur_sigma_for_step(ramp, RAMP_STEPS)

    pipe.scheduler.set_timesteps(args.steps)
    timesteps = [round(float(t)) for t in pipe.scheduler.timesteps]
    steps = shown_steps(args.steps, args.every)
    x0_rows = [(arm, source) for arm in arms for source in ("train", "uniform")]

    for name, item in _items(args, pipe, device):
        latents = item["latents"].float().to(device)
        height, width = latents.shape[2] * 8, latents.shape[3] * 8
        size = tile_size(width, height, args.tile)
        text_emb, token_content, token_valid = stack_text([item], device)
        pooled, time_ids = stack_added_cond([item], device)
        text_emb, encoder_mask, token_content = pack_text(
            text_emb, token_valid, token_content
        )
        added = {"text_embeds": pooled, "time_ids": time_ids}

        torch.manual_seed(args.seed)
        noise = lowfreq_noise(latents, cfg.noise_lf_strength)

        inputs, masks, scales, records = [], [], [], []
        x0s: dict = {key: [] for key in x0_rows}
        for i in tqdm(steps, desc=name):
            t = torch.tensor([timesteps[i]], device=device, dtype=torch.long)
            switch.apply([], [])
            noised = mask_and_noise(
                unet,
                contextlib.nullcontext,
                capture,
                scheduler,
                mask_builder,
                latents,
                noise,
                t,
                text_emb,
                added,
                encoder_mask,
                token_content,
                alpha,
                blur,
                cfg,
            )
            pair = torch.cat([noised.noisy_latents, noised.uniform_noisy])
            predicted = {}
            for arm in arms:
                if arm == "lora":
                    switch.apply(*step_adapters(i, args.steps, args.strength))
                    eps = _predict(unet, pair, t, text_emb, added, encoder_mask)
                    x0 = scheduler.predict_x0(pair.float(), eps, t.expand(2))
                    predicted[(arm, "train")] = x0[:1]
                    predicted[(arm, "uniform")] = x0[1:]
                else:
                    switch.apply([], [])
                    eps = _predict(
                        unet, noised.noisy_latents, t, text_emb, added, encoder_mask
                    )
                    predicted[(arm, "train")] = scheduler.predict_x0(
                        noised.noisy_latents.float(), eps, t
                    )
                    predicted[(arm, "uniform")] = noised.base_x0

            mask = noised.mask.float()
            scale = noised.noise_scale.float()
            subject = subject_split(mask)
            records.append(
                {
                    "step": i,
                    "t": timesteps[i],
                    "discrepancy_blended": bool(timesteps[i] < DISCREPANCY_MAX_T),
                    "mask_mean": float(mask.mean()),
                    "mask_std": float(mask.std()),
                    "scale_min": float(scale.min()),
                    "scale_max": float(scale.max()),
                    "scale_subj": _region_mean(scale, subject),
                    "scale_bg": _region_mean(scale, 1.0 - subject),
                    "finite": all(bool(ok) for ok in noised.finite.values()),
                    "x0_rmse": {
                        f"{arm}_{source}": region_errors(
                            predicted[(arm, source)], latents, mask
                        )
                        for arm, source in x0_rows
                    },
                }
            )
            inputs.append(noised.noisy_latents.half().cpu())
            masks.append(mask.cpu())
            scales.append(scale.cpu())
            for key in x0_rows:
                x0s[key].append(predicted[key].half().cpu())
            del noised, predicted, pair
        switch.apply([], [])

        frames = torch.cat(
            [latents.half().cpu(), *inputs, *(torch.cat(x0s[k]) for k in x0_rows)]
        )
        images = decode(pipe.vae, frames, size)
        clean, images = images[0], images[1:]
        count = len(steps)
        input_tiles = images[:count]
        x0_tiles = {
            key: images[count * (n + 1) : count * (n + 2)]
            for n, key in enumerate(x0_rows)
        }

        mask_tiles, mask_half = heat_row(clean, masks, 0.5)
        scale_tiles, scale_half = heat_row(clean, scales, 1.0)
        rows = [
            ("input x_t\n(train)", input_tiles + [clean]),
            (f"mask\n0.5 +-{mask_half:.3f}\nred = specified", mask_tiles + [None]),
            (f"noise scale\n1 +-{scale_half:.3f}\nred = noisier", scale_tiles + [None]),
        ]
        rows += [
            (f"{arm} x0\n{source} input", x0_tiles[(arm, source)] + [clean])
            for arm, source in x0_rows
        ]
        notes: dict[tuple[int, int], str] = {}
        for col, record in enumerate(records):
            notes[(1, col)] = (
                f"mean {record['mask_mean']:.2f} sd {record['mask_std']:.2f}"
                + ("\n+discrepancy" if record["discrepancy_blended"] else "")
            )
            notes[(2, col)] = (
                f"{record['scale_min']:.2f}-{record['scale_max']:.2f}\n"
                f"subj {record['scale_subj']:.2f} bg {record['scale_bg']:.2f}"
            )
            for n, (arm, source) in enumerate(x0_rows):
                err = record["x0_rmse"][f"{arm}_{source}"]
                notes[(3 + n, col)] = f"subj {err['subj']:.2f}\nbg {err['bg']:.2f}"

        headers = [
            f"step {r['step']}\nt {r['t']}\n{adapter_label(r['step'], args.steps, args.strength)}"
            for r in records
        ] + ["clean"]
        title = (
            f"{name}  {args.adapter_path}  progress {args.progress}  "
            f"bg_boost {cfg.noise_bg_boost}  mask_gain {cfg.mask_gain}  "
            f"blend {alpha:.2f}  blur {blur:.1f}  seed {args.seed}  "
            f"x0 notes: latent RMSE vs clean, subj/bg split at the mask's median"
        )
        sheet = make_sheet(title, headers, rows, notes, size)
        path = os.path.join(out_dir, f"train_{name}.jpg")
        sheet.save(path, quality=92)
        with open(
            os.path.join(out_dir, f"train_{name}.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(
                {
                    "name": name,
                    "adapter_path": args.adapter_path,
                    "progress": args.progress,
                    "blend_alpha": alpha,
                    "blur_sigma": blur,
                    "seed": args.seed,
                    "strength": args.strength,
                    "noise_bg_boost": cfg.noise_bg_boost,
                    "noise_t_ramp": cfg.noise_t_ramp,
                    "noise_lf_strength": cfg.noise_lf_strength,
                    "mask_gain": cfg.mask_gain,
                    "loss_bg_weight": cfg.loss_bg_weight,
                    "steps": records,
                },
                f,
                indent=1,
            )
        print(f"Wrote {path}")
        torch.cuda.empty_cache()


def run_browse(args, out_dir: str) -> None:
    cached = load_cache(args.cache_file, mmap=True)
    if args.random:
        rows = sorted(random.Random(args.seed).sample(range(len(cached)), args.count))
    else:
        rows = list(range(args.start, min(len(cached), args.start + args.count)))
    vae = load_vae()
    box = args.tile
    cols = max(1, args.cols)
    sheet = Image.new(
        "RGB", (cols * box, ((len(rows) + cols - 1) // cols) * box), (24, 24, 24)
    )
    draw = ImageDraw.Draw(sheet)
    font = _font(14)
    for n, row in enumerate(tqdm(rows, desc="decode")):
        latents = cached[row]["latents"]
        height, width = latents.shape[2], latents.shape[3]
        fit = (
            (box, round(box * height / width))
            if width >= height
            else (
                round(box * width / height),
                box,
            )
        )
        image = decode(vae, latents, fit)[0]
        x, y = (n % cols) * box, (n // cols) * box
        sheet.paste(image, (x + (box - fit[0]) // 2, y + (box - fit[1]) // 2))
        draw.rectangle((x, y, x + 52, y + 18), fill=(0, 0, 0))
        draw.text((x + 3, y + 2), str(row), fill=(255, 255, 255), font=font)
    name = os.path.splitext(os.path.basename(args.cache_file))[0]
    path = os.path.join(out_dir, f"browse_{name}_{rows[0]}-{rows[-1]}.jpg")
    sheet.save(path, quality=92)
    print(f"Wrote {path} ({len(rows)} of {len(cached)} rows)")


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output_dir", type=str, default=default_output_dir())
    parser.add_argument("--tile", type=int, default=256)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    modes = parser.add_subparsers(dest="mode", required=True)

    sample = modes.add_parser("sample", allow_abbrev=False)
    _common(sample)
    sample.add_argument("--adapter_path", type=str, default=ADAPTER_BASE_PATH)
    sample.add_argument("--arms", type=str, default="lora,base")
    sample.add_argument("--prompt", action="append", default=[])
    sample.add_argument("--prompt_ids", type=str, default="0")
    sample.add_argument("--seeds", type=int, default=2)
    sample.add_argument("--seed_base", type=int, default=1000)
    sample.add_argument("--every", type=int, default=2)
    sample.add_argument("--steps", type=int, default=NUM_INFERENCE_STEPS)
    sample.add_argument("--guidance", type=float, default=7.0)
    sample.add_argument("--strength", type=float, default=0.8)
    sample.add_argument("--width", type=int, default=832)
    sample.add_argument("--height", type=int, default=1216)
    sample.add_argument("--alpha", type=float, default=0.4)
    sample.add_argument("--sigma", type=float, default=0.2)
    sample.add_argument("--cutover", type=float, default=0.8)
    sample.add_argument("--sigma_cutover", type=float, default=0.8)
    sample.add_argument("--offset", type=float, default=0.0)
    sample.add_argument("--gamma", type=float, default=1.0)
    sample.add_argument("--latent_lf", type=float, default=1.0)
    sample.add_argument("--cond_sigma", type=float, default=0.0)
    sample.add_argument("--cond_lo", type=float, default=COND_LO)
    sample.add_argument("--cond_hi", type=float, default=COND_HI)
    sample.add_argument("--pg_strength", type=float, default=0.0)
    sample.add_argument("--pg_space", choices=PG_SPACES, default="latent")
    sample.add_argument("--tr_delta", type=float, default=0.0)
    sample.add_argument("--tr_sites", choices=list(TR_SITES), default="all")
    sample.add_argument("--eta", type=float, default=0.0)
    sample.add_argument("--negative_prompt", type=str, default=NEGATIVE_PROMPT)

    train = modes.add_parser("train", allow_abbrev=False)
    _common(train)
    train.add_argument("--adapter_path", type=str, default=ADAPTER_BASE_PATH)
    train.add_argument("--arms", type=str, default="lora,base")
    train.add_argument("--cache_file", type=str, default="")
    train.add_argument("--rows", type=str, default="0")
    train.add_argument("--image", type=str, default="")
    train.add_argument("--caption", type=str, default="")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--every", type=int, default=2)
    train.add_argument("--steps", type=int, default=NUM_INFERENCE_STEPS)
    train.add_argument("--strength", type=float, default=1.0)
    train.add_argument("--progress", type=float, default=1.0)

    browse = modes.add_parser("browse", allow_abbrev=False)
    _common(browse)
    browse.add_argument("--cache_file", type=str, required=True)
    browse.add_argument("--start", type=int, default=0)
    browse.add_argument("--count", type=int, default=48)
    browse.add_argument("--random", type=int, default=0)
    browse.add_argument("--seed", type=int, default=0)
    browse.add_argument("--cols", type=int, default=8)
    browse.set_defaults(tile=192)
    return parser


def main():
    parser = _parser()
    args, extra = parser.parse_known_args()
    if extra and args.mode != "train":
        parser.error(f"unrecognized arguments: {' '.join(extra)}")

    out_dir = os.path.join(args.output_dir, "timeline")
    os.makedirs(out_dir, exist_ok=True)

    if args.mode == "browse":
        run_browse(args, out_dir)
    elif args.mode == "sample":
        run_sample(args, out_dir)
    else:
        run_train(args, get_config(extra), out_dir)


if __name__ == "__main__":
    main()
