import argparse
import json
import math
import os
import time

import torch

from .config import default_output_dir
from .encoding import encode_for_sampling
from .eval import PROMPTS, mean_se
from .inference import ADAPTER_BASE_PATH, load_pipe
from .model import NUM_INFERENCE_STEPS
from .sampler import (
    ALL_SEGMENTS,
    COND_HI,
    COND_LO,
    NEGATIVE_PROMPT,
    adapter_weights,
    anchor_generate,
    lie_about_noise,
)

SEED_STRIDE = 100
TOP_EIGS = 8
GRAM_CHUNK_BYTES = 256 << 20
ARMS = ("lora", "base")
_UNPAIRED_ARGS = ("adapter_path", "output_dir", "out", "compare", "arms", "budget_gb")


class _Stop(Exception):
    pass


def hook_points(unet) -> list[tuple[str, torch.nn.Module]]:
    points: list[tuple[str, torch.nn.Module]] = [("conv_in", unet.conv_in)]
    for i, block in enumerate(unet.down_blocks):
        attentions = getattr(block, "attentions", None)
        for j, resnet in enumerate(block.resnets):
            points.append((f"down{i}.res{j}", resnet))
            if attentions is not None:
                points.append((f"down{i}.attn{j}", attentions[j]))
        if block.downsamplers is not None:
            points.append((f"down{i}.downsample", block.downsamplers[0]))
    mid = unet.mid_block
    points.append(("mid.res0", mid.resnets[0]))
    for j, attention in enumerate(getattr(mid, "attentions", None) or []):
        points.append((f"mid.attn{j}", attention))
        points.append((f"mid.res{j + 1}", mid.resnets[j + 1]))
    for i, block in enumerate(unet.up_blocks):
        attentions = getattr(block, "attentions", None)
        for j, resnet in enumerate(block.resnets):
            points.append((f"up{i}.res{j}", resnet))
            if attentions is not None:
                points.append((f"up{i}.attn{j}", attentions[j]))
        if block.upsamplers is not None:
            points.append((f"up{i}.upsample", block.upsamplers[0]))
    points.append(("conv_out", unet.conv_out))
    return points


def block_output(out) -> torch.Tensor:
    if isinstance(out, tuple):
        return out[0]
    if isinstance(out, torch.Tensor):
        return out
    return out.sample


def centred_gram(x: torch.Tensor, chunk_bytes: int = GRAM_CHUNK_BYTES) -> torch.Tensor:
    n, d = x.shape
    chunk = max(1, chunk_bytes // (8 * n))
    gram = torch.zeros(n, n, dtype=torch.float64, device=x.device)
    for start in range(0, d, chunk):
        block = x[:, start : start + chunk].double()
        block = block - block.mean(0, keepdim=True)
        gram += block @ block.T
        del block
    return gram


def block_stats(gram: torch.Tensor, d: int) -> dict:
    n = gram.shape[0]
    eigs = torch.linalg.eigvalsh(gram.cpu()).clamp_min(0.0).flip(0) / n
    tv = float(eigs.sum())
    square = float(eigs.pow(2).sum())
    pr = tv * tv / square if square > 0.0 else 0.0
    return {
        "d": d,
        "tv": tv,
        "pr": pr,
        "conc": tv / pr if pr > 0.0 else 0.0,
        "pc1_share": float(eigs[0]) / tv if tv > 0.0 else 0.0,
        "top_eigs": [float(v) for v in eigs[:TOP_EIGS]],
    }


def plan_groups(
    dims: list[tuple[str, int]], n: int, element_bytes: int, budget_bytes: float
) -> list[list[tuple[str, int]]]:
    groups: list[list[tuple[str, int]]] = []
    current: list[tuple[str, int]] = []
    used = 0
    for name, d in dims:
        need = n * d * element_bytes
        if current and used + need > budget_bytes:
            groups.append(current)
            current, used = [], 0
        current.append((name, d))
        used += need
    if current:
        groups.append(current)
    return groups


def step_adapter_weights(
    step: int, num_inference_steps: int, strength: float
) -> list[float]:
    if step > 0 and step == num_inference_steps - 1:
        return [0.0, 0.0, 0.0]
    return adapter_weights(step, strength)


def _cond_half(value, batch: int):
    if isinstance(value, dict):
        return {k: _cond_half(v, batch) for k, v in value.items()}
    if not torch.is_tensor(value):
        return value
    if value.dim() > 0 and value.shape[0] == 2 * batch:
        return value[batch:].clone()
    return value.clone()


def capture_unet_inputs(
    unet, steps: list[int], batch: int, generate
) -> dict[int, dict]:
    wanted = set(steps)
    last = max(steps)
    captured: dict[int, dict] = {}
    calls = [0]

    def before(module, args, kwargs):  # noqa: ARG001
        if calls[0] in wanted:
            captured[calls[0]] = {
                "args": tuple(_cond_half(a, batch) for a in args),
                "kwargs": {k: _cond_half(v, batch) for k, v in kwargs.items()},
            }

    def after(module, args, kwargs, out):  # noqa: ARG001
        step = calls[0]
        calls[0] += 1
        if step in wanted:
            captured[step]["output"] = _cond_half(block_output(out), batch)
        if step == last:
            raise _Stop

    handles = [
        unet.register_forward_pre_hook(before, with_kwargs=True),
        unet.register_forward_hook(after, with_kwargs=True),
    ]
    try:
        generate()
    except _Stop:
        pass
    finally:
        for handle in handles:
            handle.remove()
    missing = sorted(wanted - set(captured))
    if missing:
        raise RuntimeError(f"the sampler never reached steps {missing}")
    return captured


def _forward(unet, inputs: dict):
    return unet(*inputs["args"], **inputs["kwargs"])


def _dims(unet, points, inputs: dict):
    order: list[tuple[str, int, torch.dtype]] = []

    def record(name):
        def hook(module, args, out):  # noqa: ARG001
            h = block_output(out)
            order.append((name, h[0].numel(), h.dtype))

        return hook

    handles = [m.register_forward_hook(record(name)) for name, m in points]
    try:
        output = block_output(_forward(unet, inputs))
    finally:
        for handle in handles:
            handle.remove()
    first: dict[str, int] = {}
    for name, d, _ in order:
        first.setdefault(name, d)
    missing = [name for name, _ in points if name not in first]
    if missing:
        raise RuntimeError(f"hooks that never fired: {missing}")
    return list(first.items()), order[0][2], output


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    diff = (actual.float() - expected.float()).norm()
    return float(diff / expected.float().norm().clamp_min(1e-12))


@torch.no_grad()
def block_profile(
    unet, batches: list[dict], points, budget_bytes: float
) -> tuple[dict[str, dict], float]:
    dims, dtype, output = _dims(unet, points, batches[0])
    error = relative_error(output, batches[0]["output"])
    del output
    sizes = [int(b["args"][0].shape[0]) for b in batches]
    offsets = [sum(sizes[:i]) for i in range(len(sizes))]
    n = sum(sizes)
    element_bytes = torch.empty((), dtype=dtype).element_size()
    modules = dict(points)
    stats: dict[str, dict] = {}

    for group in plan_groups(dims, n, element_bytes, budget_bytes):
        device = batches[0]["args"][0].device
        staged = {
            name: torch.empty(n, d, dtype=dtype, device=device) for name, d in group
        }
        last = group[-1][0]
        cursor = [0]
        fired: set[str] = set()

        def stage(name):
            def hook(module, args, out):  # noqa: ARG001
                if name in fired:
                    return
                fired.add(name)
                h = block_output(out)
                rows = h.shape[0]
                staged[name][cursor[0] : cursor[0] + rows].copy_(h.reshape(rows, -1))
                if name == last:
                    raise _Stop

            return hook

        handles = [
            modules[name].register_forward_hook(stage(name)) for name, _ in group
        ]
        try:
            for offset, inputs in zip(offsets, batches):
                cursor[0] = offset
                fired.clear()
                try:
                    _forward(unet, inputs)
                except _Stop:
                    pass
        finally:
            for handle in handles:
                handle.remove()
        for name, d in group:
            gram = centred_gram(staged.pop(name))
            stats[name] = block_stats(gram, d)
            del gram
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {name: stats[name] for name, _ in dims}, error


def probe_prompt(pipe, encoded, seeds: list[int], args, use_lora: bool) -> dict:
    positive, positive_pooled, negative, negative_pooled = encoded
    at = sorted(set(args.at))
    captured = []
    for start in range(0, len(seeds), args.batch):
        chunk = seeds[start : start + args.batch]

        def generate(chunk=chunk):
            anchor_generate(
                pipe,
                positive,
                positive_pooled,
                negative,
                negative_pooled,
                seeds=chunk,
                use_lora=use_lora,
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
            )

        captured.append(capture_unet_inputs(pipe.unet, at, len(chunk), generate))

    points = hook_points(pipe.unet)
    result: dict[str, dict] = {}
    try:
        for step in at:
            if use_lora:
                pipe.enable_lora()
                pipe.set_adapters(
                    ALL_SEGMENTS,
                    step_adapter_weights(step, args.steps, args.strength),
                )
            else:
                pipe.disable_lora()
            with lie_about_noise(pipe, args.offset, args.gamma):
                stats, error = block_profile(
                    pipe.unet,
                    [c[step] for c in captured],
                    points,
                    args.budget_gb * (1 << 30),
                )
            result[str(step)] = {
                "blocks": stats,
                "replay_error": error,
                "timestep": float(captured[0][step]["args"][1]),
            }
    finally:
        pipe.disable_lora()
        del captured
        torch.cuda.empty_cache()
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter_path", type=str, default=ADAPTER_BASE_PATH)
    parser.add_argument("--output_dir", type=str, default=default_output_dir())
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--at", type=str, default="0")
    parser.add_argument("--arms", type=str, default="lora,base")
    parser.add_argument("--budget_gb", type=float, default=3.0)
    parser.add_argument("--prompt_limit", type=int, default=8)
    parser.add_argument("--seed_base", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=NUM_INFERENCE_STEPS)
    parser.add_argument("--guidance", type=float, default=7.0)
    parser.add_argument("--strength", type=float, default=0.8)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=1216)
    parser.add_argument("--alpha", type=float, default=0.4)
    parser.add_argument("--sigma", type=float, default=0.2)
    parser.add_argument("--cutover", type=float, default=0.8)
    parser.add_argument("--sigma_cutover", type=float, default=0.8)
    parser.add_argument("--offset", type=float, default=0.0)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--latent_lf", type=float, default=1.0)
    parser.add_argument("--cond_sigma", type=float, default=0.0)
    parser.add_argument("--cond_lo", type=float, default=COND_LO)
    parser.add_argument("--cond_hi", type=float, default=COND_HI)
    parser.add_argument("--negative_prompt", type=str, default=NEGATIVE_PROMPT)
    parser.add_argument(
        "--compare", nargs=2, metavar=("BASELINE", "CANDIDATE"), default=None
    )
    return parser


def _probe_path(path: str) -> str:
    return path if path.endswith(".json") else os.path.join(path, "probe", "probe.json")


def paired_ratios(
    candidate: list[dict], baseline: list[dict], key: str
) -> dict[str, tuple[float, float]]:
    out = {}
    for name in baseline[0]:
        logs = torch.tensor(
            [
                math.log(max(c[name][key], 1e-300) / max(b[name][key], 1e-300))
                for c, b in zip(candidate, baseline)
            ],
            dtype=torch.float64,
        )
        out[name] = mean_se(logs)
    return out


def _ratio(row: tuple[float, float]) -> str:
    mean, se = row
    t = mean / se if se > 0 else float("nan")
    return f"{math.exp(mean):6.3f}x (t {t:+5.1f})"


def print_table(
    title: str, candidate: list[dict], baseline: list[dict], n: int
) -> dict[str, dict]:
    tv = paired_ratios(candidate, baseline, "tv")
    pr = paired_ratios(candidate, baseline, "pr")
    conc = paired_ratios(candidate, baseline, "conc")
    print(f"\n{title}: {len(baseline)} prompts, N={n} (PR cap {n - 1})")
    print(
        f"  {'block':16s} {'D':>7s} {'PR base':>8s} {'PR cand':>8s} "
        f"{'TV ratio':>17s} {'PR ratio':>17s} {'conc ratio':>17s}"
    )
    rows = {}
    for name in baseline[0]:
        d = baseline[0][name]["d"]
        pr_base = sum(b[name]["pr"] for b in baseline) / len(baseline)
        pr_cand = sum(c[name]["pr"] for c in candidate) / len(candidate)
        print(
            f"  {name:16s} {d / 1e6:6.2f}M {pr_base:8.2f} {pr_cand:8.2f} "
            f"{_ratio(tv[name]):>17s} {_ratio(pr[name]):>17s} {_ratio(conc[name]):>17s}"
        )
        rows[name] = {
            "pr_base": pr_base,
            "pr_candidate": pr_cand,
            "log_tv_ratio": dict(zip(("delta", "se"), tv[name])),
            "log_pr_ratio": dict(zip(("delta", "se"), pr[name])),
            "log_conc_ratio": dict(zip(("delta", "se"), conc[name])),
        }
    lowest = min(pr, key=lambda name: pr[name][0])
    print(f"  lowest PR ratio: {lowest} {_ratio(pr[lowest])}")
    return rows


def _per_prompt(record: dict, arm: str, step: str) -> list[dict]:
    return [prompt[step]["blocks"] for prompt in record["arms"][arm]]


def load_arm(path: str) -> tuple[dict, str]:
    arm = "lora"
    for name in ARMS:
        if path.endswith(f"@{name}"):
            path, arm = path[: -len(name) - 1], name
    with open(_probe_path(path), encoding="utf-8") as f:
        record = json.load(f)
    if arm not in record["arms"]:
        raise ValueError(f"{path} has no {arm} arm (it has {sorted(record['arms'])})")
    return record, arm


def compare(baseline_path: str, candidate_path: str) -> None:
    baseline, baseline_arm = load_arm(baseline_path)
    candidate, candidate_arm = load_arm(candidate_path)
    for key in ("prompts", "seed_list"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Cannot pair: the two probes differ in {key}")
    differing = sorted(
        k
        for k in set(baseline["args"]) | set(candidate["args"])
        if k not in _UNPAIRED_ARGS + ("strength",)
        and baseline["args"].get(k) != candidate["args"].get(k)
    )
    if differing:
        print(
            "Settings that differ:",
            ", ".join(
                f"{k} {baseline['args'].get(k)} -> {candidate['args'].get(k)}"
                for k in differing
            ),
        )
    shared = set(baseline["arms"][baseline_arm][0]) & set(
        candidate["arms"][candidate_arm][0]
    )
    for step in [str(s) for s in sorted(int(s) for s in shared)]:
        if "base" in baseline["arms"] and "base" in candidate["arms"]:
            gap = max(
                abs(c[name]["pr"] - b[name]["pr"]) / max(b[name]["pr"], 1e-12)
                for c, b in zip(
                    _per_prompt(candidate, "base", step),
                    _per_prompt(baseline, "base", step),
                )
                for name in b
            )
            print(f"step {step}: base arms agree to {gap:.2e} in PR")
        print_table(
            f"step {step}: {candidate_path} vs {baseline_path}",
            _per_prompt(candidate, candidate_arm, step),
            _per_prompt(baseline, baseline_arm, step),
            baseline["args"]["n"],
        )


def main():
    args = _parser().parse_args()
    if args.compare:
        compare(*args.compare)
        return
    if args.n < 2 or args.n > SEED_STRIDE:
        raise ValueError(f"--n must be between 2 and {SEED_STRIDE}")
    args.at = sorted({int(s) for s in args.at.split(",")})
    if args.at[0] < 0 or args.at[-1] >= args.steps:
        raise ValueError(f"--at steps must lie in 0..{args.steps - 1}")
    arms = [a for a in args.arms.split(",") if a]
    if not arms or any(a not in ARMS for a in arms):
        raise ValueError(f"--arms must name some of {ARMS}")
    out_path = args.out or _probe_path(args.output_dir)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    prompts = PROMPTS[: args.prompt_limit] if args.prompt_limit > 0 else PROMPTS
    seed_list = [
        [args.seed_base + index * SEED_STRIDE + s for s in range(args.n)]
        for index in range(len(prompts))
    ]

    print("Loading pipeline...")
    pipe = load_pipe(args.adapter_path)
    pipe.set_progress_bar_config(disable=True)
    device = pipe.unet.device
    encoders = [pipe.text_encoder, pipe.text_encoder_2]
    tokenizers = [pipe.tokenizer, pipe.tokenizer_2]
    encoded = {
        prompt: encode_for_sampling(
            prompt, args.negative_prompt, encoders, tokenizers, device
        )
        for prompt in prompts
    }

    record: dict = {
        "args": {**vars(args), "arms": arms},
        "prompts": list(prompts),
        "seed_list": seed_list,
        "arms": {arm: [] for arm in arms},
    }
    for arm in arms:
        for index, prompt in enumerate(prompts):
            started = time.time()
            result = probe_prompt(
                pipe, encoded[prompt], seed_list[index], args, arm == "lora"
            )
            record["arms"][arm].append(result)
            worst = max(r["replay_error"] for r in result.values())
            print(
                f"{arm} {index + 1}/{len(prompts)} '{prompt}': "
                f"{time.time() - started:.0f} s, replay error {worst:.1e}",
                flush=True,
            )
            if worst > 1e-2:
                print(
                    f"WARNING: {arm} replay of '{prompt}' differs from the sampler's "
                    f"own UNet call by {worst:.2e} (relative)"
                )
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=1)

    errors = [
        r["replay_error"]
        for arm in arms
        for prompt in record["arms"][arm]
        for r in prompt.values()
    ]
    print(f"\nreplay vs sampler UNet output: max relative error {max(errors):.2e}")
    if "lora" in arms and "base" in arms:
        record["lora_vs_base"] = {
            str(step): print_table(
                f"step {step} (t={record['arms']['base'][0][str(step)]['timestep']:.0f}), "
                "lora vs base",
                _per_prompt(record, "lora", str(step)),
                _per_prompt(record, "base", str(step)),
                args.n,
            )
            for step in args.at
        }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1)
    print(f"\nWrote {out_path}")
    print(
        "PR (participation ratio) is the effective number of directions the seeds' "
        "activations vary along; TV is how much they vary. Same TV with lower PR is "
        "the ReDiverse collapse: several seeds committed to the same few directions."
    )


if __name__ == "__main__":
    main()
