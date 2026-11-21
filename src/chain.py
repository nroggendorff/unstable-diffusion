import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch
from safetensors.torch import save_file

from .io import LORA_PREFIX
from .model import predict_velocity
from .sampler import ALL_SEGMENTS, active_adapters, step_adapter_weights


class _NormalizeGrad(torch.autograd.Function):
    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(ctx, x, target_rms):
        ctx.target_rms = target_rms
        return x

    @staticmethod
    # pyrefly: ignore [bad-override]
    def backward(ctx, grad):
        rms = grad.float().pow(2).flatten(1).mean(1).sqrt().view(-1, 1, 1, 1)
        scale = torch.where(rms > 0, ctx.target_rms / rms, torch.ones_like(rms))
        return grad * scale.to(grad.dtype), None


def normalize_grad(x: torch.Tensor, target_rms: float) -> torch.Tensor:
    if target_rms <= 0.0:
        return x
    return _NormalizeGrad.apply(x, target_rms)


_UNKNOWN = object()


@dataclass
class Teacher:
    adapters: Sequence[str]
    use_lora: bool
    anchor_at: Callable
    raw_guidance: Callable
    losses: list = field(default_factory=list)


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


def sample_grad_window(rng, trainable_steps: int, window: int) -> set[int]:
    if window <= 0 or window >= trainable_steps:
        return set(range(trainable_steps))
    start = rng.randrange(1 - window, trainable_steps)
    return set(range(max(0, start), min(trainable_steps, start + window)))


def lora_parameters(unet, segments=ALL_SEGMENTS):
    params = []
    for name, param in unet.named_parameters():
        if "lora_" in name and any(f".{seg}.weight" in name for seg in segments):
            param.data = param.data.float()
            param.requires_grad_(True)
            params.append(param)
    return params


def save_chain_lora(unet, path: str, segment: str) -> int:
    out = {}
    for name, param in unet.named_parameters():
        for kind in ("lora_A", "lora_B"):
            suffix = f".{kind}.{segment}.weight"
            if name.endswith(suffix):
                key = LORA_PREFIX + name[: -len(suffix)] + f".{kind}.weight"
                out[key] = param.detach().float().cpu().contiguous()

    os.makedirs(path, exist_ok=True)
    save_file(out, os.path.join(path, f"{segment}.safetensors"))
    return len(out)


def _velocity(
    pipe,
    x,
    timestep,
    embeds,
    guidance,
    weights,
    use_lora,
    use_ckpt,
    adapters=ALL_SEGMENTS,
    switch: AdapterSwitch | None = None,
) -> torch.Tensor:
    if switch is None:
        switch = AdapterSwitch(pipe)

    def run(sample, prompt_embeds):
        names, scales = active_adapters(adapters, weights) if use_lora else ([], [])
        switch.apply(names, scales)

        out = predict_velocity(
            pipe.transformer, torch.cat([sample, sample]), timestep, prompt_embeds
        )
        uncond, cond = out.float().chunk(2)
        return uncond + guidance * (cond - uncond)

    if use_ckpt:
        # pyrefly: ignore [bad-return]
        return torch.utils.checkpoint.checkpoint(run, x, embeds, use_reentrant=False)
    return run(x, embeds)


def rollout_chain(
    pipe,
    sigmas: torch.Tensor,
    latents: torch.Tensor,
    positive: torch.Tensor,
    anchor_at,
    raw_guidance,
    strength: float,
    use_lora: bool,
    grad_steps: set,
    grad_target_rms: float,
    adapters=ALL_SEGMENTS,
    timestep_at=None,
    teacher: Teacher | None = None,
) -> torch.Tensor:
    steps = sigmas.shape[0] - 1
    x = latents.float()
    sigma_values = sigmas.tolist()
    switch = AdapterSwitch(pipe)

    for index in range(steps):
        needs_grad = use_lora and index in grad_steps
        weights = step_adapter_weights(index, steps, strength)
        embeds = torch.cat([anchor_at(index), positive])

        delta = sigma_values[index + 1] - sigma_values[index]
        timestep = sigmas[index] if timestep_at is None else timestep_at(index)

        carries = needs_grad or (x.requires_grad and torch.is_grad_enabled())

        with torch.set_grad_enabled(needs_grad):
            x_in = normalize_grad(x, grad_target_rms) if needs_grad else x
            velocity = _velocity(
                pipe,
                x_in,
                timestep,
                embeds,
                raw_guidance(index),
                weights,
                use_lora,
                needs_grad,
                adapters,
                switch,
            )

        if teacher is not None and needs_grad:
            with torch.no_grad():
                target = _velocity(
                    pipe,
                    x.detach(),
                    timestep,
                    torch.cat([teacher.anchor_at(index), positive]),
                    teacher.raw_guidance(index),
                    weights,
                    teacher.use_lora,
                    False,
                    teacher.adapters,
                    switch,
                )
            teacher.losses.append((velocity - target).pow(2).flatten(1).mean(1))

        with torch.set_grad_enabled(carries):
            x_next = x_in + velocity * delta

        x = x_next if carries else x_next.detach()

    switch.forget()
    return x
