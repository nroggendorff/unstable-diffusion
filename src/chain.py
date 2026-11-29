import os
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch
from safetensors.torch import save_file

from .sampler import (
    ALL_SEGMENTS,
    PG_HI,
    PG_LO,
    TR_LO,
    TR_SALT,
    TR_THETA,
    adapter_weights,
    early_weight,
    pg_eps,
    progress,
    token_push,
)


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


def active_adapters(adapters, weights) -> tuple[list[str], list[float]]:
    pairs = [(name, weight) for name, weight in zip(adapters, weights) if weight != 0.0]
    return [name for name, _ in pairs], [weight for _, weight in pairs]


_UNKNOWN = object()


@dataclass
class Teacher:
    adapters: Sequence[str]
    use_lora: bool
    anchor_at: Callable
    raw_guidance: Callable
    losses: list = field(default_factory=list)


@dataclass
class ChainGuide:
    strength: float
    space: str
    embed: Callable
    lo: float = PG_LO
    hi: float = PG_HI


class RepelSlot:
    def __init__(self):
        self.current: "ChainRepel | None" = None
        self.handles: list = []


_REPEL_SLOTS: "weakref.WeakKeyDictionary[torch.nn.Module, RepelSlot]" = (
    weakref.WeakKeyDictionary()
)


def _dispatch(slot: RepelSlot, layer: int):
    @torch.compiler.disable
    def hook(_module, _args, output):  # noqa: ARG001
        repel = slot.current
        return None if repel is None else repel.push(layer, output)

    return hook


def install_repel(unet) -> RepelSlot:
    slot = _REPEL_SLOTS.get(unet)
    if slot is None:
        slot = RepelSlot()
        layers = [m for n, m in unet.named_modules() if n.endswith(".attn1")]
        slot.handles = [
            module.register_forward_hook(_dispatch(slot, layer))
            for layer, module in enumerate(layers)
        ]
        _REPEL_SLOTS[unet] = slot
    return slot


class ChainRepel:
    def __init__(
        self,
        unet,
        batch: int,
        seed: int,
        steps: int,
        delta: float,
        theta: float = TR_THETA,
        lo: float = TR_LO,
    ):
        if delta >= 90.0:
            raise ValueError(f"token repel delta must be under 90 degrees, not {delta}")
        self.unet = unet
        self.batch = batch
        self.seed = TR_SALT ^ seed
        self.steps = steps
        self.delta = delta
        self.theta = theta
        self.lo = lo
        self.step: int | None = None
        self.slot: RepelSlot | None = None
        self.generator: torch.Generator | None = None

    @property
    def active(self) -> bool:
        return self.delta > 0.0 and self.batch >= 2

    def at(self, step: int):
        self.step = step

    def layer_seed(self, step: int, layer: int) -> int:
        return (self.seed * 131 + step) * 257 + layer

    def __enter__(self):
        if not self.active:
            return self
        slot = install_repel(self.unet)
        if slot.current is not None:
            raise RuntimeError("another ChainRepel is already active on this UNet")
        device = next(self.unet.parameters()).device
        self.generator = torch.Generator(device=device)
        slot.current = self
        self.slot = slot
        return self

    def __exit__(self, *exc):
        if self.slot is not None and self.slot.current is self:
            self.slot.current = None
        self.slot = None
        return False

    def push(self, layer: int, output: torch.Tensor):
        step = self.step
        if step is None or progress(step, self.steps) < self.lo:
            return None
        if output.shape[0] != 2 * self.batch:
            raise ValueError(
                f"attn1 saw batch {output.shape[0]} for {self.batch} seeds"
            )
        generator = self.generator
        assert generator is not None
        generator.manual_seed(self.layer_seed(step, layer))
        rows = output[-self.batch :]
        pushed = token_push(rows.detach(), self.delta, self.theta, generator)
        if rows.requires_grad:
            pushed = pushed + (rows - rows.detach())
        return torch.cat([output[: -self.batch], pushed])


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
                key = "unet." + name[: -len(suffix)] + f".{kind}.weight"
                out[key] = param.detach().float().cpu().contiguous()

    os.makedirs(path, exist_ok=True)
    save_file(out, os.path.join(path, f"{segment}.safetensors"))
    return len(out)


def _unet_eps(
    pipe,
    x,
    timestep,
    embeds,
    pooled,
    time_ids,
    sigma,
    guidance,
    weights,
    use_lora,
    use_ckpt,
    adapters=ALL_SEGMENTS,
    attention_mask=None,
    switch: AdapterSwitch | None = None,
    step_index: int | None = None,
    repel: ChainRepel | None = None,
) -> torch.Tensor:
    if switch is None:
        switch = AdapterSwitch(pipe)

    def run(sample, prompt_embeds, add_text_embeds):
        names, scales = active_adapters(adapters, weights) if use_lora else ([], [])
        switch.apply(names, scales)
        if repel is not None and step_index is not None:
            repel.at(step_index)

        model_in = torch.cat([sample, sample]) / ((sigma**2 + 1) ** 0.5)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = pipe.unet(
                model_in.to(dtype=torch.float16),
                timestep,
                encoder_hidden_states=prompt_embeds,
                encoder_attention_mask=attention_mask,
                added_cond_kwargs={
                    "text_embeds": add_text_embeds,
                    "time_ids": time_ids,
                },
            ).sample

        uncond, cond = out.float().chunk(2)
        return uncond + guidance * (cond - uncond)

    if use_ckpt:
        # pyrefly: ignore [bad-return]
        return torch.utils.checkpoint.checkpoint(
            run, x, embeds, pooled, use_reentrant=False
        )
    return run(x, embeds, pooled)


def rollout_chain(
    pipe,
    init_sigma: float,
    sigmas: torch.Tensor,
    timesteps: torch.Tensor,
    latents: torch.Tensor,
    positive: torch.Tensor,
    positive_pooled: torch.Tensor,
    time_ids: torch.Tensor,
    anchor_at,
    raw_guidance,
    strength: float,
    use_lora: bool,
    grad_steps: set,
    grad_target_rms: float,
    adapters=ALL_SEGMENTS,
    timestep_at=None,
    attention_mask=None,
    teacher: Teacher | None = None,
    positive_at: Callable | None = None,
    guide: ChainGuide | None = None,
    repel: ChainRepel | None = None,
) -> torch.Tensor:
    steps = timesteps.shape[0]
    last = steps - 1
    x = latents.float() * init_sigma
    if attention_mask is not None:
        attention_mask = torch.cat([attention_mask, attention_mask])
    sigma_values = sigmas[:steps].tolist()
    deltas = (sigmas[1 : steps + 1] - sigmas[:steps]).tolist()
    switch = AdapterSwitch(pipe)
    if guide is not None and guide.strength <= 0.0:
        guide = None
    if repel is not None and not repel.active:
        repel = None

    for index in range(steps):
        needs_grad = use_lora and index in grad_steps
        weights = [0.0, 0.0, 0.0] if index == last else adapter_weights(index, strength)
        anchor, anchor_pooled = anchor_at(index)
        step_positive, step_pooled = (
            (positive, positive_pooled) if positive_at is None else positive_at(index)
        )
        embeds = torch.cat([anchor, step_positive])
        pooled = torch.cat([anchor_pooled, step_pooled])

        sigma = sigma_values[index]
        delta = deltas[index]
        timestep = timesteps[index] if timestep_at is None else timestep_at(index)

        carries = needs_grad or (x.requires_grad and torch.is_grad_enabled())

        with torch.set_grad_enabled(needs_grad):
            x_in = normalize_grad(x, grad_target_rms) if needs_grad else x
            eps = _unet_eps(
                pipe,
                x_in,
                timestep,
                embeds,
                pooled,
                time_ids,
                sigma,
                raw_guidance(index),
                weights,
                use_lora,
                needs_grad,
                adapters,
                attention_mask,
                switch,
                index,
                repel,
            )

        if teacher is not None and needs_grad:
            teacher_anchor, teacher_pooled = teacher.anchor_at(index)
            with torch.no_grad():
                target = _unet_eps(
                    pipe,
                    x.detach(),
                    timestep,
                    torch.cat([teacher_anchor, step_positive]),
                    torch.cat([teacher_pooled, step_pooled]),
                    time_ids,
                    sigma,
                    teacher.raw_guidance(index),
                    weights,
                    teacher.use_lora,
                    False,
                    teacher.adapters,
                    attention_mask,
                    switch,
                    index,
                    repel,
                )
            teacher.losses.append((eps - target).pow(2).flatten(1).mean(1))

        if guide is not None:
            weight = early_weight(index, steps, guide.lo, guide.hi)
            if weight > 0.0:
                with torch.set_grad_enabled(needs_grad):
                    eps = pg_eps(
                        eps,
                        x.detach(),
                        sigma,
                        guide.strength,
                        weight,
                        guide.space,
                        guide.embed,
                    )

        with torch.set_grad_enabled(carries):
            x_next = x_in + eps * delta

        x = x_next if carries else x_next.detach()

    switch.forget()
    return x
