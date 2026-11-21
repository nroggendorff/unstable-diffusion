import torch

from ..model import FLOW_SHIFT, NUM_INFERENCE_STEPS

T_SCALE = 1000.0


def shift_sigma(u, shift: float = FLOW_SHIFT):
    return shift * u / (1.0 + (shift - 1.0) * u)


def sigma_for_t(t: torch.Tensor, shift: float = FLOW_SHIFT) -> torch.Tensor:
    return shift_sigma(t.float() / T_SCALE, shift)


def sample_t(
    low: int, high: int, batch: int, device, generator: torch.Generator | None = None
) -> torch.Tensor:
    u = torch.rand(batch, device=device, generator=generator)
    return low + u * (high - low)


def sampling_sigmas(
    steps: int = NUM_INFERENCE_STEPS, device="cpu", shift: float = FLOW_SHIFT
) -> torch.Tensor:
    u = torch.linspace(1.0, 1.0 / steps, steps, dtype=torch.float64)
    sigmas = shift_sigma(u, shift)
    return torch.cat([sigmas, sigmas.new_zeros(1)]).float().to(device)


def _per_sample(sigma: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return sigma.float().view(-1, *([1] * (like.ndim - 1))).to(like.device)


def add_noise(
    latents: torch.Tensor,
    noise: torch.Tensor,
    sigma: torch.Tensor,
    noise_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    s = _per_sample(sigma, latents)
    if noise_scale is not None:
        noise = noise * noise_scale
    return (1.0 - s) * latents.float() + s * noise.float()


def flow_target(
    latents: torch.Tensor,
    noise: torch.Tensor,
    noise_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    if noise_scale is not None:
        noise = noise * noise_scale
    return noise.float() - latents.float()


def predict_x0(
    x_t: torch.Tensor, velocity: torch.Tensor, sigma: torch.Tensor
) -> torch.Tensor:
    return x_t.float() - _per_sample(sigma, x_t) * velocity.float()


def compute_spatial_noise_scale(
    mask: torch.Tensor,
    t_normalized: torch.Tensor,
    bg_boost: float = 1.5,
    t_ramp: float = 0.3,
    eps: float = 1e-8,
) -> torch.Tensor:
    t = t_normalized.view(-1, 1, 1, 1)

    scale = 1.0 + (1.0 - mask) * (bg_boost - 1.0)

    envelope = (t / t_ramp).clamp(0.0, 1.0)
    scale = 1.0 + envelope * (scale - 1.0)

    rms = scale.pow(2).flatten(1).mean(1).sqrt().view(-1, 1, 1, 1)
    return scale / (rms + eps)
