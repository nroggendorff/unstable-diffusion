import torch

from .model import predict_velocity
from .scheduler import flow_target


def min_snr_weight(sigma: torch.Tensor, gamma: float) -> torch.Tensor:
    s = sigma.float()
    snr = ((1.0 - s) / s.clamp(min=1e-6)).pow(2)
    weight = (gamma / snr.clamp(min=1e-12)).clamp(max=1.0)
    return weight / weight.mean().clamp(min=1e-8)


def compute_diffusion_loss(
    model,
    noisy_latents,
    sigma,
    text_emb,
    noise,
    latents,
    noise_scale=None,
    mask=None,
    bg_weight=0.25,
    snr_gamma=0.0,
):
    target = flow_target(latents, noise, noise_scale)
    pred = predict_velocity(model, noisy_latents, sigma, text_emb)

    residual = (pred.float() - target).pow(2)

    weight = None

    if mask is not None:
        weight = bg_weight + mask.float().clamp(0.0, 1.0)
        weight = weight / weight.flatten(1).mean(1).clamp(min=1e-8).view(-1, 1, 1, 1)

    if snr_gamma > 0.0:
        snr = min_snr_weight(sigma, snr_gamma).view(-1, 1, 1, 1)
        weight = snr if weight is None else weight * snr

    if weight is None:
        return residual.mean()

    return (residual * weight).mean()
