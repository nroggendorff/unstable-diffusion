from typing import Any

import torch
import torch.nn.functional as F
import torchvision
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoModel

DINO_ID = "facebook/dinov2-base"
VGG_ID = "timm/vgg19.tv_in1k"
SPACES = ("content", "style")
DINO_SIZE = (322, 224)
VGG_SIZE = (608, 416)
VGG_LAYERS = (1, 6, 11, 20, 29)
VGG_BLOCKS = (64, 64, 128, 128, 256, 256, 512, 512, 512, 512)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DIVERSITY_ID = "facebook/dinov2-small"
DIVERSITY_LAYER = 6
DIVERSITY_SIDE = 224
DINO_PATCH = 14


def load_vgg_features() -> torch.nn.Sequential:
    layers = list(torchvision.models.vgg19().features.children())
    features = torch.nn.Sequential(*layers[: VGG_LAYERS[-1] + 1])
    path = hf_hub_download(VGG_ID, "model.safetensors")
    state = {}
    with safe_open(path, framework="pt") as weights:
        for key in weights.keys():
            if key.startswith("features."):
                index = int(key.split(".")[1])
                if index <= VGG_LAYERS[-1]:
                    state[key[len("features.") :]] = weights.get_tensor(key)
    features.load_state_dict(state)
    return features


def _resize(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(
        x, size=size, mode="bilinear", antialias=True, align_corners=False
    )


class FeatureSpaces(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dino = AutoModel.from_pretrained(DINO_ID)
        self.vgg = load_vgg_features()
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):  # noqa: ARG002
        return super().train(False)

    def forward(self, pixels: torch.Tensor) -> dict[str, torch.Tensor]:
        mean = torch.tensor(IMAGENET_MEAN, device=pixels.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=pixels.device).view(1, 3, 1, 1)
        x = (pixels.float() - mean) / std
        content = self.dino(pixel_values=_resize(x, DINO_SIZE)).pooler_output
        h = _resize(x, VGG_SIZE)
        stats = []
        with torch.autocast("cuda", dtype=torch.float16, enabled=h.is_cuda):
            for index, layer in enumerate(self.vgg):
                h = layer(h)
                if index in VGG_LAYERS:
                    flat = h.float().flatten(2)
                    stats += [flat.mean(-1), flat.std(-1)]
        return {
            "content": F.normalize(content.float(), dim=-1),
            "style": torch.cat(stats, -1),
        }


def standardize(
    raw: torch.Tensor, center: torch.Tensor, scale: torch.Tensor, blocks
) -> torch.Tensor:
    z = (raw.float() - center) / (scale + 1e-6)
    parts = torch.split(z, list(blocks), dim=-1)
    return torch.cat([b / b.shape[-1] ** 0.5 for b in parts], -1)


def style_vectors(raw: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    reference = reference.float()
    return standardize(raw, reference.mean(0), reference.std(0), VGG_BLOCKS)


def project(space: str, raw: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    if space == "content":
        return F.normalize(raw.float(), dim=-1)
    return F.normalize(style_vectors(raw, reference), dim=-1)


def dino_size(height: int, width: int, side: int = DIVERSITY_SIDE) -> tuple[int, int]:
    scale = side / min(height, width)
    rows, cols = (
        DINO_PATCH * max(1, round(n * scale / DINO_PATCH)) for n in (height, width)
    )
    return rows, cols


class DiversitySpace(torch.nn.Module):
    def __init__(self, dino: torch.nn.Module | None = None):
        super().__init__()
        model: Any = AutoModel.from_pretrained(DIVERSITY_ID) if dino is None else dino
        self.dino = model
        self.width = int(model.config.hidden_size)
        self.requires_grad_(False)
        self.eval()
        self.center: torch.Tensor | None = None
        self.scale: torch.Tensor | None = None

    def train(self, mode: bool = True):  # noqa: ARG002
        return super().train(False)

    def raw(self, pixels: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(IMAGENET_MEAN, device=pixels.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=pixels.device).view(1, 3, 1, 1)
        x = ((pixels.float() + 1.0) / 2.0 - mean) / std
        x = _resize(x, dino_size(*x.shape[-2:]))
        out = self.dino(pixel_values=x, output_hidden_states=True)
        patches = out.hidden_states[DIVERSITY_LAYER][:, 1:].float()
        cls = out.pooler_output.float()
        return torch.cat([cls, patches.mean(1), patches.std(1)], -1)

    def fit(self, raw: torch.Tensor):
        if raw.shape[0] < 2:
            raise ValueError("the diversity space needs at least two samples to fit")
        self.center = raw.float().mean(0)
        self.scale = raw.float().std(0)

    def standardize(self, raw: torch.Tensor) -> torch.Tensor:
        if self.center is None or self.scale is None:
            raise RuntimeError("fit the diversity space on calibration samples first")
        return standardize(raw, self.center, self.scale, (self.width,) * 3)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.standardize(self.raw(pixels))
