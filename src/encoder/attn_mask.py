import torch
import torch.nn.functional as F

from .mask_builder import normalize_mask


CONTENT_WIDTH = 8


def cross_attention_modules(model) -> list:
    return [
        module
        for name, module in model.named_modules()
        if name.endswith("attn2") and hasattr(module, "processor")
    ]


def _grid_for(tokens: int, latent_h: int, latent_w: int):
    for factor in (1, 2, 4, 8, 16):
        grid_h, grid_w = latent_h // factor, latent_w // factor
        if grid_h > 0 and grid_w > 0 and grid_h * grid_w == tokens:
            return grid_h, grid_w
    return None


class _CapturingProcessor:
    def __init__(self, capture):
        self.capture = capture

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        image_rotary_emb=None,  # noqa: ARG002
        **kwargs,  # noqa: ARG002
    ):
        kv = hidden_states if encoder_hidden_states is None else encoder_hidden_states

        q = attn.to_q(hidden_states).unflatten(2, (attn.heads, -1)).transpose(1, 2)
        k = attn.to_k(kv).unflatten(2, (attn.heads, -1)).transpose(1, 2)
        v = attn.to_v(kv).unflatten(2, (attn.heads, -1)).transpose(1, 2)

        q = attn.norm_q(q)
        k = attn.norm_k(k)

        mask = None
        if attention_mask is not None:
            mask = attention_mask.bool().reshape(attention_mask.shape[0], 1, 1, -1)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        self.capture.absorb(q, k, mask)

        out = out.transpose(1, 2).flatten(2, 3).type_as(q)
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        return out


class CrossAttentionCapture:
    def __init__(self, model, gain: float = 0.0):
        self.model = model
        self.gain = gain
        self._modules = cross_attention_modules(model)
        if not self._modules:
            raise RuntimeError(
                "No cross-attention (attn2) modules were found to capture. "
                "The transformer's naming may differ from this version."
            )
        self._capturing = _CapturingProcessor(self)
        self._original: list = []
        self.store = []
        self._content = None
        self._latent_hw = None

    def set_context(self, token_content_mask: torch.Tensor, latent_hw: tuple):
        self._content = token_content_mask.float()
        self._latent_hw = latent_hw

    @torch.compiler.disable
    def absorb(self, q: torch.Tensor, k: torch.Tensor, mask=None):
        if self._content is None or self._latent_hw is None:
            return

        batch, heads, positions, _ = q.shape
        content = self._content.to(q.device)
        if content.shape != (batch, k.shape[2]):
            return

        grid = _grid_for(positions, *self._latent_hw)
        if grid is None:
            return

        values = q.new_zeros((batch, 1, k.shape[2], CONTENT_WIDTH), dtype=torch.float32)
        values[:, 0, :, 0] = content
        reduced = F.scaled_dot_product_attention(
            q.float(),
            k.float(),
            values.expand(batch, heads, -1, -1).contiguous(),
            attn_mask=mask,
        )[..., 0].mean(1)
        self.store.append(reduced.view(batch, 1, grid[0], grid[1]))

    def __enter__(self):
        self.store.clear()
        self._original = [module.processor for module in self._modules]
        for module in self._modules:
            module.processor = self._capturing
        return self

    def __exit__(self, exc_type, exc, tb):
        for module, processor in zip(self._modules, self._original):
            module.processor = processor
        self._original = []

    def raw_mask(self, spatial_size: tuple[int, int]) -> torch.Tensor:
        if not self.store:
            raise RuntimeError(
                "No cross-attention weights were captured. "
                "The attention processor hook did not run."
            )

        resized = [
            F.interpolate(
                m, size=spatial_size, mode="bilinear", align_corners=False
            ).squeeze(1)
            for m in self.store
        ]
        self.store.clear()

        stack = torch.stack(resized, dim=1)

        n = stack.shape[1]
        layer_weights = torch.linspace(0.5, 1.0, n, device=stack.device)
        layer_weights = layer_weights / layer_weights.sum()

        averaged = (stack * layer_weights.view(1, n, 1, 1)).sum(dim=1)

        return averaged.unsqueeze(1)

    def build_mask(self, spatial_size: tuple[int, int]) -> torch.Tensor:
        return normalize_mask(self.raw_mask(spatial_size), self.gain)
