import random
import re
import string

import torch

MAX_TOKENS = 512

_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

_STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "if",
    "of",
    "at",
    "by",
    "for",
    "with",
    "about",
    "into",
    "through",
    "during",
    "to",
    "from",
    "up",
    "down",
    "in",
    "out",
    "on",
    "off",
    "over",
    "under",
    "again",
    "then",
    "once",
    "here",
    "there",
    "all",
    "any",
    "both",
    "each",
    "few",
    "more",
    "most",
    "other",
    "some",
    "such",
    "no",
    "nor",
    "not",
    "only",
    "own",
    "same",
    "so",
    "than",
    "too",
    "very",
    "can",
    "will",
    "just",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "having",
    "do",
    "does",
    "did",
    "doing",
    "as",
    "while",
    "that",
    "this",
    "these",
    "those",
    "it",
    "its",
    "he",
    "she",
    "they",
    "them",
    "his",
    "her",
    "their",
    "who",
    "which",
    "what",
    "where",
    "when",
    "how",
    "why",
    "also",
    "against",
    "between",
}


_CLAUSE_BOUNDARY = re.compile(r"(?<=[.,;:!?])\s+")


def split_clauses(caption: str) -> list[str]:
    parts = [part.strip() for part in _CLAUSE_BOUNDARY.split(caption.strip())]
    return [part for part in parts if part]


def _trim_dangling(text: str) -> str:
    words = text.split()
    while words:
        bare = words[-1].strip(string.punctuation).lower()
        if bare and bare not in _STOPWORDS:
            break
        words.pop()
    return " ".join(words).strip(string.punctuation + " ")


def subset_caption(caption: str, rng: random.Random, min_keep: float = 0.15) -> str:
    clauses = split_clauses(caption)
    if len(clauses) < 2:
        return caption

    keep = max(1, round(rng.uniform(min_keep, 1.0) * len(clauses)))
    if keep >= len(clauses):
        return caption

    trimmed = _trim_dangling(" ".join(clauses[:keep]))
    return trimmed if trimmed else caption


def clip_normalization(device, dtype=torch.float32):
    mean = torch.tensor(_CLIP_MEAN, device=device, dtype=dtype).view(1, 3, 1, 1)
    std = torch.tensor(_CLIP_STD, device=device, dtype=dtype).view(1, 3, 1, 1)
    return mean, std


def rms_scaled_noise(
    reference: torch.Tensor,
    sigma: float,
    generator=None,
    valid: torch.Tensor | None = None,
):
    noise = torch.randn(
        reference.shape,
        generator=generator,
        device=reference.device,
        dtype=torch.float32,
    )
    ref = reference[0].float()

    if valid is None or reference.ndim != 3:
        rms = ref.norm().item() / (ref.numel() ** 0.5)
        return (noise * sigma * rms).to(reference.dtype)

    keep = valid.to(reference.device).bool()
    rows = ref[keep[0]] if bool(keep[0].any()) else ref
    rms = rows.norm().item() / (rows.numel() ** 0.5)
    return (noise * sigma * rms * keep.unsqueeze(-1).float()).to(reference.dtype)


def _token_text(tokenizer, token_id: int) -> str:
    token = tokenizer.convert_ids_to_tokens(int(token_id))
    if token is None:
        return ""
    return token.replace("▁", "").strip().lower()


def _is_content(tokenizer, token_id: int, cache: dict) -> bool:
    if token_id not in cache:
        text = _token_text(tokenizer, token_id)
        cache[token_id] = bool(
            int(token_id) not in set(tokenizer.all_special_ids)
            and text
            and text not in _STOPWORDS
            and not all(ch in string.punctuation for ch in text)
        )
    return cache[token_id]


def _pad_tokens(tensor: torch.Tensor, length: int = MAX_TOKENS) -> torch.Tensor:
    if tensor.shape[1] >= length:
        return tensor[:, :length]
    padded = tensor.new_zeros((tensor.shape[0], length, *tensor.shape[2:]))
    padded[:, : tensor.shape[1]] = tensor
    return padded


@torch.no_grad()
def encode_prompt(prompts, text, device, content_cache=None):
    if isinstance(prompts, str):
        prompts = [prompts]
    if content_cache is None:
        content_cache = {}

    qwen = text.tokenizer(
        prompts,
        padding="longest",
        max_length=MAX_TOKENS,
        truncation=True,
        return_tensors="pt",
    )
    qwen_ids = qwen.input_ids.to(device)
    qwen_mask = qwen.attention_mask.to(device)
    if qwen_ids.shape[-1] == 0:
        qwen_ids = qwen_ids.new_zeros((qwen_ids.shape[0], 1))
        qwen_mask = qwen_mask.new_zeros((qwen_mask.shape[0], 1))

    hidden = text.encoder(
        input_ids=qwen_ids, attention_mask=qwen_mask, output_hidden_states=False
    ).last_hidden_state
    hidden = hidden * qwen_mask.to(hidden.dtype).unsqueeze(-1)

    t5 = text.t5_tokenizer(
        prompts,
        padding="longest",
        max_length=MAX_TOKENS,
        truncation=True,
        return_tensors="pt",
    )
    t5_ids = t5.input_ids.to(device)
    t5_mask = t5.attention_mask.to(device)

    embeddings = text.conditioner(
        source_hidden_states=hidden,
        target_input_ids=t5_ids,
        target_attention_mask=t5_mask,
        source_attention_mask=qwen_mask,
    )

    content = torch.tensor(
        [
            [
                float(bool(m) and _is_content(text.t5_tokenizer, int(i), content_cache))
                for i, m in zip(ids, mask)
            ]
            for ids, mask in zip(t5.input_ids.tolist(), t5.attention_mask.tolist())
        ],
        dtype=torch.float32,
        device=device,
    )
    valid = t5_mask.bool()

    return (
        _pad_tokens(embeddings),
        _pad_tokens(content),
        _pad_tokens(valid),
    )


def active_tokens(valid: torch.Tensor) -> int:
    per_position = valid.bool().any(0)
    if not bool(per_position.any()):
        return 1
    return int(per_position.nonzero().max().item()) + 1


@torch.no_grad()
def encode_for_sampling(prompts, negative_prompt, text, device):
    positive, _, valid = encode_prompt(prompts, text, device)
    negative, _, negative_valid = encode_prompt(negative_prompt, text, device)
    return positive, negative, valid, negative_valid
