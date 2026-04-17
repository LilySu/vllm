"""Token sampling — converts logits to next token ids."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class SamplingParams:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    max_tokens: int = 256
    stop_token_ids: list[int] = field(default_factory=list)


class Sampler:
    """Samples next tokens from logits.

    Supports temperature scaling, top-k, and top-p (nucleus) sampling.
    Greedy decoding when temperature=0.
    """

    def sample(self, logits: torch.Tensor,
               params: SamplingParams) -> torch.Tensor:
        if params.temperature == 0:
            return logits.argmax(dim=-1)

        logits = logits / params.temperature

        if params.top_k > 0:
            logits = _top_k_filter(logits, params.top_k)

        if params.top_p < 1.0:
            logits = _top_p_filter(logits, params.top_p)

        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)


def _top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    values, _ = torch.topk(logits, k, dim=-1)
    min_val = values[:, -1].unsqueeze(-1)
    return logits.masked_fill(logits < min_val, float("-inf"))


def _top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
    mask = cumulative_probs - torch.softmax(sorted_logits, dim=-1) >= p
    sorted_logits[mask] = float("-inf")
    return sorted_logits.scatter(1, sorted_indices, sorted_logits)
