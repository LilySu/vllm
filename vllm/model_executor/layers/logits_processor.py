"""Logits processing before sampling."""

from __future__ import annotations

import torch
import torch.nn as nn


class LogitsProcessor(nn.Module):
    """Applies the LM head and any logit-level transforms."""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, hidden_states: torch.Tensor,
                lm_head_weight: torch.Tensor) -> torch.Tensor:
        logits = torch.matmul(hidden_states, lm_head_weight.t())
        logits = logits[:, :self.vocab_size]
        return logits
