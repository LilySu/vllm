"""Token and output embeddings.

In full vLLM these are VocabParallelEmbedding and ParallelLMHead,
sharded across TP ranks. Here they are standard nn.Embedding since
there is no parallelism.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class VocabEmbedding(nn.Embedding):
    """Token embedding table. Wraps nn.Embedding with the vLLM name."""
    pass


class LMHead(nn.Module):
    """Projects hidden states to vocabulary logits.

    Often shares weights with the embedding table (tied embeddings).
    """

    def __init__(self, hidden_size: int, vocab_size: int,
                 bias: bool = False):
        super().__init__()
        self.linear = nn.Linear(hidden_size, vocab_size, bias=bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.linear(hidden_states)
