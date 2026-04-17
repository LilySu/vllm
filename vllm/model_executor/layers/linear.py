"""Linear layers for single-GPU inference.

No tensor parallelism — these are standard linear layers with optional
bias. In full vLLM, ColumnParallelLinear and RowParallelLinear shard
weights across GPUs. Here they are regular nn.Linear wrappers that
follow the same interface so model code reads identically.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ColumnParallelLinear(nn.Module):
    """Linear layer whose output dimension would be sharded in TP.

    In barebones (no TP), this is just nn.Linear. The name is kept so
    model code matches vLLM conventions.
    """

    def __init__(self, input_size: int, output_size: int,
                 bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(input_size, output_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class RowParallelLinear(nn.Module):
    """Linear layer whose input dimension would be sharded in TP."""

    def __init__(self, input_size: int, output_size: int,
                 bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(input_size, output_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class QKVParallelLinear(nn.Module):
    """Fused QKV projection. Produces Q, K, V in one matmul."""

    def __init__(self, input_size: int, head_size: int,
                 num_heads: int, num_kv_heads: int | None = None,
                 bias: bool = True):
        super().__init__()
        num_kv_heads = num_kv_heads or num_heads
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        q_size = num_heads * head_size
        kv_size = num_kv_heads * head_size
        self.linear = nn.Linear(input_size, q_size + 2 * kv_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class MergedColumnParallelLinear(nn.Module):
    """Two column-parallel projections fused into one matmul.

    Used for gate_proj + up_proj in SwiGLU-style MLPs.
    """

    def __init__(self, input_size: int, output_sizes: list[int],
                 bias: bool = False):
        super().__init__()
        self.output_sizes = output_sizes
        total = sum(output_sizes)
        self.linear = nn.Linear(input_size, total, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class ReplicatedLinear(nn.Module):
    """Linear replicated identically across all ranks (no sharding)."""

    def __init__(self, input_size: int, output_size: int,
                 bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(input_size, output_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)
