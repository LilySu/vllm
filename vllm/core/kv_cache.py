"""GPU KV cache: the physical tensor storage that blocks point into.

Each layer has its own K and V tensors, shaped as:
    [num_blocks, block_size, num_heads, head_size]

The block manager decides *which* blocks to use. This module
manages the actual GPU tensors.
"""

from __future__ import annotations

import torch


class KVCache:
    """Stores K and V tensors for all layers on a single GPU."""

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_size: int,
        block_size: int,
        num_blocks: int,
        dtype: torch.dtype,
        device: str = "cuda",
    ):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_size = head_size
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.dtype = dtype
        self.device = device

        # Allocate [num_blocks, block_size, num_heads, head_size] per layer
        # k_caches[i] and v_caches[i] are the KV tensors for layer i
        self.k_caches: list[torch.Tensor] = []
        self.v_caches: list[torch.Tensor] = []
        for _ in range(num_layers):
            k = torch.zeros(
                num_blocks, block_size, num_heads, head_size,
                dtype=dtype, device=device,
            )
            v = torch.zeros(
                num_blocks, block_size, num_heads, head_size,
                dtype=dtype, device=device,
            )
            self.k_caches.append(k)
            self.v_caches.append(v)

    def get_kv_for_layer(
        self, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k_caches[layer_idx], self.v_caches[layer_idx]

    @staticmethod
    def profile_num_available_blocks(
        total_gpu_memory: int,
        model_memory: int,
        block_size: int,
        num_layers: int,
        num_heads: int,
        head_size: int,
        dtype: torch.dtype,
    ) -> int:
        """Estimate how many KV cache blocks fit in remaining GPU memory."""
        usable_memory = int((total_gpu_memory - model_memory) * 0.90)
        bytes_per_element = torch.tensor([], dtype=dtype).element_size()
        # Each block stores K + V, across all layers
        bytes_per_block = (
            2  # K and V
            * num_layers
            * block_size
            * num_heads
            * head_size
            * bytes_per_element
        )
        if bytes_per_block == 0:
            return 0
        return usable_memory // bytes_per_block
