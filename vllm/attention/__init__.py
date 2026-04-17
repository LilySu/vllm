"""Attention backend interface.

In full vLLM, the attention backend is selected based on GPU arch:
  H100 → FlashAttn MLA
  B200 → FlashInfer MLA / CUTLASS MLA
  Fallback → Triton MLA

For barebones, we provide a single naive implementation and a clear
interface for plugging in optimized kernels.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class AttentionMetadata:
    """Everything the attention kernel needs beyond Q/K/V.

    In production this includes block tables (mapping logical blocks
    to physical KV cache blocks), sequence lengths, prefill/decode
    masks, and CUDA graph padding info.
    """
    block_tables: torch.Tensor | None = None  # [batch, max_blocks]
    seq_lens: torch.Tensor | None = None      # [batch]
    max_seq_len: int = 0
    is_prefill: bool = False
    # Slot mapping: for each token, which (block, offset) to write in cache
    slot_mapping: torch.Tensor | None = None  # [num_tokens]


def paged_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    metadata: AttentionMetadata,
    scale: float,
) -> torch.Tensor:
    """Paged attention computation.

    In production, this dispatches to:
      - csrc/attention/paged_attention_v1.cu (short sequences)
      - csrc/attention/paged_attention_v2.cu (long sequences, partitioned)
      - FlashAttention with block tables
      - FlashInfer paged decode

    Args:
        query: [num_tokens, num_heads, head_size]
        key_cache: [num_blocks, block_size, num_heads, head_size]
        value_cache: [num_blocks, block_size, num_heads, head_size]
        metadata: block tables and sequence info
        scale: attention scale factor (1/sqrt(head_size))

    Returns:
        [num_tokens, num_heads, head_size]
    """
    # TODO: implement paged attention with block table lookup.
    # This requires gathering K/V from the cache using block_tables
    # and slot_mapping, then computing scaled dot-product attention.
    raise NotImplementedError(
        "Paged attention kernel not yet implemented. "
        "Plug in a CUDA kernel from csrc/attention/ or use "
        "torch.nn.functional.scaled_dot_product_attention as a "
        "fallback for testing."
    )
