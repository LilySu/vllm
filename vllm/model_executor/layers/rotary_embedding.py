"""Rotary Positional Embeddings (RoPE).

In production, RoPE uses a fused CUDA kernel
(csrc/pos_encoding_kernels.cu). Here we use pure torch.

DeepSeek V3.2 uses a scaled variant (DeepseekScalingRoPE) that applies
YaRN-like frequency scaling. GLM uses standard RoPE.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    """Standard Rotary Positional Embedding."""

    def __init__(self, head_size: int, max_position: int = 8192,
                 base: float = 10000.0):
        super().__init__()
        self.head_size = head_size
        self.max_position = max_position
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_size, 2).float() / head_size)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, positions: torch.Tensor,
        q: torch.Tensor, k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = torch.outer(positions.float(), self.inv_freq)
        cos = freqs.cos()
        sin = freqs.sin()
        q_rotated = _apply_rotary(q, cos, sin)
        k_rotated = _apply_rotary(k, cos, sin)
        return q_rotated, k_rotated


class DeepseekScalingRoPE(RotaryEmbedding):
    """YaRN-scaled RoPE used by DeepSeek V3.2.

    Extends standard RoPE with frequency-domain scaling so the model
    can extrapolate beyond its training context length. The scaling
    parameters come from the HF config's rope_scaling dict.

    Key parameters from config:
      - factor: overall scaling factor
      - beta_fast / beta_slow: frequency band boundaries
      - mscale / mscale_all_dim: magnitude correction
    """

    def __init__(self, head_size: int, max_position: int = 163840,
                 base: float = 10000.0, scaling_factor: float = 1.0,
                 beta_fast: float = 32.0, beta_slow: float = 1.0,
                 mscale: float = 1.0, mscale_all_dim: float = 1.0,
                 original_max_position: int = 4096):
        super().__init__(head_size, max_position, base)
        self.scaling_factor = scaling_factor
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow
        self.mscale = mscale
        self.mscale_all_dim = mscale_all_dim
        self.original_max_position = original_max_position
        # TODO: implement YaRN frequency scaling on self.inv_freq
        # For now, uses base RoPE. Full implementation requires
        # computing per-dimension scaling factors based on beta_fast,
        # beta_slow, and the wavelength of each frequency band.


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor,
                  sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding to the last dimension of x."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    # Reshape cos/sin to broadcast over head dimensions
    while cos.dim() < x1.dim():
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
