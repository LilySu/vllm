"""Multi-Head Latent Attention (MLA).

DeepSeek's key innovation: instead of caching full K and V per head,
compress them into a low-rank latent representation. This reduces
KV cache by ~56x (576 values vs 32K for standard MHA).

Architecture:
  hidden -> fused_qkv_a_proj -> [q_compressed, kv_compressed, k_rope]
  q_compressed -> layernorm -> q_b_proj -> q (full dimension)
  kv_compressed -> layernorm -> kv_b_proj -> k_nope, v (expanded on the fly)
  k_rope -> RoPE -> k_pe (positional component)

  Attention operates on (q_nope + q_pe) attending to (k_nope + k_pe)
  with values v. Only kv_compressed and k_rope go into the KV cache.

In production, the attention computation dispatches to optimized kernels:
  H100: FlashAttn MLA / FlashMLA
  B200: FlashInfer MLA / CUTLASS MLA
  Fallback: Triton MLA
"""

from __future__ import annotations

import torch
import torch.nn as nn

from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding


class MLAAttention(nn.Module):
    """Multi-Head Latent Attention layer.

    Args:
        hidden_size: model hidden dimension (e.g. 7168 for DeepSeek V3)
        num_heads: number of attention heads (e.g. 128)
        qk_nope_head_dim: non-positional Q/K head dimension (e.g. 128)
        qk_rope_head_dim: positional Q/K head dimension (e.g. 64)
        v_head_dim: value head dimension (e.g. 128)
        q_lora_rank: Q compression rank (e.g. 1536)
        kv_lora_rank: KV compression rank (e.g. 512)
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        max_position: int = 163840,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank

        # Q path: hidden -> compress -> layernorm -> expand
        self.q_a_proj = ReplicatedLinear(
            hidden_size, q_lora_rank, bias=False
        )
        self.q_a_layernorm = RMSNorm(q_lora_rank)
        self.q_b_proj = ColumnParallelLinear(
            q_lora_rank, num_heads * self.qk_head_dim, bias=False
        )

        # KV path: hidden -> compress (shared across heads)
        self.kv_a_proj = ReplicatedLinear(
            hidden_size, kv_lora_rank + qk_rope_head_dim, bias=False
        )
        self.kv_a_layernorm = RMSNorm(kv_lora_rank)
        self.kv_b_proj = ColumnParallelLinear(
            kv_lora_rank,
            num_heads * (qk_nope_head_dim + v_head_dim),
            bias=False,
        )

        # Output projection
        self.o_proj = RowParallelLinear(
            num_heads * v_head_dim, hidden_size, bias=False
        )

        # Positional encoding (only for the rope dimensions)
        self.rotary_emb = RotaryEmbedding(
            qk_rope_head_dim, max_position, rope_base
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        batch_size = hidden_states.shape[0]

        # --- Q path: compress, norm, expand ---
        q_compressed = self.q_a_proj(hidden_states)
        q_compressed = self.q_a_layernorm(q_compressed)
        q = self.q_b_proj(q_compressed)
        q = q.view(batch_size, self.num_heads, self.qk_head_dim)

        # --- KV path: compress (this is what goes in KV cache) ---
        kv_compressed = self.kv_a_proj(hidden_states)
        kv_c, k_pe = kv_compressed.split(
            [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        kv_c = self.kv_a_layernorm(kv_c)

        # Expand KV latent to full K_nope and V
        kv_expanded = self.kv_b_proj(kv_c)
        kv_expanded = kv_expanded.view(
            batch_size, self.num_heads,
            self.qk_nope_head_dim + self.v_head_dim,
        )
        k_nope = kv_expanded[..., : self.qk_nope_head_dim]
        v = kv_expanded[..., self.qk_nope_head_dim :]

        # --- Apply RoPE to positional components ---
        q_nope = q[..., : self.qk_nope_head_dim]
        q_pe = q[..., self.qk_nope_head_dim :]
        k_pe = k_pe.unsqueeze(1).expand(-1, self.num_heads, -1)
        q_pe, k_pe = self.rotary_emb(positions, q_pe, k_pe)

        # --- Concatenate positional and non-positional parts ---
        q_full = torch.cat([q_nope, q_pe], dim=-1)
        k_full = torch.cat([k_nope, k_pe], dim=-1)

        # --- Attention computation ---
        # TODO: replace with paged attention kernel that reads from KV cache
        # This naive implementation is for correctness, not performance.
        scale = self.qk_head_dim ** -0.5
        attn_weights = torch.matmul(
            q_full, k_full.transpose(-1, -2)
        ) * scale
        attn_weights = torch.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, v)

        # --- Output projection ---
        attn_output = attn_output.reshape(batch_size, -1)
        return self.o_proj(attn_output)
