"""GLM-4 MoE (GLM5) model implementation.

GLM-4 MoE shares structural similarities with DeepSeek V3 — both use
MoE with shared experts. Key differences:
  - Standard multi-head attention (not MLA)
  - Different expert counts and routing
  - Standard RoPE (no YaRN scaling)

Architecture details come from the HF config at runtime.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.fused_moe import FusedMoE
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.model_executor.layers.vocab_embedding import LMHead, VocabEmbedding


class Glm4Attention(nn.Module):
    """Standard grouped-query attention for GLM-4 MoE."""

    def __init__(self, hidden_size: int, num_heads: int,
                 num_kv_heads: int, head_size: int,
                 max_position: int = 131072,
                 rope_base: float = 10000.0):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size

        self.qkv_proj = QKVParallelLinear(
            hidden_size, head_size, num_heads, num_kv_heads, bias=False
        )
        self.o_proj = RowParallelLinear(
            num_heads * head_size, hidden_size, bias=False
        )
        self.rotary_emb = RotaryEmbedding(head_size, max_position, rope_base)

    def forward(self, positions: torch.Tensor,
                hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size = hidden_states.shape[0]

        qkv = self.qkv_proj(hidden_states)
        q_size = self.num_heads * self.head_size
        kv_size = self.num_kv_heads * self.head_size
        q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)

        q = q.view(batch_size, self.num_heads, self.head_size)
        k = k.view(batch_size, self.num_kv_heads, self.head_size)
        v = v.view(batch_size, self.num_kv_heads, self.head_size)

        q, k = self.rotary_emb(positions, q, k)

        # TODO: replace with paged attention kernel
        scale = self.head_size ** -0.5
        attn_weights = torch.matmul(q, k.transpose(-1, -2)) * scale
        attn_weights = torch.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, v)

        attn_output = attn_output.reshape(batch_size, -1)
        return self.o_proj(attn_output)


class Glm4MLP(nn.Module):
    """Dense MLP for non-MoE layers."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size, [intermediate_size, intermediate_size], bias=False
        )
        self.down_proj = RowParallelLinear(
            intermediate_size, hidden_size, bias=False
        )
        self.act = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act(self.gate_up_proj(x)))


class Glm4MoeDecoderLayer(nn.Module):
    """Single GLM-4 MoE decoder layer."""

    def __init__(self, layer_idx: int, hidden_size: int,
                 num_heads: int, num_kv_heads: int, head_size: int,
                 intermediate_size: int,
                 moe_config: dict | None = None,
                 max_position: int = 131072,
                 rms_norm_eps: float = 1e-6):
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_size, rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hidden_size, rms_norm_eps)

        self.self_attn = Glm4Attention(
            hidden_size, num_heads, num_kv_heads, head_size, max_position
        )

        if moe_config is not None:
            self.mlp = FusedMoE(
                hidden_size=hidden_size,
                intermediate_size=moe_config["moe_intermediate_size"],
                num_experts=moe_config["n_routed_experts"],
                top_k=moe_config["num_experts_per_tok"],
                num_shared_experts=moe_config.get("n_shared_experts", 0),
            )
        else:
            self.mlp = Glm4MLP(hidden_size, intermediate_size)

    def forward(self, positions: torch.Tensor,
                hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class Glm4MoeModel(nn.Module):
    """The GLM-4 MoE transformer body."""

    def __init__(self, config):
        super().__init__()
        self.embed_tokens = VocabEmbedding(
            config.vocab_size, config.hidden_size
        )
        head_size = config.hidden_size // config.num_attention_heads
        num_kv_heads = getattr(
            config, "num_key_value_heads", config.num_attention_heads
        )

        self.layers = nn.ModuleList()
        for i in range(config.num_hidden_layers):
            moe_config = None
            if hasattr(config, "n_routed_experts"):
                moe_config = {
                    "n_routed_experts": config.n_routed_experts,
                    "num_experts_per_tok": config.num_experts_per_tok,
                    "moe_intermediate_size": getattr(
                        config, "moe_intermediate_size",
                        config.intermediate_size,
                    ),
                    "n_shared_experts": getattr(
                        config, "n_shared_experts", 0
                    ),
                }
            self.layers.append(
                Glm4MoeDecoderLayer(
                    layer_idx=i,
                    hidden_size=config.hidden_size,
                    num_heads=config.num_attention_heads,
                    num_kv_heads=num_kv_heads,
                    head_size=head_size,
                    intermediate_size=config.intermediate_size,
                    moe_config=moe_config,
                    rms_norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                )
            )
        self.norm = RMSNorm(
            config.hidden_size, getattr(config, "rms_norm_eps", 1e-6)
        )

    def forward(self, input_ids: torch.Tensor,
                positions: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden_states = layer(positions, hidden_states)
        return self.norm(hidden_states)


class Glm4MoeForCausalLM(nn.Module):
    """GLM-4 MoE (GLM5) for text generation."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = Glm4MoeModel(config)
        self.lm_head = LMHead(config.hidden_size, config.vocab_size)
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def forward(self, input_ids: torch.Tensor,
                positions: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor(
            hidden_states, self.lm_head.linear.weight
        )

    def load_weights(self, weights: dict[str, torch.Tensor]) -> None:
        raise NotImplementedError(
            "Weight loading requires mapping HF checkpoint names "
            "to this model's parameter names."
        )
