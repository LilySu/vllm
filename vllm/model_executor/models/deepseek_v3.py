"""DeepSeek V3.2 model implementation.

Architecture (per HF config):
  - 61 decoder layers
  - Layer 0: dense MLP. Layers 1-60: MoE (256 routed + 2 shared experts, top-6)
  - MLA attention with q_lora_rank=1536, kv_lora_rank=512
  - qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128
  - 128 attention heads
  - hidden_size=7168, vocab_size=129280
  - Scaled YaRN RoPE for 163840 context

Each layer:
  hidden -> input_layernorm -> MLA_attention -> residual
  hidden -> post_attention_layernorm -> MoE_or_MLP -> residual
"""

from __future__ import annotations

import torch
import torch.nn as nn

from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.fused_moe import FusedMoE
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mla import MLAAttention
from vllm.model_executor.layers.vocab_embedding import LMHead, VocabEmbedding


class DeepseekV3MLP(nn.Module):
    """Dense MLP used in layer 0 (non-MoE layer)."""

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


class DeepseekV3DecoderLayer(nn.Module):
    """Single transformer decoder layer with MLA + MoE/MLP."""

    def __init__(
        self,
        layer_idx: int,
        hidden_size: int,
        num_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        intermediate_size: int,
        moe_config: dict | None = None,
        max_position: int = 163840,
        rope_base: float = 10000.0,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.layer_idx = layer_idx

        self.input_layernorm = RMSNorm(hidden_size, rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hidden_size, rms_norm_eps)

        self.self_attn = MLAAttention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            max_position=max_position,
            rope_base=rope_base,
        )

        # Layer 0 uses dense MLP; all others use MoE
        if moe_config is not None:
            self.mlp = FusedMoE(
                hidden_size=hidden_size,
                intermediate_size=moe_config["moe_intermediate_size"],
                num_experts=moe_config["n_routed_experts"],
                top_k=moe_config["num_experts_per_tok"],
                num_shared_experts=moe_config.get("n_shared_experts", 0),
                routed_scaling_factor=moe_config.get(
                    "routed_scaling_factor", 1.0
                ),
            )
        else:
            self.mlp = DeepseekV3MLP(hidden_size, intermediate_size)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # Self-attention with residual
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states = residual + hidden_states

        # FFN with residual
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class DeepseekV3Model(nn.Module):
    """The transformer body (no LM head)."""

    def __init__(self, config):
        super().__init__()
        self.embed_tokens = VocabEmbedding(
            config.vocab_size, config.hidden_size
        )

        self.layers = nn.ModuleList()
        for i in range(config.num_hidden_layers):
            # Layer 0 is dense, rest are MoE
            moe_config = None
            if i > 0 and hasattr(config, "n_routed_experts"):
                moe_config = {
                    "n_routed_experts": config.n_routed_experts,
                    "num_experts_per_tok": config.num_experts_per_tok,
                    "moe_intermediate_size": config.moe_intermediate_size,
                    "n_shared_experts": getattr(
                        config, "n_shared_experts", 0
                    ),
                    "routed_scaling_factor": getattr(
                        config, "routed_scaling_factor", 1.0
                    ),
                }

            self.layers.append(
                DeepseekV3DecoderLayer(
                    layer_idx=i,
                    hidden_size=config.hidden_size,
                    num_heads=config.num_attention_heads,
                    qk_nope_head_dim=getattr(config, "qk_nope_head_dim", 128),
                    qk_rope_head_dim=getattr(config, "qk_rope_head_dim", 64),
                    v_head_dim=getattr(config, "v_head_dim", 128),
                    q_lora_rank=getattr(config, "q_lora_rank", 1536),
                    kv_lora_rank=getattr(config, "kv_lora_rank", 512),
                    intermediate_size=config.intermediate_size,
                    moe_config=moe_config,
                    max_position=getattr(
                        config, "max_position_embeddings", 163840
                    ),
                    rms_norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                )
            )

        self.norm = RMSNorm(config.hidden_size,
                            getattr(config, "rms_norm_eps", 1e-6))

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)

        for layer in self.layers:
            hidden_states = layer(positions, hidden_states)

        return self.norm(hidden_states)


class DeepseekV3ForCausalLM(nn.Module):
    """DeepSeek V3.2 for text generation.

    This is the top-level model class that the registry resolves to.
    Owns the transformer body + LM head + logits processor.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = DeepseekV3Model(config)
        self.lm_head = LMHead(config.hidden_size, config.vocab_size)
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.model(input_ids, positions)
        return hidden_states

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor(
            hidden_states, self.lm_head.linear.weight
        )

    def load_weights(self, weights: dict[str, torch.Tensor]) -> None:
        """Load weights from a flat dict of tensor name → tensor.

        Weight name mapping between HF checkpoint and this model:
          HF: model.layers.{i}.self_attn.q_a_proj.weight
          Us: model.layers.{i}.self_attn.q_a_proj.linear.weight

        TODO: implement the full weight mapping for:
          - fused qkv_a projections
          - expert weight stacking (256 experts into fused tensors)
          - tied embeddings (lm_head shares embed_tokens weights)
          - FP8 quantized weights (dequant or store as-is)
        """
        raise NotImplementedError(
            "Weight loading requires mapping HF checkpoint names "
            "to this model's parameter names. See "
            "vllm/model_executor/model_loader/ for the loader interface."
        )
