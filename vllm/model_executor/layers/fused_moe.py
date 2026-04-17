"""Mixture of Experts (MoE) layer.

DeepSeek V3.2 uses 256 routed experts with top-6 routing, plus 2
shared experts that always run. The router network produces logits
over all experts, selects the top-k, and dispatches tokens.

In production, MoE uses fused Triton/CUTLASS kernels that avoid
materializing the full token×expert assignment matrix:
  - csrc/moe/topk_softmax_kernels.cu (routing)
  - csrc/moe/moe_align_sum_kernels.cu (output aggregation)
  - Triton fused_moe kernel (the actual expert GEMMs)
  - csrc/dsv3_fused_a_gemm.cu (DeepSeek V3-specific, sm_90+)

Here we implement the math correctly but without kernel fusion.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)


class MoEGate(nn.Module):
    """Router network that assigns tokens to experts."""

    def __init__(self, hidden_size: int, num_experts: int):
        super().__init__()
        self.linear = nn.Linear(hidden_size, num_experts, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.linear(hidden_states)


class Expert(nn.Module):
    """A single MoE expert — same architecture as a dense MLP."""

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
        gate_up = self.gate_up_proj(x)
        activated = self.act(gate_up)
        return self.down_proj(activated)


class FusedMoE(nn.Module):
    """Mixture of Experts with shared experts.

    Args:
        hidden_size: input/output dimension
        intermediate_size: per-expert FFN intermediate dimension
        num_experts: total routed experts (e.g. 256)
        top_k: experts selected per token (e.g. 6)
        num_shared_experts: always-on experts (e.g. 2)
        routed_scaling_factor: scale applied to routed expert output
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        num_shared_experts: int = 0,
        routed_scaling_factor: float = 1.0,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.routed_scaling_factor = routed_scaling_factor

        self.gate = MoEGate(hidden_size, num_experts)

        # In production, expert weights are stored as a single fused tensor
        # [num_experts, 2 * intermediate_size, hidden_size] for gate+up
        # [num_experts, hidden_size, intermediate_size] for down
        # and dispatched via fused kernels.
        # Here we use individual Expert modules for clarity.
        self.experts = nn.ModuleList(
            [Expert(hidden_size, intermediate_size)
             for _ in range(num_experts)]
        )

        self.shared_experts: nn.Module | None = None
        if num_shared_experts > 0:
            shared_intermediate = intermediate_size * num_shared_experts
            self.shared_experts = Expert(hidden_size, shared_intermediate)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, hidden_size = hidden_states.shape

        # --- Routing ---
        router_logits = self.gate(hidden_states)
        routing_weights = F.softmax(router_logits, dim=-1)
        topk_weights, topk_ids = torch.topk(
            routing_weights, self.top_k, dim=-1
        )
        # Normalize selected expert weights
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        # --- Expert computation ---
        # TODO: replace with fused kernel. This loop is O(num_experts)
        # and materializes per-expert outputs. The fused kernel does
        # token-to-expert scatter, batched GEMM, and gather in one pass.
        final_output = torch.zeros_like(hidden_states)
        for i in range(self.top_k):
            expert_ids = topk_ids[:, i]
            weights = topk_weights[:, i]

            for expert_idx in range(self.num_experts):
                mask = expert_ids == expert_idx
                if not mask.any():
                    continue
                expert_input = hidden_states[mask]
                expert_output = self.experts[expert_idx](expert_input)
                final_output[mask] += weights[mask].unsqueeze(-1) * expert_output

        final_output *= self.routed_scaling_factor

        # --- Shared experts (always run) ---
        if self.shared_experts is not None:
            final_output = final_output + self.shared_experts(hidden_states)

        return final_output
