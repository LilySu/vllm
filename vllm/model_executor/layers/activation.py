"""Activation functions.

In production, SiluAndMul uses a fused CUDA kernel
(csrc/activation_kernels.cu) that computes SiLU(x[:half]) * x[half:]
in one pass. Here we use the pure-torch version.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SiluAndMul(nn.Module):
    """Fused SiLU-gated activation: SiLU(x[..., :d]) * x[..., d:]

    Used in SwiGLU MLPs. The input is the concatenated output of
    gate_proj and up_proj.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate) * up
