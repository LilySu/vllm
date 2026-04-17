# CUDA Kernels

This directory is where compiled CUDA kernels go. In production vLLM,
these provide 2-10x speedups over pure-torch implementations.

## Kernels needed for DeepSeek V3.2 + GLM5

### Attention
- `paged_attention_v1.cu` — single-pass paged attention for short sequences
- `paged_attention_v2.cu` — partitioned paged attention for long sequences
- `merge_attn_states.cu` — merge partial attention outputs
- `mla/` — CUTLASS MLA kernels for Blackwell (sm_100)

### MoE (Mixture of Experts)
- `topk_softmax_kernels.cu` — fused top-k routing
- `moe_align_sum_kernels.cu` — expert output aggregation
- `dsv3_fused_a_gemm.cu` — DeepSeek V3 fused A-GEMM (sm_90+)
- `dsv3_router_gemm_*.cu` — DeepSeek V3 router GEMMs

### Core
- `activation_kernels.cu` — fused SiLU+Mul
- `layernorm_kernels.cu` — fused RMSNorm
- `pos_encoding_kernels.cu` — fused RoPE
- `cache_kernels.cu` — KV cache copy/reshape operations

### Communication
- `custom_all_reduce.cu` — fast all-reduce for tensor parallelism
  (not needed in barebones single-GPU, but required when adding TP)

## How to integrate

Each kernel is exposed to Python via `torch.ops` or a pybind11 binding
in `torch_bindings.cpp`. The Python layer code (e.g. `layers/layernorm.py`)
calls the kernel when available and falls back to pure torch otherwise.
