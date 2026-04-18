# Learning Guide: DeepSeek V3.2 & GLM5 in vLLM

~40 files that matter, organized into 6 tracks. Read in order — each track builds on the previous one.

---

## Track 1: The Model — What DeepSeek V3.2 Actually Computes

**Goal**: Understand the forward pass math without worrying about optimization or distribution.

| # | File | Start reading at | What it teaches |
|---|------|-----------------|----------------|
| 1 | [deepseek_v2.py](vllm/model_executor/models/deepseek_v2.py#L1694) | `DeepseekV3ForCausalLM` (L1694) | The entire DeepSeek V1/V2/V3/V3.2 model. V3 is an alias for V2. Read [`DeepseekV2DecoderLayer`](vllm/model_executor/models/deepseek_v2.py#L1053) to see how each layer picks between MHA and MLA, and between dense MLP and MoE. |
| 2 | [mla.py](vllm/model_executor/layers/mla.py#L14) | `MLAModules` (L14) | The Q/KV compression math — latent projections, layernorms, and the handoff to the attention kernel. [`MultiHeadLatentAttentionWrapper`](vllm/model_executor/layers/mla.py#L34) is the outer orchestrator. |
| 3 | [mla_attention.py](vllm/model_executor/layers/attention/mla_attention.py#L280) | `MLAAttention` (L280) | 107KB file with the actual attention computation. Read [`_run_prefill_context_chunk_fa`](vllm/model_executor/layers/attention/mla_attention.py#L2294) and [`_run_prefill_new_tokens_fa`](vllm/model_executor/layers/attention/mla_attention.py#L2234) to see how prefill and decode differ. This is where KV cache updates happen. |
| 4 | [glm4_moe.py](vllm/model_executor/models/glm4_moe.py#L625) | `Glm4MoeForCausalLM` (L625) | GLM-4 MoE (closest to GLM5). Uses standard GQA attention (not MLA) + MoE. Compare [`Glm4MoeAttention`](vllm/model_executor/models/glm4_moe.py#L230) with DeepSeek's [`DeepseekV2MLAAttention`](vllm/model_executor/models/deepseek_v2.py#L865) to see what MLA changes. |

**After this track**: You can explain why MLA caches 576 values per token instead of 32K, how RoPE is applied to only the positional subspace, and how GLM5's architecture differs from DeepSeek.

---

## Track 2: MoE — How 256 Experts Are Dispatched

**Goal**: Understand routing, expert execution, and kernel fusion.

| # | File | Start reading at | What it teaches |
|---|------|-----------------|----------------|
| 1 | [fused_moe/layer.py](vllm/model_executor/layers/fused_moe/layer.py#L217) | `FusedMoE` (L217) | High-level MoE: routing, expert selection, output combination. Entry point for all MoE computation. |
| 2 | [gate_linear.py](vllm/model_executor/layers/fused_moe/router/gate_linear.py) | Top of file | The router (gating network) that produces expert logits. |
| 3 | [fused_moe_router.py](vllm/model_executor/layers/fused_moe/router/fused_moe_router.py) | Top of file | Top-k routing: softmax → topk selection → weight normalization. |
| 4 | [fused_moe.py](vllm/model_executor/layers/fused_moe/fused_moe.py#L1556) | `fused_experts` (L1556) | Core fused MoE operator. How the kernel is selected (Triton, CUTLASS, DeepGEMM) and how token-to-expert dispatch avoids materializing the full assignment matrix. |
| 5 | [deep_gemm_moe.py](vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py) | Top of file | DeepSeek's own optimized expert GEMM kernel. FP8-aware batched expert computation. |
| 6 | [shared_experts.py](vllm/model_executor/layers/fused_moe/runner/shared_experts.py) | Top of file | How the 2 shared experts (always-on, not routed) execute in parallel with routed experts. |
| 7 | [oracle/fp8.py](vllm/model_executor/layers/fused_moe/oracle/fp8.py) | Top of file | The "oracle" that picks the optimal MoE kernel backend per GPU architecture and quantization mode. |

**Also see in deepseek_v2.py**: [`DeepseekV2MoE`](vllm/model_executor/models/deepseek_v2.py#L241) — how the model instantiates MoE with 256 routed + 2 shared experts.

**After this track**: You can trace how a token gets routed to 6 of 256 experts and back, and why fused kernels exist (a naive loop over 256 experts would be ~100x slower).

---

## Track 3: Kernel Selection — Why H100 Runs Different Code Than A100

**Goal**: Understand GPU-specific kernel dispatch.

| # | File | Start reading at | What it teaches |
|---|------|-----------------|----------------|
| 1 | [cuda.py](vllm/platforms/cuda.py#L79) | `_get_backend_priorities` (L79) | **The priority table.** Returns ordered attention backends per compute capability. B200 (sm_100): FlashInfer MLA first. H100 (sm_90): FlashAttn MLA first. A100 (sm_80): Triton MLA fallback. |
| 2 | [selector.py](vllm/v1/attention/selector.py#L50) | `get_attn_backend` (L50) | Walks the priority list, checks which backends are installed, returns the first one that works. |
| 3 | [flashattn_mla.py](vllm/v1/attention/backends/mla/flashattn_mla.py) | Top of file | FlashAttention MLA backend (H100 primary). How compressed KV cache blocks are fed into FlashAttention. |
| 4 | [flashinfer_mla.py](vllm/v1/attention/backends/mla/flashinfer_mla.py) | Top of file | FlashInfer MLA backend (B200 primary). Compare with flashattn_mla — same math, different kernel. |
| 5 | [indexer.py](vllm/v1/attention/backends/mla/indexer.py#L82) | `DeepseekV32IndexerBackend` (L82) | V3.2's sparse attention indexer. Selects top-K most relevant KV tokens before full attention — the key V3.2 long-context optimization. |

**After this track**: You can predict which backend any GPU will use, and understand what "sparse MLA" means for V3.2.

---

## Track 4: Distributed — TP, EP, and Communication

**Goal**: Understand how DeepSeek V3.2 is sharded across 8+ GPUs.

| # | File | Start reading at | What it teaches |
|---|------|-----------------|----------------|
| 1 | [parallel_state.py](vllm/distributed/parallel_state.py#L1484) | `initialize_model_parallel` (L1484) | How TP/EP/PP groups are created. Key functions: [`get_tensor_model_parallel_rank()`](vllm/distributed/parallel_state.py#L1832), [`get_ep_group()`](vllm/distributed/parallel_state.py#L1254). Every distributed op references these. |
| 2 | [linear.py](vllm/model_executor/layers/linear.py) | Top of file | `ColumnParallelLinear` / `RowParallelLinear` — how MLA Q/KV projections and MoE weights are sharded across GPUs. Where all-reduce happens. |
| 3 | [all2all_utils.py](vllm/model_executor/layers/fused_moe/all2all_utils.py) | Top of file | All-to-all for MoE expert parallelism. Tokens shuffle to the GPU owning each expert, then shuffle back. |
| 4 | [custom_all_reduce.py](vllm/distributed/device_communicators/custom_all_reduce.py) | Top of file | vLLM's custom all-reduce (faster than NCCL for small messages on NVLink). Used after RowParallelLinear and EP gather. |
| 5 | [all2all.py](vllm/distributed/device_communicators/all2all.py) | Top of file | All-to-all primitives for expert parallelism dispatch. |
| 6 | [eplb_communicator.py](vllm/distributed/eplb/eplb_communicator.py) | Top of file | Expert Parallel Load Balancing — dynamically rebalances which experts live on which GPU. |

**After this track**: You understand TP (shard every layer's weights, all-reduce after) vs EP (shard experts across GPUs, all-to-all to route tokens), and how DeepSeek's 256 experts are distributed.

---

## Track 5: KV Cache, Scheduling, and Prefix Caching

**Goal**: Understand memory management and batching decisions.

| # | File | Start reading at | What it teaches |
|---|------|-----------------|----------------|
| 1 | [kv_cache_interface.py](vllm/v1/kv_cache_interface.py#L69) | `KVCacheSpec` (L69) | Base cache spec, and [`MLAAttentionSpec`](vllm/v1/kv_cache_interface.py#L275) — how MLA's compressed cache (576 values/token vs 32K for standard MHA) is described to the system. |
| 2 | [block_pool.py](vllm/v1/core/block_pool.py) | Top of file | Block-level memory management — allocating, freeing, and reusing paged KV cache blocks. |
| 3 | [kv_cache_manager.py](vllm/v1/core/kv_cache_manager.py) | Top of file | Higher-level cache manager: prefix caching (hash-based block reuse), coordination with scheduler. |
| 4 | [scheduler.py](vllm/v1/core/sched/scheduler.py#L67) | `Scheduler` (L67), then [`schedule()`](vllm/v1/core/sched/scheduler.py#L348) | The V1 scheduler (65KB). Decides which requests get prefilled vs decoded, how many tokens each, respecting KV cache block budget. |

**After this track**: You understand why MLA's 56x cache reduction matters for throughput, how prefix caching skips redundant prefill, and how the scheduler interleaves prefill and decode.

---

## Track 6: Compilation, CUDA Graphs, and Fusion

**Goal**: Understand forward pass acceleration beyond kernel selection.

| # | File | Start reading at | What it teaches |
|---|------|-----------------|----------------|
| 1 | [cuda_graph.py](vllm/compilation/cuda_graph.py#L145) | `CUDAGraphWrapper` (L145) | How CUDA graphs capture kernel launch sequences and replay them without CPU overhead. Critical for decode (same ops repeated thousands of times). |
| 2 | [cudagraph_dispatcher.py](vllm/v1/cudagraph_dispatcher.py) | Top of file | When to use CUDA graphs vs eager execution (graphs need fixed batch sizes, no dynamic control flow). |
| 3 | [mla_attn_quant_fusion.py](vllm/compilation/passes/fusion/mla_attn_quant_fusion.py) | Top of file | Graph rewriting that fuses MLA attention + FP8 quantization — reduces memory traffic. |
| 4 | [collective_fusion.py](vllm/compilation/passes/fusion/collective_fusion.py) | Top of file | Fuses all-reduce with preceding computation — hides communication latency behind compute. |

**After this track**: You understand why decode is faster than prefill (CUDA graph replay), and how kernel fusion reduces memory bandwidth pressure.

---

## Quick Reference: All Files by Topic

### Model Architecture
- [deepseek_v2.py](vllm/model_executor/models/deepseek_v2.py) — DeepSeek V1/V2/V3/V3.2 model
- [glm4_moe.py](vllm/model_executor/models/glm4_moe.py) — GLM-4 MoE model
- [registry.py](vllm/model_executor/models/registry.py) — Architecture → class mapping

### MLA Attention
- [mla.py](vllm/model_executor/layers/mla.py) — MLA wrapper and modules
- [mla_attention.py](vllm/model_executor/layers/attention/mla_attention.py) — MLA computation (107KB)
- [flashattn_mla.py](vllm/v1/attention/backends/mla/flashattn_mla.py) — FlashAttn MLA kernel
- [flashinfer_mla.py](vllm/v1/attention/backends/mla/flashinfer_mla.py) — FlashInfer MLA kernel
- [flashmla.py](vllm/v1/attention/backends/mla/flashmla.py) — FlashMLA kernel
- [cutlass_mla.py](vllm/v1/attention/backends/mla/cutlass_mla.py) — CUTLASS MLA kernel
- [triton_mla.py](vllm/v1/attention/backends/mla/triton_mla.py) — Triton MLA fallback
- [indexer.py](vllm/v1/attention/backends/mla/indexer.py) — V3.2 sparse attention indexer
- [flashinfer_mla_sparse.py](vllm/v1/attention/backends/mla/flashinfer_mla_sparse.py) — Sparse MLA (FlashInfer)
- [flashmla_sparse.py](vllm/v1/attention/backends/mla/flashmla_sparse.py) — Sparse MLA (FlashMLA)

### MoE (Mixture of Experts)
- [fused_moe/layer.py](vllm/model_executor/layers/fused_moe/layer.py) — FusedMoE / SharedFusedMoE
- [fused_moe/fused_moe.py](vllm/model_executor/layers/fused_moe/fused_moe.py) — Core fused operator
- [fused_moe/router/gate_linear.py](vllm/model_executor/layers/fused_moe/router/gate_linear.py) — Router network
- [fused_moe/router/fused_moe_router.py](vllm/model_executor/layers/fused_moe/router/fused_moe_router.py) — Top-k routing
- [fused_moe/experts/deep_gemm_moe.py](vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py) — DeepGEMM experts
- [fused_moe/runner/shared_experts.py](vllm/model_executor/layers/fused_moe/runner/shared_experts.py) — Shared experts
- [fused_moe/oracle/fp8.py](vllm/model_executor/layers/fused_moe/oracle/fp8.py) — MoE kernel oracle
- [fused_moe/all2all_utils.py](vllm/model_executor/layers/fused_moe/all2all_utils.py) — EP communication

### Kernel Selection
- [cuda.py](vllm/platforms/cuda.py) — GPU detection + backend priority table
- [selector.py](vllm/v1/attention/selector.py) — Attention backend selection

### Distributed
- [parallel_state.py](vllm/distributed/parallel_state.py) — TP/EP/PP group management
- [linear.py](vllm/model_executor/layers/linear.py) — Tensor-parallel linear layers
- [custom_all_reduce.py](vllm/distributed/device_communicators/custom_all_reduce.py) — Fast all-reduce
- [all2all.py](vllm/distributed/device_communicators/all2all.py) — All-to-all for EP
- [eplb_communicator.py](vllm/distributed/eplb/eplb_communicator.py) — EP load balancing

### KV Cache & Scheduling
- [kv_cache_interface.py](vllm/v1/kv_cache_interface.py) — Cache specs (incl. MLAAttentionSpec)
- [block_pool.py](vllm/v1/core/block_pool.py) — Block allocation
- [kv_cache_manager.py](vllm/v1/core/kv_cache_manager.py) — Cache manager + prefix caching
- [scheduler.py](vllm/v1/core/sched/scheduler.py) — V1 continuous batching scheduler

### Compilation & Acceleration
- [cuda_graph.py](vllm/compilation/cuda_graph.py) — CUDA graph capture/replay
- [cudagraph_dispatcher.py](vllm/v1/cudagraph_dispatcher.py) — Graph vs eager dispatch
- [mla_attn_quant_fusion.py](vllm/compilation/passes/fusion/mla_attn_quant_fusion.py) — MLA+quant fusion
- [collective_fusion.py](vllm/compilation/passes/fusion/collective_fusion.py) — Collective+compute fusion

---

## How to Use the Barebones Branch

The [`barebones` branch](../vllm-barebones/) has [`CALLFLOW.md`](../vllm-barebones/CALLFLOW.md) tracing the simplified execution path.

- **Barebones [`mla.py`](../vllm-barebones/vllm/model_executor/layers/mla.py)** (120 lines) shows the MLA algorithm clearly
- **Real [`mla_attention.py`](vllm/model_executor/layers/attention/mla_attention.py)** (2200+ lines) adds: KV cache integration, FP8 quantization, sparse indexing, CUDA graph compatibility, multiple backend dispatch

Read the barebones version first to understand *what* happens, then read the real file to see *how it's optimized*.

---

## Self-Check Questions

After each track, test your understanding:

| Track | Question |
|-------|----------|
| 1 | Why does MLA cache 576 values per token instead of 32K? |
| 2 | How does a token get routed to 6 of 256 experts and back? |
| 3 | Which attention backend will H100 vs A100 use for DeepSeek V3.2? |
| 4 | What's the difference between TP all-reduce and EP all-to-all? |
| 5 | How do two requests sharing a system prompt avoid duplicate prefill? |
| 6 | Why do CUDA graphs help decode but not prefill? |
