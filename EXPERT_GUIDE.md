# Deep Technical Guide: DeepSeek V3.2 Inference on vLLM

> Expert-level reference compiled from NVIDIA GTC content, GPU Mode talks, vLLM/LMSYS engineering blogs, DeepSeek's open-source kernel repos (FlashMLA, DeepGEMM, DeepEP), production deployment reports, and systems research papers. All numbers are sourced — see references at the end.

---

## Table of Contents

1. [MLA: The Kernel Engineering Challenge](#1-mla-the-kernel-engineering-challenge)
2. [MoE: From Routing to Fused Kernels](#2-moe-from-routing-to-fused-kernels)
3. [Distributed Execution: Wide-EP and Communication Overlap](#3-distributed-execution-wide-ep-and-communication-overlap)
4. [Hardware-Specific Kernel Dispatch](#4-hardware-specific-kernel-dispatch)
5. [Production Numbers That Matter](#5-production-numbers-that-matter)
6. [Open Problems and Active Debates](#6-open-problems-and-active-debates)
7. [Expert-Level Questions](#7-expert-level-questions)
8. [References](#8-references)

---

## 1. MLA: The Kernel Engineering Challenge

### 1.1 The Compression Math

MLA replaces standard KV caching with low-rank projection. From the DeepSeek-V3 technical report:

```
Standard MHA:  KV cache per token = 2 × num_heads × head_dim = 2 × 128 × 128 = 32,768 values
DeepSeek MLA:  KV cache per token = kv_lora_rank + rope_dim   = 512 + 64       = 576 values
```

**Compression ratio: 56×.** This is the single most important architectural decision for serving economics.

The math:

```
Input x_n compressed:     c^KV_n = W^DKV · x_n          (7168 → 576)
K reconstructed on-fly:   K = W^UK · C^KV               (512 → 128 × 128)
V reconstructed on-fly:   V = W^UV · C^KV               (512 → 128 × 128)
Q also compressed:        C^Q = W^DQ · X, Q = W^UQ · C^Q  (7168 → 1536 → 128 × 192)
```

### 1.2 The Weight Absorption Trick

At inference, weight matrices are fused to avoid materializing K/V:

```
W^KQ = (W^UK)^T · W^UQ    →  score = Q_absorbed · kv_c^T  (no K expansion needed)
W^OV = W^O · W^UV          →  output = attn_weights · kv_c · W^OV  (no V expansion needed)
```

This transforms MLA decode into **Multi-Query Attention over the compressed latent** — you attend directly over the 512-dim `kv_c` stored in cache, never expanding to full K/V.

**But there's a catch:** RoPE breaks this. Rotation matrices can't be absorbed because they depend on position. DeepSeek's solution: concatenate a separate position-encoded component:

```
K_h = [ W^UK · C^KV  ;  RoPE(W^KR · X) ]     ← nope (128d) + rope (64d) = 192d
Q_h = [ W^UQ · C^Q   ;  RoPE(W^QR · C^Q) ]   ← nope (128d) + rope (64d) = 192d
```

The attention score decomposes as:

```
S_h = (K_nope)^T · Q_nope + (K_rope)^T · Q_rope
       ↑ absorbed pathway      ↑ standard RoPE pathway
```

### 1.3 The KV Cache Format (FlashMLA)

From the FlashMLA repo — the exact per-token cache layout is **656 bytes**:

```
┌─────────────────────────────────────────────┐
│ 512 × float8_e4m3  (512 bytes)              │  ← quantized NoPE latent (kv_c)
│ 4 × float32        (16 bytes)               │  ← FP8 scale factors (1 per 128 values)
│ 64 × bfloat16      (128 bytes)              │  ← unquantized RoPE component (k_pe)
└─────────────────────────────────────────────┘
                                    Total: 656 bytes/token/layer
```

**Critical design decision:** The RoPE component is NOT quantized — position information is more sensitive to quantization noise than the latent representation.

### 1.4 The Register Spilling Problem

> *This is the problem kernel engineers actually spend their time on.*

MLA's effective head dimensions — query/key at 576d (512 nope + 64 rope), value at 512d — create severe **register pressure**. The attention accumulator tensor (`acc_o`) grows proportionally to `head_dim × tile_size`. On Hopper with 256 registers per thread:

- Standard MHA (head_dim=128): accumulator fits in registers ✓
- MLA (head_dim=576): accumulator overflows → **register spilling to local memory**

Register spills destroy performance because local memory lives in L1 cache (or worse, L2/DRAM), adding 10-100× latency per access.

**How each implementation handles this:**

| Implementation | Strategy | Tradeoff |
|---------------|----------|----------|
| **FlashMLA** | Warp specialization + careful tile sizing | Highly optimized but complex (~1000 lines CUDA) |
| **FlashInfer** | Block-sparse row (BSR) format + CuTe abstractions | Flexible but slightly lower peak throughput |
| **TileLang** | Automatic warp specialization from ~80 lines of Python | Matches FlashMLA perf with dramatically less code |
| **Triton** | Relies on compiler auto-tuning | Fallback — typically 30-50% slower |
| **CUTLASS MLA** | Template-based tile scheduling | Blackwell-optimized (sm_100) |

### 1.5 Absorbed vs Un-absorbed: A 3.36× FLOP Decision

From vLLM [#31473](https://github.com/vllm-project/vllm/issues/31473):

| Pathway | What it does | FLOPs | Best when |
|---------|-------------|-------|-----------|
| **Absorbed** | Premultiplies Q by `(W^UK)^T`, attends over 512-dim latent | Higher (3.36×) | Long context (bandwidth-bound, fewer KV reads) |
| **Un-absorbed** | Expands K/V from latent, runs standard 128-dim MHA | Lower | Short context (compute-bound, 3.36× fewer FLOPs) |

vLLM currently uses absorbed for prefill. Switching to un-absorbed for short-context prefill could yield **up to 3.36× speedup**. Nobody has implemented automatic switching yet.

### 1.6 FlashMLA Performance (H800 SXM5)

| Mode | Throughput | Bottleneck |
|------|-----------|------------|
| Dense MLA decode | **3000 GB/s** bandwidth | Memory bandwidth |
| Dense MLA decode (compute) | **660 TFLOPS** | Compute |
| Sparse MLA decode | **410 TFLOPS** | Compute |
| Sparse MLA prefill | **640 TFLOPS** (H800), **1450 TFLOPS** (B200) | Compute |

---

## 2. MoE: From Routing to Fused Kernels

### 2.1 DeepSeek V3.2 MoE Architecture

```
┌──────────────┐
│ hidden_states │ [batch × 7168]
└──────┬───────┘
       │
       ▼
┌──────────────┐
│   Router     │ Linear(7168 → 256) + softmax + top-6
└──────┬───────┘
       │ topk_ids: [batch × 6],  topk_weights: [batch × 6]
       │
       ├──────────────────────────────────────┐
       ▼                                      ▼
┌──────────────┐                    ┌─────────────────┐
│ 256 Routed   │ (6 active/token)  │ 2 Shared Experts│ (always active)
│ Experts      │                    │                 │
│ gate_up_proj │ 7168 → 2 × 1408   │ gate_up_proj    │ 7168 → 2 × 2816
│ SiLU × Mul   │                    │ SiLU × Mul      │
│ down_proj    │ 1408 → 7168       │ down_proj       │ 2816 → 7168
└──────┬───────┘                    └────────┬────────┘
       │                                      │
       │ × topk_weights                       │
       │ × routed_scaling_factor              │
       └──────────────┬───────────────────────┘
                      │ sum
                      ▼
               ┌──────────────┐
               │    output    │ [batch × 7168]
               └──────────────┘
```

**Key numbers:**
- Total params: 671B. Active per token: ~37B
- 256 routed experts × ~2.4B params each ≈ 614B in experts alone
- Top-6 routing: only 2.3% of experts active per token
- Shared experts always run (additional ~4.8B)

### 2.2 Why Fused Kernels Are Non-Negotiable

The naive MoE loop:

```python
for expert_idx in range(256):           # 256 iterations
    mask = (topk_ids == expert_idx)     # scatter
    out[mask] = expert(hidden[mask])    # variable-size GEMM
```

This launches **256 × 3 = 768 tiny GEMMs** per MoE layer. Each GEMM is too small to saturate the GPU. Kernel launch overhead alone (~5μs × 768 ≈ 3.8ms) exceeds the actual compute time.

**Fused MoE** does it in one kernel:

```
1. Routing:   top-k selection + weight normalization        (one kernel)
2. Scatter:   assign tokens to experts via permutation      (fused)
3. GEMM:      batched expert computation (all 6 experts)    (one kernel)
4. Gather:    weighted combination of expert outputs        (fused)
```

Total: **2-3 kernel launches** instead of 768.

### 2.3 DeepGEMM: 300 Lines of CUDA, 1550 TFLOPS

From the [DeepGEMM repo](https://github.com/deepseek-ai/DeepGEMM):

**Core design philosophy:** The entire kernel is ~300 lines. Deliberately avoids CUTLASS/CuTe template complexity while borrowing the conceptual foundations.

**Two-level FP8 accumulation:**

```
FP8 tensor cores on Hopper retain ~14 bits of precision.
DeepGEMM promotes partial results to FP32 every N_C=128 MMA operations.
This prevents catastrophic precision loss in deep accumulation chains.
```

**MoE Grouped GEMM — two layouts:**

| Layout | Use case | How it works |
|--------|----------|-------------|
| **Contiguous** | Prefill/training | Tokens concatenated per expert, segment-aligned to M block size |
| **Masked** | Decode + CUDA graphs | Mask tensors mark valid portions — solves the "token distribution unknown at graph capture time" problem |

**Mega-kernel fusion** (5 ops in one launch):

```
EP dispatch → linear1 (FP8×FP4) → SwiGLU → linear2 (FP8×FP4) → EP combine
     ↑                                                              ↑
     └── NVLink communication overlapped with tensor core compute ──┘
```

### 2.4 Expert Parallel Load Balancing (EPLB)

Without EPLB, a small subset of "hot" experts receive 10× more tokens than average:

```
Without EPLB:  decode throughput = X
With EPLB:     decode throughput = 2.54× X
               prefill throughput = 1.49× X
```

vLLM uses **288 experts** (256 original + 32 redundant copies) to enable flexible rebalancing. The EPLB algorithm:

```
1. Each MoE forward records per-token expert load
2. Sliding window aggregates stats across EP ranks
3. At rebalance interval: compute new logical→physical expert mapping
4. Orchestrate weight shuffle WITHOUT model restart
```

**Hierarchical policy** (when nodes divide expert groups evenly):

```
Pack expert groups to nodes → replicate within node → distribute to GPUs
```

**Global policy** (fallback):

```
Replicate globally → assign to GPUs based on load histogram
```

---

## 3. Distributed Execution: Wide-EP and Communication Overlap

### 3.1 Why TP Is Wrong for DeepSeek, and What Replaced It

**The shift:** vLLM moved from tensor-parallel attention to **data-parallel attention + expert-parallel MoE**.

Why TP is suboptimal for MLA:

```
TP=8:  Each rank duplicates MLA latent projections (q_a_proj, kv_a_proj)
       Only Q/KV expansion (q_b_proj, kv_b_proj) is sharded
       128 heads ÷ 8 ranks = 16 heads/rank → FlashMLA needs multiples of 64
       → Padding to 64: 4× wasted compute in attention kernel

DP+EP: Each rank keeps all 128 heads (no padding)
       Attention runs independently per rank (no cross-rank sync)
       Only MoE layers need communication (all-to-all)
```

**Result:** Wide-EP achieves **5.2× decode speedup** over TP16 baseline.

### 3.2 DeepEP: Zero-SM Communication

From the [DeepEP repo](https://github.com/deepseek-ai/DeepEP):

**High-throughput kernels** (prefill):

```
NVLink-to-RDMA hybrid forwarding
~153 GB/s intranode (NVLink), 43-58 GB/s internode (RDMA)
Only 20 SMs needed to saturate both NVLink and IB bandwidth
Remaining ~112 SMs free for compute
```

**Low-latency kernels** (decode):

```
Pure RDMA with IBGDA (InfiniBand GPU Direct Async)
WQE (Work Queue Element) submission directly from GPU
Receive via hook-based mechanism: ZERO SM consumption
CUDA graph compatible
```

| Scenario | Dispatch Latency | Bandwidth |
|----------|-----------------|-----------|
| Intranode EP8, 128 tok/batch | **77 μs** | 98 GB/s RDMA |
| Internode EP64, 128 tok/batch | **173 μs** | 43 GB/s RDMA |
| Intranode EP8, 4096 tok/batch | — | 153 GB/s NVLink |

**FP8 dispatch, BF16 combine:** Dispatch operates in FP8 (lower precision acceptable for routing). Combine outputs BF16 (higher precision for final aggregation).

### 3.3 Dual Batch Overlap (DBO)

Splits the batch into two microbatches and pipelines communication with compute:

```
Timeline (MoE layer):

Microbatch 1:  ████ dispatch ████              ████ compute ████████ combine ████
Microbatch 2:              ████ dispatch ████              ████ compute ████████ combine ████
                                        ▲                                       ▲
                                   overlap zone                            overlap zone
```

| Metric | Without DBO | With DBO | Improvement |
|--------|------------|----------|-------------|
| Prefill throughput | baseline | +27-35% | 1.27-1.35× |
| Decode throughput (128 seq/device) | 12,929 tok/s | 17,552 tok/s | **1.35×** |
| Max batch before OOM | 8,192 tok/device | 16,384 tok/device | 2× |

Minimal gains below 64 tokens/device — DBO only matters at scale.

### 3.4 DualPipe: Training Pipeline Parallelism

DeepSeek's training uses bidirectional pipeline feeding:

```
                        Pipeline Bubble Comparison
────────────────────────────────────���───────────────────────
1F1B:     (PP-1) × (F + B)
ZB1P:     (PP-1) × (F + B - 2W)
DualPipe: (PP/2-1) × (F&B + B - 3W)    ← ~half the bubble
────────────────────────────────────────────────────────────
```

---

## 4. Hardware-Specific Kernel Dispatch

### 4.1 The Priority Table

From `vllm/platforms/cuda.py`, `_get_backend_priorities()`:

**B200 / GB200 (sm_100) with MLA:**

```
1. FLASHINFER_MLA         ← primary
2. CUTLASS_MLA
3. FLASH_ATTN_MLA
4. FLASHMLA
5. TRITON_MLA             ← fallback
   + sparse variants (FLASHINFER_MLA_SPARSE, FLASHMLA_SPARSE)
```

**H100 / H200 (sm_90) with MLA:**

```
1. FLASH_ATTN_MLA         ← primary
2. FLASHMLA
3. FLASHINFER_MLA
4. TRITON_MLA             ← fallback
```

**A100 (sm_80) with MLA:**

```
1. TRITON_MLA             ← only option (no dedicated MLA kernel)
```

> **This is why nobody deploys DeepSeek V3.2 for production on A100.**
> The 2-3× performance gap between Triton MLA and FlashAttn MLA directly translates to 2-3× cost difference.

### 4.2 V3.2 Sparse Attention (DSA)

**Stage 1 — Lightning Indexer:**

```
For each new query token:
  1. Compute index scores against ALL preceding tokens
  2. Select top-2048 tokens to attend to
  3. Uses FP8 batched matmuls in a single kernel launch
```

**Stage 2 — Fine-Grained Attention:**

```
  4. GPU partial sort for top-k selection
  5. Gather selected K/V entries
  6. Run full MLA attention on ONLY the selected 2048 tokens
```

**Tradeoff:**

```
Dense MLA:  O(L²) attention     → accurate, expensive at long context
Sparse MLA: O(L × 2048) attention → 2.7× kernel overhead from indexer
                                    but massive savings at L > 8K
```

The indexer's overhead means sparse MLA is **slower** than dense MLA for short contexts. Breakeven is around 8K tokens.

### 4.3 Blackwell (GB200/GB300) Game-Changers

```
┌─────────────────────────────────────────────────────┐
│              GB200 NVL72 Specifications              │
├─────────────────────────────────────────────────────┤
│ GPUs per rack:           72 Blackwell                │
│ NVLink bandwidth/GPU:    1,800 GB/s                  │
│ Aggregate all-to-all:    130 TB/s                    │
│ Aggregate all-reduce:    260 TB/s                    │
│ HBM per GPU:             192 GB HBM3e                │
│ HBM bandwidth:           8 TB/s                      │
│ FP4 tensor core TFLOPS:  ~4500                       │
│                                                       │
│ DeepSeek R1 at EP64: ~4 experts per GPU per layer    │
└─────────────────────────────────────────────────────┘
```

**FP4 on Blackwell:**

```
NVFP4 MoE dispatch: quantize activations to FP4 BEFORE all-to-all
→ 4× reduction in communication volume vs FP16
→ 1.8× prefill improvement over FP8

Accuracy impact (vs FP8):
  MMLU:     90.7% vs 90.8%  (-0.1%)
  GSM8K:    96.1% vs 96.3%  (-0.2%)
  AIME2024: 80.0% vs 80.0%  (identical)
```

**Kernel fusions on Blackwell:**

```
RoPE + Quant + Q_Write (decode) → single kernel, eliminates intermediate HBM round-trips
Concat_K optimization → warp-based processing + vectorized memory + L2 prefetching
```

**Counterintuitive finding:** Reducing GPU count can improve prefill throughput by reducing communication overhead. MLA and MoE throughput plateau at ~64K token batch sizes, so 2-GPU serving can saturate compute on GB200.

---

## 5. Production Numbers That Matter

### 5.1 Throughput by Hardware

| GPU Config | Prefill tok/s/GPU | Decode tok/s/GPU | Cost per M Output Tokens |
|-----------|-------------------|------------------|-------------------------|
| 8× H100 SXM (TP8) | ~7,200 | ~1,400 | ~$0.60 |
| 96× H100 (EP72) | 57,674/node | 22,282/node | ~$0.20 |
| 8× H200 (Wide-EP) | — | **2,200** | ~$0.20 |
| GB200 NVL72 (FP8) | **26,156** | **13,386** | ~$0.10 |
| GB300 (FP4+TP2) | **7,360** | — | — |

### 5.2 DeepSeek's Own Production Stats

```
Average context length:        4,989 tokens
Cache hit rate:                56.3%
MTP acceptance rate:           80-90% (second token)
MTP throughput boost:          1.8×
Training MFU:                  38.9% (~385 TFLOPS causal on H800)
Training cost:                 2.788M H800 GPU hours for 14.8T tokens
```

### 5.3 The Decode Bottleneck (Hard Numbers)

From [arxiv 2503.08311](https://arxiv.org/html/2503.08311v2), profiled on H100:

```
At maximum batch sizes:
  > 50% of attention kernel cycles STALL on data access
  L1 cache hit rate:  < 12%
  L2 cache hit rate:  < 2%
  Average warp usage: < 35% (despite DRAM near-saturation)
```

The GPU is fundamentally **memory-starved** during decode. Tensor cores sit idle waiting for HBM. This is why HBM bandwidth (not TFLOPS) is the primary metric for decode hardware selection.

### 5.4 FP8 KV Cache: Not Always a Win

From vLLM contributor profiling on H200, TP8, context=3200:

```
FP8 KV:  flash_fwd_splitkv_mla_fp8_sparse_kernel  → step latency 353ms
BF16 KV: sparse_attn_fwd_kernel                    → step latency 280ms
```

**FP8 KV hurts prefill by 0.8×** but helps decode at low concurrency (2× more cache capacity → larger batches → better throughput). The tradeoff depends on your prefill:decode ratio.

### 5.5 MLA's Economic Impact

```
Without MLA (standard MHA):
  KV cache per token: 32,768 values × 2 bytes = 65 KB
  8× H200 (400 GB cache budget): max ~6M tokens cached
  At 32K context: ~190 concurrent users

With MLA:
  KV cache per token: 576 values × ~1.3 bytes (FP8+scales) = 656 bytes
  8× H200 (400 GB cache budget): max ~610M tokens cached
  At 32K context: ~19,000 concurrent users
```

**100× more concurrent users** at the same context length, on the same hardware.

---

## 6. Open Problems and Active Debates

### 6.1 The Absorbed/Un-absorbed Switching Problem

```
Short context prefill:  un-absorbed saves 3.36× FLOPs (compute-bound)
Long context prefill:   absorbed saves memory bandwidth (bandwidth-bound)
Crossover point:        depends on batch size, GPU arch, context length
Status:                 nobody has implemented automatic switching
```

### 6.2 TP Head Padding on Hopper

```
FlashMLA-Sparse requires head count = multiple of 64
128 heads ÷ TP8 = 16 heads/rank → pad to 64 → 4× wasted compute
Fix: use DP attention (128 heads/rank, no padding)
Status: vLLM recommends DP attention for V3.2 on Hopper
```

### 6.3 EPLB Under Distribution Shift

```
All EPLB experiments: tested on in-distribution data
Real-world:           workload varies by time of day, user base, topic
Problem:              rebalancing lag when expert load distribution shifts suddenly
Status:               untested in production with real variability
```

### 6.4 DBO Generalization to N-Way Overlap

```
Current: 2 microbatches (hardcoded)
Proposed: N-way overlap (XBO) — vLLM issue #30105
Benefit: better communication hiding at larger EP sizes
Status: under development
```

### 6.5 Sparse Attention Indexer Overhead

```
Dense MLA layer:  kernel time = X
Sparse MLA layer: kernel time = 2.7× X  (indexer + sparse attention)
Breakeven:        ~8K tokens
Status:           V3.2 uses sparse by default; suboptimal for short context
                  vLLM #31473 tracking optimization
```

### 6.6 Register Spilling Across Implementations

```
Problem:    MLA head_dim=576 overflows GPU register file
Impact:     10-100× latency penalty per spilled register access
Solutions:  warp specialization (FlashMLA), BSR layout (FlashInfer),
            automatic tiling (TileLang), compiler autotuning (Triton)
Status:     active competition between kernel implementations
```

### 6.7 Expert-Aware Scheduling

```
Current:    scheduler treats all requests identically
Proposal:   if request A routes to experts 0-31 and request B routes to
            experts 224-255, co-schedule them for natural load balance
Problem:    requires router prediction BEFORE the forward pass (chicken-and-egg)
Status:     no production implementation exists
```

---

## 7. Expert-Level Questions

These are the questions that distinguish surface-level understanding from technical mastery. Grouped by depth.

### Architecture & Kernel Design

- In absorbed-pathway MLA, the Q transformation `Q' = Q · (W^UK)^T` changes the effective query dimension from 192 to 512. How does this affect the arithmetic intensity of the attention kernel, and why does it make the un-absorbed pathway preferable at short context lengths?

- FlashMLA stores the RoPE component in BF16 while quantizing the NoPE latent to FP8. What happens to attention score accuracy if you quantize the RoPE component? Why is positional information more sensitive than content information to quantization noise?

- DeepGEMM uses two-level FP8 accumulation with promotion every N_C=128 MMA operations. What's the precision-throughput tradeoff of that interval? At N_C=64 you get better precision but more promotion overhead; at N_C=256 you risk catastrophic accumulation error. How would you determine the optimal N_C for a given expert GEMM shape?

- The masked layout in DeepGEMM solves CUDA graph compatibility for MoE by pre-allocating for all possible token distributions. What's the memory overhead of this approach vs contiguous layout, and at what batch size does the overhead become unacceptable?

### Distributed Systems

- With EP64 on NVL72, each GPU owns ~4 experts per layer. If the router sends 60% of tokens to 10% of experts, what's the maximum theoretical decode throughput given that the bottleneck GPU must process 6× the average load? How does EPLB's redundant expert pool (288 vs 256) change this bound?

- DeepEP's low-latency kernels achieve 77μs dispatch at EP8. The IBGDA hook-based receive consumes zero SMs. But the dispatch still requires SM resources for WQE submission. How many SMs does dispatch consume, and at what EP size does dispatch SM consumption become the bottleneck rather than network latency?

- DualPipe reduces pipeline bubbles by ~50% during training. Why isn't this technique used during inference? What property of the inference workload (single-step autoregressive generation vs multi-step training) makes bidirectional pipeline feeding inapplicable?

- When EPLB rebalances experts, the CUDA graphs captured with old routing tables become invalid. What is the cost of re-capturing graphs for all active batch sizes, and is there a way to parameterize expert assignment within a captured graph?

### Memory & Scheduling

- MLA reduces per-token KV cache from 65KB to 656 bytes, enabling 100× more concurrent users. But the `kv_b_proj` expansion during decode adds ~O(batch × seq_len × kv_lora_rank × num_heads × head_dim) FLOPs per step. At what concurrency level does the expansion compute exceed the memory bandwidth savings? Is there a closed-form expression for this crossover?

- vLLM's V1 scheduler uses a greedy policy: maximize tokens per step. Consider two requests arriving simultaneously: one with 1K prompt, one with 100K prompt. The greedy scheduler starts both. Shortest-job-first would fully serve the 1K request first (freeing blocks), then start the 100K. Under what workload distributions does SJF outperform greedy for P99 latency, and why doesn't vLLM implement it?

- Prefix caching with MLA: a standard 16-token block hashes to the same value for identical prefixes. But MLA's latent representation is computed from the *model weights*, not just the token IDs. If you fine-tune the model (changing weights), do prefix cache entries become invalid? How should cache invalidation work across model versions?

- The scheduler's `max_prefill_tokens` limits prefill chunk size to bound decode latency. But chunked prefill forces the attention kernel to handle variable-length sequences with different KV cache states per chunk. What is the overhead of chunk boundary bookkeeping in the attention metadata, and does it scale linearly with the number of chunks?

### Quantization & Numerical Precision

- FP8 KV cache hurts prefill by 0.8× on H200 but helps decode. The mechanism: FP8 attention kernels have higher instruction count per element (dequant + scale). During prefill (compute-bound), this extra instruction cost is visible. During decode (bandwidth-bound), the 2× bandwidth savings dominate. At what batch size does the crossover happen on H100 vs H200, and how does this interact with MLA's absorption trick?

- NVFP4 on Blackwell reduces all-to-all communication volume by 4× for MoE dispatch. But FP4 has only 3 mantissa bits. Per-token-group scaling (groups of 128) helps, but expert activations have different distributions for different tokens. How does quantization error in the dispatch path propagate through the expert GEMMs? Is there a formal bound on the output error?

- DeepSeek V3 was trained with FP8 expert weights from the start — the model was designed for FP8 inference. But the MLA projections (q_a_proj, kv_a_proj, kv_b_proj, q_b_proj) are BF16. If you quantize `kv_b_proj` to FP8, every cached latent gets expanded through a quantized matrix. The error is `‖kv_b_proj_fp8 · kv_c - kv_b_proj_bf16 · kv_c‖`. With rank-512 bottleneck, do small per-element errors accumulate or cancel? What's the empirical quality degradation on downstream tasks?

### Systems Performance

- The "memory gap" paper shows <35% warp usage during decode despite DRAM saturation. This implies the memory controller is the bottleneck, not the SMs. If NVIDIA doubled the number of HBM channels (doubling bandwidth) without changing SM count, would decode throughput double? Or is there a secondary bottleneck (L2 cache, NoC, TLB) that would become visible?

- CUDA graph capture for decode requires padding to fixed batch sizes. If actual batch=173 and nearest graph is padded to 256, you waste 32% of compute. The optimal set of graph sizes depends on the batch size distribution, which varies by workload. Can you formulate graph size selection as an optimization problem? What's the objective function, and is it solvable online?

- GB200 NVL72 has 130 TB/s aggregate all-to-all bandwidth across 72 GPUs. DeepSeek V3.2 with EP64 moves `batch_size × hidden_size × sizeof(fp8)` bytes per dispatch. At batch=4096: 4096 × 7168 × 1 = 28MB per dispatch. At 130 TB/s, this takes ~0.2μs. The actual measured latency is 77μs (EP8 intranode). Where do the other 76.8μs go? (Hint: software stack overhead, synchronization barriers, and PCIe latency for RDMA setup.)

---

## 8. Frontier Research: What's Coming Next

### 8.1 FlashAttention-3 Internals (Hopper)

Three techniques that define the state of the art:

**Warp specialization:**

```
Producer warps:  async TMA loads from HBM → shared memory
Consumer warps:  WGMMA (Warp-Group Matrix Multiply Accumulate)
Register trick:  setmaxnreg dynamically gives compute warps more registers
```

**Ping-pong scheduling:**

```
Warpgroup A:  ████ GEMM ████████       ████ GEMM ████████
Warpgroup B:       ████ softmax ████        ████ softmax ████
                   ↑ overlapped ↑            ↑ overlapped ↑

Why: exp() has 256× lower throughput than matmul on H100.
Ping-pong hides softmax behind the next GEMM.
```

**FP8 with incoherent processing:**

```
Before quantization:  Q' = Q·M,  K' = K·M   (M = random orthogonal matrix)
Attention:            Q'·K'^T = Q·MM^T·K^T = Q·K^T  (mathematically identical)
Effect:               Spreads outliers across dimensions → 2.6× lower quant error
```

**Numbers:** FP16 reaches 740 TFLOPS (75% H100 utilization). FP8 approaches 1.2 PFLOPS. 1.5-2.0× speedup over FA2 forward.

### 8.2 Blackwell SM100: The TMEM Revolution

The single biggest hardware change for attention kernels:

```
TMEM: 256KB dedicated memory per SM, physically next to tensor cores
      ↓
Tensor cores access TMEM WITHOUT competing for register file bandwidth
      ↓
tcgen05 instruction: direct tensor core ↔ TMEM data movement
      ↓
Eliminates the register spilling problem that plagues MLA on Hopper
```

CUTLASS 4.x adds SM100 MoE grouped GEMM with blockscaled variants for all microscaling types (FP4, FP8, MXFP4, MXFP6).

### 8.3 Speculative Decoding for MoE: Counterintuitive Results

**MoESD (NeurIPS 2025 Spotlight):** Under medium batch sizes, MoE models benefit *more* from speculative decoding than dense models. As sparsity increases (the industry trend), the batch size range where SD works actually *broadens*.

```
Key insight: "target efficiency"
─────────────────────────────────
High acceptance rate ≠ system-level speedup for MoE.
The standard assumption that verification cost is constant
(valid for dense) breaks for MoE because:
  - Different draft tokens may route to different experts
  - Expert load imbalance during verification varies per draft sequence
  - The marginal cost of verifying one more token depends on routing
```

**DeepSeek MTP numbers (production):**

```
MTP module:  14B additional params (11.5B unique + 2.5B shared)
             Includes its own 256-expert MoE layer

16× H200:   3-token MTP → 2.18 avg acceptance length, +60% throughput
128× H200:  2-token MTP → +14.2% throughput
Acceptance:  >80% for first speculated token
Decode boost: ~1.8×
```

**EAGLE-3 (NeurIPS 2025):** Tri-layer feature fusion (early/mid/late layers). Average acceptance length 4.05-7.5 tokens. 4.1-6.5× speedup at temperature 0.

**MoE-Spec:** Decouples speculation depth from memory overhead by enforcing fixed expert capacity limit per layer during verification. 10-30% higher throughput than EAGLE-3 by dropping rarely-used experts.

### 8.4 The Disaggregation Stack: PD → AFD

The serving architecture is evolving in stages:

```
2023:  Aggregated (prefill + decode on same GPU)
       └─ Problem: prefill interference destroys decode latency

2024:  PD Disaggregated (DistServe, OSDI 2024)
       └─ Separate prefill and decode GPU pools
       └─ 7.4× more requests or 12.6× tighter SLO
       └─ Problem: still suboptimal for MoE (FFN is compute-bound,
          attention is memory-bound, but both run together)

2025:  AFD — Attention-FFN Disaggregated
       └─ Separate attention (memory-bound) and FFN/experts (compute-bound)
       └─ For MoE: existing all-to-all communication absorbs AFD transfer
          costs "almost for free"
       └─ StepFun: 4,039 decode tok/s/GPU on 321B MoE under 50ms TPOT
       └─ vLLM RFC: github.com/vllm-project/vllm/issues/22799
```

**DuetServe** achieves disaggregation-level isolation on a **single GPU** via adaptive SM partitioning: attention-aware roofline model predicts latency → dynamic SM optimizer → interruption-free execution. 1.3× throughput vs SOTA while maintaining decode latency.

### 8.5 NVFP4: The Blackwell Quantization Frontier

```
┌──────────────────────────────────────────────────────┐
│                   Memory Comparison                   │
├──────────────┬────────────┬──────────────────────────┤
│ Format       │ DeepSeek V3�� Reduction vs FP16        │
├──────────────┼────────────┼──────────────────────────┤
│ FP16         │ 1,340 GB   │ baseline                 │
│ FP8          │   690 GB   │ 1.9×                     │
│ NVFP4        │   415 GB   │ 3.2×                     │
└──────────────┴────────────┴──────────────────────────┘

Accuracy (vs FP8):
  MMLU:         90.7% vs 90.8%  (-0.1%)
  LiveCodeBench: <1% degradation
  MBPP:          <1% degradation
  Ruler 64K:     <1% degradation

Key: NVFP4 uses E4M3 FP8 scaling factors (more granular than MXFP4)
     → 5% higher accuracy than MXFP4 on LLaMA 3.3 70B

KV cache with NVFP4: dequantized to FP8 before attention
  → Up to 3× TTFT reduction vs FP8 KV
  → 50% memory reduction vs FP8 KV
```

### 8.6 Expert Offloading: Single-GPU Serving

**KTransformers (SOSP 2025):** Runs DeepSeek R1 671B on **single 24GB GPU + 382GB DRAM**.

```
CPU/GPU hybrid: experts on CPU (AMX-specialized kernels), attention on GPU
"Expert Deferral": strategically overlaps CPU/GPU compute
  → CPU utilization: <75% → ~100%
  → 1.45× additional throughput, <0.5% accuracy drop

Prefill: 4.62-19.74× speedup over naive offloading
Decode:  1.25-4.09× speedup
```

**SpecMoEOff:** Combines speculative decoding with expert offloading — uses speculative tokens to enlarge workload per expert, improving hardware utilization. 2.5× decode throughput over SOTA offloading.

### 8.7 TransMLA: Retrofitting MLA onto Any Model

**TransMLA (NeurIPS 2025 Spotlight):** Converts any GQA model (LLaMA, Qwen, Mistral) to MLA format:

```
LLaMA-2-7B:  93% KV cache compression, only 6B tokens to fine-tune
             10.6× speedup at 8K context
             Directly benefits from FlashMLA/FlashInfer MLA kernel ecosystem

MHA2MLA:     0.3-0.6% of original training data to retrofit
             92.19% KV cache reduction, 0.5% LongBench performance drop
```

This means MLA is not just a DeepSeek-specific optimization — it's becoming a general technique that any model can adopt.

---

## 9. References

### DeepSeek Official Repos & Papers

- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
- [FlashMLA — Efficient MLA Decoding Kernel](https://github.com/deepseek-ai/FlashMLA)
- [DeepGEMM — FP8 GEMM Library](https://github.com/deepseek-ai/DeepGEMM)
- [DeepEP — Expert Parallelism Communication](https://github.com/deepseek-ai/DeepEP)
- [EPLB — Expert Parallel Load Balancer](https://github.com/deepseek-ai/EPLB)

### vLLM Engineering Blogs

- [Large Scale Serving: DeepSeek @ 2.2k tok/s/H200 with Wide-EP](https://blog.vllm.ai/2025/12/17/large-scale-serving.html)
- [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html)
- [DeepSeek-V3.2-Exp in vLLM](https://vllm.ai/blog/deepseek-v3-2)
- [DeepSeek-V3.2 on GB300](https://vllm.ai/blog/gb300-deepseek)
- [Wide-EP on GB200 Part 1](https://vllm.ai/blog/dsr1-gb200-part1)
- [Blackwell InferenceMAX](https://vllm.ai/blog/blackwell-inferencemax)

### LMSYS / SGLang

- [Deploying DeepSeek with PD Disaggregation on 96 H100 GPUs](https://www.lmsys.org/blog/2025-05-05-large-scale-ep/)
- [Deploying DeepSeek on GB200 NVL72 Part II](https://www.lmsys.org/blog/2025-09-25-gb200-part-2/)

### NVIDIA

- [GB200 NVL72 and Dynamo for MoE Models](https://developer.nvidia.com/blog/how-nvidia-gb200-nvl72-and-nvidia-dynamo-boost-inference-performance-for-moe-models/)
- [Blackwell World-Record DeepSeek R1 Performance](https://developer.nvidia.com/blog/nvidia-blackwell-delivers-world-record-deepseek-r1-inference-performance/)
- [Scaling Wide-EP on NVL72](https://developer.nvidia.com/blog/scaling-large-moe-models-with-wide-expert-parallelism-on-nvl72-rack-scale-systems/)
- [Introducing Dynamo](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/)

### Research Papers

- [Mind the Memory Gap: GPU Bottlenecks in Large-Batch LLM Inference](https://arxiv.org/html/2503.08311v2)
- [Insights into DeepSeek-V3: Scaling Challenges and Hardware Reflections (ISCA 2025)](https://arxiv.org/html/2505.09343v1)
- [LLM Inference Unveiled: Roofline Model Insights](https://arxiv.org/html/2402.16363v4)
- [Foundry: Template-Based CUDA Graph Context Materialization](https://arxiv.org/html/2604.06664v1)
- [NCCL EP: Unified Expert Parallel Communication API](https://arxiv.org/html/2603.13606)
- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608)
- [FlashInfer: Efficient and Customizable Attention Engine (MLSys 2025 Best Paper)](https://arxiv.org/abs/2501.01005)
- [DistServe: Disaggregating Prefill and Decoding (OSDI 2024)](https://arxiv.org/abs/2401.09670)
- [DuetServe: Disaggregation on a Single GPU](https://arxiv.org/abs/2511.04791)
- [MoESD: Speculative Decoding for Sparse MoE (NeurIPS 2025)](https://arxiv.org/abs/2505.19645)
- [MoE-Spec: Expert Budgeting for Speculative Decoding](https://arxiv.org/abs/2602.16052)
- [EAGLE-3: Tri-Layer Feature Fusion (NeurIPS 2025)](https://arxiv.org/abs/2503.01840)
- [TransMLA: Multi-Head Latent Attention Is All You Need (NeurIPS 2025)](https://arxiv.org/abs/2502.07864)
- [MHA2MLA: Towards Economical Inference](https://arxiv.org/abs/2502.14837)
- [Native Sparse Attention (DeepSeek)](https://arxiv.org/abs/2502.11089)
- [KTransformers: CPU/GPU Hybrid MoE Inference (SOSP 2025)](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/)
- [KV-Compress: Paged KV-Cache Compression](https://arxiv.org/abs/2410.00161)
- [SpecMoEOff: Hiding Offloading Latency with Speculative Decoding](https://arxiv.org/abs/2508.21706)

### Industry Blogs & Engineering

- [Red Hat: Enhancing DeepSeek with MLA and FP8 in vLLM](https://www.redhat.com/en/blog/enhancing-deepseek-models-mla-and-fp8-optimizations-vllm)
- [Red Hat: Scaling DeepSeek MoEs with vLLM and llm-d](https://developers.redhat.com/articles/2025/09/08/scaling-deepseek-style-moes-vllm-and-llm-d-using-wide-ep)
- [MoE Inference Economics from First Principles](https://www.tensoreconomics.com/p/moe-inference-economics-from-first)
- [Epoch AI: MoE vs Dense Models Inference](https://epoch.ai/gradient-updates/moe-vs-dense-models-inference)
- [Meta: Scaling LLM Inference with TP, CP, EP](https://engineering.fb.com/2025/10/17/ai-research/scaling-llm-inference-innovations-tensor-parallelism-context-parallelism-expert-parallelism/)
- [Unified FP8 for MoE RL (LMSYS)](https://www.lmsys.org/blog/2025-11-25-fp8-rl/)
- [NVIDIA: NVFP4 KV Cache Optimization](https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/)
- [Disaggregated Inference: 18 Months Later](https://haoailab.com/blogs/distserve-retro/)
- [Accelerating SGLang with MTP](https://www.lmsys.org/blog/2025-07-17-mtp/)

### Community & Technical Discussions

- [FlashInfer 0.2 Release](https://flashinfer.ai/2024/12/16/flashinfer-v02-release.html)
- [Dissecting FlashInfer Internals](https://ydnyshhh.github.io/posts/flash_infer/)
- [Understanding MLA — planetbanatt](https://planetbanatt.net/articles/mla.html)
- [DeepSeek MLA — Lior Sinai](https://liorsinai.github.io/machine-learning/2025/02/22/mla.html)
- [vLLM GitHub #31473: V3.2 Optimization Tracking](https://github.com/vllm-project/vllm/issues/31473)
- [vLLM GitHub #31368: V3.2 vs V3.1 Performance Regression](https://github.com/vllm-project/vllm/issues/31368)
- [vLLM AFD RFC](https://github.com/vllm-project/vllm/issues/22799)
- [SGLang DeepSeek V3.2 / GLM-5 Optimization Roadmap](https://github.com/sgl-project/sglang/issues/15025)
