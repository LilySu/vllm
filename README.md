# vLLM Barebones

A from-scratch minimal LLM inference engine following vLLM's architecture and conventions. Supports DeepSeek V3.2 and GLM-4 MoE (GLM5) on a single NVIDIA GPU.

## What this is

A clean-room implementation of the core components needed to serve large language models with continuous batching and prefix caching. No parallelism, no Docker, no multiprocessing — just the essential inference loop.

## What this is not

This is not a fork of vLLM. It follows the same directory structure and naming conventions so that concepts transfer, but the code is written from scratch for clarity.

## Architecture

```
vllm/
├── config/              Configuration dataclasses
│   └── __init__.py      ModelConfig, CacheConfig, SchedulerConfig, EngineConfig
│
├── entrypoints/         User-facing interfaces
│   ├── cli.py           Command-line: load model, run prompt, print output
│   └── openai/
│       └── api_server.py   OpenAI-compatible request/response schemas (HTTP TODO)
│
├── engine/
│   └── engine.py        LLMEngine — the main loop
│                         add_request() → step() → collect outputs
│
├── core/                Scheduling and memory management
│   ├── scheduler.py     Continuous batching (prefill + decode interleaving)
│   ├── block_manager.py Paged block allocator with prefix cache hash table
│   └── kv_cache.py      GPU tensor storage for K/V across all layers
│
├── worker/
│   └── model_runner.py  Prepares GPU tensors, runs forward pass, samples tokens
│
├── model_executor/
│   ├── model_loader/    Load HuggingFace checkpoints into model instances
│   ├── models/
│   │   ├── registry.py  Architecture name → model class mapping
│   │   ├── deepseek_v3.py  DeepSeek V3.2 (MLA + MoE)
│   │   └── glm.py       GLM-4 MoE (standard attention + MoE)
│   └── layers/          Building blocks
│       ├── linear.py         Dense layers (no TP sharding)
│       ├── layernorm.py      RMSNorm
│       ├── activation.py     SiLU+Mul (SwiGLU)
│       ├── rotary_embedding.py  RoPE + DeepSeek YaRN scaling
│       ├── vocab_embedding.py   Token embedding + LM head
│       ├── logits_processor.py  Hidden states → vocabulary logits
│       ├── mla.py            Multi-Head Latent Attention (DeepSeek)
│       └── fused_moe.py      Mixture of Experts with routing
│
├── attention/
│   └── __init__.py      Paged attention interface + metadata schema
│
├── sampling/
│   └── __init__.py      Temperature, top-k, top-p sampling
│
└── platforms/
    └── __init__.py      CUDA detection
```

## Execution flow

```
CLI (cli.py)
 → EngineConfig
 → LLMEngine.__init__()
    → load_model()           # HF config → registry → model class → instantiate
    → profile GPU memory     # how many KV cache blocks fit?
    → KVCache()              # allocate GPU tensors
    → BlockManager()         # paged block allocator + prefix cache
    → Scheduler()            # continuous batching logic
    → ModelRunner()          # owns model + KV cache + sampler
 → engine.add_request(prompt_tokens, sampling_params)
 → engine.step()  # repeat until done
    → scheduler.schedule()   # pick batch: prefill chunks + decode tokens
    → model_runner.execute() # prepare tensors → model.forward() → sample
    → collect outputs, check stop conditions
 → detokenize and return
```

## Key concepts

### Continuous batching
Instead of processing one request at a time, the scheduler interleaves prefill (processing new prompts) and decode (generating tokens) across multiple requests in each step. This keeps the GPU busy even when some requests are waiting.

### Paged KV cache
GPU memory for the KV cache is divided into fixed-size blocks (default 16 tokens). Blocks are allocated on demand and freed when requests finish. This avoids reserving worst-case memory per request.

### Prefix caching
When a block is completely filled, its content is hashed. If a future request has the same prefix (e.g. identical system prompt), the existing block is reused — skipping both the memory allocation and the prefill computation for those tokens.

### MLA (Multi-Head Latent Attention)
DeepSeek V3.2's attention compresses K and V into a low-rank latent space before caching. This reduces KV cache size by ~56x compared to standard multi-head attention, enabling 164K context length.

### MoE (Mixture of Experts)
Both DeepSeek V3.2 (256 experts, top-6) and GLM5 use sparse MoE layers where only a subset of experts activate per token. This gives the model more parameters without proportionally increasing compute.

## Status

| Component | Status |
|-----------|--------|
| Config | Implemented |
| Block manager + prefix caching | Implemented |
| KV cache (GPU tensors) | Implemented |
| Scheduler (continuous batching) | Implemented |
| Sampler (temperature, top-k, top-p) | Implemented |
| Model runner | Implemented (naive attention, no paged kernel) |
| Engine loop | Implemented |
| CLI entry point | Implemented |
| DeepSeek V3.2 model architecture | Implemented (forward pass, weight loading TODO) |
| GLM-4 MoE model architecture | Implemented (forward pass, weight loading TODO) |
| MLA attention | Implemented (naive, no KV cache integration) |
| MoE layer | Implemented (naive loop, no fused kernel) |
| Paged attention kernel | Interface defined, kernel TODO |
| Weight loading (safetensors) | Interface defined, mapping TODO |
| OpenAI HTTP server | Schema defined, server TODO |
| CUDA kernels | Interface documented in csrc/README.md |

## What's needed to run inference

1. **Weight loading** — map HF checkpoint tensor names to model parameters
2. **Paged attention kernel** — integrate a CUDA kernel or use `torch.nn.functional.scaled_dot_product_attention` as a bridge
3. **KV cache integration in MLA/attention** — wire the block tables into the forward pass

## Usage (once weight loading is implemented)

```bash
python -m vllm.entrypoints.cli \
    --model deepseek-ai/DeepSeek-V3 \
    --prompt "Explain quantum computing in one sentence." \
    --max-tokens 64 \
    --temperature 0
```
