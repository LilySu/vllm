# vLLM Stripped Fork: DeepSeek + GLM on NVIDIA CUDA

A lean fork of [vLLM](https://github.com/vllm-project/vllm) stripped to only support **DeepSeek** and **GLM** model families on **NVIDIA CUDA GPUs** (A100, RTX 6000 Ada, H100/H200, B200).

## Target Hardware

| GPU | Compute Capability | FP8 | MLA Acceleration | DSV3 Fused Kernels |
|-----|-------------------|-----|------------------|-------------------|
| A100 | sm_80 | No | Triton fallback | No (sm_90+ required) |
| RTX 6000 Ada | sm_89 | Yes | Triton fallback | No |
| H100 / H200 | sm_90 | Yes | FlashAttn MLA, FlashMLA | Yes |
| B200 | sm_100 | Yes | FlashInfer MLA, CUTLASS MLA | Yes + NVFP4 |

## Supported Models

### Text Generation
| Architecture | Module | Notes |
|-------------|--------|-------|
| `ChatGLMModel` | chatglm | ChatGLM2/3 |
| `ChatGLMForConditionalGeneration` | chatglm | ChatGLM2/3 |
| `DeepseekForCausalLM` | deepseek_v2 | DeepSeek V1 |
| `DeepseekV2ForCausalLM` | deepseek_v2 | DeepSeek V2 |
| `DeepseekV3ForCausalLM` | deepseek_v2 | DeepSeek V3 |
| `DeepseekV32ForCausalLM` | deepseek_v2 | DeepSeek V3.2 |
| `GlmForCausalLM` | glm | GLM base |
| `Glm4ForCausalLM` | glm4 | GLM-4 |
| `Glm4MoeForCausalLM` | glm4_moe | GLM-4 MoE |
| `Glm4MoeLiteForCausalLM` | glm4_moe_lite | GLM-4 MoE Lite (uses MLA) |
| `GlmMoeDsaForCausalLM` | deepseek_v2 | GLM MoE DSA hybrid |

### Speculative Decoding
| Architecture | Module |
|-------------|--------|
| `Eagle3DeepseekV2ForCausalLM` | deepseek_eagle3 |
| `Eagle3DeepseekV3ForCausalLM` | deepseek_eagle3 |
| `EagleDeepSeekMTPModel` | deepseek_eagle |
| `DeepSeekMTPModel` | deepseek_mtp |
| `Glm4MoeMTPModel` | glm4_moe_mtp |
| `Glm4MoeLiteMTPModel` | glm4_moe_lite_mtp |

### Tool Calling Parsers
- `deepseek_v3`, `deepseek_v31`, `deepseek_v32`
- `glm45`, `glm47`

## What Was Removed vs. Upstream vLLM

### Removed (~209K lines deleted, 349 files changed)

| Category | What was removed | Impact |
|----------|-----------------|--------|
| **Model architectures** | 252 model files (Llama, Qwen, Gemma, Mistral, Phi, etc.) | Only DeepSeek + GLM + their dependencies remain |
| **Non-CUDA platforms** | ROCm, CPU, XPU, TPU platform backends and detection | NVIDIA CUDA is the only supported platform |
| **CUDA architectures** | sm_70, sm_72, sm_75, sm_86, sm_87 | Only sm_80, sm_89, sm_90, sm_100 compiled |
| **ROCm kernels** | `csrc/rocm/` directory | No AMD GPU kernel sources |
| **CPU kernels** | `csrc/cpu/` directory | No CPU inference kernel sources |
| **Attention backends** | ROCm attention (4 files), CPU attention, XPU MLA, ROCm MLA (4 files) | 8 non-CUDA backend files removed |
| **Tool parsers** | 29 non-DeepSeek/GLM parser files | Only DeepSeek and GLM tool parsers remain |
| **Embedding models** | All embedding model registry entries | No embedding/retrieval support |
| **Multimodal models** | All multimodal model registry entries | No vision/audio/OCR model support |
| **Reward/Classification** | All reward and classification model entries | No reward modeling or classification |
| **Transformers backend** | All transformers backend model entries | No HuggingFace Transformers fallback |
| **CMake ROCm support** | HIP detection, ROCm debug flags, `_rocm_C` target | CUDA-only CMake build |
| **Jinja templates** | 28 non-DeepSeek/GLM templates from examples/ | Only ChatGLM, ChatML, DeepSeek, GLM4 templates remain |
| **Transformer configs** | 42 model config files (Arctic, Bagel, Falcon, etc.) | Only chatglm.py and eagle.py remain |
| **Multimodal processors** | 26 processor files (vision, audio, OCR) | All removed |
| **Chat templates** | 6 non-DeepSeek/GLM chat templates | Only basic and ChatML remain |
| **Tokenizers** | 4 model-specific tokenizers (Mistral, Grok2, Kimi, Qwen VL) | Only DeepSeek V3.2 and HF remain |
| **Renderers** | 3 model-specific renderers (Grok2, Mistral, Terratorch) | Only DeepSeek V3.2 and HF remain |
| **Reasoning parsers** | 15 non-DeepSeek/GLM reasoning parsers | Only DeepSeek R1, V3, and GLM45 remain |
| **Rotary embeddings** | 6 model-specific RoPE variants (Llama3/4, Gemma4, Phi3, TeleChat3) | DeepSeek scaling + generic variants remain |
| **Multimodal assets** | audio.py, image.py, video.py | Text-only models |
| **Docker** | 7 non-CUDA Dockerfiles (ROCm, CPU, TPU, XPU, ppc64le, s390x) | Only main CUDA Dockerfile |
| **Requirements** | 7 non-CUDA requirements files | Only CUDA, common, dev, lint, docs |
| **BuildKite CI** | Non-CUDA hardware tests and scripts | Only CUDA test infrastructure |
| **Model-specific utils** | vllm/utils/mistral.py | Removed |
| **Pooling examples** | Entire examples/pooling/ directory | No embedding model support |
| **Offline examples** | 10 model-specific examples (Qwen, Mistral, multimodal, LoRA) | Generic infrastructure examples remain |

### Kept (Intentionally Left as Dead Code)

These subsystems are too deeply coupled to the engine to remove safely. They have zero runtime cost when unused:

| Subsystem | Why kept | References |
|-----------|----------|------------|
| `vllm/lora/` | Woven into request pipeline, model runner, worker | 107 files |
| `vllm/multimodal/` | Imported in scheduler, worker, model runner | 246 files |
| `vllm/v1/structured_output/` | Coupled to engine request pipeline | 21 files |
| `csrc/mamba/` | Compiled but never called; `torch_bindings.cpp` is high-churn | 1 kernel |
| Mamba attention backends | Enum entries have zero cost; removing needs engine edits | 5 files |

### Optimization Kernels Preserved

All kernels relevant to DeepSeek and GLM are intact:

| Kernel | Location | Purpose |
|--------|----------|---------|
| **MLA (Multi-Head Latent Attention)** | `vllm/model_executor/layers/mla.py` + `csrc/attention/mla/` | DeepSeek V3 attention |
| **Fused MoE** | `vllm/model_executor/layers/fused_moe/` (29 files) | Expert routing and computation |
| **MoE CUDA kernels** | `csrc/moe/` (18 files incl. DSV3 router GEMMs) | GPU-accelerated MoE |
| **DSV3 fused A-GEMM** | `csrc/dsv3_fused_a_gemm.cu` | DeepSeek V3-specific fused kernel (sm_90+) |
| **Paged Attention** | `csrc/attention/paged_attention_v1.cu`, `v2.cu` | Core attention kernel |
| **MLA CUTLASS** | `csrc/attention/mla/` | CUTLASS-based MLA for Blackwell |
| **Custom All-Reduce** | `csrc/custom_all_reduce.cu` | Fast tensor parallel communication |
| **Cache kernels** | `csrc/cache_kernels.cu` | KV cache management |
| **Activation kernels** | `csrc/activation_kernels.cu` | Fused SiLU, GELU |
| **LayerNorm** | `csrc/layernorm_kernels.cu` | Fused RMSNorm |
| **Positional encoding** | `csrc/pos_encoding_kernels.cu` | RoPE kernel |
| **FP8 quantization** | `csrc/quantization/fp8/` | FP8 MoE on sm_89+ |
| **Marlin quantization** | `csrc/quantization/marlin/` | INT4/INT8 weight quantization |
| **Machete** | `csrc/quantization/machete/` | Hopper-optimized w4a16 (sm_90) |
| **CUTLASS scaled_mm** | `csrc/libtorch_stable/` | FP8/INT8 GEMM for Hopper/Blackwell |

### MLA Attention Backends Preserved

| Backend | GPU Target | Status |
|---------|-----------|--------|
| FlashAttn MLA | H100/H200 (sm_90) | Primary |
| FlashMLA | H100/H200 + B200 | Alternative |
| FlashMLA Sparse | sm_90+ with FP8 KV | Sparse attention |
| FlashInfer MLA | B200 (sm_100) | Primary for Blackwell |
| FlashInfer MLA Sparse | B200 | Sparse for Blackwell |
| CUTLASS MLA | B200 (sm_100) | High-perf for Blackwell |
| Triton MLA | All GPUs | Fallback |
| Flash Attention | All sm_80+ | Standard attention |
| FlashInfer | All sm_80+ | Alternative |
| Triton Attention | All GPUs | Fallback |

## Build Instructions

### Environment Setup
```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements/lint.txt
pre-commit install
```

### Install (Python-only changes)
```bash
VLLM_USE_PRECOMPILED=1 uv pip install -e . --torch-backend=auto
```

### Install (with kernel compilation)
```bash
# Only compiles for A100, RTX 6000 Ada, H100/H200, B200
uv pip install -e . --torch-backend=auto
```

### Run
```bash
vllm serve deepseek-ai/DeepSeek-V3 --tensor-parallel-size 8
vllm serve THUDM/glm-4-9b-chat
```

## Rebase Strategy

This fork is designed to stay rebaseable on upstream vLLM:

1. **Registry changes** are confined to `registry.py` — easy to re-trim after rebase
2. **Deleted model files** don't conflict — just re-delete after rebase adds new models
3. **CMake changes** are minimal — re-apply arch restriction after rebase
4. **Platform changes** are isolated to `__init__.py` and 5 deleted files
5. **Dead code left in place** (LoRA, multimodal, structured output) avoids conflicts in core engine files

### After rebasing on upstream:
```bash
# Re-trim model files (keeps only the listed files)
cd vllm/model_executor/models/
KEEP="__init__.py adapters.py chatglm.py config.py deepseek_eagle.py deepseek_eagle3.py deepseek_mtp.py deepseek_v2.py extract_hidden_states.py glm.py glm4.py glm4_moe.py glm4_moe_lite.py glm4_moe_lite_mtp.py glm4_moe_mtp.py interfaces.py interfaces_base.py llama.py module_mapping.py registry.py utils.py"
for f in *.py; do echo "$KEEP" | tr ' ' '\n' | grep -qx "$f" || rm "$f"; done
```

## Testing

```bash
.venv/bin/python -m pytest tests/test_stripped_fork.py -v
```
