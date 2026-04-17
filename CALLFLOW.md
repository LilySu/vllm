# DeepSeek V3.2 Call Flow

A chronological walkthrough of every function call from `python -m vllm.entrypoints.cli --model deepseek-ai/DeepSeek-V3` through to generated tokens. Each section shows the actual code that runs, in order.

---

## Phase 1: CLI Parses Arguments

**[vllm/entrypoints/cli.py:22-53](vllm/entrypoints/cli.py#L22-L53)**

Everything starts here. The CLI parses `--model`, `--prompt`, etc. into an `EngineConfig` and creates the engine.

```python
def main():
    parser = argparse.ArgumentParser(description="Barebones vLLM CLI")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="Hello, how are you?")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    # ... more args ...
    args = parser.parse_args()

    config = EngineConfig(
        model=ModelConfig(
            model=args.model,
            dtype=args.dtype,
            max_model_len=args.max_model_len,
            trust_remote_code=args.trust_remote_code,
        ),
        cache=CacheConfig(
            block_size=args.block_size,
            enable_prefix_caching=not args.disable_prefix_caching,
        ),
        scheduler=SchedulerConfig(max_num_seqs=args.max_num_seqs),
        device=args.device,
    )

    print(f"Loading model: {args.model}")
    engine = LLMEngine(config)    # ← this triggers everything below
```

The `EngineConfig` bundles four config objects. The important one is `ModelConfig` which holds the HuggingFace model name.

**[vllm/config/__init__.py:5-37](vllm/config/__init__.py#L5-L37)** — `ModelConfig`

```python
@dataclass
class ModelConfig:
    model: str                            # "deepseek-ai/DeepSeek-V3"
    dtype: str = "auto"
    max_model_len: Optional[int] = None
    quantization: Optional[str] = None
    trust_remote_code: bool = False
    revision: Optional[str] = None

    # Resolved after loading HF config
    hf_config: Optional[object] = field(default=None, repr=False)
    num_layers: int = 0
    hidden_size: int = 0
    num_heads: int = 0
    head_size: int = 0
    vocab_size: int = 0
    architecture: str = ""
```

These fields start empty. They get filled in during model loading (next section).

---

## Phase 2: Engine Initialization

**[vllm/engine/engine.py:44-90](vllm/engine/engine.py#L44-L90)** — `LLMEngine.__init__`

This is where the heavy lifting happens. The engine loads the model, profiles GPU memory, allocates the KV cache, and creates the scheduler.

```python
class LLMEngine:
    def __init__(self, config: EngineConfig):
        self.config = config

        # --- Load model ---
        self.model = load_model(config.model, config.device)

        # --- Profile memory and allocate KV cache ---
        num_blocks = self._profile_and_allocate_cache()
        config.cache.set_num_gpu_blocks(num_blocks)
```

The `load_model(config.model, config.device)` call chains into the model loader.

---

## Phase 3: Model Loading

### 3a. Load HuggingFace Config

**[vllm/model_executor/model_loader/__init__.py:32-69](vllm/model_executor/model_loader/__init__.py#L32-L69)** — `load_model()`

```python
def load_model(model_config: ModelConfig,
               device: str = "cuda") -> torch.nn.Module:
    # Step 1: resolve HF config if not already done
    if model_config.hf_config is None:
        load_hf_config(model_config)

    # Step 2: resolve model class
    model_cls = get_model_class(model_config.architecture)

    # Step 3: instantiate model
    dtype = _resolve_dtype(model_config.dtype, model_config.hf_config)
    with torch.device(device), torch.dtype(dtype):
        model = model_cls(model_config.hf_config)

    model = model.to(device=device, dtype=dtype)
    model.eval()
    return model
```

**[vllm/model_executor/model_loader/__init__.py:22-29](vllm/model_executor/model_loader/__init__.py#L22-L29)** — `load_hf_config()`

Downloads the `config.json` from HuggingFace and fills in `ModelConfig`:

```python
def load_hf_config(model_config: ModelConfig) -> None:
    hf_config = AutoConfig.from_pretrained(
        model_config.model,
        trust_remote_code=model_config.trust_remote_code,
    )
    model_config.resolve_from_hf_config(hf_config)
```

**[vllm/config/__init__.py:23-37](vllm/config/__init__.py#L23-L37)** — `resolve_from_hf_config()`

Now the empty fields in `ModelConfig` get populated from the HF config. For DeepSeek V3.2:

```python
def resolve_from_hf_config(self, hf_config) -> None:
    self.hf_config = hf_config
    self.num_layers = getattr(hf_config, "num_hidden_layers", 0)  # 61
    self.hidden_size = getattr(hf_config, "hidden_size", 0)       # 7168
    self.num_heads = getattr(hf_config, "num_attention_heads", 0) # 128
    self.head_size = self.hidden_size // self.num_heads            # 56
    self.vocab_size = getattr(hf_config, "vocab_size", 0)         # 129280
    architectures = getattr(hf_config, "architectures", [])
    self.architecture = architectures[0]  # "DeepseekV3ForCausalLM"
```

### 3b. Registry Lookup

**[vllm/model_executor/models/registry.py:25-37](vllm/model_executor/models/registry.py#L25-L37)** — `get_model_class()`

The architecture string `"DeepseekV3ForCausalLM"` gets looked up in the registry:

```python
_MODELS: dict[str, tuple[str, str]] = {
    "DeepseekV3ForCausalLM": ("deepseek_v3", "DeepseekV3ForCausalLM"),
    "DeepseekV32ForCausalLM": ("deepseek_v3", "DeepseekV3ForCausalLM"),
    # ...
}

def get_model_class(architecture: str) -> type[nn.Module]:
    if architecture not in _MODELS:
        raise ValueError(f"Unsupported architecture: {architecture}")
    module_name, class_name = _MODELS[architecture]
    module = importlib.import_module(
        f".{module_name}", package="vllm.model_executor.models"
    )
    return getattr(module, class_name)
```

This dynamically imports `vllm.model_executor.models.deepseek_v3` and returns the class `DeepseekV3ForCausalLM`.

### 3c. Model Instantiation

Back in `load_model()`, this line runs:

```python
model = model_cls(model_config.hf_config)
```

Which calls:

**[vllm/model_executor/models/deepseek_v3.py:191-196](vllm/model_executor/models/deepseek_v3.py#L191-L196)** — `DeepseekV3ForCausalLM.__init__`

```python
class DeepseekV3ForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = DeepseekV3Model(config)
        self.lm_head = LMHead(config.hidden_size, config.vocab_size)
        self.logits_processor = LogitsProcessor(config.vocab_size)
```

### 3d. Transformer Body Construction

**[vllm/model_executor/models/deepseek_v3.py:126-169](vllm/model_executor/models/deepseek_v3.py#L126-L169)** — `DeepseekV3Model.__init__`

This creates the embedding layer and all 61 decoder layers:

```python
class DeepseekV3Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = VocabEmbedding(
            config.vocab_size, config.hidden_size    # 129280, 7168
        )

        self.layers = nn.ModuleList()
        for i in range(config.num_hidden_layers):    # 61 layers
            # Layer 0 is dense, rest are MoE
            moe_config = None
            if i > 0 and hasattr(config, "n_routed_experts"):
                moe_config = {
                    "n_routed_experts": config.n_routed_experts,       # 256
                    "num_experts_per_tok": config.num_experts_per_tok,  # 6
                    "moe_intermediate_size": config.moe_intermediate_size,
                    "n_shared_experts": getattr(config, "n_shared_experts", 0),  # 2
                    "routed_scaling_factor": getattr(config, "routed_scaling_factor", 1.0),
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
                    moe_config=moe_config,  # None for layer 0, dict for layers 1-60
                ))

        self.norm = RMSNorm(config.hidden_size)
```

### 3e. Each Decoder Layer

**[vllm/model_executor/models/deepseek_v3.py:54-101](vllm/model_executor/models/deepseek_v3.py#L54-L101)** — `DeepseekV3DecoderLayer.__init__`

Each layer creates an MLA attention block and either a dense MLP (layer 0) or MoE (layers 1-60):

```python
class DeepseekV3DecoderLayer(nn.Module):
    def __init__(self, layer_idx, hidden_size, num_heads,
                 qk_nope_head_dim, qk_rope_head_dim, v_head_dim,
                 q_lora_rank, kv_lora_rank, intermediate_size,
                 moe_config=None, ...):
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_size)
        self.post_attention_layernorm = RMSNorm(hidden_size)

        self.self_attn = MLAAttention(
            hidden_size=hidden_size,       # 7168
            num_heads=num_heads,           # 128
            qk_nope_head_dim=qk_nope_head_dim,  # 128
            qk_rope_head_dim=qk_rope_head_dim,  # 64
            v_head_dim=v_head_dim,         # 128
            q_lora_rank=q_lora_rank,       # 1536
            kv_lora_rank=kv_lora_rank,     # 512
        )

        # Layer 0 uses dense MLP; all others use MoE
        if moe_config is not None:
            self.mlp = FusedMoE(
                hidden_size=hidden_size,
                intermediate_size=moe_config["moe_intermediate_size"],
                num_experts=moe_config["n_routed_experts"],   # 256
                top_k=moe_config["num_experts_per_tok"],      # 6
                num_shared_experts=moe_config.get("n_shared_experts", 0),  # 2
            )
        else:
            self.mlp = DeepseekV3MLP(hidden_size, intermediate_size)
```

### 3f. MLA Attention Construction

**[vllm/model_executor/layers/mla.py:49-98](vllm/model_executor/layers/mla.py#L49-L98)** — `MLAAttention.__init__`

The key innovation. Instead of standard QKV projections, MLA compresses Q and KV into low-rank latent spaces:

```python
class MLAAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, qk_nope_head_dim,
                 qk_rope_head_dim, v_head_dim, q_lora_rank, kv_lora_rank, ...):
        super().__init__()
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim  # 128 + 64 = 192

        # Q path: 7168 → 1536 → norm → 128 * 192 = 24576
        self.q_a_proj = ReplicatedLinear(hidden_size, q_lora_rank, bias=False)
        self.q_a_layernorm = RMSNorm(q_lora_rank)
        self.q_b_proj = ColumnParallelLinear(
            q_lora_rank, num_heads * self.qk_head_dim, bias=False)

        # KV path: 7168 → 512+64 = 576 (this is what goes in KV cache!)
        self.kv_a_proj = ReplicatedLinear(
            hidden_size, kv_lora_rank + qk_rope_head_dim, bias=False)
        self.kv_a_layernorm = RMSNorm(kv_lora_rank)
        # Expand back: 512 → 128 * (128+128) = 32768
        self.kv_b_proj = ColumnParallelLinear(
            kv_lora_rank, num_heads * (qk_nope_head_dim + v_head_dim), bias=False)

        self.o_proj = RowParallelLinear(num_heads * v_head_dim, hidden_size, bias=False)
        self.rotary_emb = RotaryEmbedding(qk_rope_head_dim, max_position)
```

### 3g. MoE Construction

**[vllm/model_executor/layers/fused_moe.py:72-101](vllm/model_executor/layers/fused_moe.py#L72-L101)** — `FusedMoE.__init__`

256 routed experts + 2 shared experts:

```python
class FusedMoE(nn.Module):
    def __init__(self, hidden_size, intermediate_size, num_experts,
                 top_k, num_shared_experts=0, routed_scaling_factor=1.0):
        super().__init__()
        self.num_experts = num_experts   # 256
        self.top_k = top_k              # 6

        self.gate = MoEGate(hidden_size, num_experts)  # router: 7168 → 256

        self.experts = nn.ModuleList(
            [Expert(hidden_size, intermediate_size) for _ in range(num_experts)])

        if num_shared_experts > 0:
            shared_intermediate = intermediate_size * num_shared_experts
            self.shared_experts = Expert(hidden_size, shared_intermediate)
```

---

## Phase 4: Memory Profiling and KV Cache

Back in `LLMEngine.__init__`, after the model is loaded:

**[vllm/engine/engine.py:51-86](vllm/engine/engine.py#L51-L86)**

```python
        # --- Profile memory and allocate KV cache ---
        num_blocks = self._profile_and_allocate_cache()
        config.cache.set_num_gpu_blocks(num_blocks)
```

**[vllm/engine/engine.py:169-197](vllm/engine/engine.py#L169-L197)** — `_profile_and_allocate_cache()`

Measures how much GPU memory the model uses, then calculates how many KV cache blocks fit in the remainder:

```python
def _profile_and_allocate_cache(self) -> int:
    torch.cuda.synchronize()
    total_mem = torch.cuda.get_device_properties(0).total_mem
    used_mem = torch.cuda.memory_allocated(0)

    num_blocks = KVCache.profile_num_available_blocks(
        total_gpu_memory=total_mem,
        model_memory=used_mem,
        block_size=self.config.cache.block_size,
        num_layers=self.config.model.num_layers,
        num_heads=kv_heads,
        head_size=kv_head_size,
        dtype=self._resolve_kv_dtype(),
    )
    return max(num_blocks, 16)
```

**[vllm/core/kv_cache.py:57-81](vllm/core/kv_cache.py#L57-L81)** — `KVCache.profile_num_available_blocks()`

```python
@staticmethod
def profile_num_available_blocks(total_gpu_memory, model_memory,
                                  block_size, num_layers, num_heads,
                                  head_size, dtype) -> int:
    usable_memory = int((total_gpu_memory - model_memory) * 0.90)
    bytes_per_element = torch.tensor([], dtype=dtype).element_size()
    bytes_per_block = (
        2              # K and V
        * num_layers   # 61 layers
        * block_size   # 16 tokens
        * num_heads
        * head_size
        * bytes_per_element
    )
    return usable_memory // bytes_per_block
```

Then the actual GPU tensors are allocated:

**[vllm/core/kv_cache.py:18-50](vllm/core/kv_cache.py#L18-L50)** — `KVCache.__init__`

```python
class KVCache:
    def __init__(self, num_layers, num_heads, head_size,
                 block_size, num_blocks, dtype, device="cuda"):
        self.k_caches: list[torch.Tensor] = []
        self.v_caches: list[torch.Tensor] = []
        for _ in range(num_layers):
            k = torch.zeros(
                num_blocks, block_size, num_heads, head_size,
                dtype=dtype, device=device)
            v = torch.zeros(
                num_blocks, block_size, num_heads, head_size,
                dtype=dtype, device=device)
            self.k_caches.append(k)
            self.v_caches.append(v)
```

---

## Phase 5: Block Manager and Scheduler Creation

**[vllm/engine/engine.py:75-86](vllm/engine/engine.py#L75-L86)**

```python
        self.block_manager = BlockManager(
            num_blocks=num_blocks,
            block_size=config.cache.block_size,
            enable_prefix_caching=config.cache.enable_prefix_caching,
        )
        self.scheduler = Scheduler(config.scheduler, self.block_manager)
        self.model_runner = ModelRunner(self.model, self.kv_cache, config.device)
```

**[vllm/core/block_manager.py:44-58](vllm/core/block_manager.py#L44-L58)** — `BlockManager.__init__`

Creates a pool of free blocks and an empty prefix cache:

```python
class BlockManager:
    def __init__(self, num_blocks, block_size, enable_prefix_caching=True):
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching

        self.free_blocks: list[PhysicalBlock] = [
            PhysicalBlock(block_id=i) for i in range(num_blocks)
        ]
        self.prefix_cache: dict[int, PhysicalBlock] = {}
        self.block_tables: dict[str, BlockTable] = {}
```

**[vllm/core/scheduler.py:91-97](vllm/core/scheduler.py#L91-L97)** — `Scheduler.__init__`

```python
class Scheduler:
    def __init__(self, config: SchedulerConfig, block_manager: BlockManager):
        self.config = config
        self.block_manager = block_manager
        self.waiting: list[SequenceState] = []
        self.running: list[SequenceState] = []
```

Engine initialization is now complete. Back in the CLI:

**[vllm/entrypoints/cli.py:55-56](vllm/entrypoints/cli.py#L55-L56)**

```python
    print(f"Model loaded. KV cache: {config.cache.num_gpu_blocks} blocks "
          f"x {config.cache.block_size} tokens/block")
```

---

## Phase 6: Submit a Request

**[vllm/entrypoints/cli.py:59-72](vllm/entrypoints/cli.py#L59-L72)**

```python
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    request = CompletionRequest(
        model=args.model,
        prompt=args.prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )

    response = generate(engine, request, tokenizer)
```

**[vllm/entrypoints/openai/api_server.py:51-75](vllm/entrypoints/openai/api_server.py#L51-L75)** — `generate()`

Tokenizes the prompt, submits it to the engine, and runs to completion:

```python
def generate(engine: LLMEngine, request: CompletionRequest,
             tokenizer) -> CompletionResponse:
    request_id = str(uuid.uuid4())

    if isinstance(request.prompt, str):
        prompt_ids = tokenizer.encode(request.prompt)
    else:
        prompt_ids = request.prompt

    params = SamplingParams(
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        max_tokens=request.max_tokens,
    )

    engine.add_request(request_id, prompt_ids, params)
    outputs = engine.run_to_completion()
```

**[vllm/engine/engine.py:92-108](vllm/engine/engine.py#L92-L108)** — `LLMEngine.add_request()`

```python
def add_request(self, request_id, prompt_token_ids, sampling_params=None):
    self.sampling_params[request_id] = sampling_params
    self.request_outputs[request_id] = RequestOutput(
        request_id=request_id,
        prompt_token_ids=list(prompt_token_ids),
        output_token_ids=[],
    )
    self.scheduler.add_request(request_id, prompt_token_ids)
```

**[vllm/core/scheduler.py:99-117](vllm/core/scheduler.py#L99-L117)** — `Scheduler.add_request()`

Checks the prefix cache first — if this prompt shares a prefix with a previous request, those blocks are reused:

```python
def add_request(self, request_id, token_ids):
    # Check prefix cache for this prompt
    cached_blocks, num_cached = self.block_manager.find_cached_prefix(
        token_ids)

    seq = SequenceState(
        request_id=request_id,
        token_ids=list(token_ids),
        prompt_len=len(token_ids),
        num_computed=num_cached,   # skip tokens already in cache
    )

    if cached_blocks:
        table = BlockTable(blocks=cached_blocks)
        self.block_manager.block_tables[request_id] = table

    self.waiting.append(seq)
```

**[vllm/core/block_manager.py:129-157](vllm/core/block_manager.py#L129-L157)** — `BlockManager.find_cached_prefix()`

Walks through the token sequence block-by-block, hashing each block and checking if it's already cached:

```python
def find_cached_prefix(self, token_ids):
    cached_blocks: list[PhysicalBlock] = []
    prior_hash = 0
    offset = 0

    while offset + self.block_size <= len(token_ids):
        chunk = tuple(token_ids[offset : offset + self.block_size])
        block_hash = hash((prior_hash, chunk))

        cached_block = self.prefix_cache.get(block_hash)
        if cached_block is None:
            break   # no more cached prefix

        cached_block.ref_count += 1
        cached_blocks.append(cached_block)
        prior_hash = block_hash
        offset += self.block_size

    return cached_blocks, offset
```

---

## Phase 7: The Engine Loop

**[vllm/engine/engine.py:145-152](vllm/engine/engine.py#L145-L152)** — `LLMEngine.run_to_completion()`

```python
def run_to_completion(self) -> list[RequestOutput]:
    all_outputs: dict[str, RequestOutput] = {}
    while self.scheduler.has_unfinished_requests():
        step_outputs = self.step()
        for out in step_outputs:
            all_outputs[out.request_id] = out
    return list(all_outputs.values())
```

This calls `step()` repeatedly. Each step does one scheduler cycle + one model forward pass.

**[vllm/engine/engine.py:110-143](vllm/engine/engine.py#L110-L143)** — `LLMEngine.step()`

```python
def step(self) -> list[RequestOutput]:
    scheduler_output = self.scheduler.schedule()
    if scheduler_output.is_empty:
        return []

    runner_output = self.model_runner.execute(
        scheduler_output, self.sampling_params)

    outputs = []
    for seq_id, token_id in runner_output.sampled_tokens.items():
        req_output = self.request_outputs[seq_id]
        req_output.output_token_ids.append(token_id)

        # Update sequence state in scheduler
        for seq in self.scheduler.running:
            if seq.request_id == seq_id:
                seq.token_ids.append(token_id)
                seq.num_computed += 1
                break

        # Check stop conditions
        params = self.sampling_params[seq_id]
        if self._should_stop(seq_id, token_id, params):
            req_output.finished = True
            self.scheduler.finish_request(seq_id)

        outputs.append(req_output)
    return outputs
```

---

## Phase 8: Scheduling

**[vllm/core/scheduler.py:129-194](vllm/core/scheduler.py#L129-L194)** — `Scheduler.schedule()`

This is the continuous batching logic. It first schedules running decode sequences (1 token each), then fills remaining budget with prefill chunks from waiting sequences:

```python
def schedule(self) -> SchedulerOutput:
    output = SchedulerOutput()
    budget = self.config.max_num_batched_tokens   # e.g. 8192

    # 1. Schedule running sequences for decode (1 token each)
    still_running = []
    for seq in self.running:
        if budget < 1:
            still_running.append(seq)
            continue
        if not self._can_append_slot(seq):
            still_running.append(seq)
            continue
        self.block_manager.append_slot(seq.request_id)
        output.decode_sequences.append(seq)
        budget -= 1
    self.running = still_running

    # 2. Schedule waiting sequences for prefill
    still_waiting = []
    for seq in self.waiting:
        if budget <= 0:
            still_waiting.append(seq)
            continue

        tokens_to_compute = seq.num_uncomputed
        chunk_size = min(
            tokens_to_compute,
            budget,
            self.config.max_prefill_tokens,   # e.g. 4096
        )

        blocks_needed = self._blocks_needed_for_tokens(
            seq.num_computed, seq.num_computed + chunk_size)
        if not self.block_manager.can_allocate(blocks_needed):
            still_waiting.append(seq)
            continue

        # Allocate blocks
        if seq.request_id not in self.block_manager.block_tables:
            self.block_manager.allocate_for_sequence(
                seq.request_id, blocks_needed)

        output.prefill_sequences.append((seq, chunk_size))
        budget -= chunk_size

        seq.num_computed += chunk_size
        if seq.num_computed >= seq.prompt_len:
            seq.state = RequestState.RUNNING
            self.running.append(seq)
        else:
            still_waiting.append(seq)

    self.waiting = still_waiting
    self.running.extend(output.decode_sequences)
    return output
```

The output is a `SchedulerOutput` containing lists of prefill and decode sequences.

---

## Phase 9: Model Runner Executes

**[vllm/worker/model_runner.py:48-84](vllm/worker/model_runner.py#L48-L84)** — `ModelRunner.execute()`

Converts the scheduler output into GPU tensors, runs the model, and samples:

```python
@torch.inference_mode()
def execute(self, scheduler_output, sampling_params) -> ModelRunnerOutput:
    if scheduler_output.is_empty:
        return ModelRunnerOutput()

    input_ids, positions, seq_ids = self._prepare_inputs(scheduler_output)

    # --- Forward pass ---
    hidden_states = self.model(input_ids, positions)

    # --- Compute logits (only for last token of each sequence) ---
    logit_indices = self._get_logit_indices(scheduler_output, input_ids)
    last_hidden = hidden_states[logit_indices]
    logits = self.model.compute_logits(last_hidden)

    # --- Sample ---
    output = ModelRunnerOutput()
    for i, seq_id in enumerate(seq_ids):
        params = sampling_params.get(seq_id, SamplingParams())
        token_logits = logits[i : i + 1]
        token_id = self.sampler.sample(token_logits, params).item()
        output.sampled_tokens[seq_id] = token_id

    return output
```

### 9a. Prepare Inputs

**[vllm/worker/model_runner.py:86-122](vllm/worker/model_runner.py#L86-L122)** — `_prepare_inputs()`

Flattens all scheduled sequences into a single batch of token IDs and positions:

```python
def _prepare_inputs(self, scheduler_output):
    all_token_ids: list[int] = []
    all_positions: list[int] = []
    seq_ids: list[str] = []

    # Prefill sequences: include the chunk of tokens being computed
    for seq, num_tokens in scheduler_output.prefill_sequences:
        start = seq.num_computed - num_tokens
        tokens = seq.token_ids[start : start + num_tokens]
        positions = list(range(start, start + num_tokens))
        all_token_ids.extend(tokens)
        all_positions.extend(positions)
        seq_ids.append(seq.request_id)

    # Decode sequences: just the last generated token
    for seq in scheduler_output.decode_sequences:
        pos = seq.num_tokens - 1
        all_token_ids.append(seq.token_ids[pos])
        all_positions.append(pos)
        seq_ids.append(seq.request_id)

    input_ids = torch.tensor(all_token_ids, dtype=torch.long, device=self.device)
    positions = torch.tensor(all_positions, dtype=torch.long, device=self.device)
    return input_ids, positions, seq_ids
```

---

## Phase 10: Model Forward Pass

The `self.model(input_ids, positions)` call in ModelRunner enters:

**[vllm/model_executor/models/deepseek_v3.py:198-204](vllm/model_executor/models/deepseek_v3.py#L198-L204)** — `DeepseekV3ForCausalLM.forward()`

```python
def forward(self, input_ids, positions) -> torch.Tensor:
    hidden_states = self.model(input_ids, positions)
    return hidden_states
```

**[vllm/model_executor/models/deepseek_v3.py:171-181](vllm/model_executor/models/deepseek_v3.py#L171-L181)** — `DeepseekV3Model.forward()`

```python
def forward(self, input_ids, positions) -> torch.Tensor:
    hidden_states = self.embed_tokens(input_ids)   # [N] → [N, 7168]

    for layer in self.layers:                       # 61 layers
        hidden_states = layer(positions, hidden_states)

    return self.norm(hidden_states)                 # final RMSNorm
```

### 10a. Embedding Lookup

**[vllm/model_executor/layers/vocab_embedding.py:14-16](vllm/model_executor/layers/vocab_embedding.py#L14-L16)**

```python
class VocabEmbedding(nn.Embedding):
    pass   # standard nn.Embedding: token_id → 7168-dim vector
```

### 10b. Each Decoder Layer

**[vllm/model_executor/models/deepseek_v3.py:103-120](vllm/model_executor/models/deepseek_v3.py#L103-L120)** — `DeepseekV3DecoderLayer.forward()`

```python
def forward(self, positions, hidden_states) -> torch.Tensor:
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
```

### 10c. RMSNorm

**[vllm/model_executor/layers/layernorm.py:25-28](vllm/model_executor/layers/layernorm.py#L25-L28)**

```python
def forward(self, x: torch.Tensor) -> torch.Tensor:
    variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + self.eps)
    return self.weight * x.to(self.weight.dtype)
```

### 10d. MLA Attention Forward

**[vllm/model_executor/layers/mla.py:100-152](vllm/model_executor/layers/mla.py#L100-L152)** — `MLAAttention.forward()`

This is the most complex part. Follow the data:

```python
def forward(self, positions, hidden_states, kv_cache=None) -> torch.Tensor:
    batch_size = hidden_states.shape[0]

    # --- Q path: compress → norm → expand ---
    q_compressed = self.q_a_proj(hidden_states)     # [N, 7168] → [N, 1536]
    q_compressed = self.q_a_layernorm(q_compressed) # normalize
    q = self.q_b_proj(q_compressed)                 # [N, 1536] → [N, 128*192]
    q = q.view(batch_size, self.num_heads, self.qk_head_dim)  # [N, 128, 192]

    # --- KV path: compress (this goes in KV cache) ---
    kv_compressed = self.kv_a_proj(hidden_states)   # [N, 7168] → [N, 576]
    kv_c, k_pe = kv_compressed.split(
        [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)  # [N,512], [N,64]
    kv_c = self.kv_a_layernorm(kv_c)               # normalize latent

    # Expand KV latent to full K_nope and V
    kv_expanded = self.kv_b_proj(kv_c)              # [N, 512] → [N, 128*(128+128)]
    kv_expanded = kv_expanded.view(
        batch_size, self.num_heads,
        self.qk_nope_head_dim + self.v_head_dim)    # [N, 128, 256]
    k_nope = kv_expanded[..., :self.qk_nope_head_dim]   # [N, 128, 128]
    v = kv_expanded[..., self.qk_nope_head_dim:]         # [N, 128, 128]

    # --- Apply RoPE to positional components ---
    q_nope = q[..., :self.qk_nope_head_dim]              # [N, 128, 128]
    q_pe = q[..., self.qk_nope_head_dim:]                # [N, 128, 64]
    k_pe = k_pe.unsqueeze(1).expand(-1, self.num_heads, -1)  # [N, 128, 64]
    q_pe, k_pe = self.rotary_emb(positions, q_pe, k_pe)

    # --- Concatenate and compute attention ---
    q_full = torch.cat([q_nope, q_pe], dim=-1)       # [N, 128, 192]
    k_full = torch.cat([k_nope, k_pe], dim=-1)       # [N, 128, 192]

    scale = self.qk_head_dim ** -0.5
    attn_weights = torch.matmul(q_full, k_full.transpose(-1, -2)) * scale
    attn_weights = torch.softmax(attn_weights, dim=-1)
    attn_output = torch.matmul(attn_weights, v)       # [N, 128, 128]

    # --- Output projection ---
    attn_output = attn_output.reshape(batch_size, -1)  # [N, 16384]
    return self.o_proj(attn_output)                     # [N, 7168]
```

### 10e. RoPE (Rotary Positional Embedding)

Called inside MLA attention:

**[vllm/model_executor/layers/rotary_embedding.py:29-38](vllm/model_executor/layers/rotary_embedding.py#L29-L38)**

```python
def forward(self, positions, q, k):
    freqs = torch.outer(positions.float(), self.inv_freq)
    cos = freqs.cos()
    sin = freqs.sin()
    q_rotated = _apply_rotary(q, cos, sin)
    k_rotated = _apply_rotary(k, cos, sin)
    return q_rotated, k_rotated
```

**[vllm/model_executor/layers/rotary_embedding.py:72-81](vllm/model_executor/layers/rotary_embedding.py#L72-L81)** — `_apply_rotary()`

```python
def _apply_rotary(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    while cos.dim() < x1.dim():
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
```

### 10f. MoE Forward (Layers 1-60)

**[vllm/model_executor/layers/fused_moe.py:103-138](vllm/model_executor/layers/fused_moe.py#L103-L138)** — `FusedMoE.forward()`

```python
def forward(self, hidden_states) -> torch.Tensor:
    batch_size, hidden_size = hidden_states.shape

    # --- Routing: which 6 of 256 experts handle each token? ---
    router_logits = self.gate(hidden_states)              # [N, 256]
    routing_weights = F.softmax(router_logits, dim=-1)
    topk_weights, topk_ids = torch.topk(
        routing_weights, self.top_k, dim=-1)              # [N, 6]
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

    # --- Expert computation ---
    final_output = torch.zeros_like(hidden_states)
    for i in range(self.top_k):          # for each of the 6 selected experts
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

    # --- Shared experts (always run on all tokens) ---
    if self.shared_experts is not None:
        final_output = final_output + self.shared_experts(hidden_states)

    return final_output
```

### 10g. Each Expert's MLP

**[vllm/model_executor/layers/fused_moe.py:54-57](vllm/model_executor/layers/fused_moe.py#L54-L57)** — `Expert.forward()`

```python
def forward(self, x) -> torch.Tensor:
    gate_up = self.gate_up_proj(x)    # [N, 2*intermediate]
    activated = self.act(gate_up)      # SiLU(gate) * up
    return self.down_proj(activated)   # [N, hidden_size]
```

**[vllm/model_executor/layers/activation.py:22-24](vllm/model_executor/layers/activation.py#L22-L24)** — `SiluAndMul.forward()`

```python
def forward(self, x) -> torch.Tensor:
    gate, up = x.chunk(2, dim=-1)
    return F.silu(gate) * up
```

### 10h. Final Norm

After all 61 layers, back in `DeepseekV3Model.forward()`:

```python
    return self.norm(hidden_states)   # RMSNorm → [N, 7168]
```

---

## Phase 11: Logits and Sampling

Back in `ModelRunner.execute()`:

**[vllm/worker/model_runner.py:72-84](vllm/worker/model_runner.py#L72-L84)**

```python
    logit_indices = self._get_logit_indices(scheduler_output, input_ids)
    last_hidden = hidden_states[logit_indices]    # pick last token per sequence
    logits = self.model.compute_logits(last_hidden)
```

**[vllm/model_executor/models/deepseek_v3.py:206-209](vllm/model_executor/models/deepseek_v3.py#L206-L209)** — `compute_logits()`

```python
def compute_logits(self, hidden_states) -> torch.Tensor:
    return self.logits_processor(hidden_states, self.lm_head.linear.weight)
```

**[vllm/model_executor/layers/logits_processor.py:16-20](vllm/model_executor/layers/logits_processor.py#L16-L20)**

```python
def forward(self, hidden_states, lm_head_weight) -> torch.Tensor:
    logits = torch.matmul(hidden_states, lm_head_weight.t())  # [N, 129280]
    logits = logits[:, :self.vocab_size]
    return logits
```

### 11a. Token Sampling

**[vllm/sampling/__init__.py:26-40](vllm/sampling/__init__.py#L26-L40)** — `Sampler.sample()`

```python
def sample(self, logits, params) -> torch.Tensor:
    if params.temperature == 0:
        return logits.argmax(dim=-1)     # greedy

    logits = logits / params.temperature

    if params.top_k > 0:
        logits = _top_k_filter(logits, params.top_k)
    if params.top_p < 1.0:
        logits = _top_p_filter(logits, params.top_p)

    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)
```

---

## Phase 12: Collect Output and Check Stop

Back in `LLMEngine.step()`:

**[vllm/engine/engine.py:123-143](vllm/engine/engine.py#L123-L143)**

```python
    for seq_id, token_id in runner_output.sampled_tokens.items():
        req_output = self.request_outputs[seq_id]
        req_output.output_token_ids.append(token_id)

        # Update sequence state in scheduler
        for seq in self.scheduler.running:
            if seq.request_id == seq_id:
                seq.token_ids.append(token_id)
                seq.num_computed += 1
                break

        # Check stop conditions
        if self._should_stop(seq_id, token_id, params):
            req_output.finished = True
            self.scheduler.finish_request(seq_id)
```

**[vllm/engine/engine.py:157-167](vllm/engine/engine.py#L157-L167)** — `_should_stop()`

```python
def _should_stop(self, request_id, token_id, params) -> bool:
    output = self.request_outputs[request_id]
    if len(output.output_token_ids) >= params.max_tokens:
        return True
    eos_id = getattr(self.config.model.hf_config, "eos_token_id", None)
    if eos_id is not None and token_id == eos_id:
        return True
    if params.stop_token_ids and token_id in params.stop_token_ids:
        return True
    return False
```

If not stopped, the loop in `run_to_completion()` calls `step()` again. The generated token is now part of `seq.token_ids`, so next step the scheduler puts this sequence in `decode_sequences` (1 new token).

---

## Phase 13: Detokenize and Return

Once all requests finish, back in `generate()`:

**[vllm/entrypoints/openai/api_server.py:77-91](vllm/entrypoints/openai/api_server.py#L77-L91)**

```python
    result = next(o for o in outputs if o.request_id == request_id)
    text = tokenizer.decode(result.output_token_ids, skip_special_tokens=True)

    return CompletionResponse(
        id=f"cmpl-{request_id[:8]}",
        model=request.model,
        choices=[CompletionChoice(
            index=0,
            text=text,
            finish_reason="stop" if result.finished else "length",
        )],
    )
```

And finally in the CLI:

**[vllm/entrypoints/cli.py:76-77](vllm/entrypoints/cli.py#L76-L77)**

```python
    print(f"Output: {response.choices[0].text}")
```

---

## Complete File Reference

| Phase | File | Key Function | What Happens |
|-------|------|-------------|-------------|
| 1 | [vllm/entrypoints/cli.py](vllm/entrypoints/cli.py) | `main()` | Parse CLI args, build config |
| 2 | [vllm/engine/engine.py](vllm/engine/engine.py) | `LLMEngine.__init__()` | Orchestrate all initialization |
| 3a | [vllm/model_executor/model_loader/__init__.py](vllm/model_executor/model_loader/__init__.py) | `load_hf_config()` | Download HF config.json |
| 3b | [vllm/model_executor/models/registry.py](vllm/model_executor/models/registry.py) | `get_model_class()` | "DeepseekV3ForCausalLM" → class |
| 3c | [vllm/model_executor/models/deepseek_v3.py](vllm/model_executor/models/deepseek_v3.py) | `DeepseekV3ForCausalLM.__init__()` | Build model + LM head |
| 3d | [vllm/model_executor/models/deepseek_v3.py](vllm/model_executor/models/deepseek_v3.py) | `DeepseekV3Model.__init__()` | Create 61 decoder layers |
| 3e | [vllm/model_executor/models/deepseek_v3.py](vllm/model_executor/models/deepseek_v3.py) | `DeepseekV3DecoderLayer.__init__()` | MLA + MoE per layer |
| 3f | [vllm/model_executor/layers/mla.py](vllm/model_executor/layers/mla.py) | `MLAAttention.__init__()` | Q/KV compression projections |
| 3g | [vllm/model_executor/layers/fused_moe.py](vllm/model_executor/layers/fused_moe.py) | `FusedMoE.__init__()` | 256 experts + router + shared |
| 4 | [vllm/core/kv_cache.py](vllm/core/kv_cache.py) | `profile_num_available_blocks()` | Calculate cache capacity |
| 4 | [vllm/core/kv_cache.py](vllm/core/kv_cache.py) | `KVCache.__init__()` | Allocate GPU tensors |
| 5 | [vllm/core/block_manager.py](vllm/core/block_manager.py) | `BlockManager.__init__()` | Create free block pool |
| 5 | [vllm/core/scheduler.py](vllm/core/scheduler.py) | `Scheduler.__init__()` | Initialize queues |
| 6 | [vllm/entrypoints/openai/api_server.py](vllm/entrypoints/openai/api_server.py) | `generate()` | Tokenize prompt, submit request |
| 6 | [vllm/core/block_manager.py](vllm/core/block_manager.py) | `find_cached_prefix()` | Look up prefix cache |
| 7 | [vllm/engine/engine.py](vllm/engine/engine.py) | `step()` | One schedule → execute → collect cycle |
| 8 | [vllm/core/scheduler.py](vllm/core/scheduler.py) | `schedule()` | Pick decode + prefill batch |
| 9 | [vllm/worker/model_runner.py](vllm/worker/model_runner.py) | `execute()` | Prepare tensors, forward, sample |
| 9a | [vllm/worker/model_runner.py](vllm/worker/model_runner.py) | `_prepare_inputs()` | Flatten sequences → GPU tensors |
| 10 | [vllm/model_executor/models/deepseek_v3.py](vllm/model_executor/models/deepseek_v3.py) | `forward()` | Embed → 61 layers → norm |
| 10c | [vllm/model_executor/layers/layernorm.py](vllm/model_executor/layers/layernorm.py) | `RMSNorm.forward()` | Normalize hidden states |
| 10d | [vllm/model_executor/layers/mla.py](vllm/model_executor/layers/mla.py) | `MLAAttention.forward()` | Compress → RoPE → attend → expand |
| 10e | [vllm/model_executor/layers/rotary_embedding.py](vllm/model_executor/layers/rotary_embedding.py) | `RotaryEmbedding.forward()` | Apply positional encoding |
| 10f | [vllm/model_executor/layers/fused_moe.py](vllm/model_executor/layers/fused_moe.py) | `FusedMoE.forward()` | Route → expert GEMMs → combine |
| 10g | [vllm/model_executor/layers/fused_moe.py](vllm/model_executor/layers/fused_moe.py) | `Expert.forward()` | gate_up → SiLU*Mul → down |
| 10g | [vllm/model_executor/layers/activation.py](vllm/model_executor/layers/activation.py) | `SiluAndMul.forward()` | SiLU(gate) * up |
| 11 | [vllm/model_executor/models/deepseek_v3.py](vllm/model_executor/models/deepseek_v3.py) | `compute_logits()` | Hidden → vocabulary logits |
| 11 | [vllm/model_executor/layers/logits_processor.py](vllm/model_executor/layers/logits_processor.py) | `LogitsProcessor.forward()` | matmul with LM head weight |
| 11a | [vllm/sampling/__init__.py](vllm/sampling/__init__.py) | `Sampler.sample()` | Temperature → top-k → top-p → sample |
| 12 | [vllm/engine/engine.py](vllm/engine/engine.py) | `_should_stop()` | Check EOS / max_tokens |
| 13 | [vllm/entrypoints/openai/api_server.py](vllm/entrypoints/openai/api_server.py) | `generate()` | Detokenize, format response |
