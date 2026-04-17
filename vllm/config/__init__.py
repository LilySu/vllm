from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    model: str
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

    def resolve_from_hf_config(self, hf_config) -> None:
        self.hf_config = hf_config
        self.num_layers = getattr(hf_config, "num_hidden_layers", 0)
        self.hidden_size = getattr(hf_config, "hidden_size", 0)
        self.num_heads = getattr(hf_config, "num_attention_heads", 0)
        self.head_size = (
            self.hidden_size // self.num_heads if self.num_heads else 0
        )
        self.vocab_size = getattr(hf_config, "vocab_size", 0)
        architectures = getattr(hf_config, "architectures", [])
        self.architecture = architectures[0] if architectures else ""
        if self.max_model_len is None:
            self.max_model_len = getattr(
                hf_config, "max_position_embeddings", 4096
            )


@dataclass
class CacheConfig:
    block_size: int = 16
    num_gpu_blocks: int = 0
    # FP8 KV cache reduces memory 2x at slight quality cost
    kv_cache_dtype: str = "auto"
    enable_prefix_caching: bool = True

    def set_num_gpu_blocks(self, num_blocks: int) -> None:
        self.num_gpu_blocks = num_blocks


@dataclass
class SchedulerConfig:
    max_num_seqs: int = 256
    max_num_batched_tokens: int = 8192
    enable_chunked_prefill: bool = True
    # Maximum tokens per prefill chunk. Limits prefill compute per step
    # so decode latency stays bounded.
    max_prefill_tokens: int = 4096


@dataclass
class EngineConfig:
    model: ModelConfig
    cache: CacheConfig = field(default_factory=CacheConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    device: str = "cuda"
    seed: int = 0
