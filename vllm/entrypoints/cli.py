"""CLI entry point.

Usage:
    python -m vllm.entrypoints.cli --model deepseek-ai/DeepSeek-V3 \
        --prompt "Hello, world"

This is the simplest way to test the engine. It loads the model,
runs a single prompt, and prints the output.
"""

from __future__ import annotations

import argparse
import sys

from vllm.config import CacheConfig, EngineConfig, ModelConfig, SchedulerConfig
from vllm.engine.engine import LLMEngine
from vllm.entrypoints.openai.api_server import CompletionRequest, generate
from vllm.sampling import SamplingParams


def main():
    parser = argparse.ArgumentParser(description="Barebones vLLM CLI")
    parser.add_argument("--model", required=True, help="HuggingFace model name or path")
    parser.add_argument("--prompt", default="Hello, how are you?")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--disable-prefix-caching", action="store_true")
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
    engine = LLMEngine(config)
    print(f"Model loaded. KV cache: {config.cache.num_gpu_blocks} blocks "
          f"x {config.cache.block_size} tokens/block")

    # Load tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=args.trust_remote_code
    )

    request = CompletionRequest(
        model=args.model,
        prompt=args.prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )

    print(f"Prompt: {args.prompt}")
    print("Generating...")
    response = generate(engine, request, tokenizer)
    print(f"Output: {response.choices[0].text}")


if __name__ == "__main__":
    main()
