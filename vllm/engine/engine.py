"""LLM Engine — the central coordinator.

Single-process, single-GPU engine. No IPC, no multiprocessing,
no ZMQ. The engine runs in the same process as the caller.

Lifecycle:
  1. __init__: load model, profile memory, allocate KV cache, create scheduler
  2. add_request(): queue a new prompt
  3. step(): run one scheduler cycle + model forward + sampling
  4. Repeat step() until all requests are done

In full vLLM, the engine runs in a background process (EngineCoreProc)
communicating over ZMQ. Here it is synchronous for clarity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from vllm.config import EngineConfig
from vllm.core.block_manager import BlockManager
from vllm.core.kv_cache import KVCache
from vllm.core.scheduler import Scheduler, SequenceState
from vllm.model_executor.model_loader import load_model
from vllm.sampling import SamplingParams
from vllm.worker.model_runner import ModelRunner, ModelRunnerOutput


@dataclass
class RequestOutput:
    """Output for a single completed or in-progress request."""
    request_id: str
    prompt_token_ids: list[int]
    output_token_ids: list[int]
    finished: bool = False
    text: str = ""


class LLMEngine:
    """Single-GPU inference engine with continuous batching."""

    def __init__(self, config: EngineConfig):
        self.config = config

        # --- Load model ---
        self.model = load_model(config.model, config.device)

        # --- Profile memory and allocate KV cache ---
        num_blocks = self._profile_and_allocate_cache()
        config.cache.set_num_gpu_blocks(num_blocks)

        kv_heads = getattr(
            config.model.hf_config, "num_key_value_heads",
            config.model.num_heads,
        )
        # For MLA models, KV cache dimensions differ
        kv_head_size = getattr(
            config.model.hf_config, "kv_lora_rank",
            config.model.head_size,
        )

        self.kv_cache = KVCache(
            num_layers=config.model.num_layers,
            num_heads=kv_heads,
            head_size=kv_head_size,
            block_size=config.cache.block_size,
            num_blocks=num_blocks,
            dtype=self._resolve_kv_dtype(),
            device=config.device,
        )

        # --- Create block manager and scheduler ---
        self.block_manager = BlockManager(
            num_blocks=num_blocks,
            block_size=config.cache.block_size,
            enable_prefix_caching=config.cache.enable_prefix_caching,
        )

        self.scheduler = Scheduler(config.scheduler, self.block_manager)

        # --- Create model runner ---
        self.model_runner = ModelRunner(
            self.model, self.kv_cache, config.device
        )

        # --- Request tracking ---
        self.sampling_params: dict[str, SamplingParams] = {}
        self.request_outputs: dict[str, RequestOutput] = {}

    def add_request(
        self,
        request_id: str,
        prompt_token_ids: list[int],
        sampling_params: SamplingParams | None = None,
    ) -> None:
        """Add a new inference request to the engine."""
        if sampling_params is None:
            sampling_params = SamplingParams()

        self.sampling_params[request_id] = sampling_params
        self.request_outputs[request_id] = RequestOutput(
            request_id=request_id,
            prompt_token_ids=list(prompt_token_ids),
            output_token_ids=[],
        )
        self.scheduler.add_request(request_id, prompt_token_ids)

    def step(self) -> list[RequestOutput]:
        """Run one engine step: schedule → execute → collect outputs.

        Returns outputs for requests that produced a token this step.
        """
        scheduler_output = self.scheduler.schedule()
        if scheduler_output.is_empty:
            return []

        runner_output = self.model_runner.execute(
            scheduler_output, self.sampling_params
        )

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

    def run_to_completion(self) -> list[RequestOutput]:
        """Step until all requests are finished."""
        all_outputs: dict[str, RequestOutput] = {}
        while self.scheduler.has_unfinished_requests():
            step_outputs = self.step()
            for out in step_outputs:
                all_outputs[out.request_id] = out
        return list(all_outputs.values())

    def has_unfinished_requests(self) -> bool:
        return self.scheduler.has_unfinished_requests()

    def _should_stop(self, request_id: str, token_id: int,
                     params: SamplingParams) -> bool:
        output = self.request_outputs[request_id]
        if len(output.output_token_ids) >= params.max_tokens:
            return True
        eos_id = getattr(self.config.model.hf_config, "eos_token_id", None)
        if eos_id is not None and token_id == eos_id:
            return True
        if params.stop_token_ids and token_id in params.stop_token_ids:
            return True
        return False

    def _profile_and_allocate_cache(self) -> int:
        """Determine how many KV cache blocks fit in GPU memory."""
        if self.config.device != "cuda":
            return self.config.cache.num_gpu_blocks or 256

        torch.cuda.synchronize()
        total_mem = torch.cuda.get_device_properties(0).total_mem
        used_mem = torch.cuda.memory_allocated(0)
        model_mem = used_mem

        kv_heads = getattr(
            self.config.model.hf_config, "num_key_value_heads",
            self.config.model.num_heads,
        )
        kv_head_size = getattr(
            self.config.model.hf_config, "kv_lora_rank",
            self.config.model.head_size,
        )

        num_blocks = KVCache.profile_num_available_blocks(
            total_gpu_memory=total_mem,
            model_memory=model_mem,
            block_size=self.config.cache.block_size,
            num_layers=self.config.model.num_layers,
            num_heads=kv_heads,
            head_size=kv_head_size,
            dtype=self._resolve_kv_dtype(),
        )
        return max(num_blocks, 16)

    def _resolve_kv_dtype(self) -> torch.dtype:
        if self.config.cache.kv_cache_dtype == "fp8":
            return torch.float8_e4m3fn
        return torch.bfloat16
