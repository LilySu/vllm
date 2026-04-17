"""Model runner — bridges the scheduler and the model.

Responsibilities:
  1. Convert SchedulerOutput into GPU tensors (input_ids, positions, etc.)
  2. Call model.forward()
  3. Compute logits and sample tokens
  4. Return results back to the engine

In full vLLM this is GPUModelRunner with CUDA graph support,
multi-step scheduling, and speculative decoding. Here it is a
single-step runner on one GPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from vllm.attention import AttentionMetadata
from vllm.core.kv_cache import KVCache
from vllm.core.scheduler import SchedulerOutput, SequenceState
from vllm.sampling import Sampler, SamplingParams


@dataclass
class ModelRunnerOutput:
    """Results of one model execution step."""
    # request_id -> sampled token id
    sampled_tokens: dict[str, int] = field(default_factory=dict)
    # request_id -> full logits (optional, for logprobs)
    logits: dict[str, torch.Tensor] | None = None


class ModelRunner:
    """Runs the model forward pass for a scheduled batch.

    Owns the model instance, KV cache, and sampler.
    """

    def __init__(self, model: torch.nn.Module, kv_cache: KVCache,
                 device: str = "cuda"):
        self.model = model
        self.kv_cache = kv_cache
        self.device = device
        self.sampler = Sampler()

    @torch.inference_mode()
    def execute(self, scheduler_output: SchedulerOutput,
                sampling_params: dict[str, SamplingParams],
                ) -> ModelRunnerOutput:
        """Run one step of inference.

        Args:
            scheduler_output: which sequences to prefill/decode
            sampling_params: per-request sampling config

        Returns:
            ModelRunnerOutput with sampled tokens per request
        """
        if scheduler_output.is_empty:
            return ModelRunnerOutput()

        input_ids, positions, seq_ids = self._prepare_inputs(
            scheduler_output
        )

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

    def _prepare_inputs(
        self, scheduler_output: SchedulerOutput
    ) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        """Flatten scheduled sequences into batched tensors.

        Returns:
            input_ids: [total_tokens]
            positions: [total_tokens]
            seq_ids: list of request_ids in logit output order
        """
        all_token_ids: list[int] = []
        all_positions: list[int] = []
        seq_ids: list[str] = []

        # Prefill sequences: include the chunk of tokens being computed
        for seq, num_tokens in scheduler_output.prefill_sequences:
            start = seq.num_computed - num_tokens  # already advanced by scheduler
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

        input_ids = torch.tensor(
            all_token_ids, dtype=torch.long, device=self.device
        )
        positions = torch.tensor(
            all_positions, dtype=torch.long, device=self.device
        )
        return input_ids, positions, seq_ids

    def _get_logit_indices(
        self, scheduler_output: SchedulerOutput,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Indices into the flattened hidden_states for logit computation.

        For prefill: last token of each chunk.
        For decode: each token (they're all single-token).
        """
        indices: list[int] = []
        offset = 0

        for _, num_tokens in scheduler_output.prefill_sequences:
            indices.append(offset + num_tokens - 1)
            offset += num_tokens

        for _ in scheduler_output.decode_sequences:
            indices.append(offset)
            offset += 1

        return torch.tensor(indices, dtype=torch.long, device=self.device)
