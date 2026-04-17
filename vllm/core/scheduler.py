"""Continuous batching scheduler.

Decides which requests to execute each step. Interleaves prefill
(processing new prompt tokens) and decode (generating one token per
request) to maximize GPU utilization.

The scheduler maintains three queues:
  - waiting:  requests that haven't started prefilling yet
  - running:  requests currently generating tokens
  - swapped:  not used (no CPU swap in barebones, single GPU)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto

from vllm.config import SchedulerConfig
from vllm.core.block_manager import BlockManager


class RequestState(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


@dataclass
class SequenceState:
    """Tracks a single request through its lifecycle."""
    request_id: str
    token_ids: list[int]       # prompt + generated so far
    prompt_len: int
    num_computed: int = 0      # tokens already in KV cache
    state: RequestState = RequestState.WAITING
    output_token_ids: list[int] = field(default_factory=list)

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def num_uncomputed(self) -> int:
        return self.num_tokens - self.num_computed

    @property
    def is_prefill(self) -> bool:
        return self.num_computed < self.prompt_len


@dataclass
class SchedulerOutput:
    """What the scheduler decided to run this step."""
    # Sequences doing prefill this step, with how many tokens each
    prefill_sequences: list[tuple[SequenceState, int]] = field(
        default_factory=list
    )
    # Sequences doing decode this step (always 1 token each)
    decode_sequences: list[SequenceState] = field(default_factory=list)
    # Sequences that finished this step
    finished_sequences: list[SequenceState] = field(default_factory=list)

    @property
    def num_prefill_tokens(self) -> int:
        return sum(n for _, n in self.prefill_sequences)

    @property
    def num_decode_tokens(self) -> int:
        return len(self.decode_sequences)

    @property
    def total_tokens(self) -> int:
        return self.num_prefill_tokens + self.num_decode_tokens

    @property
    def is_empty(self) -> bool:
        return not self.prefill_sequences and not self.decode_sequences


class Scheduler:
    """Single-GPU continuous batching scheduler.

    Each step():
      1. Admit as many decode sequences as possible (1 token each,
         needs 0 or 1 new blocks).
      2. Fill remaining token budget with prefill chunks from
         waiting requests.
      3. Return SchedulerOutput for the model runner to execute.
    """

    def __init__(self, config: SchedulerConfig,
                 block_manager: BlockManager):
        self.config = config
        self.block_manager = block_manager

        self.waiting: list[SequenceState] = []
        self.running: list[SequenceState] = []

    def add_request(self, request_id: str, token_ids: list[int]) -> None:
        # Check prefix cache for this prompt
        cached_blocks, num_cached = self.block_manager.find_cached_prefix(
            token_ids
        )

        seq = SequenceState(
            request_id=request_id,
            token_ids=list(token_ids),
            prompt_len=len(token_ids),
            num_computed=num_cached,
        )

        if cached_blocks:
            from vllm.core.block_manager import BlockTable
            table = BlockTable(blocks=cached_blocks)
            self.block_manager.block_tables[request_id] = table

        self.waiting.append(seq)

    def abort_request(self, request_id: str) -> None:
        self.waiting = [s for s in self.waiting
                        if s.request_id != request_id]
        for seq in self.running:
            if seq.request_id == request_id:
                seq.state = RequestState.FINISHED
        self.running = [s for s in self.running
                        if s.state != RequestState.FINISHED]
        self.block_manager.free_sequence(request_id)

    def schedule(self) -> SchedulerOutput:
        output = SchedulerOutput()
        budget = self.config.max_num_batched_tokens

        # 1. Schedule running sequences for decode (1 token each)
        still_running = []
        for seq in self.running:
            if budget < 1:
                still_running.append(seq)
                continue
            # Ensure KV cache has room for one more token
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
                self.config.max_prefill_tokens,
            )

            blocks_needed = self._blocks_needed_for_tokens(
                seq.num_computed, seq.num_computed + chunk_size
            )
            if not self.block_manager.can_allocate(blocks_needed):
                still_waiting.append(seq)
                continue

            # Allocate blocks if this is a new sequence
            if seq.request_id not in self.block_manager.block_tables:
                self.block_manager.allocate_for_sequence(
                    seq.request_id, blocks_needed
                )
            else:
                for _ in range(blocks_needed):
                    self.block_manager.append_slot(seq.request_id)

            output.prefill_sequences.append((seq, chunk_size))
            budget -= chunk_size

            # After prefill chunk, decide next state
            seq.num_computed += chunk_size
            if seq.num_computed >= seq.prompt_len:
                seq.state = RequestState.RUNNING
                self.running.append(seq)
            else:
                still_waiting.append(seq)

        self.waiting = still_waiting

        # Move decode sequences back to running for next step
        self.running.extend(output.decode_sequences)

        return output

    def finish_request(self, request_id: str) -> None:
        self.running = [s for s in self.running
                        if s.request_id != request_id]
        self.block_manager.free_sequence(request_id)

    def has_unfinished_requests(self) -> bool:
        return bool(self.waiting or self.running)

    def _can_append_slot(self, seq: SequenceState) -> bool:
        table = self.block_manager.block_tables.get(seq.request_id)
        if table is None:
            return False
        last_block = table.blocks[-1] if table.blocks else None
        if last_block and not last_block.is_full:
            return True
        return self.block_manager.can_allocate(1)

    def _blocks_needed_for_tokens(self, start: int, end: int) -> int:
        bs = self.block_manager.block_size
        start_block = start // bs
        end_block = (end - 1) // bs
        return max(0, end_block - start_block + 1)
