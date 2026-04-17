"""Paged block allocator with prefix caching.

Manages GPU memory as fixed-size blocks. Each block holds `block_size`
token slots in the KV cache. Prefix caching works by hashing completed
blocks so identical prefixes (e.g. system prompt) share physical blocks
across requests.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PhysicalBlock:
    block_id: int
    ref_count: int = 0
    is_full: bool = False
    hash_value: int | None = None


@dataclass
class BlockTable:
    """Per-sequence mapping from logical block index to physical block."""
    blocks: list[PhysicalBlock] = field(default_factory=list)

    @property
    def physical_block_ids(self) -> list[int]:
        return [b.block_id for b in self.blocks]

    @property
    def num_blocks(self) -> int:
        return len(self.blocks)


class BlockManager:
    """Allocates and manages paged KV cache blocks on a single GPU.

    Prefix caching: when a block is completely filled (block_size tokens),
    we hash its token content. If a future request has the same prefix
    hash, we reuse the physical block instead of recomputing.
    """

    def __init__(self, num_blocks: int, block_size: int,
                 enable_prefix_caching: bool = True):
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching

        self.free_blocks: list[PhysicalBlock] = [
            PhysicalBlock(block_id=i) for i in range(num_blocks)
        ]
        self.num_total_blocks = num_blocks

        # prefix hash -> physical block (for reuse)
        self.prefix_cache: dict[int, PhysicalBlock] = {}

        # seq_id -> BlockTable
        self.block_tables: dict[str, BlockTable] = {}

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    def can_allocate(self, num_blocks: int) -> bool:
        return self.num_free_blocks >= num_blocks

    def allocate_block(self) -> PhysicalBlock:
        if not self.free_blocks:
            raise RuntimeError("No free blocks available")
        block = self.free_blocks.pop()
        block.ref_count = 1
        return block

    def free_block(self, block: PhysicalBlock) -> None:
        block.ref_count -= 1
        if block.ref_count <= 0:
            block.ref_count = 0
            block.is_full = False
            if block.hash_value is not None:
                self.prefix_cache.pop(block.hash_value, None)
                block.hash_value = None
            self.free_blocks.append(block)

    def allocate_for_sequence(self, seq_id: str,
                              num_blocks: int) -> BlockTable:
        table = BlockTable()
        for _ in range(num_blocks):
            table.blocks.append(self.allocate_block())
        self.block_tables[seq_id] = table
        return table

    def free_sequence(self, seq_id: str) -> None:
        table = self.block_tables.pop(seq_id, None)
        if table is None:
            return
        for block in table.blocks:
            self.free_block(block)

    def append_slot(self, seq_id: str) -> int:
        """Ensure the sequence has room for one more token.

        Returns the physical block id where the token should be written.
        Allocates a new block if the current tail block is full.
        """
        table = self.block_tables[seq_id]
        if not table.blocks or table.blocks[-1].is_full:
            new_block = self.allocate_block()
            table.blocks.append(new_block)
        return table.blocks[-1].block_id

    def mark_block_full(self, seq_id: str, block_idx: int,
                        token_ids: tuple[int, ...]) -> None:
        """Mark a block as full and register it in the prefix cache."""
        table = self.block_tables[seq_id]
        block = table.blocks[block_idx]
        block.is_full = True

        if not self.enable_prefix_caching:
            return

        # Hash includes prior block hash for chain integrity
        prior_hash = 0
        if block_idx > 0:
            prior = table.blocks[block_idx - 1]
            prior_hash = prior.hash_value or 0
        block.hash_value = hash((prior_hash, token_ids))
        self.prefix_cache[block.hash_value] = block

    def find_cached_prefix(
        self, token_ids: list[int]
    ) -> tuple[list[PhysicalBlock], int]:
        """Find longest cached prefix for a token sequence.

        Returns (cached_blocks, num_cached_tokens). The caller can skip
        prefilling those tokens.
        """
        if not self.enable_prefix_caching:
            return [], 0

        cached_blocks: list[PhysicalBlock] = []
        prior_hash = 0
        offset = 0

        while offset + self.block_size <= len(token_ids):
            chunk = tuple(token_ids[offset : offset + self.block_size])
            block_hash = hash((prior_hash, chunk))

            cached_block = self.prefix_cache.get(block_hash)
            if cached_block is None:
                break

            cached_block.ref_count += 1
            cached_blocks.append(cached_block)
            prior_hash = block_hash
            offset += self.block_size

        return cached_blocks, offset
