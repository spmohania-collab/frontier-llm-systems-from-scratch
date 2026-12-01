import torch

class PagedAttentionAllocator:
    """vLLM-Style PagedAttention KV-Cache Manager: maps non-contiguous physical GPU blocks via Block Tables."""
    def __init__(self, num_physical_blocks: int = 16, block_size: int = 4):
        self.num_physical_blocks = num_physical_blocks
        self.block_size = block_size
        self.free_blocks = list(range(num_physical_blocks))
        self.ref_counts = {b: 0 for b in range(num_physical_blocks)}
        self.block_tables = {}   # seq_id -> list of physical block IDs
        self.seq_lengths = {}    # seq_id -> logical token count

    def allocate_sequence(self, seq_id: str, num_tokens: int) -> None:
        needed_blocks = (num_tokens + self.block_size - 1) // self.block_size
        if needed_blocks > len(self.free_blocks):
            raise MemoryError("GPU KV-Cache Out of Memory!")
        allocated = [self.free_blocks.pop(0) for _ in range(needed_blocks)]
        for b in allocated:
            self.ref_counts[b] = 1
        self.block_tables[seq_id] = allocated
        self.seq_lengths[seq_id] = num_tokens

    def fork_prefix_cow(self, parent_id: str, child_id: str) -> int:
        """Copy-on-Write (CoW) Prefix Sharing: shares physical KV blocks with ZERO extra VRAM!"""
        shared_blocks = list(self.block_tables[parent_id])
        for b in shared_blocks:
            self.ref_counts[b] += 1
        self.block_tables[child_id] = shared_blocks
        self.seq_lengths[child_id] = self.seq_lengths[parent_id]
        return len(shared_blocks) * self.block_size

    def append_token_cow(self, seq_id: str) -> None:
        """Appends 1 new KV token; triggers Copy-on-Write ONLY if writing into a shared physical block!"""
        cur_len = self.seq_lengths[seq_id]
        table = self.block_tables[seq_id]
        if cur_len % self.block_size == 0:
            new_blk = self.free_blocks.pop(0)
            self.ref_counts[new_blk] = 1
            table.append(new_blk)
        else:
            last_blk = table[-1]
            if self.ref_counts[last_blk] > 1:
                # Copy-on-Write split: allocate private block ONLY when diverging!
                self.ref_counts[last_blk] -= 1
                private_blk = self.free_blocks.pop(0)
                self.ref_counts[private_blk] = 1
                table[-1] = private_blk
        self.seq_lengths[seq_id] = cur_len + 1

    def stats(self) -> dict:
        used_blocks = self.num_physical_blocks - len(self.free_blocks)
        total_logical_tokens = sum(self.seq_lengths.values())
        # Contiguous pre-allocation wastes up to max_seq_len (16 tokens = 4 blocks) per sequence
        naive_contiguous_blocks = len(self.block_tables) * 4
        return {
            "physical_blocks_used": used_blocks,
            "naive_contiguous_blocks": naive_contiguous_blocks,
            "vram_saved_pct": round((1 - used_blocks / naive_contiguous_blocks) * 100, 1),
            "total_logical_tokens": total_logical_tokens,
        }

if __name__ == "__main__":
    kv_mgr = PagedAttentionAllocator(num_physical_blocks=16, block_size=4)
    # 1. Allocate 10-token system prompt (uses 3 physical blocks = 12 slots, only 2 internal waste slots!)
    kv_mgr.allocate_sequence("beam_0", num_tokens=10)
    # 2. Fork 2 parallel reasoning beams sharing the exact same physical prefix blocks (0 extra VRAM!)
    shared_toks_1 = kv_mgr.fork_prefix_cow("beam_0", "beam_1")
    shared_toks_2 = kv_mgr.fork_prefix_cow("beam_0", "beam_2")
    # 3. Diverge beam_1 by generating 1 new token -> triggers Copy-on-Write on tail block only!
    kv_mgr.append_token_cow("beam_1")

    st = kv_mgr.stats()
    print(f"[VLLM PAGED-ATTENTION] 3 Sequences ({st['total_logical_tokens']} logical tokens) fit in {st['physical_blocks_used']} physical blocks (vs. {st['naive_contiguous_blocks']} contiguous = {st['vram_saved_pct']}% KV VRAM saved!)")
    print(f"[COPY-ON-WRITE PREFIX SHARING] Shared {shared_toks_1} prefix tokens across beams | Beam_0 Table={kv_mgr.block_tables['beam_0']} vs. Beam_1 CoW Table={kv_mgr.block_tables['beam_1']}")
