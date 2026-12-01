import math, torch
import torch.nn.functional as F

torch.manual_seed(42)

def full_sequence_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """Single-GPU reference attention over full sequence length N."""
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    return torch.matmul(F.softmax(scores, dim=-1), V)

def ring_attention_4_ranks(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, num_ranks: int = 4) -> tuple:
    """Simulates Ring Attention (Sequence Parallelism) across `num_ranks` GPUs in a ring topology."""
    N, d_k = Q.shape
    scale = 1.0 / math.sqrt(d_k)
    chunk_len = N // num_ranks

    # Split Q, K, V across `num_ranks` GPUs (each GPU holds ONLY 1/num_ranks of the sequence!)
    q_shards = list(torch.chunk(Q, num_ranks, dim=0))
    k_ring = list(torch.chunk(K, num_ranks, dim=0))
    v_ring = list(torch.chunk(V, num_ranks, dim=0))

    # Per-rank running Online Softmax states (m_i, l_i, acc_o)
    m_state = [torch.full((chunk_len, 1), float("-inf")) for _ in range(num_ranks)]
    l_state = [torch.zeros((chunk_len, 1)) for _ in range(num_ranks)]
    o_state = [torch.zeros((chunk_len, d_k)) for _ in range(num_ranks)]

    # P ring communication steps: in step `hop`, rank `r` attends to KV block from `(r - hop) % num_ranks`
    for hop in range(num_ranks):
        for r in range(num_ranks):
            kv_owner = (r - hop) % num_ranks
            s_block = torch.matmul(q_shards[r], k_ring[kv_owner].t()) * scale

            # Online Softmax update across distributed ring blocks
            m_blk = torch.max(s_block, dim=-1, keepdim=True).values
            m_new = torch.maximum(m_state[r], m_blk)
            alpha = torch.exp(m_state[r] - m_new)
            p_blk = torch.exp(s_block - m_new)

            l_state[r] = alpha * l_state[r] + torch.sum(p_blk, dim=-1, keepdim=True)
            o_state[r] = o_state[r] * alpha + torch.matmul(p_blk, v_ring[kv_owner])
            m_state[r] = m_new

    out_shards = [o_state[r] / l_state[r] for r in range(num_ranks)]
    return torch.cat(out_shards, dim=0), chunk_len

if __name__ == "__main__":
    N, d_k, ranks = 64, 16, 4
    Q, K, V = torch.randn(N, d_k), torch.randn(N, d_k), torch.randn(N, d_k)

    ref_out = full_sequence_attention(Q, K, V)
    ring_out, per_gpu_seq = ring_attention_4_ranks(Q, K, V, num_ranks=ranks)

    max_err = torch.max(torch.abs(ref_out - ring_out)).item()
    print(f"[RING ATTENTION | SEQUENCE PARALLELISM] Full Seq={N} -> Per-GPU Chunk={per_gpu_seq} ({ranks}x context capacity!)")
    print(f"[RING TOPOLOGY HOPS] {ranks} overlapped KV ring transfers | Exact Online Softmax Parity={max_err:.2e}")
