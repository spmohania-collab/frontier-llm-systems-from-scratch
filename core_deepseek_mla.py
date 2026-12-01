import math, torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

def apply_rope_2d(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Applies RoPE across (B, H, T, D_rope)."""
    B, H, T, D = x.shape
    half = D // 2
    freqs = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32, device=x.device) / half))
    angles = torch.outer(torch.arange(T, dtype=torch.float32, device=x.device), freqs)
    cos = angles.cos().unsqueeze(0).unsqueeze(0)
    sin = angles.sin().unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)

class MultiHeadLatentAttention(nn.Module):
    """DeepSeek-V3 MLA: Compresses KV cache into low-rank latent c_kv + decoupled RoPE key."""
    def __init__(self, dim: int = 128, n_heads: int = 8, head_dim: int = 16, kv_latent_dim: int = 24, rope_dim: int = 8):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.kv_latent_dim = kv_latent_dim
        self.rope_dim = rope_dim

        # Query projections (content + decoupled RoPE)
        self.wq_nope = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.wq_rope = nn.Linear(dim, n_heads * rope_dim, bias=False)

        # Latent KV compression (ONLY c_kv and k_rope are cached per token!)
        self.w_dkv = nn.Linear(dim, kv_latent_dim, bias=False)
        self.wk_rope = nn.Linear(dim, rope_dim, bias=False)

        # Up-projections from compressed latent c_kv -> full multi-head K and V
        self.w_uk = nn.Linear(kv_latent_dim, n_heads * head_dim, bias=False)
        self.w_uv = nn.Linear(kv_latent_dim, n_heads * head_dim, bias=False)
        self.wo = nn.Linear(n_heads * head_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> tuple:
        B, T, D = x.shape

        # 1. Compress x into tiny KV cache tensors: c_kv (B, T, 24) + k_rope (B, T, 8) = 32 floats/token!
        c_kv = self.w_dkv(x)
        k_rope = apply_rope_2d(self.wk_rope(x).view(B, T, 1, self.rope_dim).transpose(1, 2))
        k_rope = k_rope.expand(B, self.n_heads, T, self.rope_dim)

        # 2. Reconstruct full multi-head K_nope and V from compressed latent c_kv
        k_nope = self.w_uk(c_kv).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.w_uv(c_kv).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q_nope = self.wq_nope(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q_rope = apply_rope_2d(self.wq_rope(x).view(B, T, self.n_heads, self.rope_dim).transpose(1, 2))

        # 3. Concatenate content + decoupled RoPE dimensions for attention
        q = torch.cat((q_nope, q_rope), dim=-1)  # (B, H, T, head_dim + rope_dim)
        k = torch.cat((k_nope, k_rope), dim=-1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim + self.rope_dim)
        causal_mask = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
        attn = F.softmax(scores.masked_fill(causal_mask, float("-inf")), dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)

        cached_elems_per_token = self.kv_latent_dim + self.rope_dim
        return self.wo(out), cached_elems_per_token

if __name__ == "__main__":
    mla = MultiHeadLatentAttention(dim=128, n_heads=8, head_dim=16, kv_latent_dim=24, rope_dim=8)
    x = torch.randn(2, 32, 128)
    out, mla_cache_per_tok = mla(x)
    out.pow(2).mean().backward()

    std_mha_cache_per_tok = 2 * 8 * 16  # 256 floats/token (full K + V across 8 heads)
    ratio = round(std_mha_cache_per_tok / mla_cache_per_tok, 1)
    print(f"[DEEPSEEK MLA ATTENTION] Input={tuple(x.shape)} -> Output={tuple(out.shape)}")
    print(f"[KV-CACHE COMPRESSION] Standard MHA={std_mha_cache_per_tok} floats/tok vs. MLA={mla_cache_per_tok} floats/tok ({ratio}x smaller KV cache!)")
    print(f"[BACKPROP CHECK] Gradients Healthy={all(p.grad is not None and torch.isfinite(p.grad).all() for p in mla.parameters())}")
