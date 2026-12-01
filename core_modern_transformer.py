import math, torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight

def apply_rope(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Applies Rotary Position Embeddings (RoPE) across sequence dimension T."""
    B, H, T, D = x.shape
    half = D // 2
    freqs = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32, device=x.device) / half))
    pos = torch.arange(T, dtype=torch.float32, device=x.device)
    angles = torch.outer(pos, freqs)  # (T, D/2)
    cos = angles.cos().unsqueeze(0).unsqueeze(0)  # (1, 1, T, D/2)
    sin = angles.sin().unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)

class GroupedQueryAttention(nn.Module):
    """GQA: n_heads Query heads share n_kv_heads Key/Value heads (4x KV-cache savings)."""
    def __init__(self, dim: int = 64, n_heads: int = 8, n_kv_heads: int = 2):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = dim // n_heads
        self.wq = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q), apply_rope(k)
        # Repeat KV heads to match Query head groups
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)

        # Causal scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D)
        return self.wo(out)

class SwiGLU(nn.Module):
    def __init__(self, dim: int = 64, hidden_dim: int = 176):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

class FrontierTransformerBlock(nn.Module):
    def __init__(self, dim: int = 64, n_heads: int = 8, n_kv_heads: int = 2):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = GroupedQueryAttention(dim, n_heads, n_kv_heads)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, hidden_dim=176)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

if __name__ == "__main__":
    block = FrontierTransformerBlock(dim=64, n_heads=8, n_kv_heads=2)
    x = torch.randn(2, 16, 64)  # (Batch=2, SeqLen=16, Dim=64)
    out = block(x)
    loss = out.pow(2).mean()
    loss.backward()

    kv_compression = 8 // 2
    grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in block.parameters())
    print(f"[FRONTIER TRANSFORMER BLOCK] Input={tuple(x.shape)} -> Output={tuple(out.shape)}")
    print(f"[GQA KV-CACHE SAVINGS] {kv_compression}x smaller KV cache (8 Q-heads sharing 2 KV-heads)")
    print(f"[ROPE + RMSNORM + SWIGLU BACKPROP] Total Params={sum(p.numel() for p in block.parameters())} | Gradients Healthy={grad_ok}")
