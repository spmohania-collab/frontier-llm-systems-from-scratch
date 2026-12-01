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
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight

class LatentAttentionBlock(nn.Module):
    def __init__(self, dim: int = 64, n_heads: int = 4, latent_dim: int = 16):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.w_dkv = nn.Linear(dim, latent_dim, bias=False)
        self.w_uk = nn.Linear(latent_dim, dim, bias=False)
        self.w_uv = nn.Linear(latent_dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        c_kv = self.w_dkv(x)
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_uk(c_kv).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.w_uv(c_kv).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
        attn = F.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D)
        return self.wo(out)

class SparseMoELayer(nn.Module):
    def __init__(self, dim: int = 64, hidden: int = 64, n_experts: int = 4, top_k: int = 2):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.shared = nn.Sequential(nn.Linear(dim, hidden, bias=False), nn.SiLU(), nn.Linear(hidden, dim, bias=False))
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, hidden, bias=False), nn.SiLU(), nn.Linear(hidden, dim, bias=False))
            for _ in range(n_experts)
        )
        self.gate = nn.Linear(dim, n_experts, bias=False)
        self.register_buffer("bias", torch.zeros(n_experts))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        flat = x.view(-1, D)
        out = self.shared(flat)
        scores = torch.sigmoid(self.gate(flat))
        _, idx = torch.topk(scores + self.bias.unsqueeze(0), k=self.top_k, dim=-1)
        sel = torch.gather(scores, -1, idx)
        w = sel / (sel.sum(dim=-1, keepdim=True) + 1e-6)
        counts = torch.zeros(self.n_experts, device=x.device)
        for e in range(self.n_experts):
            t_idx, k_pos = torch.where(idx == e)
            counts[e] = t_idx.numel()
            if t_idx.numel() > 0:
                out.index_add_(0, t_idx, self.experts[e](flat.index_select(0, t_idx)) * w[t_idx, k_pos].unsqueeze(-1))
        if self.training:
            ideal = (flat.size(0) * self.top_k) / self.n_experts
            with torch.no_grad():
                self.bias.add_(torch.sign(ideal - counts) * 0.04)
        return out.view(B, T, D)

class NanoDeepSeekLM(nn.Module):
    """Complete End-to-End Frontier Language Model: Token Emb + MLA + Aux-Free MoE + Tied LM Head."""
    def __init__(self, vocab: int = 26, dim: int = 64, n_layers: int = 2):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.pos_emb = nn.Embedding(128, dim)
        self.blocks = nn.ModuleList(
            nn.ModuleDict({"n1": RMSNorm(dim), "attn": LatentAttentionBlock(dim), "n2": RMSNorm(dim), "moe": SparseMoELayer(dim)})
            for _ in range(n_layers)
        )
        self.norm_f = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # Weight tying

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        B, T = ids.shape
        pos = torch.arange(T, device=ids.device).unsqueeze(0)
        x = self.tok_emb(ids) + self.pos_emb(pos)
        for blk in self.blocks:
            x = x + blk["attn"](blk["n1"](x))
            x = x + blk["moe"](blk["n2"](x))
        return self.lm_head(self.norm_f(x))

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new: int = 16) -> torch.Tensor:
        self.eval()
        cur = prompt_ids
        for _ in range(max_new):
            logits = self(cur)[:, -1, :]
            next_id = torch.argmax(logits, dim=-1, keepdim=True)
            cur = torch.cat((cur, next_id), dim=-1)
        return cur

if __name__ == "__main__":
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    text = ("deepseekmlaandmoearchitecturewithverifiablegrpo" * 12)
    ids = torch.tensor(tuple(alphabet.index(ch) for ch in text), dtype=torch.long)
    # Build mini-batches of sequence length 32
    chunks = torch.stack(tuple(ids[i:i+33] for i in range(0, len(ids) - 33, 8)))
    X, Y = chunks[:, :-1], chunks[:, 1:]

    model = NanoDeepSeekLM(vocab=26, dim=64, n_layers=2)
    opt = torch.optim.AdamW(model.parameters(), lr=0.015, weight_decay=0.01)

    total_steps = 160
    for step in range(1, total_steps + 1):
        # Linear Warmup + Cosine Decay Learning-Rate Schedule
        lr = 0.015 * (step / 20.0) if step <= 20 else 0.001 + 0.5 * 0.014 * (1 + math.cos(math.pi * (step - 20) / (total_steps - 20)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad()
        loss = F.cross_entropy(model(X).reshape(-1, 26), Y.reshape(-1))
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()
        if step in (1, 80, 160):
            print(f"  [Pre-Train Step {step:3d}] LR={lr:.4f} | CrossEntropy Loss={loss.item():.4f} | GradNorm={grad_norm:.3f}")

    seed_str = "deepseekmla"
    seed_ids = torch.tensor(tuple(alphabet.index(ch) for ch in seed_str), dtype=torch.long).unsqueeze(0)
    gen_ids = model.generate(seed_ids, max_new=20).flatten().tolist()
    decoded = "".join(alphabet[i] for i in gen_ids)
    print(f"[NANO-DEEPSEEK GENERATED] Prompt='{seed_str}' -> '{decoded}'")
