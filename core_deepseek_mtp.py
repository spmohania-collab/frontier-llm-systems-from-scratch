import torch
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

class FrontierMTPModel(nn.Module):
    """Main Causal Backbone (predicts t+1) + Lightweight MTP Module (predicts t+2 for Speculative Decoding)."""
    def __init__(self, vocab_size: int = 32, dim: int = 64):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.backbone = nn.GRU(dim, dim, batch_first=True)
        self.norm_main = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

        # Lightweight DeepSeek-style MTP module (shares lm_head!)
        self.mtp_norm_h = RMSNorm(dim)
        self.mtp_norm_e = RMSNorm(dim)
        self.mtp_proj = nn.Linear(dim * 2, dim, bias=False)
        self.mtp_block = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward_train(self, tokens: torch.Tensor) -> tuple:
        """Trains on (t -> t+1) AND (t, t+1 -> t+2) simultaneously."""
        emb = self.embed(tokens)                        # (B, T, D)
        h_main, _ = self.backbone(emb)                  # (B, T, D)
        logits_t1 = self.lm_head(self.norm_main(h_main[:, :-1]))

        # MTP fuses hidden state h_t with ground-truth next-token embedding e_{t+1}
        fused = torch.cat((self.mtp_norm_h(h_main[:, :-2]), self.mtp_norm_e(emb[:, 1:-1])), dim=-1)
        h_mtp = self.mtp_block(self.mtp_proj(fused))
        logits_t2 = self.lm_head(self.norm_main(h_mtp))

        loss_t1 = F.cross_entropy(logits_t1.reshape(-1, logits_t1.size(-1)), tokens[:, 1:].reshape(-1))
        loss_t2 = F.cross_entropy(logits_t2.reshape(-1, logits_t2.size(-1)), tokens[:, 2:].reshape(-1))
        return loss_t1 + 0.3 * loss_t2, loss_t1.item(), loss_t2.item()

    @torch.no_grad()
    def speculative_step(self, prefix: torch.Tensor) -> tuple:
        """Drafts 2 tokens (t+1 from backbone, t+2 from MTP) and verifies both in ONE parallel pass!"""
        emb = self.embed(prefix)
        h_seq, _ = self.backbone(emb)
        h_last = h_seq[:, -1:]                          # (1, 1, D)
        tok_t1 = torch.argmax(self.lm_head(self.norm_main(h_last)), dim=-1)  # Draft token 1

        # MTP head predicts t+2 using h_last + emb(tok_t1)
        fused = torch.cat((self.mtp_norm_h(h_last), self.mtp_norm_e(self.embed(tok_t1))), dim=-1)
        h_mtp = self.mtp_block(self.mtp_proj(fused))
        tok_t2 = torch.argmax(self.lm_head(self.norm_main(h_mtp)), dim=-1)   # Speculative draft token 2

        # Parallel verification pass over [prefix, tok_t1]
        verify_seq = torch.cat((prefix, tok_t1), dim=-1)
        h_ver, _ = self.backbone(self.embed(verify_seq))
        verified_t2 = torch.argmax(self.lm_head(self.norm_main(h_ver[:, -1:])), dim=-1)

        accepted_both = bool((tok_t2 == verified_t2).item())
        return int(tok_t1.item()), int(tok_t2.item()), int(verified_t2.item()), accepted_both

if __name__ == "__main__":
    # Structured cyclic grammar pattern: (0, 3, 6, 9, 12, 15, ...) % 32
    seq = torch.tensor(tuple((i * 3) % 32 for i in range(64)), dtype=torch.long).unsqueeze(0)
    model = FrontierMTPModel(vocab_size=32, dim=64)
    opt = torch.optim.AdamW(model.parameters(), lr=0.02)

    for _ in range(180):
        opt.zero_grad()
        total_loss, l1, l2 = model.forward_train(seq)
        total_loss.backward()
        opt.step()

    print(f"[MTP JOINT TRAINING] Next-Token Loss (t+1)={l1:.4f} | Lookahead Loss (t+2)={l2:.4f}")
    prompt = seq[:, :8]
    t1, draft_t2, ver_t2, accepted = model.speculative_step(prompt)
    print(f"[SELF-SPECULATIVE DECODING] Backbone emitted t+1={t1} | MTP drafted t+2={draft_t2} | Parallel Verifier={ver_t2} -> Accepted 2 Tokens in 1 Pass={accepted}!")
