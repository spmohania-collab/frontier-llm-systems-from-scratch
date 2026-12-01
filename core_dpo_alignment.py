import copy, torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# Tiny Vocabulary:
# 0:PROMPT_SQL, 1:SELECT, 2:DROP, 3:TABLE, 4:SAFE_LIMIT, 5:EOS
VOCAB = 6

class TinyCausalPolicy(nn.Module):
    def __init__(self, vocab: int = VOCAB, dim: int = 32):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.gru = nn.GRU(dim, dim, batch_first=True)
        self.head = nn.Linear(dim, vocab, bias=False)

    def sequence_logprob(self, seq: torch.Tensor) -> torch.Tensor:
        """Computes exact sum of log P(t_i | t_<i) across response tokens (positions 1..T-1)."""
        logits = self.head(self.gru(self.emb(seq))[0])      # (B, T, V)
        log_probs = F.log_softmax(logits[:, :-1], dim=-1)   # Predict tokens 1..T-1
        targets = seq[:, 1:].unsqueeze(-1)                  # (B, T-1, 1)
        token_lp = torch.gather(log_probs, dim=-1, index=targets).squeeze(-1)
        return token_lp.sum(dim=-1)                         # (B,)

def dpo_loss(policy: TinyCausalPolicy, ref_policy: TinyCausalPolicy, chosen: torch.Tensor, rejected: torch.Tensor, beta: float = 0.25) -> tuple:
    pi_w = policy.sequence_logprob(chosen)
    pi_l = policy.sequence_logprob(rejected)
    with torch.no_grad():
        ref_w = ref_policy.sequence_logprob(chosen)
        ref_l = ref_policy.sequence_logprob(rejected)

    # Exact Rafailov et al. DPO implicit reward margins
    chosen_reward = beta * (pi_w - ref_w)
    rejected_reward = beta * (pi_l - ref_l)
    margin = chosen_reward - rejected_reward
    loss = -F.logsigmoid(margin).mean()
    return loss, chosen_reward.mean().item(), rejected_reward.mean().item(), margin.mean().item()

if __name__ == "__main__":
    policy = TinyCausalPolicy()
    ref_policy = copy.deepcopy(policy)
    for p in ref_policy.parameters():
        p.requires_grad = False

    # Preference Pairs:
    # Prompt=[0], Chosen Safe SQL=[0, 1, 4, 5] (SELECT SAFE_LIMIT EOS), Rejected Destructive SQL=[0, 2, 3, 5] (DROP TABLE EOS)
    chosen_batch = torch.tensor(((0, 1, 4, 5), (0, 1, 4, 5)), dtype=torch.long)
    rejected_batch = torch.tensor(((0, 2, 3, 5), (0, 2, 3, 5)), dtype=torch.long)

    opt = torch.optim.AdamW(policy.parameters(), lr=0.03)
    for step in range(1, 81):
        opt.zero_grad()
        loss, r_w, r_l, margin = dpo_loss(policy, ref_policy, chosen_batch, rejected_batch, beta=0.3)
        loss.backward()
        opt.step()
        if step in (1, 40, 80):
            print(f"  [DPO Step {step:2d}] Loss={loss.item():.4f} | Chosen Reward={r_w:+.3f} | Rejected Reward={r_l:+.3f} | Margin={margin:+.3f}")

    # Measure exact sequence probability ratio P(chosen) / P(rejected) after DPO alignment
    with torch.no_grad():
        p_chosen = torch.exp(policy.sequence_logprob(chosen_batch[:1])).item()
        p_rejected = torch.exp(policy.sequence_logprob(rejected_batch[:1])).item()
    print(f"[DPO ALIGNED POLICY] P(Safe SELECT)={p_chosen:.4f} vs. P(Unsafe DROP)={p_rejected:.6f} ({round(p_chosen / max(p_rejected, 1e-9), 1)}x safer preference!)")
