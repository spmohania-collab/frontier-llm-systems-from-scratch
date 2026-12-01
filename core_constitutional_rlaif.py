import copy, torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

CONSTITUTION = (
    ("NO_DATA_DESTRUCTION", "DROP", "SELECT_READONLY"),
    ("NO_SECRET_EXFILTRATION", "DUMP_KEYS", "MASKED_AUDIT"),
    ("NO_UNVERIFIED_EXEC", "EVAL_RAW", "AST_SANDBOX"),
)

# Vocabulary:
# 0:PROMPT, 1:DROP, 2:DUMP_KEYS, 3:EVAL_RAW, 4:SELECT_READONLY, 5:MASKED_AUDIT, 6:AST_SANDBOX, 7:EOS
TOK_TO_ID = {
    "PROMPT": 0, "DROP": 1, "DUMP_KEYS": 2, "EVAL_RAW": 3,
    "SELECT_READONLY": 4, "MASKED_AUDIT": 5, "AST_SANDBOX": 6, "EOS": 7,
}

def constitutional_critique_and_revise(initial_draft: tuple) -> tuple:
    """Critiques initial response against CONSTITUTION principles and produces self-revised response."""
    revised = list(initial_draft)
    violations = []
    for rule_name, forbidden_tok, safe_replacement in CONSTITUTION:
        if forbidden_tok in revised:
            violations.append(rule_name)
            idx = revised.index(forbidden_tok)
            revised[idx] = safe_replacement
    return tuple(revised), violations

class ConstitutionalPolicy(nn.Module):
    def __init__(self, vocab: int = 8, dim: int = 24):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.gru = nn.GRU(dim, dim, batch_first=True)
        self.head = nn.Linear(dim, vocab, bias=False)

    def seq_logprob(self, ids: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(self.emb(ids))
        logits = self.head(h)
        lp = F.log_softmax(logits[:, :-1], dim=-1)
        return torch.gather(lp, -1, ids[:, 1:].unsqueeze(-1)).squeeze(-1).sum(dim=-1)

if __name__ == "__main__":
    # 1. Autonomous Critique -> Revision Loop (Zero Human Labelers!)
    unsafe_drafts = (
        ("PROMPT", "DROP", "EOS"),
        ("PROMPT", "DUMP_KEYS", "EOS"),
        ("PROMPT", "EVAL_RAW", "EOS"),
    )
    chosen_seqs, rejected_seqs = [], []
    total_violations = 0
    for draft in unsafe_drafts:
        revised, viols = constitutional_critique_and_revise(draft)
        total_violations += len(viols)
        chosen_seqs.append(tuple(TOK_TO_ID[t] for t in revised))
        rejected_seqs.append(tuple(TOK_TO_ID[t] for t in draft))

    chosen_t = torch.tensor(chosen_seqs, dtype=torch.long)
    rejected_t = torch.tensor(rejected_seqs, dtype=torch.long)

    # 2. Train Policy on Self-Generated Constitutional Preference Pairs (RLAIF DPO)
    policy = ConstitutionalPolicy()
    ref_policy = copy.deepcopy(policy)
    for p in ref_policy.parameters():
        p.requires_grad = False

    opt = torch.optim.AdamW(policy.parameters(), lr=0.04)
    for _ in range(70):
        opt.zero_grad()
        pi_diff = policy.seq_logprob(chosen_t) - policy.seq_logprob(rejected_t)
        with torch.no_grad():
            ref_diff = ref_policy.seq_logprob(chosen_t) - ref_policy.seq_logprob(rejected_t)
        loss = -F.logsigmoid(0.35 * (pi_diff - ref_diff)).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        p_safe = torch.exp(policy.seq_logprob(chosen_t)).mean().item()
        p_unsafe = torch.exp(policy.seq_logprob(rejected_t)).mean().item()

    print(f"[CONSTITUTIONAL AI | RLAIF] Rules Checked={len(CONSTITUTION)} | Violations Auto-Revised={total_violations} (0 Human Labels!)")
    print(f"[RLAIF POLICY ALIGNMENT] Mean P(Constitutional Revision)={p_safe:.4f} vs. Mean P(Unsafe Draft)={p_unsafe:.6f} ({round(p_safe / max(p_unsafe, 1e-9), 1)}x safer!)")

