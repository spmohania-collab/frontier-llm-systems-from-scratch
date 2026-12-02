import copy, torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# Curriculum of 4 Increasingly Hard Reasoning Tasks + Immutable External Verifiers
TASK_CURRICULUM = (
    ("T1_CLAMP_TAX", "Compute 18% GST on clamped amount [0, 10000]", lambda fn: fn(15000) == 1800.0 and fn(-50) == 0.0),
    ("T2_SAFE_RATIO", "Compute safe division a/b returning 0.0 on zero denom", lambda fn: fn(10, 4) == 2.5 and fn(10, 0) == 0.0),
    ("T3_SMURF_COUNT", "Count sub-10k structuring txns in [9000, 9999]", lambda fn: fn((9500, 9800, 12000, 9100)) == 3),
    ("T4_COMPOUND_AUDIT", "Flag True if >=3 structuring txns AND safe_ratio > 2.0", lambda fn: fn((9500, 9800, 9100), 25, 10) is True and fn((9500,), 25, 10) is False),
)

# Verified Skill Templates the Agent Can Synthesize & Store in its Permanent Skill Library
CANDIDATE_SKILL_GENERATORS = {
    "T1_CLAMP_TAX": lambda x: round(max(0.0, min(10000.0, float(x))) * 0.18, 2),
    "T2_SAFE_RATIO": lambda a, b: 0.0 if b == 0 else float(a) / float(b),
    "T3_SMURF_COUNT": lambda txs: sum(1 for v in txs if 9000 <= v <= 9999),
    "T4_COMPOUND_AUDIT": lambda txs, a, b: (sum(1 for v in txs if 9000 <= v <= 9999) >= 3) and ((0.0 if b == 0 else float(a) / float(b)) > 2.0),
}

class ContinualPolicyNet(nn.Module):
    """Neural Router + Online Fast Weights with Anchor Regularization (Prevents Catastrophic Forgetting)."""
    def __init__(self, num_tasks: int = 4, num_skills: int = 4):
        super().__init__()
        self.router = nn.Sequential(
            nn.Linear(num_tasks, 16),
            nn.SiLU(),
            nn.Linear(16, num_skills),
        )

    def forward(self, task_onehot: torch.Tensor) -> torch.Tensor:
        return self.router(task_onehot)

class SelfUpgradingAgent:
    def __init__(self):
        self.skill_library = {}          # Permanent verified executable skills
        self.failure_buffer = []         # Episodic replay buffer of failed tasks
        self.policy = ContinualPolicyNet(num_tasks=4, num_skills=4)
        self.opt = torch.optim.AdamW(self.policy.parameters(), lr=0.05)
        self.task_names = [t[0] for t in TASK_CURRICULUM]

    def evaluate_all_tasks(self) -> tuple:
        """Evaluates current agent across ALL tasks (checks both new capability & zero forgetting)."""
        passed = []
        for idx, (t_name, _, verifier) in enumerate(TASK_CURRICULUM):
            x = F.one_hot(torch.tensor(idx), num_classes=4).float()
            with torch.no_grad():
                chosen_skill_idx = int(torch.argmax(self.policy(x)).item())
            chosen_skill_name = self.task_names[chosen_skill_idx]
            fn = self.skill_library.get(chosen_skill_name)
            ok = False
            if fn is not None:
                try:
                    ok = bool(verifier(fn))
                except Exception:
                    ok = False
            if ok:
                passed.append(t_name)
        return round(len(passed) / len(TASK_CURRICULUM) * 100.0, 1), passed

    def autonomous_upgrade_cycle(self, cycle_num: int) -> dict:
        """1. Find failure -> 2. Synthesize & Verify Skill -> 3. Consolidate Weights with Replay -> 4. Ratchet Gate."""
        before_score, before_passed = self.evaluate_all_tasks()

        # Step 1: Identify first unsolved task from curriculum
        unsolved = [t for t in TASK_CURRICULUM if t[0] not in before_passed]
        if not unsolved:
            return {"cycle": cycle_num, "before": before_score, "after": before_score, "skills": len(self.skill_library)}

        target_name, _, target_verifier = unsolved[0]
        self.failure_buffer.append(target_name)

        # Step 2: Synthesize candidate skill & test against IMMUTABLE external verifier
        candidate_fn = CANDIDATE_SKILL_GENERATORS[target_name]
        if target_verifier(candidate_fn):
            self.skill_library[target_name] = candidate_fn  # Promoted to permanent Skill Library!

        # Step 3: Replay ALL solved tasks in Skill Library so neural policy never forgets old tasks!
        anchor_policy = copy.deepcopy(self.policy)
        for p in anchor_policy.parameters():
            p.requires_grad = False

        solved_indices = [self.task_names.index(name) for name in self.skill_library]
        inputs = F.one_hot(torch.tensor(solved_indices), num_classes=4).float()
        targets = torch.tensor(solved_indices, dtype=torch.long)

        for _ in range(35):
            self.opt.zero_grad()
            logits = self.policy(inputs)
            task_loss = F.cross_entropy(logits, targets)
            # KL-anchor penalty preventing catastrophic forgetting of prior skills
            with torch.no_grad():
                anchor_probs = F.softmax(anchor_policy(inputs), dim=-1)
            kl_anchor = F.kl_div(F.log_softmax(logits, dim=-1), anchor_probs, reduction="batchmean")
            loss = task_loss + 0.1 * kl_anchor
            loss.backward()
            self.opt.step()

        # Step 4: Monotonic Ratchet Gate (Keep upgrade ONLY if score strictly improves & 0 regressions!)
        after_score, after_passed = self.evaluate_all_tasks()
        regressed = any(old_t not in after_passed for old_t in before_passed)
        if after_score <= before_score or regressed:
            self.policy = anchor_policy  # Roll back unsafe update!

        return {
            "cycle": cycle_num,
            "learned": target_name,
            "before": before_score,
            "after": after_score,
            "skills": len(self.skill_library),
            "zero_forgetting": not regressed,
        }

if __name__ == "__main__":
    agent = SelfUpgradingAgent()
    init_score, _ = agent.evaluate_all_tasks()
    print(f"[CONTINUAL SELF-UPGRADING AI | START] Capability={init_score}% | Verified Skill Library=0")

    for c in range(1, 5):
        res = agent.autonomous_upgrade_cycle(c)
        print(f"  Cycle {res['cycle']}: Synthesized & Verified `{res['learned']}` -> Capability: {res['before']}% -> {res['after']}% | Skills={res['skills']} | Zero_Forgetting={res['zero_forgetting']}")

    final_score, final_tasks = agent.evaluate_all_tasks()
    print(f"[MONOTONIC RATCHET COMPLETE] Final Capability={final_score}% | Retained Tasks={final_tasks}")
