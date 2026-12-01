import random, torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
random.seed(42)

# Multi-Turn Repo-Repair Environment:
# States: 0 = Broken (Uninspected), 1 = Traceback Inspected, 2 = Patched (Unverified), 3 = Solved
# Actions: 0 = INSPECT_LOGS, 1 = PATCH_EDGE_CASE, 2 = RUN_TESTS_AND_SUBMIT
class MultiTurnCodeEnv:
    def reset(self) -> int:
        self.state = 0
        self.turns = 0
        return self.state

    def step(self, action: int) -> tuple:
        self.turns += 1
        if action == 0:  # INSPECT_LOGS
            if self.state == 0:
                self.state = 1
        elif action == 1:  # PATCH_EDGE_CASE (only succeeds cleanly after inspecting traceback!)
            if self.state == 1:
                self.state = 2
        elif action == 2:  # RUN_TESTS_AND_SUBMIT
            if self.state == 2:
                self.state = 3
                # Verifiable Reward: +1.0 for passing tests minus 0.1 per turn taken
                reward = max(0.2, 1.1 - 0.1 * self.turns)
                return self.state, reward, True
            return self.state, -0.3, True  # Failed submission penalty
        if self.turns >= 4:
            return self.state, -0.2, True
        return self.state, 0.0, False

class MultiTurnAgentPolicy(nn.Module):
    def __init__(self, n_states: int = 4, n_actions: int = 3):
        super().__init__()
        self.emb = nn.Embedding(n_states, 16)
        self.net = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, n_actions))

    def forward(self, state_id: torch.Tensor) -> torch.Tensor:
        return self.net(self.emb(state_id))

def rollout_trajectory(policy: MultiTurnAgentPolicy, env: MultiTurnCodeEnv) -> tuple:
    s = env.reset()
    log_probs = []
    total_r = 0.0
    actions_taken = []
    done = False
    while not done:
        logits = policy(torch.tensor(s, dtype=torch.long))
        dist = torch.distributions.Categorical(logits=logits)
        act = dist.sample()
        log_probs.append(dist.log_prob(act))
        actions_taken.append(int(act.item()))
        s, r, done = env.step(int(act.item()))
        total_r += r
    return torch.stack(log_probs).sum(), total_r, actions_taken

if __name__ == "__main__":
    env = MultiTurnCodeEnv()
    policy = MultiTurnAgentPolicy()
    opt = torch.optim.AdamW(policy.parameters(), lr=0.04)

    # Measure untrained multi-turn solve rate across 50 episodes
    with torch.no_grad():
        pre_wins = sum(1 for _ in range(50) if rollout_trajectory(policy, env)[1] > 0.5)

    # Multi-Turn GRPO Training Loop (G=8 trajectories per group)
    for step in range(1, 91):
        group_lps, group_rewards = [], []
        for _ in range(8):
            lp, rew, _ = rollout_trajectory(policy, env)
            group_lps.append(lp)
            group_rewards.append(rew)

        r_tensor = torch.tensor(group_rewards, dtype=torch.float32)
        if r_tensor.std() > 1e-6:
            adv = (r_tensor - r_tensor.mean()) / (r_tensor.std() + 1e-6)
            loss = -(torch.stack(group_lps) * adv).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        post_wins = sum(1 for _ in range(50) if rollout_trajectory(policy, env)[1] > 0.5)
        _, sample_r, sample_acts = rollout_trajectory(policy, env)

    action_names = ("INSPECT_LOGS", "PATCH_EDGE_CASE", "SUBMIT")
    named_seq = tuple(action_names[a] for a in sample_acts)
    print(f"[MULTI-TURN AGENTIC RLVR] Pre-GRPO Solve Rate={pre_wins*2}% -> Post-GRPO Solve Rate={post_wins*2}%")
    print(f"[LEARNED OPTIMAL TRAJECTORY] {named_seq} -> Verifiable Reward={sample_r:.2f}")

