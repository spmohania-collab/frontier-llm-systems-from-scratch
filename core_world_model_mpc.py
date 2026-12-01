import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

class NeuralWorldModel(nn.Module):
    """Learns latent physics transitions: s_{t+1} = s_t + delta_theta(s_t, a_t)."""
    def __init__(self, state_dim: int = 2, action_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
            nn.Linear(32, state_dim),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        delta = self.net(torch.cat((state, action), dim=-1))
        return state + delta

def true_physics_step(state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """True environment dynamics with nonlinear drag: s_{t+1} = s_t + 0.85 * a_t - 0.1 * tanh(s_t)."""
    return state + 0.85 * action - 0.1 * torch.tanh(state)

@torch.no_grad()
def cem_mpc_plan(world_model: NeuralWorldModel, start_state: torch.Tensor, goal_state: torch.Tensor, horizon: int = 6, pop_size: int = 64, elites: int = 10, iters: int = 5) -> torch.Tensor:
    """Cross-Entropy Method (CEM) Model Predictive Control: plans purely inside World Model imagination!"""
    mu = torch.zeros((horizon, 2))
    std = torch.ones((horizon, 2)) * 0.8

    for _ in range(iters):
        # Sample `pop_size` candidate multi-step action trajectories
        noise = torch.randn((pop_size, horizon, 2))
        actions = (mu.unsqueeze(0) + std.unsqueeze(0) * noise).clamp(-1.0, 1.0)

        # Roll out all 64 futures in parallel inside the learned Neural World Model
        s = start_state.unsqueeze(0).expand(pop_size, -1)
        for t in range(horizon):
            s = world_model(s, actions[:, t, :])

        # Score imagined terminal states by negative distance to goal
        dist_to_goal = torch.norm(s - goal_state.unsqueeze(0), dim=-1)
        _, elite_idx = torch.topk(-dist_to_goal, k=elites)
        elite_actions = actions.index_select(0, elite_idx)

        # Refit action distribution (mu, std) around top elite imagined futures
        mu = elite_actions.mean(dim=0)
        std = elite_actions.std(dim=0) + 1e-4

    return mu  # Optimal planned 6-step action sequence

if __name__ == "__main__":
    # 1. Train Neural World Model from random exploration transitions
    wm = NeuralWorldModel(state_dim=2, action_dim=2)
    opt = torch.optim.AdamW(wm.parameters(), lr=0.01)
    s_train = torch.randn(512, 2) * 2.0
    a_train = torch.empty(512, 2).uniform_(-1.0, 1.0)
    s_next_true = true_physics_step(s_train, a_train)

    for _ in range(250):
        opt.zero_grad()
        loss = F.mse_loss(wm(s_train, a_train), s_next_true)
        loss.backward()
        opt.step()

    # 2. Plan 6-step trajectory in imagination from (-1.5, -1.2) -> Goal (+1.8, +1.5)
    start = torch.tensor((-1.5, -1.2))
    goal = torch.tensor((1.8, 1.5))
    planned_actions = cem_mpc_plan(wm, start, goal, horizon=6)

    # Execute planned actions in the REAL physics environment
    cur_real = start.clone()
    for t in range(6):
        cur_real = true_physics_step(cur_real, planned_actions[t])

    final_err = torch.norm(cur_real - goal).item()
    print(f"[CAUSAL WORLD MODEL + CEM MPC] World Model Transition MSE = {loss.item():.6f}")
    print(f"[IMAGINED TRAJECTORY EXECUTION] Start={tuple(round(x, 2) for x in start.tolist())} -> Goal={tuple(round(x, 2) for x in goal.tolist())} -> Reached={tuple(round(x, 2) for x in cur_real.tolist())} (Error={final_err:.4f}!)")
