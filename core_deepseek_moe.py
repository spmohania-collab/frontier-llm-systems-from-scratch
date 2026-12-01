import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

class ExpertSwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

class DeepSeekStyleMoE(nn.Module):
    """1 Always-Active Shared Expert + Top-2 Routed Experts with Auxiliary-Free Load Balancing."""
    def __init__(self, dim: int = 64, expert_hidden: int = 64, num_routed: int = 6, top_k: int = 2):
        super().__init__()
        self.num_routed = num_routed
        self.top_k = top_k
        self.shared_expert = ExpertSwiGLU(dim, expert_hidden)
        self.routed_experts = nn.ModuleList(ExpertSwiGLU(dim, expert_hidden) for _ in range(num_routed))
        self.gate = nn.Linear(dim, num_routed, bias=False)
        # Auxiliary-free dynamic bias buffer (updated without polluting gradient loss!)
        self.register_buffer("expert_bias", torch.zeros(num_routed))

    def forward(self, x: torch.Tensor, update_bias: bool = True) -> tuple:
        B, T, D = x.shape
        flat_x = x.view(-1, D)  # (N_tokens, D)
        n_tokens = flat_x.size(0)

        # 1. Always-active shared expert output
        out = self.shared_expert(flat_x)

        # 2. Router scores + auxiliary-free load-balancing bias
        raw_scores = torch.sigmoid(self.gate(flat_x))
        biased_scores = raw_scores + self.expert_bias.unsqueeze(0)
        _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1)  # (N_tokens, top_k)

        # Compute clean normalized gating weights from unbiased scores
        selected_scores = torch.gather(raw_scores, dim=-1, index=topk_idx)
        weights = selected_scores / (selected_scores.sum(dim=-1, keepdim=True) + 1e-6)

        # 3. Dispatch tokens only to their selected Top-2 experts
        expert_counts = torch.zeros(self.num_routed, device=x.device)
        for exp_id in range(self.num_routed):
            mask = (topk_idx == exp_id)  # (N_tokens, top_k)
            token_indices, k_pos = torch.where(mask)
            expert_counts[exp_id] = token_indices.numel()
            if token_indices.numel() > 0:
                exp_in = flat_x.index_select(0, token_indices)
                exp_out = self.routed_experts[exp_id](exp_in)
                w = weights[token_indices, k_pos].unsqueeze(-1)
                out.index_add_(0, token_indices, exp_out * w)

        # 4. Auxiliary-free bias adjustment (prevents routing collapse without aux loss!)
        if update_bias and self.training:
            ideal_load = (n_tokens * self.top_k) / self.num_routed
            with torch.no_grad():
                delta = torch.sign(ideal_load - expert_counts) * 0.05
                self.expert_bias.add_(delta)

        return out.view(B, T, D), expert_counts

if __name__ == "__main__":
    moe = DeepSeekStyleMoE(dim=64, expert_hidden=64, num_routed=6, top_k=2)
    x = torch.randn(4, 32, 64)  # 128 tokens total

    # Run 25 forward steps so auxiliary-free bias balances expert load automatically
    for _ in range(25):
        out, counts = moe(x, update_bias=True)

    loss = out.pow(2).mean()
    loss.backward()

    total_params = sum(p.numel() for p in moe.parameters())
    single_expert_params = sum(p.numel() for p in moe.shared_expert.parameters())
    active_params_per_token = single_expert_params * (1 + 2)  # 1 shared + 2 routed
    print(f"[DEEPSEEK-STYLE MOE] Total Params={total_params} | Active Params/Token={active_params_per_token} ({round(100*active_params_per_token/total_params, 1)}% active per token!)")
    print(f"[AUX-FREE LOAD BALANCING] Token Counts Across 6 Routed Experts (Ideal=42.7): {tuple(int(c) for c in counts.tolist())}")
    print(f"[BACKPROP CHECK] Output={tuple(out.shape)} | Gradients Healthy={all(p.grad is not None for p in moe.parameters())}")
