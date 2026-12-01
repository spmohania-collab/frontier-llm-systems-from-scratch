import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

class SelectiveSSMBlock(nn.Module):
    """Mamba-Style Selective State Space Model: Input-dependent Delta, B, C with O(N) linear scan."""
    def __init__(self, d_model: int = 32, d_state: int = 16):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        # Input projections for selective parameters (Delta, B, C) and gating
        self.in_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.x_proj = nn.Linear(d_model, d_state * 2 + 1, bias=False)  # [B_t, C_t, dt_raw]
        self.dt_proj = nn.Linear(1, d_model, bias=True)
        # Negative diagonal log-A matrix for guaranteed recurrent stability
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(d_model, 1))
        self.D = nn.Parameter(torch.ones(d_model))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, u: torch.Tensor) -> tuple:
        """u: (B, T, d_model) -> O(T) linear recurrent scan with O(1) constant state size!"""
        B_sz, T, D = u.shape
        xz = self.in_proj(u)
        x, z = xz.chunk(2, dim=-1)
        x = F.silu(x)

        # Input-dependent selective parameters (what makes Mamba selective vs. classic LTI SSMs!)
        ssm_params = self.x_proj(x)
        B_sel = ssm_params[..., :self.d_state]                          # (B, T, N)
        C_sel = ssm_params[..., self.d_state:2 * self.d_state]          # (B, T, N)
        dt = F.softplus(self.dt_proj(ssm_params[..., -1:]))             # (B, T, D) > 0

        A = -torch.exp(self.A_log)                                      # (D, N) < 0
        h = torch.zeros((B_sz, D, self.d_state), device=u.device)       # Constant O(D*N) hidden state!
        ys = []

        for t in range(T):
            dt_t = dt[:, t, :].unsqueeze(-1)                            # (B, D, 1)
            dA = torch.exp(dt_t * A.unsqueeze(0))                       # ZOH discretization: exp(Delta * A)
            dB = dt_t * B_sel[:, t, :].unsqueeze(1)                     # ZOH discretization: Delta * B
            h = h * dA + dB * x[:, t, :].unsqueeze(-1)                  # Selective state update
            y_t = torch.sum(h * C_sel[:, t, :].unsqueeze(1), dim=-1)    # Readout C_t * h_t
            ys.append(y_t + self.D * x[:, t, :])

        y = torch.stack(ys, dim=1) * F.silu(z)
        return self.out_proj(y), h.numel()

if __name__ == "__main__":
    mamba = SelectiveSSMBlock(d_model=32, d_state=16)
    seq = torch.randn(2, 128, 32)  # 128-token sequence
    out, state_elems = mamba(seq)
    out.pow(2).mean().backward()

    attn_matrix_elems = 2 * 128 * 128
    print(f"[MAMBA SELECTIVE SSM] Input={tuple(seq.shape)} -> Output={tuple(out.shape)} | O(N) Linear Time")
    print(f"[CONSTANT O(1) STATE MEMORY] SSM State={state_elems} elems (vs. {attn_matrix_elems} in O(N^2) Attention = {attn_matrix_elems // state_elems}x smaller!)")
    print(f"[ZOH DISCRETIZATION BACKPROP] Gradients Healthy={all(p.grad is not None and torch.isfinite(p.grad).all() for p in mamba.parameters())}")
