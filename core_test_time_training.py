import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

class TestTimeTrainingLayer(nn.Module):
    """TTT Layer (Sun et al.): Hidden state IS a neural network W_fast updated via online SGD at test time."""
    def __init__(self, dim: int = 32, inner_lr: float = 0.25):
        super().__init__()
        self.dim = dim
        self.inner_lr = inner_lr
        # Outer meta-learned projections (frozen at test time)
        self.w_k = nn.Linear(dim, dim, bias=False)
        self.w_v = nn.Linear(dim, dim, bias=False)
        self.w_q = nn.Linear(dim, dim, bias=False)
        self.w_o = nn.Linear(dim, dim, bias=False)
        # Initial fast-weight state W_0
        self.w_fast_init = nn.Parameter(torch.eye(dim) * 0.1)

    def forward_stream(self, x_seq: torch.Tensor) -> tuple:
        """Processes sequence token-by-token, updating W_fast via inner-loop self-supervised gradients!"""
        T, D = x_seq.shape
        # Clone fast weights for this sequence (O(D^2) constant memory regardless of sequence length T!)
        w_fast = self.w_fast_init.clone()
        outputs = []
        inner_losses = []

        for t in range(T):
            x_t = x_seq[t]  # (D,)
            k_t = self.w_k(x_t)
            v_t = self.w_v(x_t)
            q_t = self.w_q(x_t)

            # 1. Self-supervised inner-loop objective: predict v_t from k_t using current W_fast
            pred_v = F.linear(k_t, w_fast)
            err = pred_v - v_t
            inner_loss = 0.5 * err.pow(2).mean()
            inner_losses.append(inner_loss.item())

            # 2. Analytic inner-loop gradient step on W_fast: dL/dW = err outer k_t / D
            grad_w = torch.outer(err, k_t) / D
            w_fast = w_fast - self.inner_lr * grad_w

            # 3. Query the newly updated fast-weight memory!
            z_t = F.linear(q_t, w_fast)
            outputs.append(self.w_o(z_t))

        return torch.stack(outputs, dim=0), inner_losses

if __name__ == "__main__":
    ttt = TestTimeTrainingLayer(dim=32, inner_lr=0.45)
    # Create a novel repeating concept stream unseen during pre-training
    base_pattern = F.normalize(torch.randn(4, 32), dim=-1)
    stream = base_pattern.repeat(12, 1)  # 48-token stream repeating the new pattern

    with torch.no_grad():
        out_seq, losses = ttt.forward_stream(stream)

    early_err = sum(losses[:4]) / 4.0
    late_err = sum(losses[-4:]) / 4.0
    print(f"[TEST-TIME TRAINING (TTT)] Sequence Length={stream.size(0)} | Constant Fast-Weight Memory={tuple(ttt.w_fast_init.shape)}")
    print(f"[ONLINE WEIGHT ADAPTATION] Early Inner Loss={early_err:.5f} -> Late Inner Loss={late_err:.5f} ({round(early_err / max(late_err, 1e-8), 1)}x online error reduction!)")
