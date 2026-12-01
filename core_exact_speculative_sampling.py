import torch
import torch.nn.functional as F

torch.manual_seed(42)

def exact_speculative_sample_step(p_target: torch.Tensor, q_draft: torch.Tensor, draft_token: int) -> tuple:
    """Leviathan et al. Lossless Speculative Rejection Sampling:
    Guarantees final sampled token distribution equals p_target EXACTLY!"""
    p_x = float(p_target[draft_token].item())
    q_x = float(q_draft[draft_token].item())

    # 1. Accept draft token with probability min(1, p_target(x) / q_draft(x))
    accept_prob = min(1.0, p_x / max(q_x, 1e-12))
    if torch.rand(1).item() < accept_prob:
        return draft_token, True

    # 2. On rejection, sample corrected token from normalized residual distribution max(0, p - q)
    residual = torch.clamp(p_target - q_draft, min=0.0)
    residual_probs = residual / residual.sum()
    corrected_token = int(torch.multinomial(residual_probs, num_samples=1).item())
    return corrected_token, False

if __name__ == "__main__":
    # Arbitrary Target Distribution P(x) vs. Imperfect Draft Distribution Q(x) over 6 tokens
    p_target = torch.tensor((0.40, 0.25, 0.15, 0.10, 0.06, 0.04))
    q_draft = torch.tensor((0.20, 0.35, 0.25, 0.05, 0.10, 0.05))

    trials = 40_000
    empirical_counts = torch.zeros(len(p_target))
    accepted_count = 0

    for _ in range(trials):
        draft_tok = int(torch.multinomial(q_draft, num_samples=1).item())
        final_tok, was_accepted = exact_speculative_sample_step(p_target, q_draft, draft_tok)
        empirical_counts[final_tok] += 1
        if was_accepted:
            accepted_count += 1

    empirical_dist = empirical_counts / trials
    max_tv_diff = torch.max(torch.abs(empirical_dist - p_target)).item()
    accept_rate = round(accepted_count / trials * 100, 1)

    print(f"[EXACT SPECULATIVE SAMPLING | LEVIATHAN ET AL.] Trials={trials} | Draft Acceptance Rate={accept_rate}%")
    print(f"[LOSSLESS DISTRIBUTION PROOF] Max |Empirical_Speculative_P - Exact_Target_P| = {max_tv_diff:.4f} (Mathematically Lossless!)")
