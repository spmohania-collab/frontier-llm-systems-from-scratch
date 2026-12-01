import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# 1. Simulate a 4D Hidden Layer storing 6 concepts in Superposition (more concepts than neurons!)
NUM_CONCEPTS = 6
HIDDEN_DIM = 4
SAE_DICT_DIM = 12

# True non-orthogonal concept directions inside the 4D bottleneck
true_directions = F.normalize(torch.randn(NUM_CONCEPTS, HIDDEN_DIM), dim=-1)

def sample_superposed_activations(batch_size: int = 256) -> tuple:
    """Each sample activates 1 or 2 concepts sparsely inside the 4D tangled hidden space."""
    concept_weights = torch.zeros(batch_size, NUM_CONCEPTS)
    for b in range(batch_size):
        active = torch.randperm(NUM_CONCEPTS)[:2]
        concept_weights[b, active[0]] = torch.empty(1).uniform_(1.0, 2.0).item()
        if torch.rand(1).item() > 0.5:
            concept_weights[b, active[1]] = torch.empty(1).uniform_(0.8, 1.6).item()
    hidden_acts = torch.matmul(concept_weights, true_directions)
    return hidden_acts, concept_weights

# 2. Sparse Autoencoder (SAE): Expands 4D tangled vector -> 12D Sparse Monosemantic Dictionary
class SparseAutoencoder(nn.Module):
    def __init__(self, d_in: int = HIDDEN_DIM, d_dict: int = SAE_DICT_DIM):
        super().__init__()
        self.encoder = nn.Linear(d_in, d_dict)
        self.decoder = nn.Linear(d_dict, d_in, bias=False)

    def forward(self, h: torch.Tensor) -> tuple:
        z = F.relu(self.encoder(h))
        h_recon = self.decoder(z)
        return h_recon, z

if __name__ == "__main__":
    sae = SparseAutoencoder()
    opt = torch.optim.Adam(sae.parameters(), lr=0.02)

    for step in range(1, 601):
        h_batch, _ = sample_superposed_activations(256)
        h_recon, z = sae(h_batch)
        # Reconstruction MSE + L1 Sparsity Penalty (forces monosemantic dictionary atoms!)
        recon_loss = F.mse_loss(h_recon, h_batch)
        l1_loss = 0.08 * z.abs().mean()
        loss = recon_loss + l1_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        # Normalize decoder columns to unit norm (standard Anthropic SAE constraint)
        with torch.no_grad():
            sae.decoder.weight.copy_(F.normalize(sae.decoder.weight, dim=0))

    # Evaluate how cleanly learned SAE dictionary columns align with the 6 hidden concepts
    learned_atoms = sae.decoder.weight.detach().t()  # (12, 4)
    sim_matrix = torch.matmul(true_directions, learned_atoms.t())  # (6, 12)
    best_matches = torch.max(sim_matrix, dim=-1)

    concept_names = ("Fraud_Alert", "SQL_Injection", "PII_Leak", "Latency_Spike", "Refund_Anomaly", "Auth_Bypass")
    print(f"[SAE TRAINED] Final Reconstruction MSE = {recon_loss.item():.5f} | Avg Active Features/Sample = {(z > 0.05).float().sum(dim=-1).mean().item():.2f} / {SAE_DICT_DIM}")
    print("[MONOSEMANTIC FEATURE DISCOVERY] Recovered hidden concepts from tangled 4D activations:")
    for c_idx, cname in enumerate(concept_names):
        cos_val = best_matches.values[c_idx].item()
        feat_id = best_matches.indices[c_idx].item()
        print(f"  -> Concept `{cname:14s}` matched SAE Feature #{feat_id:02d} (Cosine Sim = {cos_val:.4f})")
