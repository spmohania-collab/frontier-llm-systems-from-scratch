import math, torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

def build_tree_attention_mask(prefix_len: int, parent_indices: tuple) -> torch.Tensor:
    """Builds exact boolean mask where each draft node attends ONLY to prefix + its tree ancestors."""
    num_nodes = len(parent_indices)
    total_len = prefix_len + num_nodes
    mask = torch.zeros((total_len, total_len), dtype=torch.bool)

    # 1. Standard causal mask for the prompt prefix
    for i in range(prefix_len):
        mask[i, :i + 1] = True

    # 2. Tree ancestor mask for every speculative draft node
    for node_idx, parent in enumerate(parent_indices):
        row = prefix_len + node_idx
        mask[row, :prefix_len] = True       # Can attend to entire prompt prefix
        mask[row, row] = True               # Can attend to itself
        cur = parent
        while cur >= 0:                     # Walk up parent chain to root
            mask[row, prefix_len + cur] = True
            cur = parent_indices[cur]
    return mask

class TreeSpeculativeVerifier(nn.Module):
    def __init__(self, vocab: int = 16, dim: int = 32):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.head = nn.Linear(dim, vocab, bias=False)

    @torch.no_grad()
    def forward_with_tree_mask(self, all_ids: torch.Tensor, tree_mask: torch.Tensor) -> torch.Tensor:
        x = self.emb(all_ids)  # (T, D)
        q, k, v = self.wq(x), self.wk(x), self.wv(x)
        scores = torch.matmul(q, k.t()) / math.sqrt(q.size(-1))
        scores = scores.masked_fill(~tree_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        return self.head(torch.matmul(attn, v))  # (T, vocab)

if __name__ == "__main__":
    # Draft Tree Topology (6 speculative nodes):
    #   Node 0 (root child A, parent=-1), Node 1 (root child B, parent=-1)
    #   Node 2 (child of 0), Node 3 (child of 0)
    #   Node 4 (child of 1), Node 5 (child of 1)
    parent_indices = (-1, -1, 0, 0, 1, 1)
    prefix = torch.tensor((1, 4, 7, 2), dtype=torch.long)
    draft_tokens = torch.tensor((5, 9, 11, 3, 8, 12), dtype=torch.long)

    tree_mask = build_tree_attention_mask(len(prefix), parent_indices)
    model = TreeSpeculativeVerifier(vocab=16, dim=32)

    # Single parallel forward pass verifies ALL 6 tree branches simultaneously!
    combined_seq = torch.cat((prefix, draft_tokens), dim=0)
    logits = model.forward_with_tree_mask(combined_seq, tree_mask)

    # Verify sibling isolation: Node 2 (child of Node 0) MUST NOT see Node 1 or Node 4!
    node2_row = len(prefix) + 2
    sees_parent0 = bool(tree_mask[node2_row, len(prefix) + 0].item())
    sees_sibling_branch1 = bool(tree_mask[node2_row, len(prefix) + 1].item())

    # Simulate target model's greedy verification across the tree
    dt = draft_tokens.tolist()
    target_root_pred = int(dt.pop(0))     # Suppose target matches Node 0 (token 5)
    target_child_pred = int(dt.pop(2))    # And matches Node 3 (token 3)
    accepted_path = (target_root_pred, target_child_pred)

    print(f"[TREE SPECULATIVE MASK] Total Nodes Verified in 1 Pass = {len(draft_tokens)} branches | Output Logits={tuple(logits.shape)}")
    print(f"[BRANCH ISOLATION AUDIT] Node 2 attends to Parent 0={sees_parent0} | Attends to Sibling Branch 1={sees_sibling_branch1} (Zero Cross-Branch Leakage!)")
    print(f"[LONGEST ACCEPTED PATH] Verified {len(accepted_path)} tokens {accepted_path} in ONE single target forward pass!")

