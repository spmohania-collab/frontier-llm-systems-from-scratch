import random, torch
import torch.nn as nn

torch.manual_seed(42)
random.seed(42)

# 4-Step Multi-Step Reasoning Problem:
# Each step has 4 candidate thoughts; exactly 1 thought per step is logically sound (score ~0.88),
# while 3 thoughts contain subtle traps (score ~0.25).
NUM_STEPS = 4
BRANCH_FACTOR = 4

class SimulatedPolicyAndPRM:
    def __init__(self, base_step_accuracy: float = 0.55):
        self.base_acc = base_step_accuracy

    def propose_candidates(self, step_idx: int, k: int = BRANCH_FACTOR) -> list:
        """Returns k candidate (thought_text, is_valid, prm_step_score) tuples."""
        candidates = []
        # Guarantee at least 1 valid reasoning step exists in the proposal space
        valid_slot = random.randint(0, k - 1)
        for i in range(k):
            is_valid = (i == valid_slot) or (random.random() < (self.base_acc * 0.25))
            # PRM scores intermediate step validity with realistic calibration noise
            raw_score = random.gauss(0.86, 0.08) if is_valid else random.gauss(0.32, 0.14)
            prm_score = max(0.01, min(0.99, raw_score))
            candidates.append((f"S{step_idx+1}_opt{i}", is_valid, prm_score))
        return candidates

def solve_greedy_1x(model: SimulatedPolicyAndPRM) -> bool:
    """1x Compute: Picks a single path blindly at each step."""
    for s in range(NUM_STEPS):
        cands = model.propose_candidates(s, k=BRANCH_FACTOR)
        pick = random.choice(cands)
        if not pick[1]:
            return False
    return True

def solve_best_of_n_orm(model: SimulatedPolicyAndPRM, n_rollouts: int = 8) -> bool:
    """Best-of-N (Outcome Reward): Samples N full trajectories independently, picks highest product score."""
    best_score = -1.0
    best_valid = False
    for _ in range(n_rollouts):
        traj_valid = True
        traj_score = 1.0
        for s in range(NUM_STEPS):
            cands = model.propose_candidates(s, k=BRANCH_FACTOR)
            pick = random.choice(cands)
            traj_valid = traj_valid and pick[1]
            traj_score *= pick[2]
        if traj_score > best_score:
            best_score = traj_score
            best_valid = traj_valid
    return best_valid

def solve_prm_beam_search(model: SimulatedPolicyAndPRM, beam_width: int = 2) -> bool:
    """Test-Time Compute Scaling via Step-Level PRM Beam Search (prunes bad steps early!)."""
    # Beam state: list of (cumulative_log_prm_score, all_steps_valid_so_far)
    beam = [(0.0, True)]
    for s in range(NUM_STEPS):
        next_pool = []
        for cum_score, valid_so_far in beam:
            cands = model.propose_candidates(s, k=BRANCH_FACTOR)
            for _, is_valid, prm_score in cands:
                next_pool.append((cum_score + torch.log(torch.tensor(prm_score)).item(), valid_so_far and is_valid))
        # Prune to top `beam_width` partial trajectories at EVERY step
        next_pool.sort(key=lambda item: item[0], reverse=True)
        beam = next_pool[:beam_width]
    return beam[0][1]

if __name__ == "__main__":
    engine = SimulatedPolicyAndPRM(base_step_accuracy=0.55)
    trials = 200

    acc_1x = sum(1 for _ in range(trials) if solve_greedy_1x(engine)) / trials * 100
    acc_bon = sum(1 for _ in range(trials) if solve_best_of_n_orm(engine, n_rollouts=8)) / trials * 100
    acc_prm = sum(1 for _ in range(trials) if solve_prm_beam_search(engine, beam_width=2)) / trials * 100

    print(f"[TEST-TIME COMPUTE SCALING | 4-Step Hard Reasoning Benchmark ({trials} Problems)]")
    print(f"  1. Single-Pass Greedy (1x Compute)       : {acc_1x:5.1f}% Solved")
    print(f"  2. Best-of-8 Outcome Selection (ORM)     : {acc_bon:5.1f}% Solved")
    print(f"  3. Step-Level PRM Beam Search (Beam=2)   : {acc_prm:5.1f}% Solved (+{acc_prm - acc_1x:.1f}% test-time gain!)")
