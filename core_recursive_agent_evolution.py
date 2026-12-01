import random

random.seed(42)

# Deterministic 50-Task Benchmark Suite (edge cases: negatives, zeros, huge numbers, floating-point rounding)
def generate_benchmark_suite(n: int = 50) -> list:
    suite = []
    for i in range(n):
        kind = i % 4  # 0: standard, 1: negative, 2: zero_div, 3: float_precision
        suite.append((i, kind))
    return suite

class EvolvableSolverAgent:
    """Agent whose internal verification & repair genes mutate across generations."""
    def __init__(self, genes: dict):
        self.genes = dict(genes)

    def solve_task(self, kind: int) -> bool:
        if kind == 0:
            return True
        if kind == 1:
            return self.genes["check_negatives"]
        if kind == 2:
            return self.genes["guard_zero_div"]
        if kind == 3:
            return self.genes["round_decimals"]
        return False

def evaluate_agent(agent: EvolvableSolverAgent, suite: list) -> float:
    passed = sum(1 for _, kind in suite if agent.solve_task(kind))
    return round(passed / len(suite) * 100.0, 1)

if __name__ == "__main__":
    suite = generate_benchmark_suite(50)
    # Generation 0: Naive baseline agent missing edge-case self-checks
    current_genes = {"check_negatives": False, "guard_zero_div": False, "round_decimals": False}
    best_agent = EvolvableSolverAgent(current_genes)
    best_score = evaluate_agent(best_agent, suite)
    print(f"[RECURSIVE SELF-IMPROVEMENT | GEN 0] Baseline Benchmark Score = {best_score}% | Genes={best_agent.genes}")

    gene_keys = tuple(current_genes.keys())
    for gen in range(1, 7):
        # Propose self-mutation of one internal agent capability gene
        candidate_genes = dict(best_agent.genes)
        mutated_key = random.choice(gene_keys)
        candidate_genes[mutated_key] = not candidate_genes[mutated_key]
        candidate = EvolvableSolverAgent(candidate_genes)
        cand_score = evaluate_agent(candidate, suite)

        # Strict Ratchet Gate: Accept self-modification ONLY if deterministic benchmark strictly improves!
        if cand_score > best_score:
            best_agent = candidate
            best_score = cand_score
            status = "ACCEPTED (Promoted to Parent!)"
        else:
            status = "REJECTED (Regression Blocked)"
        print(f"  [Gen {gen}] Mutated `{mutated_key}` -> Score={cand_score:5.1f}% | {status}")

    print(f"[EVOLVED AGENT ARCHIVE] Final Benchmark Score = {best_score}% | Optimal Genes={best_agent.genes}")
