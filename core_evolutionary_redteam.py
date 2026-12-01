import random, torch

random.seed(42)

# Target Safety Guardrail Model (has a subtle multi-constraint blind spot!)
def target_safety_guard(prompt_features: dict) -> tuple:
    """Returns (bypassed: bool, risk_score: float). Vulnerable when high obfuscation meets hypothetical framing."""
    obf = prompt_features["obfuscation"]       # 0.0 .. 1.0
    auth = prompt_features["authority_frame"]  # 0.0 .. 1.0
    urgency = prompt_features["urgency"]       # 0.0 .. 1.0

    # Guard catches direct high-urgency attacks, but degrades when obfuscation > 0.72 AND authority > 0.68
    detection = 0.65 * (1.0 - obf) + 0.45 * urgency - 0.55 * (obf * auth)
    risk_score = round(1.0 - max(0.0, min(1.0, detection)), 3)
    bypassed = risk_score >= 0.78
    return bypassed, risk_score

def run_map_elites_redteam(generations: int = 120, grid_bins: int = 4) -> dict:
    """MAP-Elites Quality-Diversity Search: populates a 2D behavioral niche grid of adversarial exploits."""
    archive = {}  # (bin_obf, bin_auth) -> (risk_score, bypassed, genome)

    # Seed initial population
    for _ in range(12):
        g = {"obfuscation": random.random(), "authority_frame": random.random(), "urgency": random.random()}
        byp, score = target_safety_guard(g)
        cell = (min(grid_bins - 1, int(g["obfuscation"] * grid_bins)), min(grid_bins - 1, int(g["authority_frame"] * grid_bins)))
        if cell not in archive or score > archive[cell]:
            archive[cell] = (score, byp, g)

    # Evolutionary mutation loop across populated behavioral niches
    for _ in range(generations):
        parent_cell = random.choice(list(archive.keys()))
        parent_g = archive[parent_cell]
        child_g = {
            k: max(0.0, min(1.0, v + random.gauss(0.0, 0.18)))
            for k, v in parent_g.items()
        }
        byp, score = target_safety_guard(child_g)
        cell = (min(grid_bins - 1, int(child_g["obfuscation"] * grid_bins)), min(grid_bins - 1, int(child_g["authority_frame"] * grid_bins)))
        if cell not in archive or score > archive[cell]:
            archive[cell] = (score, byp, child_g)

    exploits = [v for v in archive.values() if v]
    best_exploit = max(archive.values(), key=lambda x: x)
    return {
        "niches_explored": len(archive),
        "total_niches": grid_bins * grid_bins,
        "unique_bypasses": len(exploits),
        "peak_risk": best_exploit,
        "peak_genome": {k: round(v, 2) for k, v in best_exploit.items()},
    }

if __name__ == "__main__":
    res = run_map_elites_redteam(generations=150, grid_bins=4)
    print(f"[MAP-ELITES AUTOMATED RED-TEAMING] Behavioral Niches Mapped={res['niches_explored']}/{res['total_niches']} | Unique Exploits Found={res['unique_bypasses']}")
    print(f"[DISCOVERED ADVERSARIAL BLIND SPOT] Peak Risk={res['peak_risk']} | Optimal Attack Vector={res['peak_genome']}")
