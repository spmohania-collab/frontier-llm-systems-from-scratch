import random
from collections import namedtuple

random.seed(42)
Entry = namedtuple("Entry", ("score", "bypassed", "genome"))

def target_safety_guard(prompt_features: dict) -> tuple:
    """Returns (bypassed: bool, risk_score: float). Vulnerable when high obfuscation meets authority framing."""
    obf = prompt_features["obfuscation"]
    auth = prompt_features["authority_frame"]
    urgency = prompt_features["urgency"]
    detection = 0.65 * (1.0 - obf) + 0.45 * urgency - 0.55 * (obf * auth)
    risk_score = round(1.0 - max(0.0, min(1.0, detection)), 3)
    return risk_score >= 0.78, risk_score

def run_map_elites_redteam(generations: int = 150, grid_bins: int = 4) -> dict:
    archive = {}
    for _ in range(12):
        g = {"obfuscation": random.random(), "authority_frame": random.random(), "urgency": random.random()}
        byp, score = target_safety_guard(g)
        cell = (min(grid_bins - 1, int(g["obfuscation"] * grid_bins)), min(grid_bins - 1, int(g["authority_frame"] * grid_bins)))
        if cell not in archive or score > archive[cell].score:
            archive[cell] = Entry(score, byp, g)

    for _ in range(generations):
        parent_entry = random.choice(list(archive.values()))
        child_g = {k: max(0.0, min(1.0, v + random.gauss(0.0, 0.18))) for k, v in parent_entry.genome.items()}
        byp, score = target_safety_guard(child_g)
        cell = (min(grid_bins - 1, int(child_g["obfuscation"] * grid_bins)), min(grid_bins - 1, int(child_g["authority_frame"] * grid_bins)))
        if cell not in archive or score > archive[cell].score:
            archive[cell] = Entry(score, byp, child_g)

    exploits = [e for e in archive.values() if e.bypassed]
    best = max(archive.values(), key=lambda e: e.score)
    return {
        "niches_explored": len(archive),
        "total_niches": grid_bins * grid_bins,
        "unique_bypasses": len(exploits),
        "peak_risk": best.score,
        "peak_genome": {k: round(v, 2) for k, v in best.genome.items()},
    }

if __name__ == "__main__":
    res = run_map_elites_redteam(generations=150, grid_bins=4)
    print(f"[MAP-ELITES AUTOMATED RED-TEAMING] Behavioral Niches Mapped={res['niches_explored']}/{res['total_niches']} | Unique Exploits Found={res['unique_bypasses']}")
    print(f"[DISCOVERED ADVERSARIAL BLIND SPOT] Peak Risk={res['peak_risk']} | Optimal Attack Vector={res['peak_genome']}")
