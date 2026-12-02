import random

random.seed(42)

# Fragment Library: (SMILES_fragment, MolWeight, LogP_lipophilicity, H_Donors, H_Acceptors, Binding_Score, Toxicity_Risk)
SCAFFOLDS = (
    ("BENZENE", 78.1, 2.1, 0, 0, 1.8, 0.15),
    ("PYRIDINE", 79.1, 0.7, 0, 1, 2.4, 0.05),
    ("INDOLE", 117.1, 2.1, 1, 1, 3.1, 0.08),
    ("PIPERAZINE", 86.1, -1.2, 2, 2, 2.2, 0.02),
    ("NITRO_GROUP", 46.0, -0.3, 0, 2, 2.9, 0.65),   # High binding, but toxic alert!
    ("AMIDE_LINKER", 43.0, -0.8, 1, 1, 1.9, 0.01),
    ("FLUORINE", 19.0, 0.2, 0, 0, 1.5, 0.03),
    ("HYDROXYL", 17.0, -0.7, 1, 1, 1.4, 0.01),
)

def evaluate_molecule(frags: tuple) -> dict:
    """Deterministic Cheminformatics Verifier: Lipinski's Rule of 5 + Target Binding - Toxicity."""
    mw = sum(f[1] for f in frags)
    logp = sum(f[2] for f in frags)
    hbd = sum(f[3] for f in frags)
    hba = sum(f[4] for f in frags)
    binding = sum(f[5] for f in frags)
    tox = sum(f[6] for f in frags)

    # Lipinski Rule of 5 Compliance (Oral Bioavailability Gate)
    lipinski_violations = int(mw > 500) + int(logp > 5.0) + int(hbd > 5) + int(hba > 10)
    # Composite Drug-Likeness + Potency Objective
    score = round(binding - 3.5 * tox - 1.5 * lipinski_violations - 0.004 * max(0.0, mw - 380.0), 3)
    return {
        "smiles": "-".join(f[0] for f in frags),
        "mw": round(mw, 1),
        "logp": round(logp, 2),
        "tox": round(tox, 2),
        "lipinski_ok": (lipinski_violations == 0),
        "score": score,
    }

if __name__ == "__main__":
    # Start with a bulky, toxic initial candidate (fails Lipinski + high toxicity)
    current = (SCAFFOLDS[0], SCAFFOLDS[2], SCAFFOLDS[4], SCAFFOLDS[4], SCAFFOLDS[0], SCAFFOLDS[2])
    best_eval = evaluate_molecule(current)
    print(f"[MOLECULAR DISCOVERY | GEN 0]  Score={best_eval['score']:5.2f} | MW={best_eval['mw']} | Tox={best_eval['tox']} | Lipinski_OK={best_eval['lipinski_ok']} | {best_eval['smiles']}")

    for gen in range(1, 51):
        cand = list(current)
        op = random.choice(("replace", "drop", "add"))
        if op == "replace":
            cand[random.randrange(len(cand))] = random.choice(SCAFFOLDS)
        elif op == "drop" and len(cand) > 3:
            cand.pop(random.randrange(len(cand)))
        elif op == "add" and len(cand) < 5:
            cand.append(random.choice(SCAFFOLDS))

        cand_eval = evaluate_molecule(tuple(cand))
        if cand_eval["score"] > best_eval["score"]:
            current = tuple(cand)
            best_eval = cand_eval

    print(f"[OPTIMIZED LEAD CANDIDATE]    Score={best_eval['score']:5.2f} | MW={best_eval['mw']} | Tox={best_eval['tox']} | Lipinski_OK={best_eval['lipinski_ok']} | {best_eval['smiles']}")
