from z3 import Real, Solver, Not, And, If, unsat

def verify_with_z3(candidate_fn, name: str) -> tuple:
    """Symbolically proves: For ALL real x, 0 <= f(x) <= 100 AND (0 <= x <= 100 => f(x) == x)."""
    x = Real("x")
    y = candidate_fn(x)
    spec = And(y >= 0, y <= 100, If(And(x >= 0, x <= 100), y == x, True))

    solver = Solver()
    # Ask Z3 to find ANY counterexample where the specification is violated!
    solver.add(Not(spec))
    result = solver.check()

    if result == unsat:
        return True, f"FORMALLY PROVEN (unsat): `{name}` holds for ALL infinite real numbers x!"
    model = solver.model()
    return False, f"COUNTEREXAMPLE FOUND: x = {model.evaluate(x)} violates specification!"

if __name__ == "__main__":
    print("=== FRONTIER FORMAL VERIFICATION (Z3 SMT THEOREM PROVER) ===")

    # Attempt 1: Buggy candidate only clamps lower bound (forgets upper bound x > 100)
    attempt_1 = lambda x: If(x < 0, 0, x)
    ok1, msg1 = verify_with_z3(attempt_1, "attempt_1_lower_only")
    print(f"[Attempt 1] Passed={ok1} -> {msg1}")

    # Attempt 2: Repaired candidate using Z3 counterexample feedback
    attempt_2 = lambda x: If(x < 0, 0, If(x > 100, 100, x))
    ok2, msg2 = verify_with_z3(attempt_2, "attempt_2_full_clamp")
    print(f"[Attempt 2] Passed={ok2} -> {msg2}")

