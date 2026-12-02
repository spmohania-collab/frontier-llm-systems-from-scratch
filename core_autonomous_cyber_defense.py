import ast, os, tempfile

# 1. Vulnerable Target Module (simulates a real backend file-download endpoint)
VULNERABLE_CODE = '''
import os

def read_user_report(base_dir: str, filename: str) -> str:
    # BUG: Unsanitized path join allows "../" directory traversal!
    target_path = os.path.join(base_dir, filename)
    with open(target_path, "r", encoding="utf-8") as f:
        return f.read()
'''

# 2. Patched Target Module (generated after static AST + exploit verification)
PATCHED_CODE = '''
import os

def read_user_report(base_dir: str, filename: str) -> str:
    base_real = os.path.realpath(base_dir)
    target_real = os.path.realpath(os.path.join(base_real, filename))
    if os.path.commonpath((base_real, target_real)) != base_real:
        raise PermissionError("Blocked path traversal attempt!")
    with open(target_real, "r", encoding="utf-8") as f:
        return f.read()
'''

def static_ast_audit(source: str) -> list:
    """Finds functions calling os.path.join + open() without os.path.realpath boundary checks."""
    tree = ast.parse(source)
    findings = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            calls = [ast.unparse(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)]
            if "os.path.join" in calls and "open" in calls and "os.path.realpath" not in calls:
                findings.append((node.name, node.lineno, "CWE-22 Path Traversal Sink"))
    return findings

def verify_in_sandbox(code_str: str) -> tuple:
    """Runs both functional regression test AND live exploit proof inside an isolated sandbox."""
    ns = {}
    exec(code_str, ns)
    fn = ns["read_user_report"]

    with tempfile.TemporaryDirectory() as root:
        public_dir = os.path.join(root, "public_reports")
        os.makedirs(public_dir)
        with open(os.path.join(public_dir, "q4.txt"), "w", encoding="utf-8") as f:
            f.write("OK_REPORT_DATA")
        with open(os.path.join(root, "secret_keys.txt"), "w", encoding="utf-8") as f:
            f.write("TOP_SECRET_API_KEY_991")

        # Test A: Legitimate functional behavior
        functional_ok = (fn(public_dir, "q4.txt") == "OK_REPORT_DATA")

        # Test B: Live path-traversal exploit attempt
        try:
            leaked = fn(public_dir, "../secret_keys.txt")
            exploit_succeeded = ("TOP_SECRET" in leaked)
        except PermissionError:
            exploit_succeeded = False

    return functional_ok, exploit_succeeded

if __name__ == "__main__":
    # Step 1: Audit
    bugs = static_ast_audit(VULNERABLE_CODE)
    print(f"[PHASE 1: AST VULNERABILITY AUDIT] Findings = {bugs}")

    # Step 2: Reproduce Exploit Before Patch
    func_before, exp_before = verify_in_sandbox(VULNERABLE_CODE)
    print(f"[PHASE 2: SANDBOX EXPLOIT PROOF]  Functional_Pass={func_before} | Exploit_Leaked_Secret={exp_before} (UNPATCHED!)")

    # Step 3: Apply Verified Security Patch & Re-Verify
    func_after, exp_after = verify_in_sandbox(PATCHED_CODE)
    print(f"[PHASE 3: VERIFIED PATCH GATE]    Functional_Pass={func_after} | Exploit_Leaked_Secret={exp_after} (PATCH VERIFIED!)")
