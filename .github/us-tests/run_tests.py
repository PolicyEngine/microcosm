"""Run the named tests, then break one rule at a time and see which tests catch it.
In .github/us-tests: tests.txt (one pytest target per line) and mutations/*.patch. A patch's first line is "# tests: <pytest targets>", its second "# rule: <what it breaks>".
Prints a summary, and writes everything to us-tests-out/."""
import json, re, subprocess, sys
from pathlib import Path
H = Path(".github/us-tests"); O = Path("us-tests-out"); O.mkdir(exist_ok=True)
def tests(targets, name):
    r = subprocess.run([sys.executable, "-m", "pytest", *targets, "-n", "4", "--dist", "loadfile", "--tb=short", "-p", "no:cacheprovider", "-rA"], capture_output=True, text=True)
    text = r.stdout + r.stderr; (O / f"{name}.txt").write_text(text)
    failed = sorted(set(re.findall(r"^(?:FAILED|ERROR) (\S+?)(?: - .*)?$", text, re.M)))
    tail = [l for l in text.splitlines() if re.search(r"\b(passed|failed|error)\b", l)]
    return r.returncode, failed, tail[-1] if tail else "no summary line", text
def git(*a): return subprocess.run(["git", *a], capture_output=True, text=True)
wanted = [l.strip() for l in (H / "tests.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
rc, failed, line, text = tests(wanted, "00-baseline"); out = {"baseline": {"rc": rc, "failed": failed, "line": line}, "mutations": {}}
print("BASELINE rc", rc, line); [print("  FAILED", f) for f in failed]
if rc: print(text[-12000:])
base_dirty = git("status", "--porcelain", "--untracked-files=no").stdout
for p in sorted((H / "mutations").glob("*.patch")) if (H / "mutations").exists() else []:
    head = p.read_text().splitlines()[:2]; targets = head[0].removeprefix("# tests:").split(); rule = head[1].removeprefix("# rule:").strip()
    a = git("apply", "--index", str(p))
    if a.returncode: out["mutations"][p.stem] = {"rule": rule, "result": "patch doesn't apply", "why": a.stderr}; print("NOT APPLIED", p.stem, a.stderr.strip()); continue
    rc, failed, line, text = tests(targets, p.stem)
    new = [f for f in failed if f not in out["baseline"]["failed"]]
    caught = rc == 1 and bool(new) and not re.search(r"\d+ errors?\b", line)
    out["mutations"][p.stem] = {"rule": rule, "result": "caught" if caught else ("NOT CAUGHT" if rc == 0 else f"rc {rc}: not a clean test failure"), "failed": failed, "line": line}
    print(out["mutations"][p.stem]["result"].upper(), p.stem, "|", rule, "|", line); [print("   ", f) for f in failed]
    b = git("apply", "--index", "-R", str(p)); assert b.returncode == 0, b.stderr
    assert git("status", "--porcelain", "--untracked-files=no").stdout == base_dirty, "the tree isn't back as it was"
(O / "summary.json").write_text(json.dumps(out, indent=1))
sys.exit(out["baseline"]["rc"] != 0 or any(m["result"] != "caught" for m in out["mutations"].values()))
