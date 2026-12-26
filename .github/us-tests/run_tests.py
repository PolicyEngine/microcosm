"""Run one share of the named tests, or one share of the deliberate breaks.
usage: run_tests.py base|mut <share number> <shares>. In .github/us-tests: tests.txt (one pytest target per line) and mutations/*.patch. A patch's first line is "# tests: <pytest targets>", its second "# rule: <what it breaks>". A share of breaks first runs its own targets unbroken.
Prints as it goes, and writes everything to us-tests-out/."""
import json, os, re, resource, signal, subprocess, sys, time
from pathlib import Path
kind, share, shares = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
H = Path(".github/us-tests"); O = Path("us-tests-out"); O.mkdir(exist_ok=True)
def tests(targets, name):
    t = time.time()
    # Output goes to the file as it comes, so a hang leaves a trace: a test over 10 minutes prints every thread's stack, and the whole step stops at 80 minutes.
    with open(O / f"{name}.txt", "w") as f:
        p = subprocess.Popen([sys.executable, "-m", "pytest", *targets, "-n", "4", "--dist", "loadfile", "--tb=short", "-p", "no:cacheprovider", "-vv", "-rA", "--durations=15", "-o", "faulthandler_timeout=600"], stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try: code = p.wait(4800)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL); p.wait(); code = 124; f.write("\nSTOPPED at 80 minutes: a test hung\n")
    text = (O / f"{name}.txt").read_text(errors="replace")
    failed = sorted(set(re.findall(r"^(?:FAILED|ERROR) (.+?)(?: - .*)?$", text, re.M)))
    tail = [l for l in text.splitlines() if re.search(r"\b(passed|failed|error)\b", l)]
    print(f"[{name}: {time.time() - t:.0f} s, largest process so far {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6:.1f} GB]", flush=True)
    return code, failed, tail[-1] if tail else "no summary line", text
def git(*a): return subprocess.run(["git", *a], capture_output=True, text=True)
def save(out): (O / "summary.json").write_text(json.dumps(out, indent=1))
wanted = [l.strip() for l in (H / "tests.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
patches = sorted((H / "mutations").glob("*.patch")) if (H / "mutations").exists() else []
if kind == "base": wanted, patches = wanted[share::shares], []
else:
    patches = patches[share::shares]
    wanted = list(dict.fromkeys(t for p in patches for t in p.read_text().splitlines()[0].removeprefix("# tests:").split()))
if not wanted: print("nothing in this share"); save({}); sys.exit(0)
rc, failed, line, text = tests(wanted, "00-unbroken"); out = {"unbroken": {"rc": rc, "failed": failed, "line": line}, "breaks": {}}; save(out)
print("UNBROKEN rc", rc, line, flush=True); [print("  FAILED", f) for f in failed]
if rc: print(text[-12000:], flush=True)
base_dirty = git("status", "--porcelain", "--untracked-files=no").stdout
for p in patches:
    head = p.read_text().splitlines()[:2]; targets = head[0].removeprefix("# tests:").split(); rule = head[1].removeprefix("# rule:").strip()
    a = git("apply", "--index", str(p))
    if a.returncode: out["breaks"][p.stem] = {"rule": rule, "result": "patch doesn't apply", "why": a.stderr}; save(out); print("NOT APPLIED", p.stem, a.stderr.strip(), flush=True); continue
    rc, failed, line, text = tests(targets, p.stem)
    new = [f for f in failed if f not in out["unbroken"]["failed"]]
    caught = rc == 1 and bool(new) and not re.search(r"\d+ errors?\b", line)
    out["breaks"][p.stem] = {"rule": rule, "result": "caught" if caught else ("NOT CAUGHT" if rc == 0 or (rc == 1 and not new) else f"rc {rc}: not a clean test failure"), "failed": new, "line": line}; save(out)
    print(out["breaks"][p.stem]["result"].upper(), p.stem, "|", rule, "|", line, flush=True); [print("   ", f) for f in new]
    b = git("apply", "--index", "-R", str(p)); assert b.returncode == 0, b.stderr
    assert git("status", "--porcelain", "--untracked-files=no").stdout == base_dirty, "the tree isn't back as it was"
sys.exit(out["unbroken"]["rc"] != 0 or any(m["result"] != "caught" for m in out["breaks"].values()))
