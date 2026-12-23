"""Reviewer's pass, read-only on the worktree: every check mode, the two generators without one (written elsewhere), then extra checks.

Args: output folder. Never writes in the worktree; compares every tracked and new file before and after.
"""
import functools, hashlib, os, subprocess, sys, time
from pathlib import Path
print = functools.partial(print, flush=True)
WT, OUT = Path.cwd(), Path(sys.argv[1]).resolve(); HERE = Path(__file__).resolve().parent
T = "tools/"
def state():
    out = subprocess.run(["git", "ls-files", "-m", "-o", "--exclude-standard"], capture_output=True, text=True, check=True).stdout.split("\n")
    return {f: hashlib.sha256((WT / f).read_bytes()).hexdigest() for f in out if f and not f.startswith(".lane-tmp") and (WT / f).is_file()}
STEPS = [
    ("audit-check", [T + "refresh_us_generated_variable_audit.py", "--check"]),
    ("lock-check", [T + "generate_us_bundle_from_constants.py", "--engine-lock-only", "--check"]),
    ("pool-check", [T + "repin_us_pool_engine_contracts.py", "--check"]),
    ("legacy-check", [T + "repin_us_spec_engine_contracts.py", "--legacy-only", "--check"]),
    ("bundle-check", [T + "generate_us_bundle_from_constants.py", "--check"]),
    ("specpins-check", [T + "repin_us_spec_engine_contracts.py", "--check"]),
    ("coverage-check", [T + "spec_engine_coverage.py", "--check"]),
    ("concepts-check", [T + "refresh_concept_coverage.py", "--engine", "policyengine-us", "--check"]),
    ("manifest-compare", [str(HERE / "manifest_compare.py")]),
    ("graph-elsewhere", [T + "graph_us_post_transfer_fixture.py", "--output", str(OUT / "graph-fixture")]),
    ("graph-compare", [str(HERE / "graph_compare.py"), str(OUT / "graph-fixture")]),
]
extra = HERE / "extra_steps.py"
if False:  # the tests run in their own job
    ns = {"OUT": OUT, "HERE": HERE}; exec(extra.read_text(), ns); STEPS += ns["STEPS"]
start, bad = state(), 0
for name, args in STEPS:
    before, t = state(), time.time(); print(f"##### {name}: {' '.join(map(str, args))}")
    r = subprocess.run([sys.executable, "-B", *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(r.stdout[-6000:].rstrip()); after = state()
    moved = sorted(f for f in set(before) | set(after) if before.get(f) != after.get(f))
    print(f"##### {name}: exit {r.returncode}, {time.time() - t:.0f} s, worktree files changed: {moved or 'none'}")
    bad |= bool(r.returncode or moved)
end = state(); print("WORKTREE", "unchanged" if start == end else sorted(f for f in set(start) | set(end) if start.get(f) != end.get(f)))
print("REVIEW ENDED", "with a failure" if bad else "clean"); sys.exit(int(bad))
