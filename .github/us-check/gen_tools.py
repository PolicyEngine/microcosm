"""Run the repository's US refresh, repin and generation tools in order, one child at a time, and say which files each one changed.

Args: steps to run, by name, or a phase: write, check. Stops at the first failure.
"""
import functools, hashlib, os, subprocess, sys, time
from pathlib import Path
print = functools.partial(print, flush=True); WT = Path.cwd()
T = "tools/"
WRITE = [
    ("audit", [T + "refresh_us_generated_variable_audit.py"]),
    ("lock", [T + "generate_us_bundle_from_constants.py", "--engine-lock-only"]),
    # The pool tool imports the package, which refuses a take_up.yaml that differs from the contract.
    ("takeup", [".github/us-check/take_up_yaml.py"]),
    ("pool", [T + "repin_us_pool_engine_contracts.py"]),
    ("manifest", [T + "build_us_release_input_coverage_manifest.py"]),
    ("legacy", [T + "repin_us_spec_engine_contracts.py", "--legacy-only"]),
    ("bundle", [T + "generate_us_bundle_from_constants.py"]),
    ("specpins", [T + "repin_us_spec_engine_contracts.py"]),
    ("coverage", [T + "spec_engine_coverage.py"]),
    ("pool2", [T + "repin_us_pool_engine_contracts.py"]),
    ("concepts", [T + "refresh_concept_coverage.py", "--engine", "policyengine-us"]),
    ("graph", [T + "graph_us_post_transfer_fixture.py"]),
]
CHECK = [
    ("audit-check", [T + "refresh_us_generated_variable_audit.py", "--check"]),
    ("lock-check", [T + "generate_us_bundle_from_constants.py", "--engine-lock-only", "--check"]),
    ("pool-check", [T + "repin_us_pool_engine_contracts.py", "--check"]),
    ("legacy-check", [T + "repin_us_spec_engine_contracts.py", "--legacy-only", "--check"]),
    ("bundle-check", [T + "generate_us_bundle_from_constants.py", "--check"]),
    ("specpins-check", [T + "repin_us_spec_engine_contracts.py", "--check"]),
    ("coverage-check", [T + "spec_engine_coverage.py", "--check"]),
    ("concepts-check", [T + "refresh_concept_coverage.py", "--engine", "policyengine-us", "--check"]),
    # No check mode: write again and expect no change.
    ("manifest-again", [T + "build_us_release_input_coverage_manifest.py"]),
    ("graph-again", [T + "graph_us_post_transfer_fixture.py"]),
]
ALL = dict(WRITE + CHECK)
def state():
    out = subprocess.run(["git", "ls-files", "-m", "-o", "--exclude-standard"], capture_output=True, text=True, check=True).stdout.split("\n")
    return {f: hashlib.sha256((WT / f).read_bytes()).hexdigest() for f in out if f and (WT / f).is_file()}
def steps(args):
    for a in args:
        if a == "write": yield from (n for n, _ in WRITE)
        elif a == "check": yield from (n for n, _ in CHECK)
        elif a.startswith("from:"): names = [n for n, _ in WRITE]; yield from names[names.index(a[5:]):]
        else: yield a
bad = 0; keep = "--keep-going" in sys.argv; until = next((float(a[8:]) for a in sys.argv if a.startswith("--until=")), float("inf"))
for name in steps([a for a in sys.argv[1:] if not a.startswith("--")]):
    if time.time() > until: print(f"##### out of time before {name}: go on with from:{name}"); bad = 1; break
    before, t = state(), time.time(); print(f"##### {name}: {' '.join(ALL[name])}")
    r = subprocess.run([sys.executable, "-B", *ALL[name]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(r.stdout[-6000:].rstrip()); after = state()
    moved = sorted(f for f in set(before) | set(after) if before.get(f) != after.get(f))
    print(f"##### {name}: exit {r.returncode}, {time.time() - t:.0f} s, files changed: {moved or 'none'}")
    if r.returncode:
        bad = 1
        if not keep: break
print("TOOLS ENDED", "with a failure" if bad else "clean"); sys.exit(bad)
