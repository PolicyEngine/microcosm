"""Run the build's shell functions with stand-ins in bash and zsh, one case each. Nothing heavy: files of a few bytes."""
import json, os, re, shutil, subprocess, sys
from pathlib import Path
here = Path(__file__).resolve().parent; w = Path(sys.argv[2]); shutil.rmtree(w, ignore_errors=True); b = w / "bin"; b.mkdir(parents=True); shutil.copy(here / ("uv" if (here / "uv").exists() else "uv_standin"), b / "uv"); os.chmod(b / "uv", 0o755)
for n, t in (*(() if sys.platform == "darwin" else (("caffeinate", '#!/bin/sh\nwhile [ "${1#-}" != "$1" ]; do shift; done\nexec "$@"\n'),)), ("git", "#!/bin/sh\nexit 0\n")): (b / n).write_text(t); os.chmod(b / n, 0o755)
os.environ["H"] = str(here)
if sys.argv[1].endswith(".md"): subprocess.run([sys.executable, "-I", here / "block.py", sys.argv[1], "200", "4000", here / "keep_standin.py", w], check=True)
else: [shutil.copy(Path(sys.argv[1]) / n, w / n) for n in ("functions.sh", "run-block.sh")]
CASES = {"keep": ("0", "", ""), "hold": ("4", "", ""), "again": ("3", "", ""), "again, then the first back": ("3", "back", ""), "can't tell": ("2", "", ""), "script error 1": ("1", "", ""), "first solve fails": ("0", "", "calibrate@200"), "second solve fails": ("3", "", "calibrate@10"), "second solve fails, then the first back": ("3", "back", "calibrate@10"), "second solve's check fails, then the first back": ("3", "back", "qa@10"), "package fails": ("0", "", "package@200")}
for shell in ("bash", "zsh"):
    for name, (answer, back, fail) in CASES.items():
        r = w / f"{shell}-{re.sub('[^a-z0-9]+', '-', name)}"; p = subprocess.run([f"/bin/{shell}", *(["-f"] if shell == "zsh" else ["--norc"]), here / "case.sh", w, r, answer, back], env={**os.environ, "PATH": f"{b}:/usr/bin:/bin", "FAIL": fail}, capture_output=True, text=True); o = p.stdout + p.stderr
        calls = (r / "calls.txt").read_text().split("\n")[:-1]; m = r / "release/releases/microcosm-us-2024-local/release_manifest.json"; m = json.loads(m.read_text()) if m.exists() else None
        print(f"== {shell}: {name}\n   calls: {'; '.join(calls)}\n   " + "\n   ".join(l for l in o.split("\n") if l and not l.startswith(("materialize ended", "calls")))); print("   package:", None if m is None else {"limit and steps": m["summary"], "stages in the run records": {k: [(x["stage"], x["limit"], x["steps"]) for x in m[k]] for k in ("resource_plan", "stage_resource_use")}})
        g = r / "checkpoints/gate_battery_shadow/calibrate.observations.json"; print("   gate folder's calibrate file is of:", json.loads(g.read_text()) if g.exists() else None)
