"""Run each example of the public Python guide in a process of its own and print what it prints."""
import subprocess, sys
from importlib.metadata import version
from pathlib import Path
print("policyengine", version("policyengine"), "us", version("policyengine-us"), "uk", version("policyengine-uk"), flush=True)
for f in sorted(Path(__file__).parent.glob("u[sk]-*.py")):
    r = subprocess.run([sys.executable, "-W", "ignore", str(f)], capture_output=True, text=True)
    print("==", f.stem, "rc", r.returncode); print(r.stdout, r.stderr[-900:] if r.returncode else "", flush=True)
