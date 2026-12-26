"""Stand-in for the laptop script on GitHub: ends with the code in $RUN/answer; with --second it says which reports it was given."""
import hashlib, json, os, sys
from pathlib import Path
second = "--second" in sys.argv; code = 0 if second else int(open(os.environ["RUN"] + "/answer").read())
for p in (Path(x) for x in sys.argv[1:] if x != "--second"):
    b = json.loads(p.read_text())["build"]; print("report", p.parent.name[:15], hashlib.sha256(p.read_bytes()).hexdigest()[:12], "limit", b["target_loss_cap"], "steps", b["epochs"])
print("the second report is read" if second else {0: "KEEP", 3: "SOLVE AGAIN AT 10", 4: "HOLD"}.get(code, "CAN'T TELL")); sys.exit(code)
