"""What d and e hold at the end. usage: compare3.py <work> <sealed>"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
W = Path(sys.argv[1]); R = "release/releases/microcosm-us-2024-local"; H5 = "populace_us_2024_acs_local.h5"; J = lambda p: json.loads(Path(p).read_text())
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24): h.update(b)
    return h.hexdigest()
def solve(title, d, h5):
    if not (d / "weights_latest.npz").exists(): print(title, "missing"); return None
    z = np.load(d / "weights_latest.npz"); s = J(d / "calibration_summary.json"); print(title, "| limit", s["target_loss_cap"], "steps", s["epochs"], int(z["epochs_done"]), "| weights", s["weights_sha256"][:16], "| start", hashlib.sha256(z["initial_weights"].tobytes()).hexdigest()[:16], "| H5", sha(h5)[:16]); return z["weights"]
u = solve("d, first solve back", W / "d/checkpoints", W / "d" / H5); v = solve("e, first solve back", W / "e/checkpoints", W / "e" / H5); print("first solves of d and e the same bit for bit:", None if u is None or v is None else bool((u == v).all()))
for d in sorted((W / "e").glob("solve-set-aside-*")): solve("e, " + d.name[:15], d, d / H5) if (d / H5).exists() else print(d.name[:15], "is empty but for", [p.name for p in d.iterdir()])
for name, d in (("d", W / "d" / R), ("e", W / "e" / R), ("e, second solve", W / "e/release-second-solve/releases/microcosm-us-2024-local")):
    if not d.is_dir(): print(name, "no package"); continue
    m, b = J(d / "release_manifest.json"), J(d / "build_manifest.json"); print(name, "files", len(list(d.iterdir())), "| limit", b["calibration"].get("target_loss_cap"), "steps", b["calibration"].get("epochs"))
    print("     stages:", [(s["stage_id"], s["status"], round(s["wall_seconds"])) for s in (m.get("stage_resource_use") or {}).get("stages", [])]); print("     plans:", [(p["stages"], p["started_at"][11:19]) for p in (m.get("resource_plan") or {}).get("invocations", [])])
