"""What is equal, and which solve do the returned packages describe? usage: compare.py <work> <sealed>"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
W, C = Path(sys.argv[1]), Path(sys.argv[2]); J = lambda p: json.loads(Path(p).read_text()); R = "release/releases/microcosm-us-2024-local"; out = {}
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24): h.update(b)
    return h.hexdigest()
aside = {float(J(d / "calibration_summary.json")["target_loss_cap"]): d for d in sorted((W / "c").glob("solve-set-aside-*")) if (d / "calibration_summary.json").exists()}; print("set aside at the end:", {k: v.name for k, v in aside.items()})
second, first, a, b = aside.get(10.0), W / "c/checkpoints", W / "a/checkpoints", W / "b/checkpoints"; H5 = "populace_us_2024_acs_local.h5"
def solve(d):
    z = np.load(d / "weights_latest.npz"); s = J(d / "calibration_summary.json"); return z["weights"], z["initial_weights"], int(z["epochs_done"]), s
def pair(title, x, y, hx, hy):
    u, v = solve(x), solve(y); r = {"homes": len(u[0]), "steps": [u[2], v[2]], "limit": [u[3]["target_loss_cap"], v[3]["target_loss_cap"]], "every weight the same bit for bit": bool((u[0] == v[0]).all()), "largest gap": float(np.abs(u[0] - v[0]).max()), "same start": bool((u[1] == v[1]).all()), "start is the design weights": bool((u[1] == np.load(b / "weights_latest.npz")["initial_weights"]).all()),
         "same H5 bytes": sha(hx) == sha(hy), "same diagnostics bytes": sha(x / "calibration_diagnostics.json") == sha(y / "calibration_diagnostics.json"), "same county report": sha(x / "county_reliability.csv") == sha(y / "county_reliability.csv")}; out[title] = r; print(f"\n## {title}\n" + json.dumps(r, indent=1))
if second: pair("second solve of c against the first solve at the old settings (b)", second, b, second / H5, W / "b" / H5)
pair("c's first solve, returned, against a's only solve", first, a, W / "c" / H5, W / "a" / H5); pair("control: a's solve against b's (must differ)", a, b, W / "a" / H5, W / "b" / H5)
def diff(x, y, p=""):
    if isinstance(x, dict) and isinstance(y, dict):
        for k in sorted(set(x) | set(y)): yield from diff(x.get(k, "<absent>"), y.get(k, "<absent>"), f"{p}/{k}")
    elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
        for i, (q, r) in enumerate(zip(x, y)): yield from diff(q, r, f"{p}[{i}]")
    elif x != y: yield p, x, y
short = lambda v: (t := json.dumps(v))[:110] + ("..." if len(t) > 110 else "")
for title, x, y in (("package of the returned first solve (c) against a package made without any second solve (a)", W / "c" / R, W / "a" / R), ("package of the second solve (c) against a", W / "c/release-second-solve/releases/microcosm-us-2024-local", W / "a" / R)):
    print(f"\n## {title}")
    if not (x.is_dir() and y.is_dir()): print("missing:", x.is_dir(), y.is_dir()); continue
    fx, fy = ({f.name for f in d.iterdir()} for d in (x, y)); print("files only in one of them:", sorted(fx ^ fy))
    for n in sorted(fx & fy):
        if (x / n).read_bytes() == (y / n).read_bytes(): print(f"{n}: the same bytes"); continue
        if not n.endswith(".json"): print(f"{n}: differs"); continue
        d = list(diff(J(x / n), J(y / n))); print(f"{n}: {len(d)} values differ"); [print("    ", p, "|", short(q), "|", short(r)) for p, q, r in d[:45]]
print("\n## limit and steps as each package records them")
for name, d in (("c, first solve back", W / "c" / R), ("c, second solve", W / "c/release-second-solve/releases/microcosm-us-2024-local"), ("a", W / "a" / R)):
    if not d.is_dir(): continue
    print(name)
    for f in sorted(d.glob("*.json")):
        def walk(o, p=""):
            if isinstance(o, dict):
                for k, v in o.items():
                    if k in ("epochs", "target_loss_cap", "county_target_loss_cap", "epoch_batch", "epochs_done") and not isinstance(v, (dict, list)): print("    ", f.name, p + "/" + k, v)
                    elif k == "release" and isinstance(v, str) and "--county-target-loss-cap" in v: print("    ", f.name, p + "/" + k, "...", v[v.index("--county-min-support"):], "| names --epochs:", "--epochs" in v)
                    else: walk(v, p + "/" + k)
            elif isinstance(o, list) and len(o) < 40: [walk(v, f"{p}[{i}]") for i, v in enumerate(o)]
        walk(J(f))
    m = J(d / "release_manifest.json"); print("     stages:", [(s["stage_id"], s["run_id"][-24:], round(s["wall_seconds"])) for s in (m.get("stage_resource_use") or {}).get("stages", [])]); print("     plans:", [(p["stages"], p["started_at"][11:19]) for p in (m.get("resource_plan") or {}).get("invocations", [])])
print("\n## gate folder (never in a package?)"); names = [f.name for d in (W / "c" / R, W / "a" / R) if d.is_dir() for f in d.iterdir()]; print("a file of it in a package:", [n for n in names if "observations" in n or "waivers" in n or "shadow" in n])
G = {"a": a / "gate_battery_shadow", "c at the end": first / "gate_battery_shadow", "c after the second solve": W / "c/logs/gate-after-second", "b": b / "gate_battery_shadow"}
for n in sorted({f.name for g in G.values() if g.is_dir() for f in g.iterdir() if f.is_file()}): print(f"{n:45s}", {k: sha(g / n)[:10] if (g / n).exists() else None for k, g in G.items()})
o = "calibrate.observations.json"
if all((g / o).exists() for g in G.values()): d = list(diff(J(G["c at the end"] / o), J(G["a"] / o))); print(o, "c at the end against a:", len(d), "values differ"); [print("    ", p, "|", short(q), "|", short(r)) for p, q, r in d[:25]]; d = list(diff(J(G["c at the end"] / o), J(G["b"] / o))); print(o, "c at the end against b:", len(d), "values differ"); [print("    ", p, "|", short(q), "|", short(r)) for p, q, r in d[:10]]
json.dump(out, open(C / "compare.json", "w"), indent=1)
