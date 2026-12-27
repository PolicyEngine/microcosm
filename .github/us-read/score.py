"""Test-only: the published calibration rows of one public US file, all of them, names with target, start and end. No data file is read. usage: score.py <part> <out folder>"""
import csv, gzip, json, os, sys, urllib.request
part, out = sys.argv[1:3]
plan = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plan.json")))[part]
base = f"https://huggingface.co/datasets/policyengine/populace-us/resolve/{plan['commit']}/{plan['folder']}/"
get = lambda n: json.load(urllib.request.urlopen(urllib.request.Request(base + n, headers={"User-Agent": "python-urllib"}), timeout=600))
d = get("calibration_diagnostics.json")
with gzip.open(os.path.join(out, part + ".tsv.gz"), "wt", newline="") as f:
    w = csv.writer(f, delimiter="\t"); w.writerow(["name", "target", "start", "end", "scale"])
    for t in d["targets"]:
        w.writerow([t.get("target_name") or t.get("name")] + [t.get(k) for k in ("target", "initial_estimate", "final_estimate", "target_loss_scale")])
m = {}
for n in ("build_manifest.json", "release_manifest.json"):
    try: m[n] = get(n)
    except Exception as e: m[n] = repr(e)
def small(x, k=0):
    if isinstance(x, dict): return {a: small(b, k + 1) for a, b in list(x.items())[:60]} if k < 3 else "..."
    if isinstance(x, list): return len(x)
    return x if not isinstance(x, str) else x[:160]
json.dump({"folder": plan["folder"], "rows": len(d["targets"]), "top": {k: v for k, v in d.items() if not isinstance(v, (list, dict))}, "keys": list(d["targets"][0]), "manifests": small(m)}, open(os.path.join(out, part + ".json"), "w"), indent=1); print(len(d["targets"]))
