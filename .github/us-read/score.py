"""Test-only: every Historic Table 2 state total among one public US file's own published calibration rows. No data file is read. usage: score.py <part> <out folder>"""
import json, os, sys, urllib.request
part, out = sys.argv[1:3]
plan = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plan.json")))[part]
url = f"https://huggingface.co/datasets/policyengine/populace-us/resolve/{plan['commit']}/{plan['folder']}/calibration_diagnostics.json"
with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}), timeout=300) as r: d = json.load(r)
rows = []
for t in d["targets"]:
    n = t.get("target_name") or t.get("name") or ""
    if "state_broad" in n or ("rent" in n and "congressional" not in n):
        rows.append([n] + [t.get(k) for k in ("target", "initial_estimate", "final_estimate", "target_loss_scale", "target_loss_weight")])
top = {k: v for k, v in d.items() if not isinstance(v, (list, dict))}
json.dump({"folder": plan["folder"], "commit": plan["commit"], "top": top, "all rows": len(d["targets"]), "rows": rows}, open(os.path.join(out, part + ".json"), "w")); print(len(rows))
