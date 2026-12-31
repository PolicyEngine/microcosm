"""Test-only: how many tax units in one public US file have net business income, by state, both columns together. Counts only, no amounts. Reads a few columns, no engine. usage: score.py <part> <out folder> [local file]"""
import json, os, shutil, sys, urllib.request
import h5py, numpy as np
part, out = sys.argv[1:3]
plan = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plan.json")))[part]
if len(sys.argv) > 3: path = sys.argv[3]
else:
    spot = max((d for d in (os.environ["RUNNER_TEMP"], "/mnt") if os.access(d, os.W_OK)), key=lambda d: shutil.disk_usage(d).free)
    path = os.path.join(spot, part + ".h5")
    url = f"https://huggingface.co/datasets/policyengine/populace-us/resolve/{plan['commit']}/{plan['file']}"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}), timeout=120) as r, open(path, "wb") as f: shutil.copyfileobj(r, f, 1 << 24)
print("size", os.path.getsize(path), "spec", plan.get("size"))
assert plan.get("size") in (None, os.path.getsize(path))
def column(group, name, step=200_000):
    if "table" in group:  # pandas' table format: a few rows at a time
        import pandas as pd
        with pd.HDFStore(path, "r") as store:
            key = group.name.strip("/"); n = store.get_storer(key).nrows
            return np.concatenate([store.select(key, start=i, stop=i + step, columns=[name])[name].to_numpy() for i in range(0, n, step)])
    else:  # fixed format: blocks
        for k in group:
            if k.endswith("_items"):
                items = [x.decode() if isinstance(x, bytes) else str(x) for x in group[k][:]]
                if name in items:
                    j, v = items.index(name), group[k.replace("_items", "_values")]
                    if v.shape[0] == len(items) and v.shape[1] != len(items): return v[j, :]
                    return np.concatenate([v[i:i + step][:, j] for i in range(0, v.shape[0], step)])
    raise KeyError(name)
with h5py.File(path, "r") as f:
    p, h, t = f["person"], f["household"], f["tax_unit"]
    a, b = (np.nan_to_num(column(p, c).astype(float)) for c in ("self_employment_income_before_lsr", "sstb_self_employment_income_before_lsr"))
    pt = column(p, "person_tax_unit_id").astype(np.int64); ph = column(p, "person_household_id").astype(np.int64)
    hid = column(h, "household_id").astype(np.int64); hw = column(h, "household_weight").astype(float); state = column(h, "state_fips").astype(np.int64)
    try: hc = column(h, "household_support_clone_index").astype(np.int64)
    except KeyError: hc = np.zeros(len(hid), np.int64)
units, first, inverse = np.unique(pt, return_index=True, return_inverse=True)
o = np.argsort(hid); at = o[np.searchsorted(hid[o], ph[first])]; assert (hid[at] == ph[first]).all()
w, st, c = hw[at] / 1e3, state[at], hc[at]
add = lambda v: np.bincount(inverse, weights=v, minlength=len(units))
main, second = add(a), add(b); net = main + second
kinds = {"units": np.ones(len(units), bool), "any": net != 0, "400 or a loss": (net >= 400) | (net < 0), "profit": net > 0, "loss": net < 0, "main column": main != 0, "second column": second != 0,
         "someone with a business": add((a != 0).astype(float) + (b != 0)) > 0, "records any": None}
r = {"file": plan["file"], "commit": plan["commit"], "homes": len(hid), "tax units": len(units), "unit": "thousands of weighted tax units", "states": {}, "by copy": {}}
def counts(mask): return {**{k: round(float(w[mask & v].sum()), 3) for k, v in kinds.items() if v is not None}, "records any": int((mask & (net != 0)).sum())}
r["country"] = counts(np.ones(len(units), bool))
for k in np.unique(st): r["states"][str(k)] = counts(st == k)
for k in np.unique(c): r["by copy"][str(k)] = counts(c == k)
d = os.path.join(os.path.dirname(path), part + "-diag.json")
with urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/datasets/policyengine/populace-us/resolve/{plan['commit']}/{os.path.dirname(plan['file'])}/calibration_diagnostics.json", headers={"User-Agent": "python-urllib"}), timeout=120) as x, open(d, "wb") as f: shutil.copyfileobj(x, f, 1 << 24)
rows = []
def walk(o, p=""):
    if isinstance(o, dict):
        s = json.dumps({k: v for k, v in o.items() if not isinstance(v, (dict, list))})
        if "schedule_c" in s and ("count" in s or "returns" in s): rows.append({"at": p[:120], **{k: v for k, v in o.items() if not isinstance(v, (dict, list)) or len(json.dumps(v)) < 400}})
        else:
            for k, v in o.items():
                if "schedule_c" in str(k) and ("count" in str(k) or "returns" in str(k)): rows.append({"at": p[:120], "key": k, "value": v if len(json.dumps(v)) < 1500 else str(v)[:1500]})
                else: walk(v, p + "/" + str(k))
    elif isinstance(o, list):
        for v in o: walk(v, p + "[]")
walk(json.load(open(d)))
r["rows"] = rows; print("rows", len(rows)); json.dump(r, open(os.path.join(out, part + ".json"), "w"), indent=1); print(r["country"])
