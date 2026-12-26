"""Test-only: rental income stored in one public US file, 2024, netted inside each tax unit, by state and by kind of record. Reads a few columns with h5py, no engine. Weighted totals only. usage: score.py <part> <out folder> [local file]"""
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
def names(group):
    if "table" in group:
        import pandas as pd
        with pd.HDFStore(path, "r") as store: return list(store.select(group.name.strip("/"), start=0, stop=1).columns)
    out = []
    for k in group:
        if k.endswith("_items"): out += [x.decode() if isinstance(x, bytes) else str(x) for x in group[k][:]]
    return out
with h5py.File(path, "r") as f:
    p, h = f["person"], f["household"]
    every = names(p); rent = sorted(x for x in every if "rent" in x.lower() or "royal" in x.lower()); print(rent)
    got = {c: np.nan_to_num(column(p, c).astype(float)) for c in ("rental_income", "farm_rent_income") if c in every}
    ph = column(p, "person_household_id").astype(np.int64); tu = column(p, "person_tax_unit_id").astype(np.int64)
    hid = column(h, "household_id").astype(np.int64); hw = column(h, "household_weight").astype(float); fips = column(h, "state_fips").astype(np.int64)
    try: hc = column(h, "household_support_clone_index").astype(np.int64)
    except KeyError: hc = np.zeros(len(hid), np.int64)
o = np.argsort(hid); at = o[np.searchsorted(hid[o], ph)]; assert (hid[at] == ph).all()
u, first, inv = np.unique(tu, return_index=True, return_inverse=True)
w, st, cl = hw[at][first], fips[at][first], hc[at][first]
r = {"file": plan["file"], "commit": plan["commit"], "homes": len(hid), "people": len(ph), "units": len(u), "columns with rent or royalty": rent, "split units": int((np.bincount(inv, weights=hw[at]) > 0).sum())}
def sums(x, m):
    g, l = x > 0, x < 0
    return [float((x * w)[m].sum() / 1e9), float((x * w)[m & g].sum() / 1e9), float((x * w)[m & l].sum() / 1e9), float(w[m & g].sum() / 1e6), float(w[m & l].sum() / 1e6), int((m & g).sum()), int((m & l).sum())]
all_ = np.ones(len(u), bool)
for c, v in got.items():
    x = np.bincount(inv, weights=v, minlength=len(u))
    r[c] = {"US": sums(x, all_), "by kind": {str(k): sums(x, cl == k) for k in np.unique(cl)}, "states": {str(k): sums(x, st == k) for k in np.unique(st)}}
json.dump(r, open(os.path.join(out, part + ".json"), "w"), indent=1); print({k: (v["US"] if isinstance(v, dict) else v) for k, v in r.items()})
