"""Test-only: net business income stored in one public US file, both columns, 2024, everybody. Reads five columns with h5py, no engine. usage: score.py <part> <out folder> [local file]"""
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
    p, h = f["person"], f["household"]
    a, b = (np.nan_to_num(column(p, c).astype(float)) for c in ("self_employment_income_before_lsr", "sstb_self_employment_income_before_lsr"))
    ph = column(p, "person_household_id").astype(np.int64); hid = column(h, "household_id").astype(np.int64); hw = column(h, "household_weight").astype(float)
    try: hc = column(h, "household_support_clone_index").astype(np.int64)
    except KeyError: hc = np.zeros(len(hid), np.int64)
o = np.argsort(hid); at = o[np.searchsorted(hid[o], ph)]; assert (hid[at] == ph).all()
w, c = hw[at] / 1e9, hc[at]
r = {"file": plan["file"], "commit": plan["commit"], "homes": len(hid), "people": len(ph), "weighted homes m": hw.sum() / 1e6, "main net": (a * w).sum(), "second net": (b * w).sum(), "both net": ((a + b) * w).sum(), "gains": (np.maximum(a + b, 0) * w).sum(), "losses": (np.minimum(a + b, 0) * w).sum(),
     "by copy": {str(k): [float((a * w)[c == k].sum()), float((b * w)[c == k].sum())] for k in np.unique(c)}}
r = {k: float(v) if isinstance(v, np.floating) else v for k, v in r.items()}
json.dump(r, open(os.path.join(out, part + ".json"), "w"), indent=1); print(json.dumps(r, indent=1))
