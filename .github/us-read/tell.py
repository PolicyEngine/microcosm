"""What a solve did to children's poverty and to all of December's rows, left out or not. usage: tell.py <surface> <traits> <weights.npz> <out.json> <variant> <start>"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from variant import traits
src, folder, at, out, kind, start = Path(sys.argv[1]), *sys.argv[2:7]; rows = json.loads((src / "rows.json").read_text())["rows"]; h = pd.read_parquet(src / "homes.parquet"); A = sparse.csr_matrix(sparse.load_npz(src / "matrix.npz")).astype(np.float64); t = traits(folder, h.household_id.to_numpy())
W = {"start": h.w0.to_numpy(float), "published": h.w_end.to_numpy(float), "solved": np.load(at)["w"].astype(float)}; st, cd = h.state_fips.to_numpy(int), h.congressional_district_geoid.astype(int).to_numpy(); cols = [c for c in t.columns if c not in ("household_id", "state", "weight")]; T = t[cols].to_numpy(float); acs = h.household_spine.astype(str).to_numpy() == "acs_2024_1yr"
us, si = np.unique(st, return_inverse=True); ud, di = np.unique(cd, return_inverse=True); target = np.array([r["target"] for r in rows]); r = {"variant": kind, "start_name": start, "columns": cols, "states": us.tolist(), "districts": ud.tolist()}
for k, w in W.items():
    end = A @ w; miss = np.abs(end - target) / np.maximum(np.abs(target), 1); kish = lambda i, m: (np.bincount(i, w, minlength=m) ** 2 / np.bincount(i, w * w, minlength=m)).tolist()
    r[k] = {"nation": (w @ T).tolist(), "acs": ((w * acs) @ T).tolist(), "by_state": [np.bincount(si, w * T[:, j], minlength=len(us)).tolist() for j in range(len(cols))], "by_district": [np.bincount(di, w * T[:, cols.index(c)], minlength=len(ud)).tolist() for c in ("people", "poor", "children", "poor_children")],
            "effective_homes": float(w.sum() ** 2 / (w * w).sum()), "effective_by_state": kish(si, len(us)), "effective_by_district": kish(di, len(ud)), "within10": float((miss <= .1).mean()), "misses": np.round(miss, 5).tolist()}
json.dump(r, open(out, "w")); print("told", kind, start)
