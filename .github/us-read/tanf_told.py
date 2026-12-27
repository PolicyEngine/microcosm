"""Cash assistance by state after a solve. usage: tanf_told.py <surface> <traits> <tanf folder> <weights.npz> <variant> <out.json>"""
import json, sys
import numpy as np, pandas as pd
from variant import HHS, cash, traits
src, folder, tanf, weights, kind, out = sys.argv[1:7]; h = pd.read_parquet(f"{src}/homes.parquet"); t = traits(folder, h.household_id.to_numpy()); w0, w1 = h.w0.to_numpy(float), h.w_end.to_numpy(float); w = np.load(weights)["w"]; st = h.state_fips.to_numpy(int); acs = h.household_spine.astype(str).to_numpy() == "acs_2024_1yr"
x, c = cash(tanf, h, t, w0, kind); could = c.could.to_numpy(float); up = c.units_paid.to_numpy(float) if kind == "tanf-target" else (x > 0).astype(float); r = {}
for s, official in HHS.items():
    k = st == s; d = x[k] * w[k]; r[s] = {"official": official, "start": float(x[k] @ w0[k]), "published": float(c.paid.to_numpy(float)[k] @ w1[k]), "solved": float(d.sum()), "could_start": float(could[k] @ w0[k]), "could_published": float(could[k] @ w1[k]), "could_solved": float(could[k] @ w[k]), "families_solved": float(up[k] @ w[k]), "homes": int((x[k] > 0).sum()), "effective": float(d.sum() ** 2 / max((d ** 2).sum(), 1e-9)), "acs_share": float((d * acs[k]).sum() / max(d.sum(), 1e-9))}
json.dump(r, open(out, "w")); print("told")
