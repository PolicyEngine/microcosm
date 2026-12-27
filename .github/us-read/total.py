"""Totals by state of the per-home results, at the file's weights and, for December, at the weights its solve started from. usage: total.py <o folder> <d folder> <surface> <out.json>"""
import glob, json, sys
import numpy as np, pandas as pd
out = {}
for k, folder in (("o", sys.argv[1]), ("d", sys.argv[2])):
    z = [np.load(p) for p in sorted(glob.glob(f"{folder}/**/b*.npz", recursive=True))]; t = pd.DataFrame({c: np.concatenate([x[c] for x in z]) for c in z[0].files}); print(k, len(z), "blocks", len(t), "homes"); cols = [c for c in t.columns if c not in ("household_id", "state", "weight")]
    w = {"final": t.weight.to_numpy(float)}
    if k == "d":
        h = pd.read_parquet(f"{sys.argv[3]}/homes.parquet").set_index("household_id").loc[t.household_id]; assert np.allclose(h.w_end.to_numpy(), w["final"], rtol=1e-5); w["start"] = h.w0.to_numpy(float); a = h.household_spine.astype(str).to_numpy() == "acs_2024_1yr"; w["start_acs"], w["final_acs"] = w["start"] * a, w["final"] * a
    us, i = np.unique(t.state, return_inverse=True); X = t[cols].to_numpy(float); out[k] = {"columns": cols, "states": us.tolist(), **{n: [np.bincount(i, x * X[:, j], minlength=len(us)).tolist() for j in range(len(cols))] for n, x in w.items()}}
json.dump(out, open(sys.argv[4], "w")); print("total pass")
