"""Sums by state and district of the blocks in a folder, small enough to send. usage: reduce.py <folder with b*.npz> <out.npz>. Money income goes into bins of $1,000, for the medians."""
import glob, sys
import numpy as np
z = [np.load(p, allow_pickle=False) for p in sorted(glob.glob(sys.argv[1] + "/b*.npz"))]; cols = sorted(set.intersection(*(set(x.files) for x in z)) - {"household_id", "weight", "state", "district"}); every = set.union(*(set(x.files) for x in z))
d = {c: np.concatenate([x[c] for x in z]) for c in (*cols, "weight", "state", "district")}; w = d["weight"]; out = {"columns": np.array(cols), "lacking": np.array(sorted(every - set(cols) - {"household_id", "weight", "state", "district"})), "blocks": np.array([p.split("/")[-1][:3] for p in sorted(glob.glob(sys.argv[1] + "/b*.npz"))]), "homes": np.array([len(w)])}
money = sum(d[c] for c in ("household_market_income", "social_security", "ssi", "tanf", "unemployment_compensation")) - d["capital_gains"]; b = np.clip(np.floor(money / 1000), -100, 2000).astype(int) + 100
for key in ("state", "district"):
    u, i = np.unique(d[key].astype(int), return_inverse=True); n = len(u); out[f"{key}_codes"] = u; out[f"{key}_sums"] = np.stack([np.bincount(i, w * d[c], minlength=n) for c in cols]); out[f"{key}_w"] = np.bincount(i, w, minlength=n); out[f"{key}_w2"] = np.bincount(i, w * w, minlength=n)
    c, j = np.unique(i * 3000 + b, return_inverse=True); out[f"{key}_cell"] = c.astype(np.int32); out[f"{key}_cell_w"] = np.bincount(j, w).astype(np.float32)
np.savez_compressed(sys.argv[2], **out); print("reduced", len(z), "blocks", len(w), "homes, lacking", out["lacking"].tolist())
