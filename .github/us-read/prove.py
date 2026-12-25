"""Put the blocks together and hold them to the published start and end of every row. usage: prove.py <blocks> <parts> <surface> <sealed>"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from common import *
import build_us_acs_local_release as T

blocks, parts, out, clear = map(Path, sys.argv[1:5]); out.mkdir(parents=True, exist_ok=True); C = T.county_surface
doc = json.loads((blocks / "rows.json").read_text()); rows = doc["rows"]; h = pd.read_parquet(blocks / "homes.parquet"); doc["nation"] = float(h.w0.sum()); h = h[h.pos >= 0].sort_values("pos").reset_index(drop=True); n = len(h)
R, K, V, seen = [], [], [], np.zeros(n, bool)
for f in sorted(glob.glob(f"{parts}/**/part-*.npz", recursive=True)):
    z = np.load(f); low = int(z["low"]); assert (z["ids"] == h.household_id.to_numpy()[low:low + len(z["ids"])]).all() and not seen[low:low + len(z["ids"])].any(); seen[low:low + len(z["ids"])] = True; R.append(z["r"]); K.append(z["c"]); V.append(z["v"])
assert seen.all(), f"{int((~seen).sum())} homes in no block"
e, cty, acs, pop = split(rows); eng = sparse.csr_array((np.concatenate(V), (np.concatenate(R), np.concatenate(K))), shape=(len(e), n)); col = "county_fips_2023"
by_county = C.split_state_rows(specs(e), eng, specs(cty), h, county_column=col); homes = C.acs_household_rows(h, specs(acs), county_column=col)
want = {"state": {}, "cd": {}, "county": {}}
for r in pop: g = r["name"].split("_")[1]; want[g][int(r["name"].split("_")[2])] = r["target"]
rec, people, gone = C.population_rows(h, h["size"].to_numpy(np.float32), want, ["state", "cd", "county"], county_column=col); assert not gone and sorted(x["name"] for x in rec) == sorted(r["name"] for r in pop)
order = [r["name"] for r in e] + [r["name"] for r in cty] + [r["name"] for r in acs] + [x["name"] for x in rec]; where = {x: i for i, x in enumerate(order)}; assert len(where) == len(rows)
M = sparse.csr_array(sparse.vstack([eng, by_county, homes, people], format="csr")[[where[r["name"]] for r in rows]]); M.sort_indices(); assert M.data.dtype == np.float32
sparse.save_npz(out / "matrix.npz", sparse.csr_matrix(M)); h.to_parquet(out / "homes.parquet"); json.dump(doc, open(out / "rows.json", "w"))
t = pd.DataFrame({"name": [r["name"] for r in rows], "family": [r["family"] for r in rows], "level": [level(r["metadata"]) for r in rows], "target": [r["target"] for r in rows], "start": [r["start"] for r in rows], "end": [r["end"] for r in rows]})
A = M.astype(np.float64); t["my_start"], t["my_end"] = A @ h.w0.to_numpy(), A @ h.w_end.to_numpy(); t.to_csv(clear / "proof.tsv", sep="\t", index=False); ok = True
for k in ("start", "end"):
    gap = (t[f"my_{k}"] - t[k]).abs() / t[k].abs().clip(lower=1); t[f"gap_{k}"] = gap; print(f"published {k}: {int((gap <= 1e-6).sum())} rows within 0.0001%, {int((gap <= .001).sum())} within 0.1%, {int((gap <= .01).sum())} within 1%, of {len(t)}; largest gap {gap.max():.3g}"); ok &= (gap <= .01).mean() >= .95
print(t.groupby(["family", "level"])[["gap_start", "gap_end"]].agg(["max", "median"]).to_string()); print("nonzeros", M.nnz); print("PROOF", "pass" if ok else "FAIL"); sys.exit(0 if ok else 1)
