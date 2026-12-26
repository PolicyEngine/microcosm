"""The held-out county rows: values, draw, matrix rows and proof, all with the release tool's own code. usage: heldout.py <downloads> <surface> <sealed>"""
import csv, io, json, sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd
from scipy import sparse
from common import *
import build_us_acs_local_release as T
from microcosm.build.cross_grain import cross_grain_metadata

down, src, clear = map(Path, sys.argv[1:4]); clear.mkdir(parents=True, exist_ok=True); C = T.county_surface; P, col = C.PARENT_KEY, "county_fips_2023"
assert sha(down / "soi.csv") == "f5cfc2b9bd4ed26e1e07d3405e2f167842b8463fb2201c652aa70c47847f4374" and sha(down / "b11001.json") == "a0c2f64ad5f7172cded551364fc15d6bc37bbbc75ac135f7be00c8622d31d01a"
rows = json.loads((src / "rows.json").read_text())["rows"]; S = specs(rows); at = {s.name: i for i, s in enumerate(S)}; h = pd.read_parquet(src / "homes.parquet"); M = sparse.csr_array(sparse.load_npz(src / "matrix.npz").tocsr()); w_end, w0 = h.w_end.to_numpy(float), h.w0.to_numpy(float)
raw = defaultdict(dict)
for r in csv.DictReader(io.StringIO((down / "soi.csv").read_text("latin1"))):
    s, c = int(r["STATEFIPS"]), int(r["COUNTYFIPS"])
    if c and int(r["agi_stub"]) == 0: raw[s, "adjusted_gross_income"][s * 1000 + c] = float(r["A00100"]) * 1000; raw[s, "return_count"][s * 1000 + c] = float(r["N1"])
j = json.loads((down / "b11001.json").read_text()); ix = {k: i for i, k in enumerate(j[0])}
for r in j[1:]:
    s = int(r[ix["state"]])
    if s != 72: raw[s, "households"][s * 1000 + int(r[ix["county"]])] = float(r[ix["B11001_001E"]])
merged = {int(host): [int(host), int(a)] for a, host in C.DECLARED_SOI_COMBINED_CELLS.items()}
new, gap, built = [], [], 0
for p in S:
    kind = p.name.rsplit(".", 1)[-1] if ".state_broad." in p.name and p.name.split(".")[5] == "all" and not p.name.startswith("county_") else "households" if p.name.startswith("acs_households_state_") else ""
    if kind not in ("adjusted_gross_income", "return_count", "households"): continue
    b = raw[int(p.metadata["state_fips"]), kind]; tot = sum(b.values())
    for c, v in sorted(b.items()):
        name, value = f"county_{c:05d}__{p.name}", p.value * v / tot; built += 1
        if name in at: gap.append(abs(value / S[at[name]].value - 1)); continue
        cell = [f"{x:05d}" for x in sorted(merged.get(c, [c]))] if kind != "households" else [f"{c:05d}"]
        cross = cross_grain_metadata(value_before=v, factor=p.value / tot, control=p.value, parent=p.name, members=cell if len(cell) > 1 else ())
        meta = {**p.metadata, "ledger_geography_level": "county", "county_fips": f"{c:05d}", **cross} if kind != "households" else {"geography_level": "county", "county_fips": f"{c:05d}", "state_fips": p.metadata["state_fips"], "source_measure_id": p.metadata["source_measure_id"], **cross}
        import dataclasses; new.append(dataclasses.replace(p, name=name, measure=name, value=value, metadata=meta))
print(f"county rows built {built}; {len(gap)} trained ones, largest gap to the published target {max(gap):.3g}; not trained {len(new)}")
trained = [s for s in S if s.name.startswith("county_")]; assert len(gap) == len(trained)
records = [C.target_record(s) for s in [*trained, *new]]; pops = {int(s.name.split("_")[2]): s.value for s in S if s.name.startswith("pop_county_")}; args = SimpleNamespace(soi_mode=C.SOI_MODE, county_column=col, county_holdout_fraction=0.1, county_holdout_salt=C.COUNTY_HOLDOUT_SALT)
C.attach_county_populations(records, {"county": pops}, args); got = json.loads(json.dumps(C.assign_roles(records, args))); want = json.loads((down / "run_identity.json").read_text())["county_holdout"]
print("the tool's own draw equals the published receipt:", got == want, {k: got[k] for k in ("eligible_targets", "held_units", "held_targets", "salt")}); assert got == want
held = [i for i, r in enumerate(records) if r["role"] == "holdout"]; assert held == list(range(len(trained), len(records))), "the held-out rows are not the rows the report leaves out"
soi, acs = [s for s in new if s.family == "irs_soi"], [s for s in new if s.family != "irs_soi"]; parents = sorted({s.metadata[P] for s in soi}); k = [at[p] for p in parents]
H = sparse.csr_array(sparse.vstack([C.split_state_rows([S[i] for i in k], sparse.csr_array(M[k]), soi, h, county_column=col), C.acs_household_rows(h, acs, county_column=col)], format="csr")); order = [*soi, *acs]; rec = {r["name"]: r for r in records}; rec = [rec[s.name] for s in order]; H.sort_indices()
end, start, value = H.astype(np.float64) @ w_end, H.astype(np.float64) @ w0, np.array([s.value for s in order]); err = np.abs(end - value) / np.maximum(np.abs(value), 1)
pub = {r["county_fips"]: r for r in csv.DictReader(open(down / "rel.csv")) if r["holdout_max_abs_rel_error"]}; mine = {}
for r, e in zip(rec, err, strict=True):
    for c in C.record_counties(r): assert f"{c:05d}" not in mine; mine[f"{c:05d}"] = e
assert set(mine) == set(pub), (len(mine), len(pub)); d = np.array([abs(mine[c] - float(pub[c]["holdout_max_abs_rel_error"])) for c in mine])
print(f"error of every held-out row under the published weights against the published error: {len(d)} counties, {int((d <= 1e-9).sum())} equal within 1e-9, largest gap {d.max():.3g}"); print("PROOF", "pass" if d.max() <= 1e-6 else "FAIL"); assert d.max() <= 1e-6
up = [{**C.target_record(S[at[q]]), "role": "train"} for q in sorted({r[P] for r in rec})]; full = [*rec, *up]; base = C.pro_rata_baseline(full, list(range(len(rec)))); t = pd.DataFrame({"name": [s.name for s in order], "unit": [r["holdout_unit"] for r in rec], "target": value, "start": start, "published": end, "pro_rata": base}); t.to_csv(clear / "held.tsv", sep="\t", index=False)
sparse.save_npz(src / "held.npz", sparse.csr_matrix(H)); json.dump({"held": rec, "parents": up}, open(src / "held.json", "w")); sparse.save_npz(clear / "held.npz", sparse.csr_matrix(H)); print("nonzeros", H.nnz)
print(json.dumps({k: v for k, v in C.score_county_holdout(full, H, design_weights=w0, final_weights=w_end, cap=10.0).items() if k != "targets"}, indent=1))
