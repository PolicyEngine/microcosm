"""The homes of December's public state and district file, the weights its solve started from, and the published target rows.

usage: cut.py <downloads> <blocks> <homes per block>
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from common import *
import build_us_acs_local_release as T
from microcosm.build.us_runtime.h5_io import LegacyCalibratedUSH5Households, load_legacy_calibrated_us_h5_columns
from microcosm.build.us_runtime.local_materialize_pool import MaterializeChunkFiles
from microcosm.frame.adapters.policyengine_us import PolicyEngineUSEngine

down, out, size = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
say = lambda *a: print(f"{time.time() - t0:7.0f}s", *a, flush=True)
assert sha(down / "diag.json") == SHA["diag.json"]
diag = json.loads((down / "diag.json").read_text()); rows = []
for i, t in enumerate(diag["targets"]):
    m = t["metadata"]
    if STATES and state_of(m) not in STATES: continue
    rows.append({"at": i, "name": t["target_name"], "entity": t["entity"], "period": t["period"], "source": t["source"], "metadata": m, "family": t["registry"]["family"], "signed": t["registry"]["signed"], "notes": t["registry"]["notes"] or "",
                 "target": t["compiled_target"], "start": t["initial_estimate"], "end": t["final_estimate"], "loss_weight": t["target_loss_weight"], "scale": t["target_loss_scale"]})
json.dump({"rows": rows, "all_rows": len(diag["targets"]), "loss_weight_sum": sum(t["target_loss_weight"] for t in diag["targets"])}, open(out / "rows.json", "w")); say("rows", len(rows), "with a scale of their own", sum(r["scale"] not in (None, max(abs(r["target"]), 1.0)) for r in rows)); say("recorded solve", {k: v for k, v in (diag.get("build") or {}).items() if isinstance(v, (int, float, str))}); del diag

want = {"household": ["household_spine", "household_source_id", "household_support_clone_index", "state_fips", "county_fips", "county_fips_2023", "congressional_district_geoid", "TYPEHUGQ", "WGTP"],
        "person": ["PWGTP", "rental_income", "farm_rent_income", "farm_operations_income"]}
f = load_legacy_calibrated_us_h5_columns(down / "local.h5", want, expected_sha256=SHA["local.h5"]); say("county file read")
h = pd.DataFrame({c: f.table("household")[c].to_numpy() for c in ["household_id", *want["household"]]}); h["w_end"] = f.weights_for("household").values; n = len(h)
p = {c: f.table("person")[c].to_numpy() for c in ["person_household_id", "person_tax_unit_id", *want["person"]]}
at = pd.Index(h.household_id).get_indexer(p["person_household_id"]); assert (at >= 0).all(); h["size"] = np.bincount(at, minlength=n)
unit, first = np.unique(p["person_tax_unit_id"], return_index=True); pu = np.searchsorted(unit, p["person_tax_unit_id"]); home = at[first]; assert (home[pu] == at).all()
rent = np.bincount(pu, p["rental_income"].astype(float) + p["farm_rent_income"].astype(float)); add = lambda v: np.bincount(home, v, minlength=n)
h["rent_gain"], h["rent_loss"], h["rent_units"] = add(np.maximum(rent, 0)), add(np.minimum(rent, 0)), add(rent != 0)
for c in ("farm_rent_income", "farm_operations_income", "rental_income"): h[c] = np.bincount(at, p[c].astype(float), minlength=n)
# The weights the solve started from: base_pool.with_optional_acs_spine at --acs-share 0.8.
d = load_legacy_calibrated_us_h5_columns(down / "donor.h5", {"household": ["household_id"]}, expected_sha256=SHA["donor.h5"]); did, dw = d.table("household")["household_id"].to_numpy(), d.weights_for("household").values
spine = h.household_spine.astype(str).to_numpy(); don, acs = spine == "asec_puf", spine == "acs_2024_1yr"; assert (don | acs).all()
j = pd.Index(did).get_indexer(h.household_id[don]); say("donor homes found", int((j >= 0).sum()), "of", int(don.sum()), "donor file", len(did)); assert (j >= 0).all() and len(did) == don.sum()
raw = np.zeros(n); raw[don] = dw[j]; wg = h.WGTP.to_numpy(float); gq = acs & (wg == 0); raw[acs] = wg[acs]
pw = np.bincount(at, np.nan_to_num(p["PWGTP"].astype(float)), minlength=n); assert (h["size"][gq] == 1).all(); raw[gq] = pw[gq]; assert (raw > 0).all() and np.isfinite(raw).all()
mass = float(dw.sum()); base_target = mass * (1.0 - 0.8); w0 = np.zeros(n); w0[don] = raw[don] * (base_target / mass); w0[acs] = raw[acs] * ((mass - base_target) / raw[acs].sum()); w0[np.argmax(w0)] += mass - w0.sum(); h["w0"] = w0
ess = lambda w: w.sum() ** 2 / (w ** 2).sum()
say("mass donor", mass, "file", h.w_end.sum(), "start", w0.sum()); say("effective homes, start", ess(w0), "end", ess(h.w_end.to_numpy()), "published 178987.7")
pub = json.loads((down / "build.json").read_text())["gates"]["weight_origin"]["detail"]; worst = {}
for k, w in (("design", w0), ("calibrated", h.w_end.to_numpy())):
    for key, code in (("effective_sample_size_by_state", h.state_fips), ("effective_sample_size_by_district", h.congressional_district_geoid)):
        g = pd.DataFrame({"c": code.astype(int).astype(str), "w": w, "s": w * w}).groupby("c")[["w", "s"]].sum(); mine = g.w ** 2 / g.s; worst[f"{k} {key}"] = (len(mine), float(max(abs(mine[c] / v - 1) for c, v in pub[k][key].items())))
say("effective homes against the published figures, areas and largest relative gap", worst)
for s in (36, 34, 9):
    k = h.state_fips.to_numpy() == s; say("state", s, "homes", int(k.sum()), "weight start", w0[k].sum(), "end", h.w_end[k].sum())
keep = np.isin(h.state_fips, STATES) if STATES else np.ones(n, bool); pos = np.flatnonzero(keep); h["pos"] = -1; h.loc[keep, "pos"] = np.arange(len(pos)); h.astype({c: str for c in ("household_spine", "county_fips", "county_fips_2023")}).to_parquet(out / "homes.parquet"); del f, d, p
if not STATES:
    json.dump({"homes": n, "size": size}, open(out / "nation.json", "w")); say("whole nation: the blocks are cut by the jobs that use them"); sys.exit(0)
r = LegacyCalibratedUSH5Households(down / "local.h5", expected_sha256=SHA["local.h5"]); frame = r.select(pos); r.close(); say("selected", frame.n("household"), "homes", frame.n("person"), "people")
frame, dropped = T.project_input_only(frame); say("held back", {k: len(v) for k, v in dropped.items()}); names = set(PolicyEngineUSEngine().variables())
blank = {f"{e}.{c}": int(frame.table(e)[c].isna().sum()) for e in frame.entities for c in set(frame.table(e).columns) & names if frame.table(e)[c].isna().any()}; say("engine inputs with blanks", blank); assert not blank
ids = frame.table("household")["household_id"].to_numpy().copy(); assert (ids == h.household_id.to_numpy()[pos]).all(); pp = pd.Index(ids).get_indexer(frame.table("person")["person_household_id"].to_numpy())
T.assert_group_entities_nest_in_households(frame); T.assert_medicaid_claiming_tax_units_local(frame, work="target rows")
files = MaterializeChunkFiles.write(out / "chunks", (T._household_chunk(frame, ids, pp, i, low, size) for i, low in enumerate(range(0, len(ids), size))))
json.dump([[Path(a).name, b] for a, b in files.files], open(out / "chunks.json", "w")); say("blocks", len(files))
