"""Whose records make the states' rental income wrong? December's public state and district file at the weights its solve started from. Totals by state and kind of record only. usage: who.py <downloads> <surface> <out>"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from common import *
from microcosm.build.us_runtime.h5_io import load_legacy_calibrated_us_h5_columns
down, src, out = map(Path, sys.argv[1:4]); t0 = time.time(); say = lambda *a: print(f"{time.time() - t0:6.0f}s", *a, flush=True)
PARTS = ["taxable_interest_income", "tax_exempt_interest_income", "qualified_dividend_income", "non_qualified_dividend_income", "rental_income", "farm_rent_income", "estate_income"]; ANSWER = "acs_interest_dividend_rental_income"
f = load_legacy_calibrated_us_h5_columns(down / "local.h5", {"household": ["household_spine", "household_support_clone_index", "state_fips"], "person": [*PARTS, ANSWER, "RNT_VAL", "tax_unit_role_input", "age"]}, expected_sha256=SHA["local.h5"])
H, P = f.table("household"), f.table("person"); g = pd.read_parquet(src / "homes.parquet"); assert (g.household_id.to_numpy() == H["household_id"].to_numpy()).all(); w0 = g.w0.to_numpy(float); w1 = f.weights_for("household").values.astype(float)
at = pd.Index(H["household_id"]).get_indexer(P["person_household_id"]); assert (at >= 0).all(); w, we, st = w0[at], w1[at], H["state_fips"].to_numpy()[at].astype(int); say("people", len(P), "roles", P["tax_unit_role_input"].astype(str).value_counts().to_dict())
spine = H["household_spine"].astype(str).to_numpy()[at]; clone = pd.to_numeric(H["household_support_clone_index"], errors="coerce").fillna(0).to_numpy()[at].astype(int); role = np.array([(v.decode() if isinstance(v, bytes) else str(v)).upper() for v in P["tax_unit_role_input"]]); acs = spine == "acs_2024_1yr"
assert set(role[acs]) <= {"HEAD", "SPOUSE", "DEPENDENT"}, set(role[acs]); head = np.isin(role, ["HEAD", "SPOUSE"]); age = P["age"].to_numpy(float); kind = np.select([acs & head & (age >= 15), acs, clone == 0, clone == 1], ["acs head or spouse", "acs other", "cps", "tax copy"], "gains copy")
x = {c: np.nan_to_num(P[c].to_numpy(float)) for c in PARTS}; rent = x["rental_income"]; a_raw = P[ANSWER].to_numpy(float); say("blank answers on acs people", int(np.isnan(a_raw[acs]).sum()), "of", int(acs.sum())); a = np.nan_to_num(a_raw); draws = np.column_stack([x[c] for c in PARTS]); total = draws.sum(1)
# the rule January has for dependents (acs_local_dependent_income._reconcile), here for every acs person: positive draws share the own answer, none left -> interest, a negative answer is rent
pos = np.maximum(draws, 0); s = pos.sum(1); target = np.maximum(a, 0); scale = np.divide(target, s, out=np.zeros_like(target), where=s > 0); split = pos * scale[:, None]; none = (s == 0) & (target > 0); split[none, 0] = target[none]; split[a < 0, PARTS.index("rental_income")] = a[a < 0]; assert np.allclose(split[acs].sum(1), a[acs], atol=.01)
own = np.where(acs, split[:, PARTS.index("rental_income")], rent)
irs = {r["name"].split(".state_broad.")[1].split(".")[0]: r for r in json.loads((Path(__file__).parent / "us_net_income_loss_scales.json").read_text())["rows"] if r["kind"] == "rental"}
rows = {r["name"]: r for r in json.loads((src / "rows.json").read_text())["rows"]}
def kish(v): v = np.abs(v[v != 0]); return float(v.sum() ** 2 / (v ** 2).sum()) if len(v) else 0.0
def about(m, v):
    r, q = v[m], w[m]; k = r * q; o = np.sort(np.abs(k))[::-1]
    return {"gains": float(k[k > 0].sum()), "losses": float(k[k < 0].sum()), "end": float((r * we[m]).sum()), "gainers": float(q[r > 0].sum()), "losers": float(q[r < 0].sum()), "gain records": int((r > 0).sum()), "loss records": int((r < 0).sum()), "effective gain records": kish(k[k > 0]), "effective loss records": kish(k[k < 0]), "top 10 share": float(o[:10].sum() / max(o.sum(), 1))}
def answers(m):
    r, q, y, c = rent[m], w[m], a[m], total[m]
    return {"people": float(q.sum()), "with an answer above zero": float(q[y > 0].sum()), "with an answer below zero": float(q[y < 0].sum()), "answer": float((y * q).sum()), "answer below zero": float((np.minimum(y, 0) * q).sum()), "drawn parts": float((c * q).sum()),
            "drawn rent of people who answered zero": [float((np.maximum(r, 0) * q)[y == 0].sum()), float((np.minimum(r, 0) * q)[y == 0].sum())], "drawn rent of people with an answer above zero": [float((np.maximum(r, 0) * q)[y > 0].sum()), float((np.minimum(r, 0) * q)[y > 0].sum())], "drawn rent of people with an answer below zero": [float((np.maximum(r, 0) * q)[y < 0].sum()), float((np.minimum(r, 0) * q)[y < 0].sum())],
            "drawn gains above the own answer": float((np.maximum(np.maximum(r, 0) - np.maximum(y, 0), 0) * q).sum()), "split": {p: [float((np.maximum(split[m][:, i], 0) * q).sum()), float((np.minimum(split[m][:, i], 0) * q).sum())] for i, p in enumerate(PARTS)}, "drawn": {p: [float((np.maximum(draws[m][:, i], 0) * q).sum()), float((np.minimum(draws[m][:, i], 0) * q).sum())] for i, p in enumerate(PARTS)}}
from microcosm.calibrate.geography_constants import US_STATE_POSTAL_TO_NUMERIC_FIPS as FIPS
R = {}
for name, r in irs.items():
    k = st == int(FIPS[name.upper()]); t = rows[r["name"]]["target"]; R[name] = {"target": t, "net 2023": r["net"], "returns 2023": r["returns"], "start of the row": rows[r["name"]]["start"], "kinds": {z: about(k & (kind == z), rent) for z in ("acs head or spouse", "acs other", "cps", "tax copy", "gains copy")}, "acs rent if the own answer is split": {z: about(k & (kind == z), own) for z in ("acs head or spouse", "acs other")}, "acs answers": {z: answers(k & (kind == z)) for z in ("acs head or spouse", "acs other")}}
out.mkdir(parents=True, exist_ok=True); json.dump(R, open(out / "who.json", "w"), indent=1); tot = lambda z: [round(sum(v["kinds"][z][q] for v in R.values()) / 1e9, 1) for q in ("gains", "losses")]; say({z: tot(z) for z in ("acs head or spouse", "acs other", "cps", "tax copy", "gains copy")})
