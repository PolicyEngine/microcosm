"""Checks 2 and 4. (2) ACS heads' parts made to sum to the own answer, drawn losses kept. (4) How rent, interest and dividends split by state in the CPS's own answers, in the tax copies and on ACS heads. Sums by state only. usage: own.py <downloads> <surface> <out>"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from common import *
PARTS = ["taxable_interest_income", "tax_exempt_interest_income", "qualified_dividend_income", "non_qualified_dividend_income", "rental_income", "farm_rent_income", "estate_income"]; ANSWER = "acs_interest_dividend_rental_income"; RAW = ["INT_VAL", "DIV_VAL", "RNT_VAL"]; I = PARTS.index("rental_income")
def net_split(d, a):
    """Rows of parts d that sum to the answer a. Zero answer: nothing. Losses stay as drawn and the gains are scaled to make up the rest; where the answer is below the drawn losses, the losses are scaled to it and gains go; no gains to scale: interest; a loss nobody drew: rent."""
    g, l = np.maximum(d, 0), np.minimum(d, 0); G, L = g.sum(1), l.sum(1); out = np.zeros_like(d); rest = a - L
    up = (a != 0) & (rest >= 0); m = up & (G > 0); out[m] = l[m] + g[m] * (rest[m] / G[m])[:, None]; m = up & (G == 0); out[m] = l[m]; out[m, 0] += rest[m]
    m = (a < 0) & (rest < 0) & (L < 0); out[m] = l[m] * (a[m] / L[m])[:, None]; m = (a < 0) & (L == 0); out[m] = 0; out[m, I] = a[m]
    assert np.allclose(out.sum(1), a, atol=.01), "parts and answer differ"; return out
t = net_split(np.array([[10., 0, 0, 0, 30, 0, 0], [10, 0, 0, 0, -30, 0, 0], [0, 0, 0, 0, -30, 0, 0], [0, 0, 0, 0, 0, 0, 0], [5, 0, 0, 0, 5, 0, 0], [0, 0, 0, 0, 7, 0, 0], [0, 0, 0, 0, -9, 0, 0]]), np.array([20., 20, -60, -5, 0, -4, 6])); assert t[0, I] == 15 and t[0, 0] == 5 and t[1, I] == -30 and t[1, 0] == 50 and t[2, I] == -60 and t[3, I] == -5 and not t[4].any() and t[5, I] == -4 and t[6, I] == -9 and t[6, 0] == 15
if __name__ == "__main__":
    from microcosm.build.us_runtime.h5_io import load_legacy_calibrated_us_h5_columns
    from microcosm.calibrate.geography_constants import US_STATE_POSTAL_TO_NUMERIC_FIPS as FIPS
    down, src, out = map(Path, sys.argv[1:4]); t0 = time.time(); say = lambda *a: print(f"{time.time() - t0:6.0f}s", *a, flush=True)
    f = load_legacy_calibrated_us_h5_columns(down / "local.h5", {"household": ["household_spine", "household_support_clone_index", "state_fips"], "person": [*PARTS, ANSWER, *RAW, "tax_unit_role_input", "age"]}, expected_sha256=SHA["local.h5"])
    H, P = f.table("household"), f.table("person"); g = pd.read_parquet(src / "homes.parquet"); assert (g.household_id.to_numpy() == H["household_id"].to_numpy()).all()
    at = pd.Index(H["household_id"]).get_indexer(P["person_household_id"]); assert (at >= 0).all(); w, st = g.w0.to_numpy(float)[at], H["state_fips"].to_numpy()[at].astype(int)
    acs = H["household_spine"].astype(str).to_numpy()[at] == "acs_2024_1yr"; clone = pd.to_numeric(H["household_support_clone_index"], errors="coerce").fillna(0).to_numpy()[at].astype(int); role = np.array([(v.decode() if isinstance(v, bytes) else str(v)).upper() for v in P["tax_unit_role_input"]]); head = np.isin(role, ["HEAD", "SPOUSE"]) & (P["age"].to_numpy(float) >= 15)
    kind = np.select([acs & head, acs, clone == 0, clone == 1], ["acs head or spouse", "acs other", "cps", "tax copy"], "gains copy"); d = np.nan_to_num(np.column_stack([P[c].to_numpy(float) for c in PARTS])); a = np.nan_to_num(P[ANSWER].to_numpy(float)); raw = np.nan_to_num(np.column_stack([P[c].to_numpy(float) for c in RAW])); say("loaded", len(P), {c: int((raw[:, i] != 0).sum()) for i, c in enumerate(RAW)})
    own = d.copy(); m = acs & head; own[m] = net_split(d[m], a[m]); BANDS = [0, 1e3, 1e4, 5e4, 1e5, 2.5e5, 5e5, np.inf]
    two = lambda v, q: [float((np.maximum(v, 0) * q).sum()), float((np.minimum(v, 0) * q).sum())]; R = {}
    for s, code in FIPS.items():
        k = st == int(code); Z = R[s.lower()] = {}
        if not k.any(): del R[s.lower()]; continue
        for z in ("acs head or spouse", "acs other", "cps", "tax copy", "gains copy"):
            n = k & (kind == z); q = w[n]; Z[z] = {"people": float(q.sum()), "drawn": {p: two(d[n, i], q) for i, p in enumerate(PARTS)}}
            if z == "acs head or spouse":
                r = d[n, I]; Z[z] |= {"answer": two(a[n], q), "own": {p: two(own[n, i], q) for i, p in enumerate(PARTS)}, "gains by size of the draw": [[float((r * q)[(r > lo) & (r <= hi)].sum()), int(((r > lo) & (r <= hi)).sum())] for lo, hi in zip(BANDS, BANDS[1:])], "answer by size": [[float((a[n] * q)[(a[n] > lo) & (a[n] <= hi)].sum()), float((np.maximum(r, 0) * q)[(a[n] > lo) & (a[n] <= hi)].sum()), float((np.maximum(d[n], 0).sum(1) * q)[(a[n] > lo) & (a[n] <= hi)].sum())] for lo, hi in zip(BANDS, BANDS[1:])]}
            if z == "cps": Z[z]["own answers"] = {c: two(raw[n, i], q) + [int((raw[n, i] != 0).sum())] for i, c in enumerate(RAW)}
    out.mkdir(parents=True, exist_ok=True); json.dump(R, open(out / "own.json", "w"), indent=1); say(len(R), "states")
