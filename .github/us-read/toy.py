"""A made-up surface, to see that solve.py runs. usage: toy.py <surface>"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); g = np.random.default_rng(0); n = 3000
st = g.choice([36, 34, 9], n); hc = st * 1000 + g.choice([1, 3, 5], n); w0 = g.lognormal(4, 1, n); rent = np.where(g.random(n) < .2, g.normal(3e3, 2e4, n), 0).astype(np.float32); agi = g.lognormal(11, 1, n).astype(np.float32); size = g.integers(1, 5, n)
h = pd.DataFrame({"household_spine": g.choice(["asec_puf", "acs_2024_1yr"], n), "state_fips": st, "county_fips_2023": hc.astype(str), "w0": w0, "w_end": w0 * g.lognormal(0, .5, n), "size": size, "rent_gain": np.maximum(rent, 0).astype(float), "rent_loss": np.minimum(rent, 0).astype(float), "farm_rent_income": 1.0, "farm_operations_income": 2.0})
rows, mat = [], []
def row(name, fam, lev, m, v, unit="usd", t=None):
    s = float(v @ w0); t = s * 1.05 if t is None else t; mat.append(v.astype(np.float32)); rows.append({"name": name, "family": fam, "metadata": {"ledger_geography_level": lev, "ledger_measure_unit": unit, **m}, "target": t, "start": s, "end": t, "loss_weight": 1.0})
for s, a in ((36, "ny"), (34, "nj"), (9, "ct")):
    k = st == s; m = {"state_fips": f"{s:02d}"}; row(f"irs_soi.ty2023.historic_table_2.state_broad.{a}.all.rental_royalty_income_amount", "irs_soi", "state", m, rent * k, t=-1e4 if s == 36 else 1e4); row(f"irs_soi.ty2023.historic_table_2.state_broad.{a}.all.adjusted_gross_income", "irs_soi", "state", m, agi * k); row(f"pop_state_{s:02d}", "census_population", "state", m, size * k, "count")
    for c in (1, 3, 5): row(f"county_{s:02d}{c:03d}__irs_soi.x.adjusted_gross_income", "irs_soi", "county", {"county_fips": f"{s:02d}{c:03d}"}, agi * (hc == s * 1000 + c))
sparse.save_npz(out / "matrix.npz", sparse.csr_matrix(np.array(mat))); h.to_parquet(out / "homes.parquet"); json.dump({"rows": rows, **({"all_rows": len(rows), "loss_weight_sum": float(len(rows)), "nation": float(w0.sum())} if len(sys.argv) > 2 else {"all_rows": 100, "loss_weight_sum": 100.0, "nation": float(w0.sum() * 10)})}, open(out / "rows.json", "w"))
