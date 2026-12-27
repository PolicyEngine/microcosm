"""A made-up surface with all 51 state rental rows, to see that pairs.py runs. usage: toy.py <surface> <list of net incomes>"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); g = np.random.default_rng(0); n = 6000
net = [r for r in json.load(open(sys.argv[2]))["rows"] if r["kind"] == "rental"] if len(sys.argv) > 2 else [{"name": f"x.state_broad.{i:02d}.rental", "net": 1e8 * (1 + i)} for i in range(51)]
st = g.integers(0, 51, n); w0 = g.lognormal(4, 1, n); rent = np.where(g.random(n) < .4, g.normal(3e3, 2e4, n), 0).astype(np.float32); agi = g.lognormal(11, 1, n).astype(np.float32)
h = pd.DataFrame({"household_spine": g.choice(["asec_puf", "acs_2024_1yr"], n), "state_fips": st + 1, "congressional_district_geoid": (st + 1) * 100 + g.integers(1, 4, n), "w0": w0, "w_end": w0 * g.lognormal(0, .5, n), "rent_gain": np.maximum(rent, 0).astype(float), "rent_loss": np.minimum(rent, 0).astype(float), "farm_rent_income": 1.0})
inv = {m: np.where(g.random(n) < p, g.lognormal(6, 1.5, n), 0).astype(np.float32) for m, p in (("taxable_interest_amount", .5), ("tax_exempt_interest_amount", .1), ("ordinary_dividends_amount", .3))}
rows, mat = [], []
def row(name, v, t=None):
    s = float(v @ w0); mat.append(v.astype(np.float32)); rows.append({"name": name, "target": s * 1.05 if t is None else t, "start": s, "end": s, "loss_weight": 1.0})
for i, r in enumerate(net): row(r["name"], rent * (st == i), t=r["net"] * 1e-3); row(r["name"].replace("rental_royalty_income_amount", "adjusted_gross_income"), agi * (st == i)); [row(r["name"].replace("rental_royalty_income_amount", m), v * (st == i)) for m, v in inv.items()]; row(f"homes.{i}", np.ones(n) * (st == i))
sparse.save_npz(out / "matrix.npz", sparse.csr_matrix(np.array(mat))); h.to_parquet(out / "homes.parquet"); json.dump({"rows": rows}, open(out / "rows.json", "w"))
