"""One block, one fill, one year. usage: own_block.py <h5> <block> <stored|survey|both> <year> <fills.npz or -> <out folder>
Saves tax-unit and household columns. Prints pass or fail and the time only."""
import os, resource, sys, time
from importlib.metadata import version
import numpy as np, pandas as pd
from policyengine_us import Microsimulation
from policyengine_us.data.dataset_schema import USSingleYearDataset
from microcosm.build.us_runtime.household_batches import checked_batch_engine
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BLOCKS, OUT6, index, reader
assert version("policyengine-us") == "2.180.7" and version("policyengine-core") == "3.43.0"
h5, b, name, year, fills, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6]
t0, rows = time.time(), reader(h5); hh, pp, ph, heads, block = index(rows); mine, who = block == b, block[ph] == b
people = rows("person", who); assert (people.person_id.values == pp.person_id.values[who]).all()
given = people.real_estate_taxes.values.astype(float)
if name != "stored":
    z = np.load(fills); assert (z["person_id"] == pp.person_id.values).all(); given = z[name][who]; people["real_estate_taxes"] = given.astype(people.real_estate_taxes.dtype)
tables = {"person": people, "household": rows("household", mine)}
for u in ("tax_unit", "spm_unit", "family", "marital_unit"):
    tables[u] = rows(u, np.isin(rows(u, columns=[f"{u}_id"])[f"{u}_id"].values, people[f"person_{u}_id"].values))
STORED = {"salt", "salt_deduction", "itemized_taxable_income_deductions", "tax_unit_itemizes", "tax_unit_is_filer", "income_tax", "state_income_tax", "snap"}
assert not STORED & {c for t in tables.values() for c in t.columns}, "the file stores a figure the test needs computed"
sim = Microsimulation(dataset=USSingleYearDataset(**tables, time_period=2024), dataset_end_year=max(year, 2024)); n = int(mine.sum())
with checked_batch_engine(sim, refuse_population_aggregates=True, batch=b, batches=BLOCKS, work="owners' property tax", remedy="so its value is wrong.") as engine:
    v = lambda x: np.asarray(engine.calculate(x, year).values)
    f = lambda x: v(x).astype(float)
    assert (v("household_id") == hh.household_id.values[mine]).all() and (v("person_id") == people.person_id.values).all(), "order"
    paid = f("real_estate_taxes"); r = paid[given > 0] / given[given > 0]; assert (paid[given == 0] == 0).all() and (not len(r) or (np.ptp(r) < 1e-4 * r.mean() and (year != 2024 or abs(r.mean() - 1) < 1e-5))), "the property tax didn't take"
    unit = v("tax_unit_id"); pu = pd.Series(np.arange(len(unit)), index=unit).loc[people.person_tax_unit_id.values].values; local = ph[who] - np.flatnonzero(mine)[0]
    home = np.full(len(unit), -1); home[pu] = local; assert (home >= 0).all() and (home[pu] == local).all(), "a tax unit in two households"
    people6 = sum(np.where(np.nan_to_num(people[c].values.astype(float)) > 0, 1, 0) for c in OUT6 if c in people); assert sum(c in people for c in OUT6) >= 5, "Schedule A columns"
    result = {"tax_unit_id": unit, "home": home, "household_id": hh.household_id.values[mine], "itemizes": v("tax_unit_itemizes").astype(bool), "filer": v("tax_unit_is_filer").astype(bool), "salt_deduction": f("salt_deduction"),
              "property_tax": np.bincount(pu, paid, minlength=len(unit)), "schedule_a": np.bincount(pu, people6, minlength=len(unit)) > 0, "income_tax": f("income_tax"),
              "state_income_tax": f("state_income_tax"), "medical": f("medical_expense_deduction"), "weight": f("tax_unit_weight")}
    if name == "stored" and year == 2024:
        add = lambda x: np.bincount(local, f(x), minlength=n); snap = np.asarray(engine.calculate("snap", year, map_to="household").values).astype(float) > 0
        os.makedirs(f"{out}/draw", exist_ok=True); pd.DataFrame({"household_id": hh.household_id.values[mine], "income": sum(add(x) for x in ("market_income", "social_security", "unemployment_compensation")), "old": np.bincount(local, v("age") >= 65, minlength=n) > 0, "snap": snap}).to_parquet(f"{out}/draw/draw-{b:02d}.parquet")
assert all(np.isfinite(x).all() for x in result.values() if x.dtype.kind == "f")
os.makedirs(f"{out}/units", exist_ok=True); np.savez_compressed(f"{out}/units/{name}-{year}-{b:02d}.npz", **result)
print(f"block {b} {name} {year}: pass, {time.time() - t0:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True)
