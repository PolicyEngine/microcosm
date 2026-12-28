"""Per home of one public file, 2024: how many months a year a family gets TANF in the model. usage: score.py <blocks folder> <block> <out folder>. The public log gets names, pass or fail and the time."""
import glob, os, sys, time
from importlib.metadata import version
import numpy as np, pandas as pd
from policyengine_us.variables.gov.hhs.tanf.cash.tanf_if_takes_up import STATE_TANF_VARIABLES
from policyengine_us import CountryTaxBenefitSystem, Microsimulation
from policyengine_us.data.dataset_schema import USSingleYearDataset
from microcosm.build.us_runtime.household_batches import checked_batch_engine
root, block, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; Y, t0 = 2024, time.time(); folder = f"{root}/block-{block:02d}"; assert version("policyengine-us") == "2.180.7"
read = lambda e: pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{folder}/{e}-*.parquet"))], ignore_index=True)
tables = {e: read(e) for e in ("person", "household", "tax_unit", "spm_unit", "family", "marital_unit")}; system = CountryTaxBenefitSystem()
for t in tables.values():                                # a blank means unknown: the model's own default, as in the comparison
    for c in t.columns:
        if c in system.variables and t[c].isna().any():
            v = system.variables[c]; d = v.default_value; d = d.name if hasattr(d, "name") else d; t[c] = t[c].astype(object).where(t[c].notna(), d).astype(t[c].dtype if t[c].dtype.kind == "f" else object)
people = tables["person"]; hid = tables["household"].household_id.values; n = len(hid); ph = pd.Series(np.arange(n), index=hid).loc[people.person_household_id.values].values
sim = Microsimulation(dataset=USSingleYearDataset(**{k: v.copy() for k, v in tables.items()}, time_period=Y), dataset_end_year=Y, spm={"geography_kind": "county"})
with checked_batch_engine(sim, refuse_population_aggregates=True, batch=block, batches=64, work="resources step by step", remedy="so its value is wrong.") as e:
    v = lambda x: np.asarray(e.calculate(x, Y).values).astype(float); s = lambda x: np.asarray(e.calculate(x, Y, map_to="spm_unit").values).astype(float)
    assert (v("household_id") == hid).all() and (v("person_id") == people.person_id.values).all(), "order"
    unit = v("spm_unit_id"); could, paid = v("tanf_if_takes_up"), v("tanf"); home = pd.Series(ph, index=people.person_spm_unit_id.values).groupby(level=0).first().loc[unit].values
    amount = np.zeros((12, len(unit))); yearly = []
    for name in STATE_TANF_VARIABLES:
        if str(system.variables[name].definition_period).lower().endswith("month"): amount += np.stack([np.asarray(e.calculate(name, f"{Y}-{m:02d}").values).astype(float) for m in range(1, 13)])
        else: x = v(name); amount += x / 12; yearly.append(name)
assert np.allclose(amount.sum(0), could, atol=1.0), "the months don't add up to the year"
print("states with a yearly rule:", len(yearly), " ".join(yearly), flush=True)
months = (amount > 0).sum(0); F = lambda x: np.bincount(home, x.astype(float), minlength=n).astype(np.float32); r = {"household_id": hid, "state": tables["household"].state_fips.to_numpy(int), "weight": tables["household"].household_weight.to_numpy(float)}
r["could_ever"], r["could_months"], r["paid_ever"], r["paid_months"] = F(could > 0), F(months * (could > 0)), F(paid > 0), F(months * (paid > 0)); r["could_all_year"], r["paid_all_year"], r["paid_dollars"] = F((could > 0) & (months == 12)), F((paid > 0) & (months == 12)), F(paid)
os.makedirs(out, exist_ok=True); np.savez_compressed(f"{out}/b{block:02d}.npz", **r); print(f"block {block}: {len(r)} columns, {n} homes, {time.time() - t0:.0f} s", flush=True)
