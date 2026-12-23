"""One block, one version of the file, one SALT policy, one year. Saves household columns. Prints pass or fail and the time only: the log is public.

usage: run_block.py <blocks folder> <block> <version> <policy> <year> <out folder>
"""
import glob, os, resource, sys, time
from importlib.metadata import version
import numpy as np, pandas as pd
from policyengine_us import Microsimulation
from policyengine_us.data.dataset_schema import USSingleYearDataset
from policyengine_core.reforms import Reform
from microcosm.build.us_runtime.household_batches import checked_batch_engine

assert version("policyengine-us") == "2.180.7" and version("policyengine-core") == "3.43.0"
SALT, FOREVER = "gov.irs.deductions.itemized.salt_and_real_estate", "2026-01-01.2100-12-31"
STATUS = ("SINGLE", "JOINT", "HEAD_OF_HOUSEHOLD", "SURVIVING_SPOUSE", "SEPARATE")
POLICY = {"current": None,
          "cap10": {f"{SALT}.cap.{s}": {FOREVER: 5_000 if s == "SEPARATE" else 10_000} for s in STATUS},
          "nocap": {**{f"{SALT}.cap.{s}": {FOREVER: np.inf} for s in STATUS}, f"{SALT}.phase_out.in_effect": {FOREVER: False}}}
root, block, name, policy, year, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
t0, folder = time.time(), f"{root}/block-{block:02d}"
read = lambda e: pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{folder}/{e}-*.parquet"))], ignore_index=True)
tables = {e: read(e) for e in ("person", "household", "tax_unit", "spm_unit", "family", "marital_unit")}
people = tables["person"]; fills = [c for c in people if c.startswith("fill_")]; given = people["real_estate_taxes"].to_numpy(float)
if name != "published":
    given = people[f"fill_{name}"].to_numpy(float); people["real_estate_taxes"] = given.astype(people.real_estate_taxes.dtype)
tables["person"] = people = people.drop(columns=fills)
data = USSingleYearDataset(**tables, time_period=2024)
reform = Reform.from_dict(POLICY[policy], country_id="us") if POLICY[policy] else None
sim = Microsimulation(dataset=data, reform=reform, dataset_end_year=max(year, 2024))
hid = tables["household"].household_id.values; pos = pd.Series(np.arange(len(hid)), index=hid); n = len(hid)
with checked_batch_engine(sim, refuse_population_aggregates=True, batch=block, batches=64, work="SALT by district", remedy="so its value is wrong.") as engine:
    v = lambda x: np.asarray(engine.calculate(x, year).values)
    assert (v("household_id") == hid).all() and (v("person_id") == people.person_id.values).all(), "order"
    w = v("household_weight").astype(float); base = tables["household"].household_weight.to_numpy(float); ratio = w[base > 0] / base[base > 0]; assert np.ptp(ratio) < 1e-5 * ratio.mean() and (year != 2024 or abs(ratio.mean() - 1) < 1e-6), "weights"
    ret = v("real_estate_taxes").astype(float); r = ret[given > 0] / given[given > 0]; assert (ret[given == 0] == 0).all() and (not len(r) or np.ptp(r) < 1e-4 * r.mean()) and (year != 2024 or not len(r) or abs(r.mean() - 1) < 1e-5), "the property tax didn't take"
    unit = v("tax_unit_id"); at = pd.Series(np.arange(len(unit)), index=unit); pu = at.loc[people.person_tax_unit_id.values].values
    home = np.full(len(unit), -1); home[pu] = pos.loc[people.person_household_id.values].values; assert (home >= 0).all() and (home[pu] == pos.loc[people.person_household_id.values].values).all(), "a tax unit in two households"
    item = v("tax_unit_itemizes").astype(bool) & v("tax_unit_is_filer").astype(bool)
    h = lambda x, m=None: np.bincount(home, np.where(m, x, 0) if m is not None else x, minlength=n).astype(np.float32)
    salt, ded = v("salt").astype(float), v("salt_deduction").astype(float)
    result = {"household_id": hid, "weight_factor": np.array([ratio.mean()]), "itemizers": h(item.astype(float)), "salt_claimers": h((item & (ded > 0)).astype(float)), "salt_before_cap": h(salt, item), "salt_deduction": h(ded, item),
              "real_estate_claimed": h(np.bincount(pu, ret, minlength=len(unit)), item), "real_estate_claimers": h((item & (np.bincount(pu, ret, minlength=len(unit)) > 0)).astype(float)), "salt_before_cap_everyone": h(salt),
              "income_tax": h(v("income_tax").astype(float)), "state_income_tax": h(v("state_income_tax").astype(float))}
assert all(np.isfinite(x).all() for x in result.values() if x.dtype.kind == "f")
os.makedirs(out, exist_ok=True); np.savez_compressed(f"{out}/{name}-{policy}-{year}-{block:02d}.npz", **result)
print(f"block {block} {name} {policy} {year}: pass, {time.time() - t0:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True)
