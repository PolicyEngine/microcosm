"""One block, one version of the file, one SALT policy, one year. Saves household columns. Prints pass or fail and the time only: the log is public.

usage: run_block.py <blocks folder> <block> <version> <policy> <year> <out folder>
"""
import glob, os, resource, sys, time
from importlib.metadata import version
import numpy as np, pandas as pd
from policyengine_us import Microsimulation
from policyengine_us.data.dataset_schema import USSingleYearDataset
from policyengine_us.tools.calculate_chunked import _household_positions
from policyengine_core.reforms import Reform
from microcosm.build.us_runtime.household_batches import checked_batch_engine

assert version("policyengine-us") == "2.180.7" and version("policyengine-core") == "3.43.0"
SALT, FOREVER = "gov.irs.deductions.itemized.salt_and_real_estate", "2026-01-01.2100-12-31"
STATUS = ("SINGLE", "JOINT", "HEAD_OF_HOUSEHOLD", "SURVIVING_SPOUSE", "SEPARATE")
POLICY = {"current": None,
          "cap10": {f"{SALT}.cap.{s}": {FOREVER: 5_000 if s == "SEPARATE" else 10_000} for s in STATUS},
          "nocap": {**{f"{SALT}.cap.{s}": {FOREVER: np.inf} for s in STATUS}, f"{SALT}.phase_out.in_effect": {FOREVER: False}}}
root, block, name, policy, year, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
assert policy == "current", "this rerun is for current law only"
t0, folder = time.time(), f"{root}/block-{block:02d}"
read = lambda e: pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{folder}/{e}-*.parquet"))], ignore_index=True)
tables = {e: read(e) for e in ("person", "household", "tax_unit", "spm_unit", "family", "marital_unit")}
people = tables["person"]; fills = [c for c in people if c.startswith("fill_")]; given = people["real_estate_taxes"].to_numpy(float)
if name != "published":
    given = people[f"fill_{name}"].to_numpy(float); people["real_estate_taxes"] = given.astype(people.real_estate_taxes.dtype)
tables["person"] = people = people.drop(columns=fills)
STORED = {"salt", "salt_cap", "salt_deduction", "itemized_taxable_income_deductions", "tax_unit_itemizes", "tax_unit_is_filer", "files_return_for_aca_ptc", "adjusted_gross_income", "income_tax", "state_income_tax", "exemptions", "agi_plus_section_911_931_933_exclusions"}
assert not STORED & {c for t in tables.values() for c in t.columns}, "the file stores a figure the test needs computed"
data = USSingleYearDataset(**tables, time_period=2024); _household_positions(data)          # the engine's own check that no unit or claim crosses households
reform = Reform.from_dict(POLICY[policy], country_id="us") if POLICY[policy] else None
sim = Microsimulation(dataset=data, reform=reform, dataset_end_year=max(year, 2024))
hid = tables["household"].household_id.values; pos = pd.Series(np.arange(len(hid)), index=hid); n = len(hid)
with checked_batch_engine(sim, refuse_population_aggregates=True, batch=block, batches=64, work="SALT by district", remedy="so its value is wrong.") as engine:
    v = lambda x: np.asarray(engine.calculate(x, year).values)
    assert (v("household_id") == hid).all() and (v("person_id") == people.person_id.values).all(), "order"
    w = v("household_weight").astype(float); base = tables["household"].household_weight.to_numpy(float); ratio = w[base > 0] / base[base > 0]; heads = sim.tax_benefit_system.parameters.calibration.gov.census.populations.total; factor = float(heads(f"{year}-01-01") / heads("2024-01-01")); assert abs(w.sum() / base.sum() / factor - 1) < 1e-5, "weights didn't grow with the population"; assert np.ptp(ratio) < 1e-5 * ratio.mean() and (year != 2024 or abs(ratio.mean() - 1) < 1e-6), "weights"
    ret = v("real_estate_taxes").astype(float); r = ret[given > 0] / given[given > 0]; assert (ret[given == 0] == 0).all() and (not len(r) or np.ptp(r) < 1e-4 * r.mean()) and (year != 2024 or not len(r) or abs(r.mean() - 1) < 1e-5), "the property tax didn't take"
    cpi = sim.tax_benefit_system.parameters.gov.bls.cpi.cpi_u; rise = float(cpi(f"{year}-01-01") / cpi("2024-01-01")); grew = float(ret.sum() / given.sum()) if len(r) else rise; assert abs(grew / rise - 1) < 1e-3, "property tax didn't grow with prices"
    unit = v("tax_unit_id"); at = pd.Series(np.arange(len(unit)), index=unit); pu = at.loc[people.person_tax_unit_id.values].values
    home = np.full(len(unit), -1); home[pu] = pos.loc[people.person_household_id.values].values; assert (home >= 0).all() and (home[pu] == pos.loc[people.person_household_id.values].values).all(), "a tax unit in two households"
    # The cap and the deduction, worked out here from the law, must be what the engine used.
    filing = np.asarray(engine.calculate("filing_status", year, decode_enums=True).values).astype(str); assert set(filing) <= set(STATUS), "filing status names"
    paid = np.bincount(pu, ret, minlength=len(unit)); state = v("state_and_local_sales_or_income_tax").astype(float); assert np.allclose(v("salt").astype(float), state + paid, rtol=1e-4, atol=1), "SALT isn't state tax plus property tax"
    part = np.where(filing == "SEPARATE", .5, 1.); magi = v("agi_plus_section_911_931_933_exclusions").astype(float); salt, ded, cap = v("salt").astype(float), v("salt_deduction").astype(float), v("salt_cap").astype(float)
    if policy == "nocap": want = np.full(len(unit), np.inf); assert np.isposinf(cap).all(), "the cap is still there"
    else:
        want = part * (10_000. if policy == "cap10" or year == 2024 else np.maximum(10_000, 40_400 - .3 * np.maximum(0, magi - 505_000 * part))); assert np.allclose(cap, want, rtol=1e-4, atol=1), "the cap isn't the law's"
    room = np.maximum(0, v("adjusted_gross_income").astype(float) - v("exemptions").astype(float)); assert np.allclose(ded, np.minimum(want, np.minimum(salt, room)), rtol=1e-4, atol=1), "the deduction isn't the smaller of the two"
    # The release's district rows also count a unit that files only to claim the premium tax credit (SOI_FILER_VARIABLE).
    files, narrow = v("files_return_for_aca_ptc").astype(bool), v("tax_unit_is_filer").astype(bool); assert not (narrow & ~files).any(), "a filer by one rule and not by the wider one"
    item = v("tax_unit_itemizes").astype(bool) & files; item_narrow = v("tax_unit_itemizes").astype(bool) & narrow
    h = lambda x, m=None: np.bincount(home, np.where(m, x, 0) if m is not None else x, minlength=n).astype(float)
    result = {"household_id": hid, "weight_factor": np.array([factor]), "price_factor": np.array([grew]), "itemizers": h(item.astype(float)), "salt_claimers": h((item & (ded > 0)).astype(float)), "gross_salt": h(salt, item), "salt_deduction": h(ded, item),
              "itemizers_narrow": h(item_narrow.astype(float)), "salt_deduction_narrow": h(ded, item_narrow), "gross_salt_narrow": h(salt, item_narrow),
              "property_tax": h(paid), "real_estate_claimed": h(paid, item), "real_estate_claimers": h((item & (paid > 0)).astype(float)), "gross_salt_everyone": h(salt),
              "income_tax": h(v("income_tax").astype(float)), "state_income_tax": h(v("state_income_tax").astype(float))}
assert all(np.isfinite(x).all() for x in result.values() if x.dtype.kind == "f")
os.makedirs(out, exist_ok=True); np.savez_compressed(f"{out}/{name}-{policy}-{year}-{block:02d}.npz", **result)
print(f"block {block} {name} {policy} {year}: pass, {time.time() - t0:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True)
