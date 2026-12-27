"""Per home of one public file, 2024: the dollars and people of benefit programs, most of them not matched to any total. usage: score.py <blocks folder> <block> <out folder>. The public log gets names, pass or fail and the time."""
import glob, os, sys, time
from importlib.metadata import version
import numpy as np, pandas as pd
from policyengine_us import CountryTaxBenefitSystem, Microsimulation
from policyengine_us.data.dataset_schema import USSingleYearDataset
from microcosm.build.us_runtime.household_batches import checked_batch_engine
NAMES = ("tanf", "wic", "housing_assistance", "spm_unit_capped_housing_subsidy", "free_school_meals", "reduced_price_school_meals", "school_meal_net_subsidy", "spm_unit_school_lunch_subsidy", "chip", "head_start", "early_head_start", "spm_unit_energy_subsidy", "veterans_benefits", "workers_compensation", "child_support_received", "social_security", "social_security_retirement", "social_security_disability", "social_security_survivors", "social_security_dependents", "ssi", "snap", "unemployment_compensation", "commodity_supplemental_food_program", "general_assistance", "rent", "pre_subsidy_rent")
UNITS = ("tanf", "wic", "housing_assistance", "receives_housing_assistance", "chip_enrolled", "head_start", "spm_unit_energy_subsidy", "veterans_benefits", "workers_compensation", "ssi", "social_security", "unemployment_compensation")
root, block, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; Y, t0 = 2024, time.time(); folder = f"{root}/block-{block:02d}"; assert version("policyengine-us") == "2.180.7"
read = lambda e: pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{folder}/{e}-*.parquet"))], ignore_index=True)
tables = {e: read(e) for e in ("person", "household", "tax_unit", "spm_unit", "family", "marital_unit")}; system = CountryTaxBenefitSystem()
for t in tables.values():                                # a blank means unknown: the model's own default, as in the comparison
    for c in t.columns:
        if c in system.variables and t[c].isna().any():
            v = system.variables[c]; d = v.default_value; d = d.name if hasattr(d, "name") else d; t[c] = t[c].astype(object).where(t[c].notna(), d).astype(t[c].dtype if t[c].dtype.kind == "f" else object)
people = tables["person"]; hid = tables["household"].household_id.values; n = len(hid); ph = pd.Series(np.arange(n), index=hid).loc[people.person_household_id.values].values
sim = Microsimulation(dataset=USSingleYearDataset(**{k: v.copy() for k, v in tables.items()}, time_period=Y), dataset_end_year=Y, spm={"geography_kind": "county"})
with checked_batch_engine(sim, refuse_population_aggregates=True, batch=block, batches=64, work="benefit programs", remedy="so its value is wrong.") as e:
    assert (np.asarray(e.calculate("household_id", Y).values).astype(float) == hid).all() and (np.asarray(e.calculate("person_id", Y).values).astype(float) == people.person_id.values).all(), "order"
    r = {"household_id": hid, "state": tables["household"].state_fips.to_numpy(int), "weight": tables["household"].household_weight.to_numpy(float), "people": np.bincount(ph, minlength=n).astype(np.float32)}
    for x in NAMES:
        if x not in system.variables: print("not in this model:", x, flush=True); continue
        r[x] = np.asarray(e.calculate(x, Y, map_to="household").values).astype(np.float64).astype(np.float32)
    for x in UNITS:
        a = np.asarray(e.calculate(x, Y).values).astype(float); m = system.variables[x].entity.key
        own = {"person": ph, "spm_unit": None}[m]
        if own is None:
            unit = np.asarray(e.calculate("spm_unit_id", Y).values).astype(float); own = pd.Series(ph, index=people.person_spm_unit_id.values).groupby(level=0).first().loc[unit].values
        r[f"{x}__count"] = np.bincount(own, (a > 0).astype(float), minlength=n).astype(np.float32)
os.makedirs(out, exist_ok=True); np.savez_compressed(f"{out}/b{block:02d}.npz", **r); print(f"block {block}: {len(r)} columns, {n} homes, {time.time() - t0:.0f} s", flush=True)
