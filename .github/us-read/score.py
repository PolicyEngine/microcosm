"""Per home of one public file, 2024: children in SPM poverty when a family's resources are built up step by step, and when one part is left out. usage: score.py <blocks folder> <block> <out folder>. The public log gets names, pass or fail and the time."""
import glob, os, sys, time
from importlib.metadata import version
import numpy as np, pandas as pd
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
    unit = v("spm_unit_id"); su = pd.Series(np.arange(len(unit)), index=unit).loc[people.person_spm_unit_id.values].values; poor = v("in_poverty") == 1; line = v("spm_unit_spm_threshold"); net = v("spm_unit_net_income")
    part = {"market": v("spm_unit_market_income"), "ss": s("social_security"), "ssi": s("ssi"), "snap": s("snap"), "tanf": s("tanf"), "ui": s("total_unemployment_compensation"), "housing": v("spm_unit_capped_housing_subsidy"), "eitc": s("eitc"), "actc": s("refundable_ctc"), "ctc": s("non_refundable_ctc"), "expenses": -v("spm_unit_spm_expenses")}
    benefits, tax = v("spm_unit_benefits") + s("acp") + s("ebb"), v("spm_unit_taxes"); earn = s("employment_income") + s("self_employment_income")
part["other"] = benefits - sum(part[k] for k in ("ss", "ssi", "snap", "tanf", "ui", "housing")); part["tax"] = -(tax + part["eitc"] + part["actc"] + part["ctc"])
assert np.allclose(sum(part.values()), net, atol=1.0), "the parts don't add up to net income"; same = (net < line) == poor; print("poverty by net income agrees in", round(float(same.mean()), 6), "of the units", flush=True)
STEPS = [("market",), ("ss", "ui"), ("ssi", "tanf"), ("snap",), ("housing",), ("other",), ("tax",), ("ctc", "actc"), ("eitc",), ("expenses",)]
kid = people.age.to_numpy(float) < 18; H = lambda x: np.bincount(ph, x.astype(float), minlength=n).astype(np.float32); r = {"household_id": hid, "state": tables["household"].state_fips.to_numpy(int), "weight": tables["household"].household_weight.to_numpy(float), "people": H(np.ones(len(people))), "children": H(kid), "poor": H(poor[su]), "poor_children": H(kid & poor[su])}
got = np.zeros(len(unit))
for i, names in enumerate(STEPS):
    got = got + sum(part[k] for k in names); low = got < line; r[f"step{i}_{'_'.join(names)}"] = H(kid & low[su]); r[f"all_step{i}_{'_'.join(names)}"] = H(low[su])
for k in ("ss", "ssi", "snap", "tanf", "ui", "housing", "other", "eitc", "actc", "ctc", "expenses", "tax"): r[f"without_{k}"] = H(kid & (net - part[k] < line)[su])
deep = v("in_deep_poverty") == 1; half = line / 2; print("deep poverty by net income agrees in", round(float(((net < half) == deep).mean()), 6), "of the units", flush=True); same2 = (net < half) == deep
r["deep_children"] = H(kid & deep[su])
for k in ("tanf", "housing", "snap", "ssi"): r[f"deep_without_{k}"] = H(kid & (net - part[k] < half)[su])
r["tanf_children"] = H(kid & (part["tanf"] > 0)[su]); r["tanf_dollars"] = np.bincount(pd.Series(ph, index=people.person_spm_unit_id.values).groupby(level=0).first().loc[unit].values, part["tanf"], minlength=n).astype(np.float32); r["children_market_half"] = H(kid & (part["market"] < half)[su])
assert same2.mean() > .9999
os.makedirs(out, exist_ok=True); np.savez_compressed(f"{out}/b{block:02d}.npz", **r); print(f"block {block}: {len(r)} columns, {n} homes, {time.time() - t0:.0f} s", flush=True); assert same.mean() > .9999
