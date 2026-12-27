"""One block of one public file, as published, 2024: household sums of the lines in the plan. usage: score.py <blocks folder> <block> <out folder>. The public log gets names, pass or fail and the time."""
import glob, json, os, resource, sys, time
from importlib.metadata import version
import numpy as np, pandas as pd
from policyengine_us import Microsimulation
from policyengine_us.data.dataset_schema import USSingleYearDataset
from microcosm.build.us_runtime.household_batches import checked_batch_engine
root, block, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; Y, t0 = 2024, time.time(); folder = f"{root}/block-{block:02d}"
assert version("policyengine-us") == "2.180.7"
read = lambda e: pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{folder}/{e}-*.parquet"))], ignore_index=True)
tables = {e: read(e) for e in ("person", "household", "tax_unit", "spm_unit", "family", "marital_unit")}
# The release's own register (us/fiscal_target_registers.json at 15dab735d) defines these four; they are no model variables.
SAME = {"rent_and_royalty_net_income_less_loss": "rental_income", "business_net_income_less_loss": "total_self_employment_income", "partnership_and_s_corp_net_income_less_loss": "tax_unit_partnership_s_corp_income"}
FILER = "files_return_for_aca_ptc"                      # the release's own rule for a filed return
MASKED = ["adjusted_gross_income", "employment_income", "eitc", "ctc", "refundable_ctc", "income_tax_after_nonrefundable_credits", "taxable_social_security", "rent_and_royalty_net_income_less_loss", "business_net_income_less_loss", "partnership_and_s_corp_net_income_less_loss"]
PLAIN = ["income_tax", "state_income_tax", "snap", "ssi", "tanf", "social_security", "unemployment_compensation", "capital_gains", "household_market_income", "household_net_income", "medicaid_enrolled"]
from policyengine_us import CountryTaxBenefitSystem
system, filled = CountryTaxBenefitSystem(), {}
for e, t in tables.items():                             # a blank means unknown: it gets the model's own default, as a column that isn't there does
    for c in t.columns:
        if c in system.variables and t[c].isna().any():
            v = system.variables[c]; d = v.default_value; d = d.name if hasattr(d, "name") else d; filled[f"{e}.{c}"] = int(t[c].isna().sum()); t[c] = t[c].astype(object).where(t[c].notna(), d).astype(t[c].dtype if t[c].dtype.kind == "f" else object)
hid = tables["household"].household_id.values; pos = pd.Series(np.arange(len(hid)), index=hid); n = len(hid); people = tables["person"]; notes = {"block": block, "blanks filled": filled}
def run(names, spm):
    sets = {"spm": dict(spm)} if spm else {}
    sim = Microsimulation(dataset=USSingleYearDataset(**{k: v.copy() for k, v in tables.items()}, time_period=Y), dataset_end_year=Y, **sets); known = set(sim.tax_benefit_system.variables)
    if "stored" not in notes:
        cols = {c for t in tables.values() for c in t.columns}; notes["stored"] = sorted(cols & {*MASKED, *PLAIN, FILER, "in_poverty"}); notes["unknown"] = sorted(c for c in cols if c not in known)
    got = {}
    with checked_batch_engine(sim, refuse_population_aggregates=True, batch=block, batches=64, work="two files compared", remedy="so its value is wrong.") as e:
        v = lambda x, m=None: np.asarray((e.calculate(x, Y, map_to=m) if m else e.calculate(x, Y)).values)
        assert (v("household_id") == hid).all() and (v("person_id") == people.person_id.values).all(), "order"
        unit = v("tax_unit_id"); at = pd.Series(np.arange(len(unit)), index=unit); pu = at.loc[people.person_tax_unit_id.values].values; ph = pos.loc[people.person_household_id.values].values; home = np.full(len(unit), -1); home[pu] = ph; assert (home >= 0).all()
        h = lambda x: np.bincount(home, x, minlength=n).astype(float); p = lambda x: np.bincount(ph, x, minlength=n).astype(float)
        for x in names:
            try:
                if x == "returns": got[x] = h(v(FILER).astype(bool).astype(float))
                elif x == "income_tax_after_nonrefundable_credits": got[x] = h(np.floor(np.maximum(v("income_tax_before_credits", "tax_unit").astype(float) - v("income_tax_non_refundable_credits", "tax_unit").astype(float), 0) + .5) * v(FILER).astype(bool))
                elif x in SAME: got[x] = h(v(SAME[x], "tax_unit").astype(float) * v(FILER).astype(bool))
                elif x in MASKED: got[x] = h(v(x, "tax_unit").astype(float) * v(FILER).astype(bool))
                elif x == "in_poverty":
                    poor, age = v(x, "person").astype(float), people.age.to_numpy(float); ok = np.isfinite(poor); kid = age < 18
                    got.update(people=p(ok.astype(float)), poor=p((ok & (poor == 1)).astype(float)), children=p((ok & kid).astype(float)), poor_children=p((ok & kid & (poor == 1)).astype(float)))
                elif x == "medicaid_enrolled": got[x] = p((v(x, "person").astype(float) > 0).astype(float))
                else: got[x] = v(x, "household").astype(float)
            except Exception as err: notes.setdefault("failed", {})[x] = f"{type(err).__name__}: {str(err)[:300]}"
        w = v("household_weight").astype(float); base = tables["household"].household_weight.to_numpy(float); assert np.allclose(w, base, rtol=1e-5, atol=1e-6), "weights"
    return got
house = tables["household"]; result = {"household_id": hid, "weight": house.household_weight.to_numpy(float), "state": house.state_fips.to_numpy(float), "district": house.congressional_district_geoid.astype(str).to_numpy(dtype=str)}
for label, names, spm in (("main", ["returns", *MASKED, *PLAIN], None), ("poverty", ["in_poverty"], {"geography_kind": "county"})):
    try: result.update(run(names, spm)); notes[label] = "pass"
    except Exception as err: notes[label] = f"{type(err).__name__}: {str(err)[:600]}"
if "poor" not in result:
    try: result.update(run(["in_poverty"], None)); notes["poverty default"] = "pass"
    except Exception as err: notes["poverty default"] = f"{type(err).__name__}: {str(err)[:600]}"
os.makedirs(out, exist_ok=True); np.savez_compressed(f"{out}/b{block:02d}.npz", **result); json.dump(notes, open(f"{out}/b{block:02d}.json", "w"), indent=1)
bad = [k for k in ("main",) if notes[k] != "pass"] + list(notes.get("failed", {})) + ([] if "poor" in result else ["poverty"])
print(f"block {block}: {len(result)} columns, blanks filled in {len(filled)} columns {sorted(filled)}, stored {notes.get('stored')}, not there: {bad or 'none'}, {time.time() - t0:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True)
for k in ("main", "poverty", "poverty default"): print("  ", k, notes.get(k, "-")[:200])
sys.exit(1 if bad else 0)
