"""Who files, Medicaid cost, Maryland tax, student credit and the farm-rent probe on every k-th household of the public f50bd5d file.

Runs like next/read-gh/national.py, once in each engine. Usage: national_law.py FILE.h5 EVERY BATCHES OUT.json
"""
import json, sys
from importlib.metadata import version
import numpy as np
import pandas as pd
from microcosm.frame.adapters.policyengine_us import us_dataset_through
from policyengine_core.reforms import Reform
from policyengine_us import Microsimulation
from policyengine_us.data import USSingleYearDataset

path, every, batches, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
E = ("person", "household", "tax_unit", "spm_unit", "family", "marital_unit")
PLAIN = [
    "medicaid", "medicaid_enrolled", "medicaid_cost_if_enrolled", "american_opportunity_credit",
    "refundable_american_opportunity_credit", "non_refundable_american_opportunity_credit",
    "md_income_tax", "md_income_tax_before_credits", "md_local_income_tax_before_credits", "md_eitc",
    "md_refundable_eitc", "md_non_refundable_eitc", "md_ctc", "or_ctc", "ut_ctc", "va_eitc",
    "ca_tanf", "co_ccap_subsidy", "vt_ccfap", "ne_child_care_subsidies", "is_snap_eligible",
    "employer_state_unemployment_tax", "alternative_minimum_tax", "ca_amt", "in_poverty",
    "eitc", "refundable_ctc", "assigned_aca_ptc", "qualified_business_income_deduction",
]
FILERS = "files_return_for_aca_ptc"
BANDS = [-np.inf, 1, 5e3, 1e4, 1.5e4, 2e4, 2.5e4, 3e4, 4e4, 5e4, 1e5, np.inf]

with pd.HDFStore(path, "r") as store:
    keys = {k.strip("/").split("/")[0]: k for k in store.keys()}
    full = {e: store[keys[e]] for e in E}
homes = full["household"].household_id.to_numpy()[::every]


def cut(ids):
    p = full["person"][full["person"].person_household_id.isin(ids)]
    t = {"person": p, "household": full["household"][full["household"].household_id.isin(ids)]}
    for e in E[2:]:
        t[e] = full[e][full[e][f"{e}_id"].isin(p[f"person_{e}_id"])]
    return {k: v.reset_index(drop=True) for k, v in t.items()}


result = {"us": version("policyengine-us"), "core": version("policyengine-core"), "households": len(homes), "totals": {}, "filers": {}, "farm_rent_2026": {}, "errors": {}}


def add(group, name, amount):
    result[group][name] = result[group].get(name, 0.0) + float(amount)


# The probe qbi_farm_rent_income_exclusion: the 2026 list less farm_rent_income.
def without_farm_rent():
    from policyengine_us import CountryTaxBenefitSystem

    listed = CountryTaxBenefitSystem().parameters("2026-01-01").gov.irs.deductions.qbi.income_definition
    kept = [name for name in listed if name != "farm_rent_income"]
    assert len(kept) == len(listed) - 1
    return Reform.from_dict({"gov.irs.deductions.qbi.income_definition": {"2026-01-01.2026-12-31": kept}}, country_id="us")


reform = without_farm_rent()
for i in range(batches):
    tables = cut(homes[i::batches])
    sim = Microsimulation(dataset=us_dataset_through(USSingleYearDataset(**tables, time_period=2024), 2024))
    for name in PLAIN:
        try:
            v = sim.calculate(name, 2024)
            x, w = np.asarray(v.values, dtype=float), np.asarray(v.weights, dtype=float)
            add("totals", name, (x * w).sum())
            add("totals", name + "#count", ((x != 0) * w).sum())
        except Exception as error:
            result["errors"][name] = f"{type(error).__name__}: {error}"[:300]
    flag = sim.calculate(FILERS, 2024)
    w, files = np.asarray(flag.weights, dtype=float), np.asarray(flag.values, dtype=bool)

    def unit(name):
        return np.asarray(sim.calculate(name, 2024, map_to="tax_unit").values, dtype=float)

    agi, c = unit("adjusted_gross_income"), unit("self_employment_income")
    size, required = unit("tax_unit_size"), unit("tax_unit_is_required_to_file")
    add("filers", "returns", (w * files).sum())
    add("filers", "required", (w * (required > 0)).sum())
    add("filers", "people", (w * files * size).sum())
    add("filers", "agi", (w * files * agi).sum())
    add("filers", "schedule_c_net", (w * files * c).sum())
    add("filers", "schedule_c_returns", (w * files * (c != 0)).sum())
    for low, high in zip(BANDS, BANDS[1:]):
        inside = files & (agi >= low) & (agi < high)
        add("filers", f"returns {low:g} to {high:g}", (w * inside).sum())
        add("filers", f"agi {low:g} to {high:g}", (w * inside * agi).sum())
        add("filers", f"schedule_c_returns {low:g} to {high:g}", (w * inside * (c != 0)).sum())
    del sim
    for arm, change in (("baseline", None), ("without", reform)):
        try:
            later = Microsimulation(dataset=us_dataset_through(USSingleYearDataset(**tables, time_period=2024), 2026), reform=change)
            v = later.calculate("qualified_business_income_deduction", 2026)
            add("farm_rent_2026", arm, (np.asarray(v.values, dtype=float) * np.asarray(v.weights, dtype=float)).sum())
            del later
        except Exception as error:
            result["errors"]["farm_rent " + arm] = f"{type(error).__name__}: {error}"[:300]
    json.dump(result, open(out, "w"), indent=1)
print("errors", result["errors"])
