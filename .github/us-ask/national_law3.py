"""Itemized returns that count toward IRS rows, Maryland and everyone, and the 2026 farm-income deduction of one filer.

Runs like national_law2.py, once in each engine. Usage: national_law3.py FILE.h5 EVERY BATCHES OUT.json
"""
import json, sys
from importlib.metadata import version
import numpy as np
import pandas as pd
from microcosm.frame.adapters.policyengine_us import us_dataset_through
from policyengine_core.reforms import Reform
from policyengine_us import CountryTaxBenefitSystem, Microsimulation, Simulation
from policyengine_us.data import USSingleYearDataset

path, every, batches, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
E = ("person", "household", "tax_unit", "spm_unit", "family", "marital_unit")
BANDS = [-np.inf, 1, 1e4, 2.5e4, 5e4, 7.5e4, 1e5, np.inf]
ITEMS = ["itemized_taxable_income_deductions", "salt_deduction", "charitable_deduction", "interest_deduction", "medical_expense_deduction"]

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


result = {"us": version("policyengine-us"), "core": version("policyengine-core"), "households": len(homes), "MD": {}, "US": {}, "farm": {}, "errors": {}}


def add(group, name, amount):
    result[group][name] = result[group].get(name, 0.0) + float(amount)


for i in range(batches):
    tables = cut(homes[i::batches])
    sim = Microsimulation(dataset=us_dataset_through(USSingleYearDataset(**tables, time_period=2024), 2024))
    home = tables["person"].drop_duplicates("person_tax_unit_id").set_index("person_tax_unit_id").person_household_id
    state_of = tables["household"].set_index("household_id").state_fips
    fips = state_of.loc[home.loc[tables["tax_unit"].tax_unit_id].to_numpy()].to_numpy().astype(int)
    weight = np.asarray(sim.calculate("tax_unit_size", 2024).weights, dtype=float)

    def get(name):
        return np.asarray(sim.calculate(name, 2024).values, dtype=float)

    files, itemizes, agi, taxable = get("files_return_for_aca_ptc") > 0, get("tax_unit_itemizes") > 0, get("adjusted_gross_income"), get("taxable_income")
    amounts = {name: get(name) for name in ITEMS}
    counted = files & itemizes & (amounts[ITEMS[0]] > 0)
    for group, here in (("MD", fips == 24), ("US", fips > 0)):
        add(group, "units that itemize", weight[here & itemizes].sum())
        add(group, "units that itemize and don't file", weight[here & itemizes & ~files].sum())
        add(group, "filers", weight[here & files].sum())
        add(group, "filers' taxable income", (weight * taxable)[here & files].sum())
        add(group, "filers with taxable income", weight[here & files & (taxable > 0)].sum())
        add(group, "itemized returns", weight[here & counted].sum())
        for name, x in amounts.items():
            add(group, f"{name} on itemized returns", (weight * x)[here & counted].sum())
        for low, high in zip(BANDS, BANDS[1:]):
            add(group, f"itemized returns {low:g} to {high:g}", weight[here & counted & (agi >= low) & (agi < high)].sum())
    del sim
    json.dump(result, open(out, "w"), indent=1)

# The situation in tests/engine_scenario/us/test_us_farm_business_income.py, at two amounts.
listed = CountryTaxBenefitSystem().parameters("2026-01-01").gov.irs.deductions.qbi.income_definition
kept = [name for name in listed if name not in ("farm_operations_income", "farm_rent_income")]
reform = Reform.from_dict({"gov.irs.deductions.qbi.income_definition": {"2026-01-01.2026-12-31": kept}}, country_id="us")
systems = {"baseline": CountryTaxBenefitSystem(), "reformed": CountryTaxBenefitSystem(reform=(reform,))}
for leaf in ("farm_operations_income", "farm_rent_income"):
    for amount in (10_000.0, 60_000.0):
        for arm, system in systems.items():
            situation = {
                "people": {"adult": {"age": {"2026": 40}, leaf: {"2026": amount}}},
                "tax_units": {"tax_unit": {"members": ["adult"], "filing_status": {"2026": "SINGLE"}}},
                "spm_units": {"spm_unit": {"members": ["adult"]}},
                "households": {"household": {"members": ["adult"], "state_code": {"2026": "CA"}}},
            }
            sim = Simulation(tax_benefit_system=system, situation=situation)
            for name in ("qualified_business_income", "taxable_income_less_qbid", "qualified_business_income_deduction"):
                try:
                    result["farm"][f"{leaf} {amount:.0f} {arm} {name}"] = float(sim.calculate(name, 2026)[0])
                except Exception as error:
                    result["errors"][f"{leaf} {amount:.0f} {arm} {name}"] = f"{type(error).__name__}: {error}"[:300]
json.dump(result, open(out, "w"), indent=1)
print("errors", result["errors"])
