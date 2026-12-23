"""Which step moves Virginia's 2024 EITC, and which states' income tax moves. Weighted sums only.

Runs like national_law.py, once in each engine. Usage: national_law2.py FILE.h5 EVERY BATCHES OUT.json
"""
import json, sys
from importlib.metadata import version
import numpy as np
import pandas as pd
from microcosm.frame.adapters.policyengine_us import us_dataset_through
from policyengine_us import Microsimulation
from policyengine_us.data import USSingleYearDataset

path, every, batches, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
E = ("person", "household", "tax_unit", "spm_unit", "family", "marital_unit")
BY_STATE = ["state_income_tax", "tax_unit_itemizes", "taxable_income_deductions", "id_ctc", "ny_ctc", "or_ctc"]
VIRGINIA = [
    "eitc", "ctc", "refundable_ctc", "income_tax", "tax_unit_itemizes", "adjusted_gross_income",
    "va_agi", "va_deductions", "va_taxable_income", "va_income_tax_before_non_refundable_credits",
    "va_claims_eitc_or_low_income_credit", "va_low_income_tax_credit", "va_low_income_tax_credit_eligible",
    "va_refundable_eitc_if_claimed", "va_non_refundable_eitc_if_claimed",
    "va_income_tax_if_claiming_refundable_eitc", "va_income_tax_if_claiming_non_refundable_eitc",
    "va_claims_refundable_eitc", "va_refundable_eitc", "va_non_refundable_eitc", "va_eitc", "va_income_tax",
]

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


result = {"us": version("policyengine-us"), "core": version("policyengine-core"), "households": len(homes), "by_state": {}, "virginia": {}, "errors": {}}


def add(group, name, amount):
    result[group][name] = result[group].get(name, 0.0) + float(amount)


for i in range(batches):
    tables = cut(homes[i::batches])
    sim = Microsimulation(dataset=us_dataset_through(USSingleYearDataset(**tables, time_period=2024), 2024))
    # Each tax unit's state, from the tables: map_to shares a household value out by head count.
    home = tables["person"].drop_duplicates("person_tax_unit_id").set_index("person_tax_unit_id").person_household_id
    state_of = tables["household"].set_index("household_id").state_fips
    fips = state_of.loc[home.loc[tables["tax_unit"].tax_unit_id].to_numpy()].to_numpy().astype(int)
    # Same order as the engine? Reported, not enforced: the engine may store ids in a narrower type.
    ids = np.asarray(sim.calculate("tax_unit_id", 2024).values).astype(np.float32)
    add("virginia", "units in table order", (ids == tables["tax_unit"].tax_unit_id.to_numpy().astype(np.float32)).mean() / batches)
    weight = np.asarray(sim.calculate("tax_unit_size", 2024).weights, dtype=float)
    for name in BY_STATE + VIRGINIA:
        try:
            x = np.asarray(sim.calculate(name, 2024).values, dtype=float)
            assert len(x) == len(weight), f"{name} is not a tax unit variable"
        except Exception as error:
            result["errors"][name] = f"{type(error).__name__}: {error}"[:300]
            continue
        if name in BY_STATE:
            for state in np.unique(fips):
                add("by_state", f"{name} {state}", (x * weight)[fips == state].sum())
        if name in VIRGINIA:
            va = fips == 51
            add("virginia", name, (x * weight)[va].sum())
            add("virginia", name + "#count", ((x != 0) * weight)[va].sum())
    del sim
    json.dump(result, open(out, "w"), indent=1)
print("errors", result["errors"])
