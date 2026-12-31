import pandas as pd
import policyengine as pe

# Variation uses a plain loop. No custom dataset is required for
# a single-household earnings sweep.
employment_incomes = [0, 20_000, 40_000, 60_000, 80_000]

rows = []
for income in employment_incomes:
    result = pe.us.calculate_household(
        people=[
            {"age": 35, "employment_income": income},
            {"age": 8},
            {"age": 5},
        ],
        tax_unit={"filing_status": "SINGLE"},
        marital_unit=[{"members": [0]}, {"members": [1]}, {"members": [2]}],
        household={"state_code": "CA"},
        year=2026,
        spm={"geography_kind": "national"},
    )
    rows.append({
        "employment_income": income,
        "household_net_income": result.household.household_net_income,
        "eitc": result.tax_unit.eitc,
        "snap": result.spm_unit.snap,
    })

earnings_grid = pd.DataFrame(rows)
print(earnings_grid.to_string(index=False))
