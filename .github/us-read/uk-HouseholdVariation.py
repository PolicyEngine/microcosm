import pandas as pd
import policyengine as pe

employment_incomes = [0, 10_000, 20_000, 30_000, 40_000]

rows = []
for income in employment_incomes:
    result = pe.uk.calculate_household(
        people=[
            {"age": 35, "employment_income": income},
            {"age": 8},
            {"age": 5},
        ],
        benunit={},
        household={"region": "LONDON", "rent": 12_000},
        year=2026,
    )
    rows.append({
        "employment_income": income,
        "hbai_household_net_income": result.household.hbai_household_net_income,
        "universal_credit": result.benunit.universal_credit,
        "child_benefit": result.benunit.child_benefit,
    })

earnings_grid = pd.DataFrame(rows)
print(earnings_grid.to_string(index=False))
