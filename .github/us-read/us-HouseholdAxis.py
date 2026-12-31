import policyengine as pe

result = pe.us.calculate_household(
    people=[
        {"age": 35, "employment_income": 40000},
        {"age": 33},
        {"age": 8},
        {"age": 5},
    ],
    tax_unit={"filing_status": "JOINT"},
    marital_unit=[{"members": [0, 1]}, {"members": [2]}, {"members": [3]}],
    household={"state_code": "TX"},
    year=2026,
    spm={"geography_kind": "national"},
)

# People and marital units came in as lists, so their results are lists.
print("people:", len(result.person))
print("marital units:", len(result.marital_unit))

print(result.person[0].employment_income)
print(result.tax_unit.eitc)
print(result.household.household_net_income)
