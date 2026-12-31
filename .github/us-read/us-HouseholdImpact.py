import policyengine as pe

result = pe.us.calculate_household(
    # One dict per person - keys are any person-level variable on the US model.
    # Adults default to the same tax unit and household.
    people=[
        {"age": 35, "employment_income": 40000},  # primary earner
        {"age": 33},                              # spouse
        {"age": 8},                               # dependent
        {"age": 5},                               # dependent
    ],
    # Tax-unit inputs (filing status, etc.)
    tax_unit={"filing_status": "JOINT"},
    # Each married couple and each single person is a marital unit of their own.
    marital_unit=[{"members": [0, 1]}, {"members": [2]}, {"members": [3]}],
    # State selects state rules. Use national SPM thresholds for this example.
    household={"state_code": "TX"},
    # Year determines which parameter values apply.
    year=2026,
    spm={"geography_kind": "national"},
)

# Attribute access on the typed result. One dict (or none) for a group entity
# gives one object. A list of groups gives a list, as people do.
print(f"Net income: ${result.household.household_net_income:,.0f}")
print(f"EITC: ${result.tax_unit.eitc:,.0f}")
print(f"SNAP: ${result.spm_unit.snap:,.0f}")
