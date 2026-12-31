import policyengine as pe

result = pe.us.calculate_household(
    people=[{"age": 35, "employment_income": 50000}],
    tax_unit={"filing_status": "SINGLE"},
    household={"state_code": "CA"},
    year=2026,
    spm={"geography_kind": "national"},
)

# Entity sections are attribute access, not dict access.
# People are a list. The tax unit and the household are one object each here.
print(result.person[0].employment_income)
print(result.tax_unit.income_tax)
print(result.household.household_tax)
