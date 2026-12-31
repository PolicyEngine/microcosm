import policyengine as pe

result = pe.uk.calculate_household(
    people=[{"age": 35, "employment_income": 30000}],
    benunit={},
    household={"region": "LONDON", "rent": 15000},
    year=2026,
)

# Entity sections are attribute access, not dict access.
print(result.person[0].income_tax)
print(result.benunit.universal_credit)
print(result.household.household_net_income)
