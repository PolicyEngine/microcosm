import policyengine as pe

result = pe.uk.calculate_household(
    people=[
        {"age": 35, "employment_income": 30000},
        {"age": 33},
        {"age": 8},
        {"age": 5},
    ],
    benunit={},
    household={"region": "NORTH_WEST", "rent": 12000},
    year=2026,
)

# People are a list. The benefit unit and the household are one object each.
print("people:", len(result.person))

print(result.person[0].employment_income)
print(result.benunit.universal_credit)
print(result.household.household_net_income)
