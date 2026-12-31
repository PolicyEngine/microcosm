import policyengine as pe

result = pe.uk.calculate_household(
    # One dict per person - keys are any person-level variable on the UK model.
    people=[
        {"age": 35, "employment_income": 30000},  # primary earner
        {"age": 33},                              # partner
        {"age": 8},                               # dependent
        {"age": 5},                               # dependent
    ],
    # Benefit unit (adult(s) + dependent children). Empty dict uses defaults.
    benunit={},
    # Household inputs.
    household={"rent": 12000, "region": "NORTH_WEST"},
    # Year determines which parameter values apply.
    year=2026,
)

# Attribute access on the typed result. Group entities (benunit, household)
# are single objects; person sections are lists (result.person[0]).

print(f"HBAI net income: £{result.household.hbai_household_net_income:,.0f}")
print(f"Child benefit: £{result.benunit.child_benefit:,.0f}")
print(f"Universal credit: £{result.benunit.universal_credit:,.0f}")
