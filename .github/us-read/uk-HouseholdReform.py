import policyengine as pe

people = [{"age": 35, "employment_income": 30000}]
household = {"region": "LONDON"}

# Reforms are plain {parameter_path: value} dicts.
reform = {"gov.hmrc.income_tax.allowances.personal_allowance.amount": 15000}

baseline = pe.uk.calculate_household(
    people=people, household=household, year=2026,
)
reformed = pe.uk.calculate_household(
    people=people, household=household, year=2026,
    reform=reform,
)

change = reformed.household.household_net_income - baseline.household.household_net_income
print(f"Change in net income: £{change:,.0f}")
