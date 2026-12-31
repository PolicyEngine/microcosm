import policyengine as pe

people = [{"age": 35, "employment_income": 50000}]
tax_unit = {"filing_status": "SINGLE"}
household = {"state_code": "CA"}

# Reforms are plain {parameter_path: value} dicts.
reform = {"gov.irs.deductions.standard.amount.SINGLE": 30950}

baseline = pe.us.calculate_household(
    people=people, tax_unit=tax_unit, household=household, year=2026,
    spm={"geography_kind": "national"},
)
reformed = pe.us.calculate_household(
    people=people, tax_unit=tax_unit, household=household, year=2026,
    spm={"geography_kind": "national"},
    reform=reform,
)

change = reformed.household.household_net_income - baseline.household.household_net_income
print(f"Change in net income: ${change:,.0f}")
