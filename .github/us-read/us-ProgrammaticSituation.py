import policyengine as pe

def family_with_children(num_children: int, state: str = "CA", year: int = 2026):
    people = [
        {"age": 35, "employment_income": 50000},
        {"age": 33, "employment_income": 25000},
    ]
    for i in range(num_children):
        people.append({"age": max(1, 10 - i)})
    children = [{"members": [2 + i]} for i in range(num_children)]
    return pe.us.calculate_household(
        people=people,
        tax_unit={"filing_status": "JOINT"},
        marital_unit=[{"members": [0, 1]}, *children],
        household={"state_code": state},
        year=year,
        spm={"geography_kind": "national"},
    )

for n in (0, 2, 4):
    result = family_with_children(n)
    print(f"{n} children: CTC = ${result.tax_unit.ctc:,.0f}")
