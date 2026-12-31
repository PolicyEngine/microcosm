import policyengine as pe

def family_with_children(num_children: int, region: str = "LONDON", year: int = 2026):
    people = [
        {"age": 35, "employment_income": 30000},
        {"age": 33, "employment_income": 18000},
    ]
    for i in range(num_children):
        people.append({"age": max(1, 10 - i)})
    return pe.uk.calculate_household(
        people=people,
        benunit={},
        household={"region": region},
        year=year,
    )

for n in (0, 2, 4):
    result = family_with_children(n)
    print(f"{n} children: child benefit = £{result.benunit.child_benefit:,.0f}")
