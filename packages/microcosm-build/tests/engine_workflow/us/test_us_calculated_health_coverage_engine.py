"""Calculated health coverage from the installed policyengine-us.

The engine-free tests cover batching and alignment with a fake engine. This one
checks that the real engine has the variables the tool asks for and gives each of a
few plain households the coverage the law gives it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from test_support.microcosm_build.us_county_files import load_tool

YEAR = 2024
NEW_YORK, TEXAS, COLORADO = (36, 36061), (48, 48201), (8, 8031)
#: (state and county, members as (age, wages), takes up a full-price plan)
HOUSEHOLDS = [
    (NEW_YORK, [(30, 12_000), (5, 0)], False),  # Medicaid for both.
    (NEW_YORK, [(30, 52_000), (5, 0)], False),  # CHIP for the child.
    (TEXAS, [(70, 0)], False),  # Medicare by age, and SSI without other income.
    (TEXAS, [(40, 35_000)], False),  # A premium tax credit.
    (TEXAS, [(40, 300_000)], True),  # A credit of $0, and buys a plan anyway.
    (TEXAS, [(40, 300_000)], False),  # A credit of $0, and buys nothing.
    # A premium tax credit for all five. Insurers charge for three children only.
    (TEXAS, [(40, 110_000), (12, 0), (10, 0), (8, 0), (6, 0)], False),
    (COLORADO, [(40, 15_000)], False),  # OmniSalud, because of immigration status.
]
UNDOCUMENTED = 14


def _tables() -> dict[str, pd.DataFrame]:
    people = [
        {"person_household_id": household, "age": age, "employment_income": wages}
        for household, (_, members, _) in enumerate(HOUSEHOLDS, start=1)
        for age, wages in members
    ]
    person = pd.DataFrame(people).assign(
        takes_up_medicare_if_eligible=True, takes_up_ssi_if_eligible=True
    )
    person["person_id"] = np.arange(1, len(person) + 1)
    person["immigration_status"] = np.where(
        person.person_id.eq(UNDOCUMENTED), "UNDOCUMENTED", "CITIZEN"
    )
    households = np.arange(1, len(HOUSEHOLDS) + 1)
    for unit in ("tax_unit", "spm_unit", "family"):
        person[f"person_{unit}_id"] = person.person_household_id
    person["person_marital_unit_id"] = person.person_id
    return {
        "person": person,
        "household": pd.DataFrame(
            {
                "household_id": households,
                "household_weight": 1_000.0,
                "state_fips": [place[0] for place, _, _ in HOUSEHOLDS],
                "county_fips": [place[1] for place, _, _ in HOUSEHOLDS],
            }
        ),
        "tax_unit": pd.DataFrame(
            {
                "tax_unit_id": households,
                "takes_up_aca_if_eligible": [False] * 3
                + [True, True, False, True, False],
                "takes_up_unsubsidized_aca_marketplace": [
                    full for _, _, full in HOUSEHOLDS
                ],
            }
        ),
        "spm_unit": pd.DataFrame({"spm_unit_id": households}),
        "family": pd.DataFrame({"family_id": households}),
        "marital_unit": pd.DataFrame({"marital_unit_id": person.person_id}),
    }


def test_the_engine_gives_plain_households_their_coverage() -> None:
    tool = load_tool("build_us_calculated_health_coverage")
    tables = _tables()
    whole, batched = (
        tool.calculated_coverage(
            tables, YEAR, batch_households=size, log=lambda message: None
        )
        for size in (len(HOUSEHOLDS), 4)
    )
    pd.testing.assert_frame_equal(whole, batched)
    coverage = whole.set_index("person_id")

    def who(name: str) -> list[int]:
        return coverage.index[coverage[name] > 0].tolist()

    assert who("medicaid_enrolled")[:2] == [1, 2]
    assert who("chip_enrolled") == [4]
    assert who("medicare_enrolled") == [5]
    assert who("ssi") == [5]
    # No income is too high for the 2024 credit, so both count as eligible for it.
    assert who("person_receives_aca") == [6, 7, 9, 10, 11, 12]
    assert who("aca_enrollee_without_premium") == [13]
    assert who("marketplace_enrolled") == [6, 7, 9, 10, 11, 12, 13]
    assert who("co_omnisalud_eligible") == [14]
