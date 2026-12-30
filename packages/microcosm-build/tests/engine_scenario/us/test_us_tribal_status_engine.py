"""What the pinned engine does with the tribal-status inputs (microcosm#1657).

Each test sets the columns the stage writes, by the stage's own names, on one
made-up adult in Texas, and reads the exemption the engine gives. The hours
worked and the waived area are set here rather than left to the engine's
defaults, which can change.
"""

from __future__ import annotations

import pytest

from microcosm.build.us_runtime.tribal_status import US_TRIBAL_STATUS_OUTPUT_COLUMNS


def _texan(*, age: int, year: int, has_status: bool, **inputs: dict[object, object]):
    """A single adult in Texas who neither works nor has income."""

    from policyengine_us import Simulation

    person: dict[str, dict[object, object]] = {
        "age": {year: age},
        "immigration_status_str": {year: "CITIZEN"},
        "employment_income_before_lsr": {year: 0},
        "weekly_hours_worked_before_lsr": {year: 0},
        "hours_worked_last_week": {year: 0},
        "has_indian_health_service_coverage_at_interview": {year: False},
        **{column: {year: has_status} for column in US_TRIBAL_STATUS_OUTPUT_COLUMNS},
        **inputs,
    }
    members = {"members": ["adult"]}
    return Simulation(
        situation={
            "people": {"adult": person},
            "households": {"home": {**members, "state_name": {year: "TX"}}},
            "tax_units": {"tax_unit": members},
            "spm_units": {"spm_unit": members},
            "families": {"family": members},
            "marital_units": {"marital_unit": members},
        }
    )


@pytest.mark.parametrize(
    ("year", "has_status", "barred"),
    [
        (2027, True, False),
        (2027, False, True),
        (2024, True, False),
        (2024, False, False),
    ],
)
def test_the_status_exempts_from_medicaids_work_requirement(
    year: int, has_status: bool, barred: bool
) -> None:
    simulation = _texan(
        age=40,
        year=year,
        has_status=has_status,
        medicaid_category={year: "ADULT"},
        medicaid_community_engagement_pass_through_eligible={f"{year}-01": False},
    )
    assert simulation.calculate(
        "is_medicaid_ineligible_due_to_work_requirement", year
    ).tolist() == [barred]


@pytest.mark.parametrize(
    ("month", "has_status", "exempt"),
    [
        ("2026-01", True, True),
        ("2026-01", False, False),
        ("2024-06", True, False),
        ("2024-06", False, False),
    ],
)
def test_the_status_exempts_from_snaps_time_limit(
    month: str, has_status: bool, exempt: bool
) -> None:
    year = int(month[:4])
    simulation = _texan(
        age=30,
        year=year,
        has_status=has_status,
        is_in_snap_abawd_waived_area={month: False},
        is_snap_abawd_discretionary_exempt={year: False},
    )
    assert simulation.calculate("is_snap_abawd_exempt", month).tolist() == [exempt]
