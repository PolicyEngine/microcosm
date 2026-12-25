"""What the pinned engine reads from ``ssn_card_type`` and the status.

The immigration stage's last step (``microcosm.build.us_runtime.immigration``,
module docstring, step 7) gives people whose status allows work by itself the
permit card's value, because the pinned engine decides on the card alone.
These tests hold that reason to the engine that the build runs.
"""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from microcosm.build.us_runtime.immigration import (
    _WORK_AUTHORIZED_STATUS_VALUES,
    IMMIGRATION_STATUS_VALUES,
    _ssn_card_type_by_status,
)

#: Both cards with every status that the stage gives a documented non-citizen,
#: and with those on the list that it never gives.
_PAIRS = tuple(
    product(
        ("OTHER_NON_CITIZEN", "NON_CITIZEN_VALID_EAD"),
        [
            status
            for status in dict.fromkeys(
                (*IMMIGRATION_STATUS_VALUES, *_WORK_AUTHORIZED_STATUS_VALUES)
            )
            if status not in ("CITIZEN", "UNDOCUMENTED")
        ],
    )
)
#: The rules that ask each person for a number valid for work, by year.
_RULES = (
    ("meets_eitc_identification_requirements", 2024),
    ("meets_ctc_child_identification_requirements", 2024),
    ("meets_ctc_identification_requirements", 2026),
    ("meets_eitc_identification_requirements", 2026),
)


def test_the_list_of_statuses_that_allow_work_is_the_engines() -> None:
    """The stage's list is a copy of the engine's, which policyengine-us#12889
    added. An engine without it knows every name on the copy; an engine that
    has it must give the same list, in the years that a build uses."""

    from policyengine_us import CountryTaxBenefitSystem

    system = CountryTaxBenefitSystem()
    known = system.variables["immigration_status"].possible_values
    assert set(_WORK_AUTHORIZED_STATUS_VALUES) <= {status.name for status in known}

    immigration = system.parameters.gov.dhs.immigration
    if "work_authorized_status" in immigration.children:
        for year in (2024, 2026):
            engine = immigration.work_authorized_status(f"{year}-01-01")
            assert tuple(engine) == _WORK_AUTHORIZED_STATUS_VALUES


@pytest.fixture(scope="module")
def simulation():
    """One adult per pair, each alone, with the pair given for both years."""

    from policyengine_us import Simulation

    names = [f"person_{index}" for index in range(len(_PAIRS))]
    years = ("2024", "2026")
    return Simulation(
        situation={
            "people": {
                name: {
                    "age": dict.fromkeys(years, 40),
                    "ssn_card_type": dict.fromkeys(years, card),
                    "immigration_status_str": dict.fromkeys(years, status),
                }
                for name, (card, status) in zip(names, _PAIRS, strict=True)
            },
            "households": {
                f"household_{name}": {
                    "members": [name],
                    "state_code": dict.fromkeys(years, "TX"),
                }
                for name in names
            },
        }
    )


@pytest.mark.parametrize(("rule", "year"), _RULES)
def test_the_written_card_passes_the_rules_for_a_status_that_allows_work(
    simulation, rule: str, year: int
) -> None:
    cards, statuses = (
        np.asarray(part, dtype=object) for part in zip(*_PAIRS, strict=True)
    )
    written = _ssn_card_type_by_status(cards, statuses)
    passes = dict(zip(_PAIRS, simulation.calculate(rule, year), strict=True))
    for card, status, final in zip(cards, statuses, written, strict=True):
        if status in _WORK_AUTHORIZED_STATUS_VALUES:
            assert final == "NON_CITIZEN_VALID_EAD"
            assert passes[final, status], (card, status)


@pytest.mark.parametrize(("rule", "year"), _RULES)
def test_the_pinned_engine_decides_on_the_card_alone(
    simulation, rule: str, year: int
) -> None:
    """The reason for the step. An engine with policyengine-us#12889 reads the
    status of an ``OTHER_NON_CITIZEN`` person and fails here. Then the step no
    longer changes a credit on the pinned engine: decide whether it stays for
    users of older engines, and update this test with that decision."""

    passes = dict(zip(_PAIRS, simulation.calculate(rule, year), strict=True))
    assert {
        card: {bool(value) for (own, _), value in passes.items() if own == card}
        for card in ("OTHER_NON_CITIZEN", "NON_CITIZEN_VALID_EAD")
    } == {"OTHER_NON_CITIZEN": {False}, "NON_CITIZEN_VALID_EAD": {True}}
