"""State comparison rows measure what their published source counts."""

from __future__ import annotations

import numpy as np

from microcosm.build.us_runtime.reform_validation import (
    federal_eitc_state_level_specs,
    state_program_level_specs,
    state_reform_specs,
)
from microcosm.build.us_runtime.source_coverage import (
    hard_target_package_aliases,
)

_IOWA = "gov.states.ia.tax.income.credits.child_care.fraction"


def test_iowa_hf1020_covers_every_bracket_from_25_000() -> None:
    """The bill pays 50% at an Iowa income of $25,000 and more. The rows name
    brackets by number, so an engine that adds one moves the numbers."""
    from policyengine_us.system import system

    (spec,) = (
        spec for spec in state_reform_specs(period=2025) if spec.id == "state.ia.hf1020"
    )
    brackets = system.parameters.get_child(_IOWA).brackets
    starts = [bracket.threshold("2025-01-01") for bracket in brackets]
    assert starts[3:] == [25_000, 35_000, 40_000, 45_000, 90_000]
    assert brackets[3].amount("2025-01-01") == 0.5
    changed = {f"{_IOWA}[{number}].amount": [0.5] for number in range(4, len(brackets))}
    assert {
        path: list(change.values()) for path, change in spec.parameter_changes.items()
    } == changed


def test_idaho_child_credit_stops_at_the_tax() -> None:
    """Idaho pays the credit only against tax. The cap is the one that the
    engine's own list of nonrefundable credits uses, and the credit is alone on
    that list."""
    from policyengine_us import Simulation
    from policyengine_us.system import system

    (level,) = (s for s in state_program_level_specs() if s.id == "state_id_ctc")
    assert level.cap_variable == "id_income_tax_before_non_refundable_credits"
    credits = system.parameters.get_child(
        "gov.states.id.tax.income.credits.non_refundable"
    )
    assert credits("2024-01-01") == ["id_ctc"]
    capped = []
    for wages in (0, 20_000, 80_000):
        people = {
            "parent": {"age": {"2024": 40}, "employment_income": {"2024": wages}},
            "child": {"age": {"2024": 8}},
        }
        members = {"members": list(people)}
        homes = {
            name: {"home": dict(members)}
            for name in ("tax_units", "families", "spm_units")
        }
        household = {"home": {**members, "state_code": {"2024": "ID"}}}
        simulation = Simulation(
            situation={"people": people, **homes, "households": household}
        )
        amount, tax, used = (
            float(simulation.calculate(name, 2024).sum())
            for name in (
                level.variable,
                level.cap_variable,
                "id_non_refundable_credits",
            )
        )
        assert amount == 205
        assert np.isclose(min(amount, tax), used)
        capped.append(used)
    assert capped[0] == 0 and capped[-1] == 205


def test_federal_eitc_by_state_is_in_sample() -> None:
    """The build calibrates each state's EITC, so these rows prove nothing."""
    calibrated = any(
        alias.startswith("soi-historic-table-2-state-eitc")
        for alias in hard_target_package_aliases()
    )
    assert calibrated
    assert all(
        spec.in_sample is calibrated for spec in federal_eitc_state_level_specs()
    )
