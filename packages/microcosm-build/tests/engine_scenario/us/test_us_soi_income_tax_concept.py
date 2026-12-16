"""SOI's income tax after credits in policyengine-us.

SOI's income tax after credits (A06500, N06500) is Form 1040 line 22: income
tax before credits less the nonrefundable credits, floored at zero, before
every refundable credit and without the Schedule 2 Part II taxes. The release
tool reads it as ``income_tax_before_credits`` less
``income_tax_non_refundable_credits``, floored at zero and rounded to whole
dollars (``SOI_DIFFERENCE_CONCEPTS``, ``soi_difference_concept_values``).
These households pin the identities that reading rests on at the locked
engine:

- ``income_tax_capped_non_refundable_credits`` equals
  ``min(income_tax_before_credits, income_tax_non_refundable_credits)`` to
  within a cent, so line 22 lies within rounding of the tax before credits
  less the capped credits;
- ``income_tax_before_refundable_credits`` equals the tax before credits less
  the capped credits, plus the net investment income tax, the recapture of
  investment credit, unreported payroll tax and the qualified retirement
  penalty; and
- ``income_tax`` equals that less ``income_tax_refundable_credits``.

The carer's nonrefundable credits exceed a small positive tax, which is where
the engine's float32 cap leaves a residue: under policyengine-us 2.145.3,
which this branch locks, as under 2.180.7 and 2.2.1, the tax less the capped
credits comes out at 4.9e-05, not zero.
Line 22 read from the uncapped credits is zero, so the carer is no return with
tax.

They also show that ``max(income_tax, 0)``, which the SOI rows read before,
misses line 22 in both directions: refundable credits pull it below, and the
net investment income tax pushes it above.
"""

from __future__ import annotations

import numpy as np
import pytest

YEAR = 2024
_PEOPLE = {
    # Head of household, one child, $45,000 of wages: line 22 tax remains
    # after the nonrefundable child tax credit, and the EITC refunds more.
    "parent": {"age": {YEAR: 35}, "employment_income": {YEAR: 45_000}},
    "child": {"age": {YEAR: 5}},
    # $250,000 of wages and $150,000 of interest: net investment income tax.
    "investor": {
        "age": {YEAR: 50},
        "employment_income": {YEAR: 250_000},
        "taxable_interest_income": {YEAR: 150_000},
    },
    "retiree": {"age": {YEAR: 70}},
    # Head of household, two children, $22,040.40 of wages and $3,456.78 of
    # child care: about $1,083 of nonrefundable credits against $14 of tax.
    "carer": {"age": {YEAR: 35}, "employment_income": {YEAR: 22_040.39754}},
    "toddler": {"age": {YEAR: 4}},
    "pupil": {"age": {YEAR: 7}},
}
_UNITS = {
    "parent_unit": (("parent", "child"), "HEAD_OF_HOUSEHOLD"),
    "investor_unit": (("investor",), "SINGLE"),
    "retiree_unit": (("retiree",), "SINGLE"),
    "carer_unit": (("carer", "toddler", "pupil"), "HEAD_OF_HOUSEHOLD"),
}
_SPM_INPUTS = {"carer_unit": {"childcare_expenses": {YEAR: 3_456.78}}}
_PART_II_TAXES = (
    "net_investment_income_tax",
    "recapture_of_investment_credit",
    "unreported_payroll_tax",
    "qualified_retirement_penalty",
)
_CONCEPT = "income_tax_after_nonrefundable_credits"


@pytest.fixture(scope="module")
def tax_units() -> dict[str, dict[str, float]]:
    from policyengine_us import Simulation

    situation = {
        "people": _PEOPLE,
        "tax_units": {
            name: {"members": list(members), "filing_status": {YEAR: status}}
            for name, (members, status) in _UNITS.items()
        },
        "families": {
            f"{name}_family": {"members": list(members)}
            for name, (members, _) in _UNITS.items()
        },
        "spm_units": {
            f"{name}_spm": {"members": list(members), **_SPM_INPUTS.get(name, {})}
            for name, (members, _) in _UNITS.items()
        },
        "households": {
            f"{name}_household": {
                "members": list(members),
                "state_code_str": {YEAR: "TX"},
            }
            for name, (members, _) in _UNITS.items()
        },
        "marital_units": {
            f"{person}_marital": {"members": [person]} for person in _PEOPLE
        },
    }
    simulation = Simulation(situation=situation)
    variables = (
        "income_tax_before_credits",
        "income_tax_non_refundable_credits",
        "income_tax_capped_non_refundable_credits",
        "income_tax_before_refundable_credits",
        "income_tax_refundable_credits",
        "income_tax",
        *_PART_II_TAXES,
    )
    values = {
        variable: np.asarray(simulation.calculate(variable, YEAR), dtype=np.float64)
        for variable in variables
    }
    return {
        unit: {variable: float(values[variable][index]) for variable in variables}
        for index, unit in enumerate(_UNITS)
    }


def _line_22(unit: dict[str, float]) -> float:
    """The release tool's value for the unit, from the register's variables."""

    from microcosm.build.us_runtime import (
        SOI_DIFFERENCE_CONCEPTS,
        soi_difference_concept_values,
    )

    minuend, subtrahend = SOI_DIFFERENCE_CONCEPTS[_CONCEPT]
    return float(soi_difference_concept_values([unit[minuend]], [unit[subtrahend]])[0])


def _before_less_capped(unit: dict[str, float]) -> float:
    return (
        unit["income_tax_before_credits"]
        - unit["income_tax_capped_non_refundable_credits"]
    )


@pytest.mark.parametrize("name", sorted(_UNITS))
def test_capped_credits_are_the_credits_up_to_the_tax(tax_units, name):
    unit = tax_units[name]
    assert unit["income_tax_capped_non_refundable_credits"] == pytest.approx(
        min(
            unit["income_tax_before_credits"],
            unit["income_tax_non_refundable_credits"],
        ),
        abs=0.01,
    )
    assert _line_22(unit) == pytest.approx(_before_less_capped(unit), abs=0.51)
    assert 0 <= _line_22(unit) <= np.floor(unit["income_tax_before_credits"] + 0.5)


@pytest.mark.parametrize("name", sorted(_UNITS))
def test_engine_income_tax_adds_part_ii_taxes_and_nets_refundable_credits(
    tax_units, name
):
    unit = tax_units[name]
    before_refundable = _before_less_capped(unit) + sum(
        unit[tax] for tax in _PART_II_TAXES
    )
    assert unit["income_tax_before_refundable_credits"] == pytest.approx(
        before_refundable, abs=0.01
    )
    assert unit["income_tax"] == pytest.approx(
        unit["income_tax_before_refundable_credits"]
        - unit["income_tax_refundable_credits"],
        abs=0.01,
    )


def test_a_unit_whose_credits_exceed_its_tax_owes_no_line_22_tax(tax_units):
    carer = tax_units["carer_unit"]
    assert (
        0
        < carer["income_tax_before_credits"]
        < carer["income_tax_non_refundable_credits"]
    )
    assert _line_22(carer) == 0.0
    assert carer["income_tax"] < 0


def test_positive_income_tax_misses_line_22_both_ways(tax_units):
    parent = tax_units["parent_unit"]
    assert _line_22(parent) >= 1
    assert parent["income_tax_refundable_credits"] > 0
    assert max(parent["income_tax"], 0.0) < _line_22(parent)

    investor = tax_units["investor_unit"]
    assert investor["net_investment_income_tax"] > 0
    assert investor["income_tax"] == pytest.approx(
        _line_22(investor) + investor["net_investment_income_tax"], abs=0.51
    )
    assert investor["income_tax"] > _line_22(investor)

    retiree = tax_units["retiree_unit"]
    assert _line_22(retiree) == 0
    assert retiree["income_tax"] == 0
