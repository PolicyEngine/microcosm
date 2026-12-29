"""The engine reads survivor income and outside help where the build writes them."""

from __future__ import annotations

import pytest

from microcosm.build.us_runtime.survivor_income import (
    US_SURVIVOR_AND_ASSISTANCE_INPUTS,
    US_SURVIVOR_INCOME_ROUTED_COLUMNS,
)


@pytest.fixture(scope="module")
def system():
    from policyengine_us import CountryTaxBenefitSystem

    return CountryTaxBenefitSystem()


@pytest.mark.parametrize(
    "column", [*US_SURVIVOR_AND_ASSISTANCE_INPUTS, *US_SURVIVOR_INCOME_ROUTED_COLUMNS]
)
def test_each_column_is_a_yearly_person_input(system, column) -> None:
    variable = system.variables[column]
    assert variable.is_input_variable()
    assert variable.entity.key == "person"
    assert str(variable.definition_period).lower() == "year"
    assert variable.value_type is float


def test_the_inputs_mean_what_the_cps_answers_do(system) -> None:
    assert system.variables["survivor_benefits"].documentation == (
        "Survivor benefits other than Social Security survivor benefits."
    )
    assert system.variables["financial_assistance"].documentation == (
        "Cash financial assistance from friends or relatives outside the household."
    )


@pytest.mark.parametrize(
    "path",
    [
        "gov.ssa.ssi.income.sources.unearned",
        "gov.usda.snap.income.sources.unearned",
        "gov.usda.wic.income.sources",
        "gov.usda.school_meals.income.sources",
        "gov.hhs.tanf.cash.income.sources.unearned",
        "gov.hud.annual_income.sources.unearned",
        "gov.household.spm_unit_benefits",
        "gov.household.household_benefits",
    ],
)
def test_the_income_tests_and_resources_count_both(system, path) -> None:
    sources = system.parameters.get_child(path)("2024-01-01")
    assert set(US_SURVIVOR_AND_ASSISTANCE_INPUTS) <= set(sources)
