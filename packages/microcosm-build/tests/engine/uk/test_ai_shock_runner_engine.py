"""The AI shock runner on one synthetic household, through policyengine-uk.

No dataset is needed: the runner's ``simulation_factory`` builds each
simulation from a situation, so the baseline and shocked runs are real engine
runs over the same household.
"""

from __future__ import annotations

import numpy as np
import pytest
from policyengine_uk import Simulation

from microcosm.build.uk_runtime.ai_shock_runner import (
    _calculate,
    run_ai_shock_analysis,
)
from microcosm.build.uk_runtime.ai_shock_scenarios import ShockScenario

PERIOD = 2025
CAPITAL_ONLY = ShockScenario("capital", displacement_rate=0.0, wage_uplift=0.0)
#: One adult earns, so a draw displaces them with 99% probability, and this
#: seed's draw 0 does.
JOB_LOSS = ShockScenario(
    "job_loss",
    displacement_rate=0.99,
    wage_uplift=0.0,
    capital_return_increase=0.0,
    n_draws=1,
)


def _run(adult: dict, scenario: ShockScenario, **kwargs):
    """The runner's result and its shocked simulation, for an adult and a child."""

    simulations = []

    def factory(_dataset):
        people = {
            "adult": {name: {PERIOD: value} for name, value in adult.items()},
            "child": {"age": {PERIOD: 8}},
        }
        people["adult"].setdefault("age", {PERIOD: 40})
        members = list(people)
        simulations.append(
            Simulation(
                situation={
                    "people": people,
                    "benunits": {"benunit": {"members": members}},
                    "households": {
                        "household": {
                            "members": members,
                            "region": {PERIOD: "LONDON"},
                            "household_weight": {PERIOD: 2.0},
                        }
                    },
                }
            )
        )
        return simulations[-1]

    result = run_ai_shock_analysis(
        object(),
        scenario,
        soc_major_group=[2000, np.nan],
        period=PERIOD,
        simulation_factory=factory,
        **kwargs,
    )
    return result, *simulations


def _adult(sim, variable: str) -> float:
    return float(_calculate(sim, variable, PERIOD, "person")[0])


@pytest.mark.parametrize(
    "stream",
    [
        "savings_interest_income",
        "other_investment_income",
        "individual_savings_account_interest_income",
        "individual_savings_account_dividend_income",
        "dividend_income",
    ],
)
def test_capital_shock_raises_each_stream_once(stream):
    _, baseline, shocked = _run({stream: 1_005.0}, CAPITAL_ONLY)

    gain = _calculate(
        shocked, "household_market_income", PERIOD, "household"
    ) - _calculate(baseline, "household_market_income", PERIOD, "household")
    assert gain[0] == pytest.approx(400.0, abs=0.01)
    # Tax treatment follows the stream: ISA income stays untaxed.
    if stream.startswith("individual_savings_account"):
        assert _adult(shocked, "income_tax") == _adult(baseline, "income_tax")


def test_job_loss_clears_the_jobs_inputs_and_moves_tax():
    result, baseline, shocked = _run(
        {
            "employment_income": 30_000.0,
            "hours_worked": 1_820.0,
            "employment_status": "FT_EMPLOYED",
            "employee_pension_contributions": 1_200.0,
            "personal_pension_contributions": 600.0,
            "jsa_contrib_reported": 500.0,
            "private_pension_income": 1_000.0,
        },
        JOB_LOSS,
    )

    assert _adult(baseline, "employment_income") == 30_000.0
    assert _adult(baseline, "weekly_hours") == pytest.approx(35.0)
    for variable in (
        "employment_income",
        "weekly_hours",
        "in_work",
        "employee_pension_contributions",
        "jsa_contrib",
    ):
        assert _adult(shocked, variable) == 0.0, variable
    assert _adult(shocked, "personal_pension_contributions") == 600.0
    assert _adult(shocked, "private_pension_income") == 1_000.0
    status = np.asarray(shocked.calculate("employment_status", PERIOD)).astype(str)
    assert status[0] == "UNEMPLOYED"
    assert result.employment_status_applied

    # The cost is the household's balance change at weight two.
    change = _calculate(baseline, "gov_balance", PERIOD, "household") - _calculate(
        shocked, "gov_balance", PERIOD, "household"
    )
    assert change[0] > 0.0
    assert result.exchequer_cost == pytest.approx(2.0 * change[0])


def test_zero_shock_changes_nothing():
    none = ShockScenario("none", 0.0, 0.0, capital_return_increase=0.0)
    result, *_ = _run({"employment_income": 30_000.0, "hours_worked": 1_820.0}, none)
    assert result.exchequer_cost == 0.0
    assert result.gini_change == 0.0


def test_job_loss_clears_reported_student_loan_repayments():
    _, baseline, shocked = _run(
        {"employment_income": 30_000.0, "student_loan_repayments": 400.0}, JOB_LOSS
    )
    assert _adult(baseline, "student_loan_repayments") == 400.0
    assert _adult(shocked, "student_loan_repayments") == 0.0


def test_mixed_worker_keeps_the_business():
    _, _, shocked = _run(
        {
            "employment_income": 30_000.0,
            "self_employment_income": 10_000.0,
            "hours_worked": 2_080.0,
            "employment_status": "FT_EMPLOYED",
        },
        JOB_LOSS,
    )
    assert _adult(shocked, "employment_income") == 0.0
    assert _adult(shocked, "self_employment_income") == 10_000.0
    assert _adult(shocked, "weekly_hours") == pytest.approx(10.0)
    status = np.asarray(shocked.calculate("employment_status", PERIOD)).astype(str)
    assert status[0] == "PT_SELF_EMPLOYED"


def test_outcomes_are_the_mean_of_the_single_draws():
    """At 50%, one earner loses the job in some draws and keeps it in others."""

    adult = {"employment_income": 30_000.0, "hours_worked": 1_820.0}
    parameters = {
        "displacement_rate": 0.5,
        "wage_uplift": 0.0,
        "capital_return_increase": 0.0,
        "n_draws": 4,
    }
    scenario = ShockScenario("half", **parameters)
    average, *simulations = _run(adult, scenario)
    singles = [_run(adult, scenario, draw_index=d)[0] for d in range(4)]

    assert len(simulations) == 5
    costs = [single.exchequer_cost for single in singles]
    assert min(costs) == 0.0 < max(costs)
    assert average.exchequer_cost == pytest.approx(np.mean(costs))
    assert average.poverty_rate_change_bhc == pytest.approx(
        np.mean([single.poverty_rate_change_bhc for single in singles])
    )
    assert average.employment_status_applied
