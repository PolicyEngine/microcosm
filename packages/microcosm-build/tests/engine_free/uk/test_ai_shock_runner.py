"""AI shock runner: pure summary math, grid construction, dataclass I/O.

Everything here runs without policyengine_uk installed or real data — the
runner's pure parts are the unit under test. The engine-facing smoke test is
in ``tests/engine/uk/test_ai_shock_runner_engine.py``.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from microcosm.build.uk_runtime.ai_shock_runner import (
    GRID_CAPITAL_RETURN_INCREASE,
    AgeBandDelta,
    DecileDelta,
    PopulationMetrics,
    ScenarioResult,
    age_band_deltas,
    build_scenario_grid,
    decile_deltas,
    decile_ids,
    gini,
    scenario_result_from_dict,
    weighted_mean,
    write_grid_csv,
    write_grid_json,
)

# ----------------------------------------------------------------------
# Grid construction
# ----------------------------------------------------------------------


def test_default_grid_is_the_whole_point_subset_of_the_jr16_plots():
    grid = build_scenario_grid()
    assert len(grid) == 50  # 10 displacement x 5 wage points
    rates = sorted({scenario.displacement_rate for scenario in grid})
    uplifts = sorted({scenario.wage_uplift for scenario in grid})
    assert rates == pytest.approx([r / 100 for r in range(1, 11)])
    assert uplifts == pytest.approx([u / 100 for u in range(1, 6)])
    # The +0.4pp capital shock is always on.
    assert all(
        scenario.capital_return_increase == GRID_CAPITAL_RETURN_INCREASE
        for scenario in grid
    )
    assert len({scenario.name for scenario in grid}) == 50
    assert any(scenario.name == "grid_emp7pct_wage2pct" for scenario in grid)


def test_grid_custom_margins_and_seed():
    grid = build_scenario_grid(
        displacement_rates=(0.02,), wage_uplifts=(0.01, 0.03), seed=7, n_draws=3
    )
    assert [scenario.name for scenario in grid] == [
        "grid_emp2pct_wage1pct",
        "grid_emp2pct_wage3pct",
    ]
    assert all(s.seed == 7 and s.n_draws == 3 for s in grid)


def test_grid_can_be_the_121_points_jr16_plots():
    grid = build_scenario_grid(
        displacement_rates=[d / 100 for d in range(11)],
        wage_uplifts=[w / 200 for w in range(11)],
    )
    plotted = {(s.displacement_rate, s.wage_uplift) for s in grid}
    assert len(plotted) == 121
    assert {
        (s.displacement_rate, s.wage_uplift) for s in build_scenario_grid()
    } < plotted


# ----------------------------------------------------------------------
# Pure summary math
# ----------------------------------------------------------------------


def test_weighted_mean():
    assert weighted_mean(np.array([1.0, 3.0]), np.array([1.0, 3.0])) == 2.5
    assert weighted_mean(np.array([]), np.array([])) == 0.0


def test_gini_known_values():
    # Perfect equality.
    assert gini(np.full(5, 10.0), np.ones(5)) == pytest.approx(0.0)
    # One person holds everything: G -> (n-1)/n with equal weights.
    values = np.array([0.0, 0.0, 0.0, 100.0])
    assert gini(values, np.ones(4)) == pytest.approx(0.75)
    # Weight-replication invariance: weight 2 equals a duplicated record.
    a = gini(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 1.0]))
    b = gini(np.array([1.0, 2.0, 2.0, 3.0]), np.ones(4))
    assert a == pytest.approx(b)


def test_gini_rejects_bad_input():
    with pytest.raises(ValueError, match="finite"):
        gini(np.array([1.0, np.nan]), np.ones(2))
    with pytest.raises(ValueError, match="non-negative"):
        gini(np.array([1.0, 2.0]), np.array([1.0, -1.0]))


def test_decile_ids_equal_weights():
    income = np.arange(100, dtype=float)
    deciles = decile_ids(income, np.ones(100))
    assert deciles.min() == 1 and deciles.max() == 10
    counts = np.bincount(deciles)[1:]
    assert counts.tolist() == [10] * 10
    # Monotone in income.
    assert (np.diff(deciles[np.argsort(income)]) >= 0).all()


def test_decile_ids_respects_weights():
    # One heavy low-income record should fill the bottom deciles.
    income = np.array([1.0, 2.0, 3.0])
    deciles = decile_ids(income, np.array([8.0, 1.0, 1.0]))
    assert deciles[0] == 1 and deciles[2] == 10


@pytest.mark.parametrize("factor", [1.0, 0.33, 0.1, 0.7, 3.3, 1e-6, 1234.567])
@pytest.mark.parametrize("n_records", [10, 1_000])
def test_decile_ids_do_not_change_when_weights_are_rescaled(factor, n_records):
    deciles = decile_ids(np.arange(float(n_records)), np.full(n_records, factor))
    assert deciles.tolist() == np.repeat(np.arange(1, 11), n_records // 10).tolist()


def test_decile_ids_keep_a_rank_that_is_really_below_the_boundary():
    # The second record starts at 0.0999 of the weight: decile 1, not 2.
    deciles = decile_ids([1.0, 2.0], [0.0999, 0.9001])
    assert deciles.tolist() == [1, 1]


def test_decile_deltas_fixed_at_baseline():
    baseline = np.arange(1.0, 101.0)
    shocked = baseline.copy()
    shocked[-10:] = 0.0  # top decile wiped out, JR16-style displacement
    deltas = decile_deltas(baseline, shocked, np.ones(100))
    assert len(deltas) == 10
    assert all(d.mean_income_change == 0.0 for d in deltas[:-1])
    top = deltas[-1]
    assert top.decile == 10
    # Reported within the *baseline* decile even though income collapsed.
    assert top.baseline_mean_income == pytest.approx(95.5)
    assert top.mean_income_change == pytest.approx(-95.5)
    assert top.weighted_population == 10.0


def test_age_band_deltas():
    age = np.array([20.0, 30.0, 70.0])
    baseline = np.array([100.0, 200.0, 300.0])
    shocked = np.array([50.0, 200.0, 330.0])
    deltas = age_band_deltas(age, baseline, shocked, np.ones(3))
    by_band = {d.age_band: d for d in deltas}
    assert set(by_band) == {"16-24", "25-34", "35-44", "45-54", "55-64", "65+"}
    assert by_band["16-24"].mean_income_change == pytest.approx(-50.0)
    assert by_band["25-34"].mean_income_change == pytest.approx(0.0)
    assert by_band["65+"].mean_income_change == pytest.approx(30.0)
    assert by_band["35-44"].weighted_population == 0.0


# ----------------------------------------------------------------------
# Dataclass round-trip and writers
# ----------------------------------------------------------------------


def _result(name: str = "central", draw_index: int | None = None) -> ScenarioResult:
    baseline = PopulationMetrics(
        gov_balance=100.0,
        poverty_rate_bhc=0.15,
        poverty_rate_ahc=None,
        gini_equivalised_income=0.32,
    )
    shocked = PopulationMetrics(
        gov_balance=90.0,
        poverty_rate_bhc=0.17,
        poverty_rate_ahc=None,
        gini_equivalised_income=0.34,
    )
    return ScenarioResult(
        scenario=name,
        displacement_rate=0.07,
        wage_uplift=0.026,
        capital_return_increase=0.004,
        baseline=baseline,
        shocked=shocked,
        exchequer_cost=10.0,
        poverty_rate_change_bhc=0.02,
        poverty_rate_change_ahc=None,
        gini_change=0.02,
        by_decile=(
            DecileDelta(1, 10.0, 9.0, -1.0, 100.0),
            DecileDelta(2, 20.0, 21.0, 1.0, 100.0),
        ),
        by_age_band=(AgeBandDelta("16-24", 15.0, 12.0, -3.0, 50.0),),
        employment_status_applied=True,
        shock_summary={"scenario": name, "employment": {"displaced_count": 3.0}},
        draw_index=draw_index,
        n_draws_simulated=50 if draw_index is None else 1,
    )


def test_scenario_result_json_round_trip():
    result = _result()
    payload = json.loads(json.dumps(result.to_dict()))
    assert scenario_result_from_dict(payload) == result


def test_payload_without_a_draw_label_is_read_as_its_single_draw():
    payload = _result().to_dict()
    del payload["draw_index"], payload["n_draws_simulated"]
    payload["shock_summary"] = {"employment": {"returned_draw": 4}}
    result = scenario_result_from_dict(payload)
    assert (result.draw_index, result.n_draws_simulated) == (4, 1)


def test_write_grid_json_and_csv(tmp_path):
    results = [_result("central"), _result("low", draw_index=0)]
    json_path = tmp_path / "out" / "results.json"
    write_grid_json(results, json_path)
    loaded = json.loads(json_path.read_text())
    assert [scenario_result_from_dict(item) for item in loaded] == results

    paths = write_grid_csv(results, tmp_path / "out")
    assert set(paths) == {"overall", "by_decile", "by_age_band"}
    import pandas as pd

    overall = pd.read_csv(paths["overall"])
    assert overall["scenario"].tolist() == ["central", "low"]
    assert overall["exchequer_cost"].tolist() == [10.0, 10.0]
    by_decile = pd.read_csv(paths["by_decile"])
    assert len(by_decile) == 4  # 2 scenarios x 2 deciles
    by_age = pd.read_csv(paths["by_age_band"])
    assert overall["draw"].tolist() == ["average", "0"]
    assert overall["n_draws_simulated"].tolist() == [50, 1]
    assert by_decile["draw"].tolist() == ["average", "average", "0", "0"]
    assert by_age["draw"].tolist() == ["average", "0"]
    assert by_age["age_band"].tolist() == ["16-24", "16-24"]


# ----------------------------------------------------------------------
# Exposure attachment (engine-free parts of the engine-facing path)
# ----------------------------------------------------------------------


def test_run_ai_shock_analysis_requires_exposure_or_major_group():
    import pandas as pd

    from microcosm.build.uk_runtime.ai_shock_runner import _attach_exposure_columns

    with pytest.raises(ValueError, match="soc_major_group"):
        _attach_exposure_columns(
            pd.DataFrame({"age": [30.0]}),
            exposure=None,
            soc_major_group=None,
            complementarity=None,
        )


def test_attach_exposure_from_major_group_uses_crosswalk():
    import pandas as pd

    from microcosm.build.uk_runtime.ai_exposure import (
        load_major_group_ai_exposure_table,
    )
    from microcosm.build.uk_runtime.ai_shock_runner import _attach_exposure_columns

    persons = _attach_exposure_columns(
        pd.DataFrame({"age": [30.0, 40.0], "employment_income": [3e4, 2e4]}),
        exposure=None,
        soc_major_group=[2000, 9000],
        complementarity=None,
    )
    table = load_major_group_ai_exposure_table()
    assert persons["ai_exposure"].iloc[0] == pytest.approx(table.loc["2", "c_aioe"])
    assert persons["ai_exposure"].iloc[1] == pytest.approx(table.loc["9", "c_aioe"])
    assert np.isfinite(persons["ai_complementarity"]).all()


# ----------------------------------------------------------------------
# Missing occupations, capital streams and the lost job's inputs
# ----------------------------------------------------------------------


def _persons(**columns):
    import pandas as pd

    return pd.DataFrame(columns)


def test_child_without_occupation_keeps_the_household_in_the_run(recwarn):
    from microcosm.build.uk_runtime.ai_shock_runner import _attach_exposure_columns

    persons = _attach_exposure_columns(
        _persons(age=[30.0, 8.0], employment_income=[30_000.0, 0.0]),
        exposure=None,
        soc_major_group=[2000, np.nan],
        complementarity=None,
    )
    assert np.isfinite(persons["ai_exposure"].iloc[0])
    assert np.isnan(persons["ai_exposure"].iloc[1])
    assert len(persons) == 2
    # A child has no occupation to look up, so there is nothing to warn about.
    assert not [w for w in recwarn if "exposure match" in str(w.message)]


@pytest.mark.parametrize("exposure", [None, [0.5, np.nan]])
def test_employee_without_a_score_is_refused(exposure):
    from microcosm.build.uk_runtime.ai_shock_runner import _attach_exposure_columns

    with pytest.raises(ValueError, match="eligible employee"):
        _attach_exposure_columns(
            _persons(age=[30.0, 40.0], employment_income=[30_000.0, 20_000.0]),
            exposure=exposure,
            soc_major_group=[2000, np.nan] if exposure is None else None,
            complementarity=None,
        )


def test_employee_without_a_complementarity_score_is_refused():
    from microcosm.build.uk_runtime.ai_shock_runner import _attach_exposure_columns

    with pytest.raises(ValueError, match="complementarity"):
        _attach_exposure_columns(
            _persons(age=[30.0, 40.0], employment_income=[30_000.0, 20_000.0]),
            exposure=[0.5, 0.6],
            soc_major_group=[2000, np.nan],
            complementarity=None,
        )


def test_lost_job_inputs_are_cleared_and_independent_income_is_kept():
    from microcosm.build.uk_runtime.ai_shock_runner import lost_job_inputs

    persons = _persons(
        employment_income=[30_000.0, 30_000.0, 30_000.0],
        self_employment_income=[0.0, 10_000.0, 0.0],
        hours_worked=[1_820.0, 2_080.0, 1_820.0],
        employee_pension_contributions=[1_200.0] * 3,
        jsa_contrib_reported=[500.0] * 3,
    )
    inputs = lost_job_inputs(persons, np.array([True, True, False]))

    # The only job is gone; the mixed worker keeps the self-employed quarter
    # of their hours; the third person keeps everything.
    assert inputs["hours_worked"].tolist() == [0.0, 520.0, 1_820.0]
    assert inputs["employee_pension_contributions"].tolist() == [0.0, 0.0, 1_200.0]
    assert inputs["jsa_contrib_reported"].tolist() == [0.0, 0.0, 500.0]
    assert "self_employment_income" not in inputs
    assert "personal_pension_contributions" not in inputs


def test_status_after_a_lost_job_follows_the_work_that_is_left():
    from microcosm.build.uk_runtime.ai_shock_runner import status_after_lost_job

    status = status_after_lost_job(
        np.array(["FT_EMPLOYED"] * 3 + ["PT_EMPLOYED"], dtype=object),
        displaced=np.array([True, True, True, False]),
        self_employment_income=np.array([0.0, 5_000.0, 40_000.0, 0.0]),
        hours_worked=np.array([0.0, 520.0, 1_820.0, 900.0]),
    )
    assert status.tolist() == [
        "UNEMPLOYED",
        "PT_SELF_EMPLOYED",
        "FT_SELF_EMPLOYED",
        "PT_EMPLOYED",
    ]


# ----------------------------------------------------------------------
# The runner over a stand-in engine: draws, groups and error handling
# ----------------------------------------------------------------------


class _StandInSimulation:
    """Single-person households taxed at 100% on their wage.

    Poverty is having no wage, so every outcome is known by hand.
    """

    def __init__(self, inputs, missing=(), failing=()):
        from types import SimpleNamespace

        self.inputs = dict(inputs)
        self.failing = failing
        names = {
            "in_poverty_bhc",
            "in_poverty_ahc",
            "employment_status",
            "gov_balance",
        }
        self.tax_benefit_system = SimpleNamespace(
            variables=dict.fromkeys(names - set(missing))
        )

    def calculate(self, variable, period=None, map_to=None):
        if variable in self.failing:
            raise RuntimeError(f"{variable} broke")
        wage = self.inputs["employment_income"]
        if variable in ("gov_balance", "equiv_household_net_income"):
            return wage
        if variable in ("in_poverty_bhc", "in_poverty_ahc"):
            return wage == 0.0
        if variable in ("person_weight", "household_weight"):
            return np.ones(len(wage))
        if variable == "employment_status":
            return np.full(len(wage), "FT_EMPLOYED", dtype=object)
        return self.inputs.get(variable, np.zeros(len(wage)))

    def set_input(self, variable, period, values):
        if variable in self.failing:
            raise RuntimeError(f"{variable} broke")
        self.inputs[variable] = np.asarray(values)

    def get_holder(self, variable):
        from types import SimpleNamespace

        return SimpleNamespace(get_known_periods=list)


def _run_stand_in(scenario, *, wages=(100.0, 1_000.0), missing=(), failing=(), **kw):
    from microcosm.build.uk_runtime.ai_shock_runner import run_ai_shock_analysis

    inputs = {
        "employment_income": np.asarray(wages, dtype=float),
        "age": np.full(len(wages), 30.0),
    }
    simulations = []

    def factory(_dataset):
        # Only the shocked simulations break, so the baseline can be built.
        broken = failing if simulations else ()
        simulations.append(_StandInSimulation(inputs, missing, broken))
        return simulations[-1]

    kw = {"exposure": np.ones(len(wages))} | kw
    result = run_ai_shock_analysis(
        object(), scenario, period=2025, simulation_factory=factory, **kw
    )
    return result, simulations


def _scenario(rate=0.5, **kw):
    from microcosm.build.uk_runtime.ai_shock_scenarios import ShockScenario

    kw = {"wage_uplift": 0.0, "capital_return_increase": 0.0} | kw
    return ShockScenario("test", displacement_rate=rate, **kw)


def test_outcomes_are_averaged_over_every_draw():
    average, simulations = _run_stand_in(_scenario())
    singles = [_run_stand_in(_scenario(), draw_index=d)[0] for d in range(50)]

    assert len(simulations) == 51  # the baseline and 50 draws
    costs = [single.exchequer_cost for single in singles]
    # One of the two jobs goes in each draw, and which one varies.
    assert set(costs) == {100.0, 1_000.0}
    assert average.exchequer_cost == pytest.approx(np.mean(costs))
    assert average.gini_change == pytest.approx(
        np.mean([single.gini_change for single in singles])
    )
    assert average.poverty_rate_change_bhc == pytest.approx(0.5)
    for position, row in enumerate(average.by_age_band):
        assert row.mean_income_change == pytest.approx(
            np.mean([s.by_age_band[position].mean_income_change for s in singles])
        )
    for position, row in enumerate(average.by_decile):
        assert row.mean_income_change == pytest.approx(
            np.mean([s.by_decile[position].mean_income_change for s in singles])
        )
    assert (average.draw_index, average.n_draws_simulated) == (None, 50)
    assert average.shock_summary["employment"]["returned_draw"] is None
    assert (singles[3].draw_index, singles[3].n_draws_simulated) == (3, 1)


def test_wage_summary_is_averaged_over_draws():
    scenario = _scenario(wage_uplift=0.1)
    average, _ = _run_stand_in(scenario, complementarity=[1.0, 1.0])
    singles = [
        _run_stand_in(scenario, complementarity=[1.0, 1.0], draw_index=d)[0]
        for d in range(50)
    ]
    wage = average.shock_summary["wage"]
    assert wage["weighted_wage_bill_change"] == pytest.approx(
        np.mean([s.shock_summary["wage"]["weighted_wage_bill_change"] for s in singles])
    )
    assert wage["uniform_fallback"] is False


def test_a_scenario_without_job_losses_is_simulated_once():
    result, simulations = _run_stand_in(_scenario(rate=0.0))
    assert len(simulations) == 2
    assert (result.draw_index, result.n_draws_simulated) == (None, 1)


def test_nine_major_groups_are_not_pooled():
    result, _ = _run_stand_in(
        _scenario(rate=0.07),
        wages=np.full(900, 100.0),
        exposure=None,
        soc_major_group=np.repeat(np.arange(1, 10) * 1000, 100),
        draw_index=0,
    )
    groups = result.shock_summary["employment"]["by_occupation_group"]
    assert set(groups) == set("123456789")


def test_two_digit_groups_allocate_losses_apart_from_the_score_lookup():
    result, _ = _run_stand_in(
        _scenario(rate=0.1),
        wages=np.full(40, 100.0),
        exposure=None,
        soc_major_group=np.repeat([4000, 9000], 20),
        occupation_group=np.repeat([41, 42, 91, 92], 10),
        draw_index=0,
    )
    groups = result.shock_summary["employment"]["by_occupation_group"]
    assert {label: row["job_loss_quota_weighted"] for label, row in groups.items()} == (
        pytest.approx({"41": 2.0, "42": 2.0, "91": 0.0, "92": 0.0})
    )


def test_an_employee_without_an_occupation_group_is_refused():
    with pytest.raises(ValueError, match="occupation_group"):
        _run_stand_in(_scenario(), occupation_group=["11", None])


def test_a_gap_in_the_defaulted_major_groups_says_what_to_do():
    """Own scores for everyone, one employee without a major group."""

    scores = {"exposure": [0.2, 0.8], "complementarity": [0.5, 0.5]}
    with pytest.raises(ValueError, match="soc_major_group") as error:
        _run_stand_in(_scenario(), soc_major_group=[2000, np.nan], **scores)
    message = str(error.value)
    assert "Pass 'occupation_group', or leave out 'soc_major_group'" in message
    # The rows can be licensed microdata, so the message holds no count.
    assert "at least one" in message and " 1 " not in message

    # Both ways out work.
    _run_stand_in(_scenario(), draw_index=0, **scores)
    _run_stand_in(
        _scenario(),
        soc_major_group=[2000, np.nan],
        occupation_group=["a", "a"],
        draw_index=0,
        **scores,
    )


def test_an_employee_without_a_major_group_is_told_what_to_pass():
    """The crosswalk path: no scores of the caller's own."""

    with pytest.raises(ValueError, match="soc_major_group") as error:
        _run_stand_in(_scenario(), exposure=None, soc_major_group=[2000, np.nan])
    message = str(error.value)
    assert "pass 'exposure', 'complementarity' and 'occupation_group'" in message
    assert "at least one" in message and " 1 " not in message

    # The way out the message names works.
    result, _ = _run_stand_in(
        _scenario(),
        exposure=[0.6, 0.3],
        complementarity=[0.6, 0.6],
        occupation_group=["2", "missing"],
        draw_index=0,
    )
    groups = result.shock_summary["employment"]["by_occupation_group"]
    assert set(groups) == {"2", "missing"}


def test_a_microcosm_releases_own_occupation_columns_run():
    result, _ = _run_stand_in(
        _scenario(rate=0.1),
        wages=np.full(40, 100.0),
        exposure=None,
        soc_major_group=np.repeat(["ADMINISTRATIVE_AND_SECRETARIAL", "ELEMENTARY"], 20),
        occupation_group=np.repeat(
            [
                "ADMINISTRATIVE",
                "SECRETARIAL_AND_RELATED",
                "ELEMENTARY_TRADES_AND_RELATED",
                "ELEMENTARY_ADMINISTRATION_AND_SERVICE",
            ],
            10,
        ),
        draw_index=0,
    )
    groups = result.shock_summary["employment"]["by_occupation_group"]
    assert groups["ADMINISTRATIVE"]["job_loss_quota_weighted"] == pytest.approx(2.0)
    assert groups["ELEMENTARY_TRADES_AND_RELATED"]["job_loss_quota_weighted"] == 0.0


def test_own_scores_with_major_groups_use_the_nine_groups():
    result, _ = _run_stand_in(
        _scenario(),
        exposure=[0.8, 0.8],
        complementarity=[0.5, 0.5],
        soc_major_group=[2000, 4000],
        draw_index=0,
    )
    groups = result.shock_summary["employment"]["by_occupation_group"]
    assert set(groups) == {"2", "4"}


def test_absent_poverty_flag_and_status_are_reported_as_absent():
    result, _ = _run_stand_in(
        _scenario(n_draws=2), missing=("in_poverty_ahc", "employment_status")
    )
    assert result.poverty_rate_change_ahc is None
    assert result.poverty_rate_change_bhc == pytest.approx(0.5)
    assert result.employment_status_applied is False


@pytest.mark.parametrize("variable", ["in_poverty_bhc", "employment_status"])
def test_unexpected_errors_reach_the_caller(variable):
    with pytest.raises(RuntimeError, match=f"{variable} broke"):
        _run_stand_in(_scenario(n_draws=1), failing=(variable,))
