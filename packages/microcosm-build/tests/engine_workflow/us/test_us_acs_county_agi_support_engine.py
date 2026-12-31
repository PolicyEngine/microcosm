"""The pre-R2 county AGI check against R2's SOI AGI measure (microcosm#922).

``tools/check_us_acs_county_agi_support.py`` computes each household's AGI
with R2's projection, reviewed-null fill and dataset builder, in household
chunks. Only filing units contribute (microcosm#1644). The engine counts
only the positive income sources of a tax unit's
head and spouse (``irs_gross_income``), and only an adult can be a head or a
spouse, so income held by a dependent, or by a tax unit without an adult,
adds nothing. This test runs the check's engine pass on six households and
compares it with the production SOI materializer's AGI measure, the value
R2's state AGI row stores (#1660 review).
"""

from __future__ import annotations

import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import pytest

from microcosm.calibrate.target_rows import household_values
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from microcosm.frame.adapters import policyengine_us as policyengine_us_adapter
from test_support.microcosm_build.us_acs_local_release_tool import (
    staging_households_of,
)
from test_support.microcosm_build.us_batched_target_materialization import (
    ACA_INPUTS,
    _load_builder_module,
    _soi,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")
# 10 files voluntarily, but only a dependent earned the $5k.
# 20 must file on the head's $30k of wages.
# 30 has $100 of interest and no filing reason. The $8k is a dependent's.
# 40 files for the EITC on the spouse's $20k of wages.
# 50 is a lone minor, with no head or spouse and no filing reason.
# 60 files voluntarily, so the $2k capital loss remains negative.
_EXPECTED_AGI = [0.0, 30_000.0, 0.0, 20_000.0, 0.0, -2_000.0]


def _check():
    path = _TEST_PATHS.repository / "tools" / "check_us_acs_county_agi_support.py"
    spec = importlib.util.spec_from_file_location("check_us_county_agi_engine", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _frame(*, with_nulls: bool) -> Frame:
    household = np.asarray([1, 1, 2, 3, 3, 4, 4, 5, 6, 6], "int64")
    tax_unit = np.asarray([10, 10, 20, 30, 30, 40, 40, 50, 60, 60], "int64")
    interest = [0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    if with_nulls:
        # A registered null: the fill step gives it the engine default, 0.
        interest[0] = np.nan
    persons = pd.DataFrame(
        {
            "person_id": np.arange(1, 11, dtype="int64"),
            "person_household_id": household,
            "person_tax_unit_id": tax_unit,
            "person_spm_unit_id": tax_unit * 10,
            "person_family_id": tax_unit * 100,
            "person_marital_unit_id": np.asarray(
                [1, 2, 3, 4, 5, 6, 6, 7, 8, 9], "int64"
            )
            * 10_000,
            "age": np.asarray(
                [40.0, 10.0, 40.0, 70.0, 16.0, 40.0, 38.0, 16.0, 50.0, 12.0]
            ),
            "employment_income_before_lsr": np.asarray(
                [0.0, 5_000.0, 30_000.0, 0.0, 8_000.0, 0.0, 20_000.0, 6_000.0, 0.0, 0.0]
            ),
            "taxable_interest_income": np.asarray(interest),
            "short_term_capital_gains": np.asarray(
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2_000.0, 0.0]
            ),
        }
    )
    tables = {"person": persons}
    for entity in ("tax_unit", "spm_unit", "family", "marital_unit"):
        ids = np.unique(persons[f"person_{entity}_id"].to_numpy())
        tables[entity] = pd.DataFrame({f"{entity}_id": ids})
    tables["tax_unit"] = tables["tax_unit"].assign(**ACA_INPUTS)
    tables["tax_unit"]["would_file_taxes_voluntarily"] = tables["tax_unit"][
        "tax_unit_id"
    ].isin([10, 60])
    tables["household"] = pd.DataFrame(
        {
            "household_id": np.arange(1, 7, dtype="int64"),
            "state_fips": np.full(6, 6, dtype="int64"),
        }
    )
    return Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(np.ones(6), WeightKind.DESIGN)},
    )


def _stage_filled_columns(check, release) -> set[str]:
    return {
        column
        for _entity, column in check.reviewed_fills.stage_filled_never_default(release)
    }


def test_filer_agi_cannot_hold_back_any_stage_fill() -> None:
    """Filing reaches all stage fills through the credit formulas. AGI
    also reaches two Form 7206 inputs only through the module-level helper
    (microcosm#1675)."""

    from microcosm.frame.adapters.policyengine_us import (
        PolicyEngineUSVariableMetadataIndex,
    )

    check = _check()
    release = check._release_tool()
    inputs = check.agi_engine_inputs(
        PolicyEngineUSVariableMetadataIndex(follow_helpers=True), release.PERIOD
    )
    gapped = check.agi_engine_inputs(
        PolicyEngineUSVariableMetadataIndex(), release.PERIOD
    )
    stage_filled = _stage_filled_columns(check, release)

    assert "employment_income_before_lsr" in inputs
    form_7206 = {
        "s_corp_shareholder_medicare_wages",
        "self_employed_health_insurance_plan_business",
    }
    assert form_7206 <= inputs - gapped
    assert "takes_up_aca_if_eligible" in inputs
    assert "would_file_taxes_voluntarily" in inputs
    assert stage_filled
    assert stage_filled <= inputs
    frame = _frame(with_nulls=False).with_columns(
        "tax_unit",
        tax_unit_spine=["acs_2024_1yr"] * 6,
        takes_up_eitc=[True] * 5 + [None],
    )
    with pytest.raises(SystemExit, match="takes_up_eitc.*--feed"):
        check.hold_back_null_runtime_columns(
            frame,
            never_default_filled=release.NEVER_DEFAULT_FILLED,
            stage_filled=check.reviewed_fills.stage_filled_never_default(release),
            agi_inputs=inputs,
        )


def test_the_years_a_formula_reads_in_come_from_the_engine() -> None:
    """charitable_contributions_ald, the 2020 deduction for non-itemizers,
    reads the itemization choice in exactly the years whose above-the-line
    deductions list it, and in such a year AGI reads stage-filled take-up
    columns through it."""

    from policyengine_core.periods import period as engine_period
    from policyengine_us import CountryTaxBenefitSystem

    from microcosm.frame.adapters.policyengine_us import (
        PolicyEngineUSVariableMetadataIndex,
    )

    check = _check()
    release = check._release_tool()
    system = CountryTaxBenefitSystem()
    deduction = system.variables["charitable_contributions_ald"]
    years = range(2015, int(release.PERIOD) + 1)
    listed = [
        year
        for year in years
        if "charitable_contributions_ald"
        in system.parameters(f"{year}-01-01").gov.irs.ald.deductions
    ]
    reading = [
        year
        for year in years
        if not check._reads_nothing(
            deduction, engine_period(str(year)), system.parameters
        )
    ]

    assert listed
    assert reading == listed
    index = PolicyEngineUSVariableMetadataIndex()
    stage_filled = _stage_filled_columns(check, release)
    assert (
        check._engine_inputs(index, (check.AGI_VARIABLE,), listed[0], system=system)
        & stage_filled
    )
    assert check._engine_inputs(
        index, (check.AGI_VARIABLE,), release.PERIOD, system=system
    ).isdisjoint(stage_filled)


def test_filer_agi_computes_no_population_aggregate_in_r2_s_year() -> None:
    """The AGI and filing trace stays clear of the batch guard's variables."""

    from policyengine_us import Simulation

    check = _check()
    release = check._release_tool()
    year = int(release.PERIOD)
    members = ["head", "spouse", "child"]
    simulation = Simulation(
        situation={
            "people": {
                "head": {
                    "age": {year: 70},
                    "employment_income": {year: 30_000},
                    "social_security": {year: 12_000},
                    "charitable_cash_donations": {year: 500},
                },
                "spouse": {
                    "age": {year: 66},
                    "self_employment_income": {year: 8_000},
                },
                "child": {"age": {year: 10}},
            },
            "tax_units": {"tax_unit": {"members": members}},
            "spm_units": {"spm_unit": {"members": members}},
            "families": {"family": {"members": members}},
            "marital_units": {
                "couple": {"members": ["head", "spouse"]},
                "child": {"members": ["child"]},
            },
            "households": {
                "household": {"members": members, "state_name": {year: "CT"}}
            },
        }
    )
    simulation.trace = True
    simulation.calculate("files_return_for_aca_ptc", year)
    simulation.calculate(check.AGI_VARIABLE, year)
    computed: set[str] = set()
    nodes = list(simulation.tracer.trees)
    while nodes:
        node = nodes.pop()
        computed.add(node.name)
        nodes.extend(node.children)

    assert check.AGI_VARIABLE in computed
    assert "files_return_for_aca_ptc" in computed
    assert computed.isdisjoint(_load_builder_module().US_POPULATION_AGGREGATE_VARIABLES)


def test_a_formula_that_returns_before_reading_passes_on_no_read() -> None:
    """A probed formula runs on a population that refuses reads. One that
    returns first passes on only its defined_for variable; one that reads,
    hides the refusal or fails passes on all its reads."""

    from types import SimpleNamespace

    check = _check()

    def gated(population, period, parameters):
        if not parameters(period).active:
            return 0
        return population("flag", period)

    def hiding(population, period, parameters):
        try:
            return population("hidden", period)
        except Exception:
            return 0

    def failing(population, period, parameters):
        raise ValueError("no such parameter")

    def variable(formula, defined_for=None):
        return SimpleNamespace(
            get_formula=lambda period: formula,
            adds=None,
            subtracts=None,
            definition_period="year",
            defined_for=defined_for,
        )

    system = SimpleNamespace(
        variables={
            "adjusted_gross_income": variable(
                lambda population, period, parameters: population("gated", period)
            ),
            "gated": variable(gated, defined_for="eligible"),
            "hiding": variable(hiding),
            "failing": variable(failing),
        },
        parameters=lambda period: SimpleNamespace(active=period.start.year == 2020),
    )
    closure = SimpleNamespace(
        root="adjusted_gross_income",
        formula_nodes=("adjusted_gross_income", "failing", "gated", "hiding"),
        input_leaves=("eligible", "flag", "hidden", "other", "wages"),
        edges=(
            ("adjusted_gross_income", "failing"),
            ("adjusted_gross_income", "gated"),
            ("adjusted_gross_income", "hiding"),
            ("adjusted_gross_income", "wages"),
            ("failing", "other"),
            ("gated", "eligible"),
            ("gated", "flag"),
            ("hiding", "hidden"),
        ),
    )
    index = SimpleNamespace(variable_dependency_closure=lambda name: closure)

    assert check.agi_engine_inputs(index, 2024, system=system) == {
        "eligible",
        "hidden",
        "other",
        "wages",
    }
    assert check.agi_engine_inputs(index, 2020, system=system) == {
        "eligible",
        "flag",
        "hidden",
        "other",
        "wages",
    }


def test_the_behavioral_responses_read_nothing_in_a_pass_without_a_reform() -> None:
    """Through the engine's ``get_behavioral_response_measurements`` helper,
    the behavioral responses read ``household_net_income``, and through it
    the take-up flags R2's stages fill. An engine pass without a reform has no
    baseline, so the responses return 0 before reading anything and the labor
    supply elasticity effects are never computed (microcosm#1675). The check's
    probe runs them as such a pass does, so their reads drop out of the AGI's
    inputs in R2's year."""

    from policyengine_core.periods import period as engine_period
    from policyengine_us import CountryTaxBenefitSystem, Simulation

    from microcosm.frame.adapters.policyengine_us import (
        PolicyEngineUSVariableMetadataIndex,
    )

    check = _check()
    release = check._release_tool()
    system = CountryTaxBenefitSystem()
    index = PolicyEngineUSVariableMetadataIndex(follow_helpers=True)
    stage_filled = _stage_filled_columns(check, release)
    assert not check._engine_inputs(index, (check.AGI_VARIABLE,), None).isdisjoint(
        stage_filled
    )
    assert check._engine_inputs(
        index, (check.AGI_VARIABLE,), release.PERIOD, system=system
    ).isdisjoint(stage_filled)
    year = engine_period(str(release.PERIOD))
    for name in (
        "labor_supply_behavioral_response",
        "capital_gains_behavioral_response",
    ):
        variable = system.variables[name]
        assert check._reads_nothing(variable, year, system.parameters), name

    y = str(release.PERIOD)
    members = {"members": ["filer"]}
    simulation = Simulation(
        situation={
            "people": {
                "filer": {
                    "age": {y: 40},
                    "employment_income_before_lsr": {y: 50_000},
                    "self_employment_income_before_lsr": {y: 10_000},
                    "long_term_capital_gains_before_response": {y: 20_000},
                    "weekly_hours_worked_before_lsr": {y: 40},
                }
            },
            "tax_units": {"tax_unit": members},
            "spm_units": {"spm_unit": members},
            "families": {"family": members},
            "marital_units": {"marital_unit": members},
            "households": {"household": {**members, "state_code_str": {y: "TX"}}},
        }
    )
    assert simulation.baseline is None
    for name in (
        "labor_supply_behavioral_response",
        "capital_gains_behavioral_response",
        "weekly_hours_worked_behavioural_response",
    ):
        assert float(simulation.calculate(name, release.PERIOD)[0]) == 0.0, name
    assert float(simulation.calculate("adjusted_gross_income", release.PERIOD)[0]) > 0
    for name in ("income_elasticity_lsr", "substitution_elasticity_lsr"):
        assert simulation.get_holder(name).get_known_periods() == [], name


def test_the_charitable_deduction_counts_only_in_a_year_that_lists_it() -> None:
    """policyengine-us 2.145.3's 2020 charitable deduction for non-itemizers
    lowers AGI in 2020, which lists it, and is 0 in R2's year, which does not:
    the year the check's probe finds it reading in."""

    from policyengine_us import Simulation

    check = _check()
    release = check._release_tool()

    for year, deduction in ((2020, 300.0), (release.PERIOD, 0.0)):
        y = str(year)
        members = {"members": ["filer"]}
        simulation = Simulation(
            situation={
                "people": {
                    "filer": {
                        "age": {y: 40},
                        "employment_income": {y: 50_000},
                        "charitable_cash_donations": {y: 1_000},
                    }
                },
                "tax_units": {"tax_unit": members},
                "spm_units": {"spm_unit": members},
                "families": {"family": members},
                "marital_units": {"marital_unit": members},
                "households": {"household": {**members, "state_code_str": {y: "TX"}}},
            }
        )
        got = simulation.calculate("charitable_contributions_ald", year)
        assert float(got[0]) == deduction, year


def test_household_agi_counts_only_heads_and_spouses_as_the_soi_row_does(
    tmp_path,
) -> None:
    check = _check()
    release = check._release_tool()
    summary = tmp_path / "staging.summary.json"
    summary.write_text(
        json.dumps(
            {
                "reviewed_engine_input_nulls": [
                    {
                        "entity": "person",
                        "column": "taxable_interest_income",
                        "missing_rows": 1,
                        "rows": 10,
                    }
                ]
            }
        )
    )

    agi, receipt = check.household_agi(
        _frame(with_nulls=True), summary, release=release, hh_chunk=2, batch=1
    )

    np.testing.assert_array_equal(agi, _EXPECTED_AGI)
    assert receipt["chunks"] == 3
    assert receipt["households_per_batch"] == 1
    assert receipt["reviewed_fill_columns"] == 1
    assert receipt["null_runtime_columns_held_back"] == {}

    builder = _load_builder_module()
    _, target_rows, _registry, compilation = builder._materialize_target_frame_and_rows(
        _frame(with_nulls=False),
        (_soi("agi_amount", "adjusted_gross_income"), _soi("returns", "count")),
        maximum_microsim_batch_size=None,
    )
    assert compilation["dropped_target_names"] == []
    np.testing.assert_array_equal(
        household_values(target_rows, "returns"), [1, 1, 0, 1, 0, 1]
    )
    np.testing.assert_array_equal(household_values(target_rows, "agi_amount"), agi)


def test_r2s_own_agi_pass_stores_the_soi_rows_agi(tmp_path) -> None:
    """R2 computes each household's AGI before minimum support on a county
    SOI surface (microcosm#1661), one chunk at a time; it must be the value
    the state SOI AGI row stores, as the pre-check's is."""

    check = _check()
    release = check._release_tool()
    summary = tmp_path / "staging.summary.json"
    summary.write_text(
        json.dumps(
            {
                "reviewed_engine_input_nulls": [
                    {
                        "entity": "person",
                        "column": "taxable_interest_income",
                        "missing_rows": 1,
                        "rows": 10,
                    }
                ]
            }
        )
    )

    # The pass reads each chunk's other columns from the staging H5 (tracker
    # task 3.1 · 8); the frame holds every column it stores.
    frame = _frame(with_nulls=True)
    with staging_households_of(release, frame, tmp_path) as (staging, staging_h5):
        agi = release._household_agi(
            frame, staging, summary, staging_h5=staging_h5, hh_chunk=2
        )

    np.testing.assert_array_equal(agi, _EXPECTED_AGI)


@pytest.mark.parametrize(
    "missing", ["files_return_for_aca_ptc", "would_file_taxes_voluntarily"]
)
def test_both_agi_passes_require_filer_inputs(tmp_path, monkeypatch, missing):
    import policyengine_us

    check = _check()
    release = check._release_tool()
    frame = _frame(with_nulls=False)
    if missing == "files_return_for_aca_ptc":
        # A system of the test's own without the input: policyengine-us's own
        # system is shared by every reader in the process.
        system = policyengine_us.CountryTaxBenefitSystem()
        monkeypatch.delitem(system.variables, missing)
        monkeypatch.setattr(
            policyengine_us_adapter,
            "policyengine_us_current_law_system",
            lambda: system,
        )
    else:
        frame = frame.replace_tables(
            tax_unit=frame.table("tax_unit").drop(columns=missing)
        )
    summary = tmp_path / "summary.json"
    summary.write_text("{}")
    with (
        staging_households_of(release, frame, tmp_path) as (staging, staging_h5),
        pytest.raises(RuntimeError, match=rf"{missing}.*#1644"),
    ):
        release._household_agi(frame, staging, summary, staging_h5=staging_h5)
    with pytest.raises(RuntimeError, match=rf"{missing}.*#1644"):
        check.household_agi(frame, summary, release=release)


def test_soi_counts_a_ptc_only_return_but_not_zero_credit_take_up():
    from policyengine_us import Microsimulation

    builder = _load_builder_module()
    frame = _frame(with_nulls=False)
    frame = frame.select(frame.table("person").person_household_id.isin([2, 3]))
    frame = frame.with_columns(
        "person",
        employment_income_before_lsr=np.zeros(3),
        taxable_interest_income=[200.0, 100.0, 0.0],
    ).with_columns("tax_unit", takes_up_aca_if_eligible=[True, True])
    sim = Microsimulation(
        dataset=builder._dataset_from_frame(frame, through_year=builder.PERIOD)
    )
    # Isolate the filing decision from the premium schedule.
    sim.set_input("aca_ptc_before_filing_gate", builder.PERIOD, np.array([500.0, 0.0]))
    np.testing.assert_array_equal(
        sim.calculate("tax_unit_is_filer", builder.PERIOD), [False, False]
    )
    np.testing.assert_array_equal(
        sim.calculate("effective_takes_up_aca", builder.PERIOD), [True, True]
    )
    rows = builder._base_simulation_household_columns(
        frame,
        (_soi("returns", "count"), _soi("agi", "adjusted_gross_income")),
        simulation=sim,
        system=sim.tax_benefit_system,
    )
    np.testing.assert_array_equal(rows["returns"], [1, 0])
    np.testing.assert_array_equal(rows["agi"], [200.0, 0.0])
    np.testing.assert_array_equal(
        _check()._release_tool()._soi_agi_by_household(frame, sim, builder.PERIOD),
        rows["agi"],
    )
