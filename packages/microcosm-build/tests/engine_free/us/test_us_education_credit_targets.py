"""Historic Table 2 measures education credits used on filed returns."""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from microcosm.build.us_runtime import fiscal_targets as fiscal
from microcosm.build.us_runtime.target_loss_weights import (
    fiscal_target_concept_budget_key,
    fiscal_target_loss_weights,
)
from test_support.microcosm_build.us_batched_target_materialization import (
    _nested_frame,
)
from test_support.microcosm_build.us_fiscal_refresh_builder import load_builder_module
from test_support.microcosm_build.us_fiscal_targets import (
    _cbo_income_source_projection_fact,
    _dynamic_ledger_fact,
    _soi_congressional_district_fact,
    packaged_reference_facts,
)

_TOTAL = "irs_soi.ty2023.historic_table_2.us.all."
_NONREFUNDABLE = "education_tax_credits"
_REFUNDABLE = "refundable_american_opportunity_credit"
_MEASURES = {
    "nonrefundable_education_credit_amount": (80, _NONREFUNDABLE),
    "nonrefundable_education_credit_returns": (11, _NONREFUNDABLE),
    "refundable_education_credit_amount": (40, _REFUNDABLE),
    "refundable_education_credit_returns": (7, _REFUNDABLE),
}


def _fact(measure, *, year=2023, band="all", state=False, table="historic_table_2.us"):
    if state:
        table = "historic_table_2.state_broad.ca"
    record_set = f"irs_soi.ty{year}.{table}"
    fact = _dynamic_ledger_fact(
        source_record_id=f"{record_set}.{band}.{measure}",
        source_name="irs_soi",
        measure_id=measure,
        value=_MEASURES[measure][0],
        period_value=year,
        layout_record_set_id=record_set,
        geography_level="state" if state else "country",
        geography_id="0400000US06" if state else "0100000US",
        dimensions={"filing_status": "all", "income_range": band},
        groupby_dimension="us:statutes/26/62#adjusted_gross_income",
        groupby_value_id=band,
    )
    fact["period"]["type"] = "tax_year"
    if measure.endswith("_returns"):
        fact["observed_measure"]["unit"] = "count"
    return fact


def _compile(*facts):
    return fiscal.compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _cbo_income_source_projection_fact(2023, "adjusted_gross_income", value=80),
            _cbo_income_source_projection_fact(
                2024, "adjusted_gross_income", value=100
            ),
            *facts,
        ],
        target_period=2024,
        age_targets=True,
    )


def _soi(registry):
    return [s for s in registry if s.family == "irs_soi"]


@pytest.fixture(scope="module")
def registry():
    return _compile(*map(_fact, _MEASURES))


def test_four_national_rows_bind_once_each(registry):
    rows = _soi(registry)
    assert sorted(s.name for s in rows) == sorted(_TOTAL + m for m in _MEASURES)
    for spec in rows:
        meta = spec.metadata
        measure = meta["source_measure_id"]
        _, variable = _MEASURES[measure]
        count = measure.endswith("_returns")
        assert spec.name == _TOTAL + measure
        assert spec.period == 2024
        assert meta["source_period"] == "2023"
        assert meta["ledger_geography_level"] == "country"
        assert meta["ledger_measure_unit"] == ("count" if count else "usd")
        assert meta["measure_mode"] == ("indicator_sum" if count else "sum")
        assert meta["materializer"] == "irs_soi_slice"
        assert meta["source_variable"] == variable
        assert meta["soi_return_universe"] == "all_returns"
        assert meta["filing_status"] == "All"
        assert (meta["agi_lower_bound"], meta["agi_upper_bound"]) == ("-inf", "inf")
        assert not {"taxable_only", "itemized_only", "state_fips"} & meta.keys()
        unit = "returns" if count else "amount"
        assert (
            spec.hierarchy.target.label == f"{spec.hierarchy.category.label} ({unit})"
        )
        if variable == _NONREFUNDABLE:
            assert (
                meta["base_variables"]
                == "education_tax_credits,income_tax_before_credits"
            )
            assert spec.hierarchy.category.label == "Nonrefundable education credits"
        else:
            assert meta["base_variable"] == _REFUNDABLE
            assert (
                spec.hierarchy.category.label
                == "Refundable American Opportunity credit"
            )


def test_amounts_age_by_agi_and_counts_stay_at_source(registry):
    for spec in _soi(registry):
        measure = spec.metadata["source_measure_id"]
        value, _ = _MEASURES[measure]
        if measure.endswith("_amount"):
            assert spec.value == value * 1.25
            assert spec.metadata["aging_factor_source"] == (
                "cbo.revenue_projection.ty2024.income_by_source.adjusted_gross_income."
                "projected_amount"
            )
        else:
            assert spec.value == value
            assert spec.metadata["aging_factor_source"] == "not_dollar_amount"


def test_each_row_has_its_own_loss_budget(registry):
    rows = _soi(registry)
    assert len({fiscal_target_concept_budget_key(s) for s in rows}) == 4
    weights = fiscal_target_loss_weights(registry)
    assert all(weights[registry.specs.index(s)] > 0 for s in rows)


@pytest.mark.parametrize(
    "other",
    [
        pytest.param(partial(_fact, year=2022), id="older"),
        pytest.param(partial(_fact, year=2024), id="newer"),
        pytest.param(partial(_fact, band="10k_to_25k"), id="band"),
        pytest.param(partial(_fact, state=True), id="state"),
        pytest.param(partial(_soi_congressional_district_fact, value=6), id="district"),
        pytest.param(partial(_fact, table="table_3_3.us"), id="other-table"),
    ],
)
def test_other_rows_cannot_replace_or_join_the_totals(other):
    rejected = [other(m) for m in _MEASURES]
    for fact in rejected:
        assert fiscal._soi_reference_from_fact(fact, target_period=2024) is None
    assert not _soi(_compile(*rejected))
    rows = _soi(_compile(*rejected, *map(_fact, _MEASURES)))
    assert sorted(s.name for s in rows) == sorted(_TOTAL + m for m in _MEASURES)


def test_all_returns_id_cannot_hide_a_filing_status_or_income_band():
    single = _fact("nonrefundable_education_credit_amount")
    single["dimensions"]["filing_status"] = "single"
    band = _fact("refundable_education_credit_returns")
    band["layout"]["groupby_value_id"] = "10k_to_25k"
    assert not _soi(_compile(single, band))


def test_only_the_2024_build_uses_these_totals():
    for measure in _MEASURES:
        assert (
            fiscal._soi_reference_from_fact(_fact(measure), target_period=2025) is None
        )


@pytest.mark.parametrize("present", [0, 1, 4])
def test_missing_rows_are_optional_and_named_in_the_receipt(present):
    facts = list(map(_fact, _MEASURES))[:present]
    assert len(_soi(_compile(*facts))) == present
    receipt = fiscal.us_fiscal_target_exclusion_receipt(facts, target_period=2024)
    assert receipt.get("missing_education_credit_totals", []) == sorted(
        _TOTAL + m for m in list(_MEASURES)[present:]
    )


@pytest.fixture(scope="module")
def household_credits(registry):
    builder = load_builder_module()
    frame = _nested_frame()
    units = frame.table("tax_unit")["tax_unit_id"].to_numpy()
    # Each tax unit has its own tax limit. Units 10 and 11 share a household.
    np.testing.assert_array_equal(units, [10, 11, 20, 30, 40, 41, 42, 50])
    arrays = {
        "filing_status": np.full(len(units), "SINGLE"),
        "files_return_for_aca_ptc": units != 30,
        "income_tax_before_credits": np.array([20, 90, 30, 120, 0, 60, 0, 100]),
        _NONREFUNDABLE: np.array([60, 15, 75, 50, 70, 0, 0, 30]),
        _REFUNDABLE: np.array([7, 5, 90, 60, 40, 0, 0, 0]),
        "state_income_tax": np.zeros(len(units)),
    }
    tax_unit = SimpleNamespace(entity=SimpleNamespace(key="tax_unit"))
    system = SimpleNamespace(variables=dict.fromkeys(arrays, tax_unit))

    def calculate(variable, *, period):
        assert period == 2024
        if variable in ("rental_income", "farm_rent_income"):
            return np.zeros(frame.n("person"))
        return arrays.get(variable, np.zeros(len(units)))

    columns = builder._base_simulation_household_columns(
        frame,
        tuple(_soi(registry)),
        simulation=SimpleNamespace(calculate=calculate),
        system=system,
    )
    # One amount and count for each credit, in the order above.
    return np.column_stack([columns[_TOTAL + m] for m in _MEASURES])


def test_only_the_nonrefundable_amount_stops_at_tax(household_credits):
    np.testing.assert_array_equal(household_credits[1], [30, 1, 90, 1])


def test_zero_tax_removes_only_the_nonrefundable_count_and_amount(household_credits):
    np.testing.assert_array_equal(household_credits[3], [0, 0, 40, 1])
    np.testing.assert_array_equal(household_credits[4], [30, 1, 0, 0])


def test_nonfilers_contribute_nothing(household_credits):
    np.testing.assert_array_equal(household_credits[2], [0, 0, 0, 0])


def test_two_returns_sum_after_limits_and_each_counts_once_per_credit(
    household_credits,
):
    np.testing.assert_array_equal(household_credits[0], [35, 2, 12, 2])


def test_table_1_4_dollar_gate_ignores_education_credits(registry):
    builder = load_builder_module()
    control = SimpleNamespace(
        name="irs_soi.ty2023.table_1_4.all.taxable_interest_amount@2024",
        target=100,
        final_estimate=100,
        relative_error=0,
    )
    misses = [
        SimpleNamespace(
            name=f"{s.name}@2024", target=s.value, final_estimate=0, relative_error=-1
        )
        for s in _soi(registry)
    ]
    result = SimpleNamespace(diagnostics=[control, *misses])
    assert builder._release_soi_table_1_4_national_dollar_fit_failures(result) == []
