"""Schedule 1 deductions use the national all-returns totals in IRS Table 1.4."""

from types import SimpleNamespace

import numpy as np
import pytest

from microcosm.build.us_runtime import fiscal_targets as fiscal
from microcosm.build.us_runtime.target_loss_weights import fiscal_target_loss_weights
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

_TOTAL = "irs_soi.ty2023.table_1_4.all."
_PENSION = "self_employed_pension_contribution_ald"
_HEALTH = "self_employed_health_insurance_ald"
_IRA = "ira_deduction_amount"


def _fact(measure, value=100, *, year=2023, band="all", table="table_1_4"):
    record_set = f"irs_soi.ty{year}.{table}"
    fact = _dynamic_ledger_fact(
        source_record_id=f"{record_set}.{band}.{measure}",
        layout_record_set_id=record_set,
        source_name="irs_soi",
        measure_id=measure,
        period_value=year,
        dimensions={"filing_status": "all", "income_range": band},
        groupby_value_id=band,
        value=value,
    )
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
    return {s.name: s for s in registry if s.family == "irs_soi"}


def test_pension_uses_only_the_2023_total_and_ages_it_by_agi():
    registry = _compile(
        _fact(_PENSION, 200),
        _fact(_PENSION, 400, year=2022),
        _fact(_PENSION, 600, year=2024),
        _fact(_PENSION, 50, band="under_10k"),
        _fact(_PENSION, 90, table="table_1_2"),
        _fact(f"{_PENSION}_returns"),
        _soi_congressional_district_fact("self_employed_retirement_plans_returns", 7),
    )
    rows = _soi(registry)
    assert set(rows) == {_TOTAL + _PENSION}
    spec = rows[_TOTAL + _PENSION]
    assert spec.period == 2024
    assert spec.value == 250
    assert spec.metadata["aging_factor_source"] == (
        "cbo.revenue_projection.ty2024.income_by_source.adjusted_gross_income."
        "projected_amount"
    )
    assert spec.metadata["measure_mode"] == "sum"
    assert spec.metadata["base_variable"] == _PENSION
    assert fiscal_target_loss_weights(registry)[registry.specs.index(spec)] > 0


def test_missing_pension_total_refuses_bands_and_older_totals():
    with pytest.raises(ValueError, match="Missing.*all-returns.*" + _TOTAL + _PENSION):
        _compile(_fact(_PENSION, year=2022), _fact(_PENSION, band="under_10k"))


def test_national_build_requires_pensions_even_if_the_series_is_missing():
    with pytest.raises(ValueError, match=_TOTAL + _PENSION):
        fiscal.require_national_pension_deduction(_compile().specs)


def test_health_binds_the_2023_amount_and_count_only():
    measures = (_HEALTH, f"{_HEALTH}_returns")
    other = [
        *(_fact(m, 60, year=y) for m in measures for y in (2022, 2024)),
        *(_fact(m, 50, band="under_10k") for m in measures),
        *(_fact(m, 90, table="table_1_2") for m in measures),
        *(_soi_congressional_district_fact(m, 9) for m in measures),
    ]
    assert not _soi(_compile(*other))
    registry = _compile(*other, *map(_fact, measures))
    rows = _soi(registry)
    assert set(rows) == {_TOTAL + m for m in measures}
    assert {row.metadata["base_variable"] for row in rows.values()} == {_HEALTH}
    amount, count = (rows[_TOTAL + m] for m in measures)
    assert amount.metadata["measure_mode"] == "sum"
    assert amount.value == 125
    assert count.metadata["measure_mode"] == "indicator_sum"
    assert count.value == 100
    weights = fiscal_target_loss_weights(registry)
    assert all(weights[registry.specs.index(row)] > 0 for row in rows.values())


def test_ira_waits_for_the_national_amount_and_skips_the_count():
    other = [
        _fact("ira_deduction_returns"),
        _fact(_IRA, band="under_10k"),
        _fact(_IRA, table="table_1_2"),
        _fact(_IRA, year=2022),
        _soi_congressional_district_fact(_IRA, 90),
        _soi_congressional_district_fact("ira_deduction_returns", 7),
    ]
    assert not _soi(_compile(*other))
    rows = _soi(_compile(*other, _fact(_IRA)))
    assert set(rows) == {_TOTAL + _IRA}
    spec = rows[_TOTAL + _IRA]
    assert spec.metadata["base_variable"] == "traditional_ira_deduction"
    assert spec.metadata["measure_mode"] == "sum"
    assert spec.value == 125


def test_engine_deductions_count_only_filers_within_each_household():
    builder = load_builder_module()
    frame = _nested_frame()
    units = frame.table("tax_unit")["tax_unit_id"].to_numpy()
    # Units 10 and 11 share a household. Only 11 and 40 file a return.
    # Persons 7 and 8 are in unit 40.
    files = np.isin(units, [11, 40])
    people = frame.table("person")["person_id"].to_numpy()
    ira = np.select([people == 3, people == 7, people == 8], [15, 4, 6], 25)
    arrays = {
        "filing_status": np.full(len(units), "SINGLE"),
        "files_return_for_aca_ptc": files,
        _PENSION: np.select([units == 11, units == 40], [30, 9], 70),
        _HEALTH: np.select([units == 11, units == 40], [12, 0], 55),
        "self_employed_pension_contributions_desired": np.full(len(units), 900),
        "state_income_tax": np.zeros(len(units)),
    }
    tax_unit = SimpleNamespace(entity=SimpleNamespace(key="tax_unit"))
    variables = dict.fromkeys(arrays, tax_unit)
    # The engine holds the IRA deduction by person.
    arrays["traditional_ira_deduction"] = ira
    variables["traditional_ira_deduction"] = SimpleNamespace(
        entity=SimpleNamespace(key="person")
    )
    system = SimpleNamespace(variables=variables)

    def calculate(variable, *, period):
        assert period == 2024
        if variable in ("rental_income", "farm_rent_income"):
            return np.zeros(frame.n("person"))
        return arrays.get(variable, np.zeros(len(units)))

    rows = _soi(_compile(*map(_fact, (_PENSION, _IRA, _HEALTH, f"{_HEALTH}_returns"))))
    columns = builder._base_simulation_household_columns(
        frame,
        tuple(rows.values()),
        simulation=SimpleNamespace(calculate=calculate),
        system=system,
    )
    np.testing.assert_array_equal(columns[_TOTAL + _PENSION], [30, 0, 0, 9, 0])
    np.testing.assert_array_equal(columns[_TOTAL + _IRA], [15, 0, 0, 10, 0])
    np.testing.assert_array_equal(columns[_TOTAL + _HEALTH], [12, 0, 0, 0, 0])
    np.testing.assert_array_equal(
        columns[_TOTAL + _HEALTH + "_returns"], [1, 0, 0, 0, 0]
    )
