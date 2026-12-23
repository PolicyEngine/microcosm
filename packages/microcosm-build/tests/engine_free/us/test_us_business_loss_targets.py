"""National Table 1.4 business rows on synthetic filing units."""

import numpy as np
import pytest

from microcosm.build.us_runtime import compile_us_fiscal_target_registry, fiscal_targets
from test_support.microcosm_build import us_batched_target_materialization as helpers
from test_support.microcosm_build.us_fiscal_targets import (
    _cbo_income_source_projection_fact,
    _soi_capital_gains_fact,
    packaged_reference_facts,
)

_LEVELS = {
    "business_net_income_returns": 3,
    "business_net_income_amount": 600,
    "business_net_loss_returns": 2,
    "business_net_loss_amount": 400,
}


def _row(measure, year=2023, *, table="table_1_4"):
    record_set = f"irs_soi.ty{year}.{table}"
    fact = _soi_capital_gains_fact(
        year,
        source_record_id=f"{record_set}.all.{measure}",
        layout_record_set_id=record_set,
        measure_id=measure,
        value=_LEVELS.get(measure, 200),
    )
    fact["observed_measure"]["unit"] = "count" if measure.endswith("returns") else "usd"
    return fact


def _compile(*facts):
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _cbo_income_source_projection_fact(2023, "net_business_income", value=100),
            _cbo_income_source_projection_fact(2024, "net_business_income", value=125),
            *facts,
        ],
        target_period=2024,
        age_targets=True,
    )
    return {
        spec.metadata["source_measure_id"]: spec
        for spec in registry.specs
        if spec.metadata.get("source_measure_id")
        in {*_LEVELS, "schedule_c_income_amount"}
    }


def test_ageing_keeps_the_business_net_with_or_without_split_rows():
    net = _row("schedule_c_income_amount", table="historic_table_2.us")
    assert set(_compile(net)) == {"schedule_c_income_amount"}
    specs = _compile(net, *map(_row, _LEVELS))
    assert {key: row.value for key, row in specs.items()} == {
        "schedule_c_income_amount": 250,
        "business_net_income_amount": 750,
        "business_net_loss_amount": 500,
        "business_net_income_returns": 3,
        "business_net_loss_returns": 2,
    }


@pytest.mark.parametrize("measure", _LEVELS)
def test_business_legs_require_the_national_all_returns_row(measure):
    def ignored(fact):
        assert fiscal_targets._soi_reference_from_fact(fact, target_period=2024) is None

    ignored(_row(measure, 2024, table="historic_table_2.us"))
    fact = _row(measure, 2024)
    fact["geography"] = {"level": "state", "id": "0400000US06"}
    ignored(fact)
    fact = _row(measure, 2024)
    fact["layout"]["groupby_value_id"] = "under_5000"
    ignored(fact)
    fact = _row(measure, 2024)
    fact["dimensions"]["income_range"] = "under_5000"
    ignored(fact)
    fact = _row(measure, 2024)
    fact["constraints"] = [
        {"variable": "adjusted_gross_income", "operator": "<", "value": 5000}
    ]
    ignored(fact)
    fact = _row(measure, 2024)
    fact["dimensions"]["filing_status"] = "single"
    ignored(fact)


def test_business_rows_net_spouses_before_scoring_filing_units(monkeypatch):
    specs = _compile(*map(_row, _LEVELS))
    assert set(specs) == set(_LEVELS)
    variable = "total_self_employment_income"
    assert all(s.metadata["base_variable"] == variable for s in specs.values())
    builder = helpers._load_builder_module()
    original = helpers._record_value

    def record_value(name, record_id):
        if name == variable:
            # Unit 10 nets to 200 and shares a household with loss unit 11.
            # Unit 20 does not file. Unit 30 breaks even. Unit 40 loses 300.
            return {
                1: 300,
                2: -100,
                3: -50,
                4: -600,
                5: -80,
                6: 80,
                7: 50,
                8: -350,
                9: 40,
                10: 10,
            }.get(record_id, 0)
        if name == "files_return_for_aca_ptc":
            return record_id != 20
        return original(name, record_id)

    monkeypatch.setitem(helpers._VARIABLE_ENTITIES, variable, "person")
    monkeypatch.setattr(helpers, "_record_value", record_value)
    register = builder.SOI_VARIABLE_MAP
    helpers._install_fake_engine(builder, monkeypatch, reform_specs=())
    monkeypatch.setattr(builder, "SOI_VARIABLE_MAP", register)
    frame, rows, _, compilation = builder._materialize_target_frame_and_rows(
        helpers._nested_frame(), tuple(specs.values()), maximum_microsim_batch_size=None
    )
    assert not compilation["dropped_target_names"]
    household = helpers._household_with_target_rows(frame, rows)
    expected = {
        "business_net_income_amount": [200, 0, 0, 50, 0],
        "business_net_income_returns": [1, 0, 0, 2, 0],
        "business_net_loss_amount": [50, 0, 0, 300, 0],
        "business_net_loss_returns": [1, 0, 0, 1, 0],
    }
    for key, values in expected.items():
        np.testing.assert_array_equal(household[specs[key].measure], values)
