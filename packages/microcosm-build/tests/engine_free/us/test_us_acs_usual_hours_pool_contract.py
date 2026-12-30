from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import stacked_spine
from microcosm.build.us_runtime.acs_inputs import map_acs_native_inputs
from microcosm.build.us_runtime.multispine_pool import _merge_source_operator_outputs
from microcosm.build.us_runtime.operator_boundary import (
    assert_operator_free_source_frame,
)
from test_support.microcosm_build.us_stacked_spine import (
    _GAP_FILL_TEST_PLAN,
    _gap_fill_with_test_authority,
    _source_frame,
    _stacked_gap_fixture,
)

HOURS = "weekly_hours_worked_before_lsr"


def _source(count):
    return _source_frame(
        household_ids=list(range(1, count + 1)), weights=[1.0] * count, stratum="acs"
    )


def _mapped():
    frame = _source(3)
    raw = frame.table("person").rename(columns={"age": "AGEP"})
    people = raw.assign(
        WKHP=[45, np.nan, np.nan], WKL=[1, 2, np.nan], FWKHP=[1, np.nan, np.nan]
    )
    return map_acs_native_inputs(frame.replace_tables(person=people))


@pytest.mark.parametrize(
    "change", ["hour", "zero", "blank", "raw", "float", "bool", "extra"]
)
def test_boundary_recomputes_usual_hours_and_exact_receipt(change):
    mapped = _mapped()
    frame = mapped.frame
    receipts = dict(mapped.native_inputs)
    assert_operator_free_source_frame(frame, label="ACS", native_inputs=receipts)
    person = frame.table("person").copy()
    receipt = dict(receipts[HOURS])
    if change == "hour":
        person.loc[0, HOURS] += 1
    elif change == "zero":
        person.loc[1, HOURS] = np.nan
    elif change == "blank":
        person.loc[2, HOURS] = 0
    elif change == "raw":
        person.loc[0, "WKHP"] = 46
    elif change == "float":
        receipt["allocated_value_rows"] = 1.0
    elif change == "bool":
        receipt["allocated_value_rows"] = True
    else:
        receipt["unexpected"] = 0
    receipts[HOURS] = receipt
    with pytest.raises(ValueError, match=HOURS):
        assert_operator_free_source_frame(
            frame.replace_tables(person=person), label="ACS", native_inputs=receipts
        )


def test_merge_uses_person_ids_with_repeated_index():
    pool = _source(3)
    person = pool.table("person").copy()
    person.index = [0, 0, 1]
    person[HOURS] = [np.nan, 45.0, 0.0]
    pool = type(pool)(
        {
            name: person if name == "person" else pool.table(name)
            for name in pool.entities
        },
        pool.schema,
        {name: pool.weights_for(name) for name in pool.weighted_entities},
        pool.strata.set_axis(person.index),
    )
    source = _source(1)
    operated = source.replace_tables(
        person=source.table("person").assign(**{HOURS: 40.0})
    )
    result, _ = _merge_source_operator_outputs(
        pool,
        operated,
        {"person": frozenset([HOURS])},
        operator_name="hours_worked",
    )
    assert result.table("person")[HOURS].tolist() == [40, 45, 0]


@pytest.mark.parametrize("corrupt", [False, True])
def test_gap_fill_preserves_observations_and_fills_blanks(monkeypatch, corrupt):
    frame = _stacked_gap_fixture()
    person = frame.table("person").copy()
    acs = person[stacked_spine.support_channel_column("person")].eq("acs")
    person[HOURS] = 40.0
    person.loc[acs, HOURS] = np.resize([45.0, 0.0, np.nan], acs.sum())
    direction = replace(
        _GAP_FILL_TEST_PLAN[0],
        target_families={"person": {"source_operator_hours_worked": (HOURS,)}},
    )

    def fill():
        return _gap_fill_with_test_authority(
            frame.replace_tables(person=person),
            plan=(direction,),
            seed=578,
            n_estimators=10,
        )

    if corrupt:
        transfer = stacked_spine.transfer_acs_inputs

        def overwrite(*args, **kwargs):
            result = transfer(*args, **kwargs)
            changed = result.frame.table("person").copy()
            changed.loc[acs & person[HOURS].eq(45), HOURS] = 46.0
            return replace(result, frame=result.frame.replace_tables(person=changed))

        monkeypatch.setattr(stacked_spine, "transfer_acs_inputs", overwrite)
        with pytest.raises(ValueError, match="observed ACS hours"):
            fill()
    else:
        actual = fill().frame.table("person")[HOURS]
        pd.testing.assert_series_equal(actual, person[HOURS].fillna(40))


def test_native_45_hour_week_changes_hourly_overtime_premium():
    from tools.compare_acs_hours import premium

    mapped = _mapped()
    assert_operator_free_source_frame(
        mapped.frame, label="ACS", native_inputs=mapped.native_inputs
    )
    hours = mapped.frame.table("person")[HOURS].fillna(40).to_numpy()
    np.testing.assert_allclose(premium(hours), [55_000 * 2.5 / 47.5, 0, 0])
    np.testing.assert_array_equal(premium(np.full(3, 40)), np.zeros(3))
