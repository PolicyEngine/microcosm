"""National Medicare disability months on synthetic survey and tax support."""

import ast

import numpy as np
import pandas as pd
import pytest

from microcosm.build import us_runtime as us
from microcosm.build.source_runtime import run_source_stage
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.paths import paths_for

_OUTPUT = "months_receiving_social_security_disability"


def _frame(n=2, **columns):
    ids = np.arange(1, n + 1)
    person = pd.DataFrame(
        {
            "person_id": ids,
            "person_source_id": ids,
            "person_spine_source_id": ids,
            "person_support_channel": "asec",
            "person_support_clone_index": 0,
            "age": 43,
            "SS_VAL": 500,
            "social_security_disability": 500,
            "MCARE": 1,
            "meets_medicare_esrd_entitlement": ids == 1,
            "has_als": ids == 2,
            **columns,
        }
    )
    tables = {"person": person}
    for group in US_SCHEMA.group_entities:
        person[US_SCHEMA.membership_column(group)] = ids
        tables[group] = pd.DataFrame({US_SCHEMA.entity_id_column(group): ids})
    weights = Weights(ids * 0.5, WeightKind.DESIGN)
    return Frame(tables, US_SCHEMA, {"household": weights})


def _months(frame):
    result, _ = us.with_us_ssdi_medicare_months(frame)
    months = result.table("person")[_OUTPUT]
    assert pd.api.types.is_integer_dtype(months)
    assert months.isin([0, 24]).all()
    return months.tolist()


@pytest.mark.parametrize(
    "column,values",
    [
        ("person_support_channel", ["asec", "acs"]),
        ("age", [64, 65]),
        ("age", [20, 19]),
        ("SS_VAL", [1, 0]),
        ("social_security_disability", [1, 0]),
        ("MCARE", [1, 2]),
        ("MCARE", [1, 0]),
    ],
)
def test_each_condition_is_necessary(column, values):
    assert _months(_frame(**{column: values})) == [24, 0]


def test_assembled_copies_retain_survey_origin_but_use_their_own_benefits():
    frame = _frame(
        8,
        person_source_id=[1, 1, 1, 2, 2, 3, 3, 3],
        person_spine_source_id=[1, 1, 1, 2, 2, 1, 1, 1],
        person_support_channel=["asec"] * 5 + ["acs"] * 3,
        person_support_clone_index=[0, 1, 2, 0, 1, 0, 1, 2],
        social_security_disability=[50, 0, 20, 0, 40, 50, 50, 50],
    )
    result, totals = us.with_us_ssdi_medicare_months(frame)
    assert result.table("person")[_OUTPUT].tolist() == [24, 0, 24, 0, 24, 0, 0, 0]
    assert totals["by_support_channel"] == {
        "asec": {"records": 3, "weighted": 4.5},
        "acs": {"records": 0, "weighted": 0.0},
    }


def test_legacy_channels_include_primary_and_tail_copies_of_asec():
    frame = _frame(
        3,
        person_source_id=[1, 1, 1],
        person_support_channel=["asec", "puf_tax_detail", "puf_tax_detail"],
        person_support_clone_index=[0, 1, 2],
    )
    person = frame.table("person").drop(columns="person_spine_source_id")
    result, totals = us.with_us_ssdi_medicare_months(
        frame.replace_tables(person=person)
    )
    assert result.table("person")[_OUTPUT].tolist() == [24, 24, 24]
    assert totals["by_support_channel"] == {
        "asec": {"records": 1, "weighted": 0.5},
        "puf_tax_detail": {"records": 2, "weighted": 2.5},
    }


def test_imputed_ssdi_without_an_asec_report_and_age_floor_exclusions():
    frame = _frame(
        7,
        person_source_id=[1, 2, 2, 3, 4, 5, 6],
        person_spine_source_id=[1, 2, 2, 3, 4, 5, 6],
        person_support_clone_index=[0, 0, 1, 0, 0, 0, 0],
        age=[64, 50, 50, 19, 18, 19, 19],
        SS_VAL=[500, 0, 0, 500, 500, 0, 500],
        social_security_disability=[500, 0, 700, 100, 50, 100, 500],
        MCARE=[1, 1, 1, 1, 1, 1, 2],
    )
    result, totals = us.with_us_ssdi_medicare_months(frame)
    assert result.table("person")[_OUTPUT].tolist() == [24, 0, 0, 0, 0, 0, 0]
    assert totals == {
        "assigned": {"records": 1, "weighted": 0.5},
        "by_support_channel": {"asec": {"records": 1, "weighted": 0.5}},
        "no_reported_social_security_weighted": 1.5,
        "excluded_by_age_floor": {"records": 2, "weighted": 4.5},
    }


@pytest.mark.parametrize(
    "column",
    [
        "age",
        "SS_VAL",
        "social_security_disability",
        "MCARE",
        "person_support_channel",
        "person_support_clone_index",
        "person_source_id",
    ],
)
def test_missing_required_column(column):
    frame = _frame()
    person = frame.table("person").drop(columns=column)
    with pytest.raises(ValueError, match=column):
        us.with_us_ssdi_medicare_months(frame.replace_tables(person=person))


@pytest.mark.parametrize("bad", [-1, 1.5, 3, np.nan])
def test_invalid_mcare_on_an_asec_copy(bad):
    frame = _frame(person_support_clone_index=[0, 1], MCARE=[1, bad])
    with pytest.raises(ValueError, match="MCARE"):
        us.with_us_ssdi_medicare_months(frame)


@pytest.mark.parametrize("column", ["age", "SS_VAL", "social_security_disability"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_input_on_an_asec_copy(column, bad):
    frame = _frame(person_support_clone_index=[0, 2], **{column: [40, bad]})
    with pytest.raises(ValueError, match=column):
        us.with_us_ssdi_medicare_months(frame)


def test_acs_values_are_outside_the_asec_source_checks():
    frame = _frame(
        person_support_channel=["asec", "acs"],
        age=[44, np.nan],
        SS_VAL=[500, np.inf],
        social_security_disability=[200, np.nan],
        MCARE=[1, 9],
    )
    assert _months(frame) == [24, 0]


def test_no_assignments_is_an_error_even_with_a_positive_acs_row():
    frame = _frame(person_support_channel=["asec", "acs"], MCARE=[2, 1])
    with pytest.raises(ValueError, match="24 months"):
        us.with_us_ssdi_medicare_months(frame)


def test_recomputes_stale_months_and_preserves_other_columns_and_weights():
    frame = _frame(MCARE=[1, 2], **{_OUTPUT: [np.nan, 24]})
    before = {entity: frame.table(entity) for entity in frame.entities}
    first, totals = us.with_us_ssdi_medicare_months(frame)
    second, repeated = us.with_us_ssdi_medicare_months(first)
    assert totals == repeated
    assert first.table("person")[_OUTPUT].tolist() == [24, 0]
    assert frame.weighted_entities == first.weighted_entities
    for entity, original in before.items():
        pd.testing.assert_frame_equal(frame.table(entity), original)
        table = first.table(entity)
        pd.testing.assert_frame_equal(second.table(entity), table)
        if entity == "person":
            original = original.drop(columns=_OUTPUT)
            table = table.drop(columns=_OUTPUT)
        pd.testing.assert_frame_equal(table, original)
    for entity in frame.weighted_entities:
        weights = frame.weights_for(entity)
        for result in (first, second):
            assert result.weights_for(entity).kind == weights.kind
            np.testing.assert_array_equal(
                result.weights_for(entity).values, weights.values
            )
    assert _months(second.with_columns("person", MCARE=[2, 1])) == [0, 24]


def test_manifest_runs_the_national_person_stage():
    stage = us.US_SOURCE_MANIFEST.stage_map()["ssdi_medicare_months"]
    assert stage == us.us_ssdi_medicare_months_stage_spec()
    assert stage.grain == "person"
    assert stage.outputs == us.US_SSDI_MEDICARE_MONTHS_OUTPUT_COLUMNS == (_OUTPUT,)
    assert stage.survey == us.US_DONORS[stage.stage].survey == "Census CPS ASEC"
    assert stage.stage == us.US_SSDI_MEDICARE_MONTHS_STAGE_NAME
    assert stage.stage in us.US_STAGE_NAMES
    frame = _frame(age=[20, 65])
    result = run_source_stage(
        stage,
        tables={"person": frame.table("person")},
        operation_handlers=us.us_source_operation_handlers(),
    )
    assert result[_OUTPUT].tolist() == [24, 0]


def test_national_release_requires_the_column():
    assert _OUTPUT in us.POST_REFERENCE_ECPS_REQUIRED_INPUTS


def test_builder_runs_once_unconditionally_after_the_medicare_gate():
    path = (
        paths_for("microcosm-build").repository
        / "tools/build_us_fiscal_refresh_release.py"
    )
    main = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "_main"
    )
    calls = [
        node
        for node in ast.walk(main)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", "") == "with_us_ssdi_medicare_months"
    ]
    assert len(calls) == 1
    # A direct assignment in _main runs on both paths, outside the pool guard.
    index = next(
        i
        for i, stmt in enumerate(main.body)
        if getattr(stmt, "value", None) is calls[0]
    )
    assert ast.unparse(calls[0].args[0]) == "base_frame"
    target = main.body[index].targets[0]
    assert target.elts[0].id == "base_frame"
    gate = main.body[index - 1].value
    assert gate.func.id == "_national_frame_gate"
    assert gate.args[0].value == "us_national_medicare_take_up"
    telemetry = main.body[index + 1].body[0].value
    assert ast.unparse(telemetry.func) == "telemetry.stage"
    assert telemetry.args[0].value == "ssdi_medicare_months"
    assert any(
        kw.value.id == target.elts[1].id
        for kw in telemetry.keywords
        if kw.arg == "details"
    )
