"""Synthetic assigned households and recording engines only (microcosm#2035)."""

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.us_runtime.acs_local_ssi_medicaid_take_up import (
    ACS_LOCAL_SSI_TAKE_UP_COLUMN,
)
from microcosm.build.us_runtime.medicaid_take_up import (
    US_MEDICAID_ELIGIBILITY_COLUMN as ELIGIBLE,
)
from microcosm.build.us_runtime.medicaid_take_up import (
    US_MEDICAID_TAKE_UP_VARIABLE as FLAG,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from tools import build_us_acs_local_release as acs
from tools import build_us_fiscal_refresh_release as fiscal
from tools import us_medicaid_evaluation as evaluation

ENROLLED = "medicaid_enrolled"
SUMMARY = Path("synthetic-summary.json")
# Child and caretaker in each household. Neither response copies the flag.
ANSWERS = {
    ELIGIBLE: {11: 1, 12: 0, 21: 1, 22: 1},
    ENROLLED: {11: 0, 12: 0, 21: 1, 22: 0},
}


def _assigned(order=(2, 0, 3, 1)):
    person = pd.DataFrame(
        {
            "person_id": [11, 12, 21, 22],
            "age": [9, 40, 6, 35],
            FLAG: [False, True, True, False],
            ACS_LOCAL_SSI_TAKE_UP_COLUMN: [True, False, False, True],
        }
    )
    tables = {}
    for entity in ("household", "tax_unit", "family", "spm_unit", "marital_unit"):
        person[f"person_{entity}_id"] = [1, 1, 2, 2]
        tables[entity] = pd.DataFrame({f"{entity}_id": [1, 2]})
    tables["person"] = person.iloc[list(order)]
    return Frame(
        tables, US_SCHEMA, {"household": Weights(np.ones(2), kind=WeightKind.DESIGN)}
    )


class _Engine:
    def __init__(self, frame):
        self.dataset = frame
        self.calls = []
        self.aggregate = False

    def calculate(self, name, *, period, map_to):
        person = self.dataset.table("person")
        self.calls.append((name, period, map_to, person.copy()))
        return person.person_id.map(ANSWERS[name]).to_numpy(dtype=np.int8)

    def get_holder(self, variable):
        return SimpleNamespace(
            get_known_periods=lambda: [fiscal.PERIOD] if self.aggregate else []
        )


@pytest.fixture(autouse=True)
def no_country_engine(monkeypatch):
    monkeypatch.setitem(sys.modules, "policyengine_us", None)


@pytest.fixture
def engines(monkeypatch):
    built = []
    monkeypatch.setattr(
        acs,
        "_formula_owned_columns",
        lambda view: pytest.fail("unexpected ACS preparation"),
    )

    def fresh(view):
        assert not built or built[-1].dataset is None
        built.append(_Engine(view))
        return built[-1]

    monkeypatch.setattr(fiscal, "_input_batch_engine", fresh)
    return built


def _evaluate(view, route="national", size=1):
    return evaluation.evaluate_assigned_medicaid(
        view,
        route=route,
        batch_size=size,
        summary_path=SUMMARY if route == "acs" else None,
    )


@pytest.mark.parametrize("route", ["national", "acs"])
def test_assigned_households_and_route_preparation(route, engines, monkeypatch, capsys):
    frame = _assigned()
    if route == "acs":
        frame = frame.with_columns(
            "person", other_input=np.nan, **{ELIGIBLE: False, ENROLLED: True}
        )
    original = {entity: frame.table(entity).copy() for entity in frame.entities}
    fills = []

    def context(summary_path, *, engine, system, summary=None):
        assert engine is None and system is None and summary is None
        fills.append(summary_path)
        default = SimpleNamespace(value_type=float, default_value=3.0)
        return acs._ReviewedNullContext(
            register={("person", "other_input"): {"missing_rows": 4}},
            declared=set(),
            input_names={"other_input"},
            system=SimpleNamespace(variables={"other_input": default}),
        )

    monkeypatch.setattr(
        acs, "_formula_owned_columns", lambda view: {ELIGIBLE, ENROLLED}
    )
    monkeypatch.setattr(acs, "_reviewed_null_context", context)
    results = _evaluate(frame, route)
    assert capsys.readouterr() == ("", "")
    assert fills == ([SUMMARY] if route == "acs" else [])
    assert len(engines) == 2
    for household, engine in enumerate(engines, 1):
        assert engine.dataset is None
        assert [call[0] for call in engine.calls] == [ELIGIBLE, ENROLLED]
        expected = original["person"].loc[
            original["person"].person_household_id == household
        ]
        if route == "acs":
            expected = expected.drop(columns=[ELIGIBLE, ENROLLED]).assign(
                other_input=3.0
            )
        for _, period, map_to, people in engine.calls:
            assert (period, map_to) == (fiscal.PERIOD, "person")
            pd.testing.assert_frame_equal(people, expected)
    for result, name in zip(results, ANSWERS, strict=True):
        np.testing.assert_array_equal(
            result,
            frame.person.person_id.map(ANSWERS[name]).to_numpy(dtype=np.int8),
            strict=True,
        )
    for entity, table in original.items():
        pd.testing.assert_frame_equal(frame.table(entity), table)


@settings(max_examples=8, deadline=None)
@given(st.permutations(range(4)), st.integers(1, 2))
def test_person_order_independent_of_batches(order, size):
    frame = _assigned(order)
    with pytest.MonkeyPatch.context() as patch:
        plan = evaluation.household_batch_plan

        def reverse(*args, **kwargs):
            result = plan(*args, **kwargs)
            return replace(result, batches=result.batches[::-1])

        patch.setattr(evaluation, "household_batch_plan", reverse)
        patch.setattr(fiscal, "_input_batch_engine", _Engine)
        results = _evaluate(frame, size=size)
    for values, name in zip(results, ANSWERS, strict=True):
        np.testing.assert_array_equal(values, frame.person.person_id.map(ANSWERS[name]))


@pytest.mark.parametrize("name", [ELIGIBLE, ENROLLED])
@pytest.mark.parametrize(
    "bad",
    [
        [1],
        [[1, 0]],
        [np.nan, 0],
        [pd.NA, 1],
        [2, 0],
        [-1, 1],
        [1, 0.5],
        ["0", "1"],
        None,
    ],
)
def test_invalid_raw_output_releases_engine(name, bad, engines, monkeypatch):
    calculate = _Engine.calculate

    def invalid(self, variable, **kwargs):
        return bad if variable == name else calculate(self, variable, **kwargs)

    monkeypatch.setattr(_Engine, "calculate", invalid)
    with pytest.raises(ValueError, match=name):
        _evaluate(_assigned())
    assert len(engines) == 1 and engines[0].dataset is None


def test_calculation_failure_releases_engine(engines, monkeypatch):
    def fail(self, variable, **kwargs):
        if variable == ENROLLED:
            raise RuntimeError("synthetic failure")
        return np.ones(2)

    monkeypatch.setattr(_Engine, "calculate", fail)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        _evaluate(_assigned())
    assert len(engines) == 1 and engines[0].dataset is None


@pytest.mark.parametrize("route,size", [("national", 1), ("acs", 2)])
@pytest.mark.parametrize("problem", ["group", "claim", "aggregate"])
def test_batch_refusals(route, size, problem, engines, monkeypatch):
    frame = _assigned()
    monkeypatch.setattr(acs, "_prepass_view_contract", lambda view, **kwargs: view)
    if problem == "group":
        frame = frame.with_columns("person", person_family_id=[1, 1, 2, 2])
    elif problem == "claim":
        frame = frame.with_columns("person", medicaid_claiming_tax_unit_id=[1, 0, 0, 0])
    else:
        calculate = _Engine.calculate

        def aggregate(self, name, **kwargs):
            self.aggregate = name == ENROLLED
            return calculate(self, name, **kwargs)

        monkeypatch.setattr(_Engine, "calculate", aggregate)
    with pytest.raises(ValueError, match="nested|claiming|aggregate"):
        _evaluate(frame, route, size)
    assert len(engines) == int(problem == "aggregate")
    assert all(engine.dataset is None for engine in engines)


@pytest.mark.parametrize("ids", [[11, 11], [11, 99], [11, None], [11], [21, 22]])
def test_batch_keys_must_cover_each_person_once(ids, engines, monkeypatch):
    original = evaluation._batch

    def altered(view, **kwargs):
        keys, eligible, enrolled = original(view, **kwargs)
        if kwargs["batch"] == 1:
            return np.asarray(ids), eligible[: len(ids)], enrolled[: len(ids)]
        return keys, eligible, enrolled

    monkeypatch.setattr(evaluation, "_batch", altered)
    with pytest.raises(ValueError, match="person"):
        _evaluate(_assigned())


@pytest.mark.parametrize(
    "column,bad",
    [
        ("person_id", [1, 1, 2, 3]),
        ("person_id", [1, None, 2, 3]),
        ("person_id", ["a", "b", " ", "c"]),
        (FLAG, [1, 0, None, 0]),
        (FLAG, [1, 2, 1, 0]),
    ],
)
def test_invalid_assignment_before_preparation(column, bad, engines):
    frame = _assigned()
    # A frame refuses some of these ids, so they go into the table it stores.
    frame._tables["person"][column] = bad
    with pytest.raises(ValueError):
        _evaluate(frame, "acs")
    assert not engines


@pytest.mark.parametrize(
    "options",
    [
        {"route": "acs", "batch_size": 1},
        {"route": "other", "batch_size": 1},
        *(
            {"route": "national", "batch_size": size}
            for size in [None, 0, -1, True, 1.5]
        ),
    ],
)
def test_invalid_options(options, engines):
    with pytest.raises(ValueError):
        evaluation.evaluate_assigned_medicaid(_assigned(), **options)
    assert not engines


@pytest.mark.parametrize("column", [ELIGIBLE, ENROLLED])
def test_national_cannot_feed_a_stored_answer(column, engines):
    frame = _assigned()
    frame = frame.with_columns("person", **{column: True})
    with pytest.raises(ValueError, match="stored"):
        _evaluate(frame)
    assert not engines


def test_acs_cannot_overwrite_assignment(engines, monkeypatch):
    frame = _assigned()
    original = frame.person.copy()

    def overwrite(view, **kwargs):
        return view.with_columns("person", **{FLAG: True})

    monkeypatch.setattr(acs, "_prepass_view_contract", overwrite)
    with pytest.raises(ValueError, match="assignment"):
        _evaluate(frame, "acs")
    assert not engines
    pd.testing.assert_frame_equal(frame.person, original)
