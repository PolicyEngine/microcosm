"""Exercise the five person-level writes with positional forest predictions."""

from importlib import import_module

import numpy as np
import pandas as pd
import pytest

from microcosm.build.source_runtime import SourceRuntimeError
from test_support.microcosm_build.us_weeks_unemployed import (
    _gate_frame,
    _stacked_gate_frame,
    us_weeks_unemployed_summary,
)


@pytest.fixture(
    params=[
        ("workers_compensation", ["workers_compensation"]),
        ("child_support", ["child_support_received", "child_support_expense"]),
        ("disability_benefits", ["disability_benefits"]),
        (
            "prior_year_income",
            ["employment_income_last_year", "self_employment_income_last_year"],
        ),
        ("weeks_unemployed", ["weeks_unemployed"]),
    ],
    ids=lambda case: case[0],
)
def stage(request, monkeypatch):
    name, columns = request.param
    module = import_module(f"microcosm.build.us_runtime.{name}")
    operation = getattr(module, f"us_{name}_stage_spec")().operations[2]
    impute = getattr(module, f"impute_us_{name}_to_puf_support_from_manifest")
    roles = ["DEPENDENT", "HEAD", "DEPENDENT", "SPOUSE"]
    people = pd.DataFrame(
        {
            "person_support_channel": ["asec"] * 4 + ["puf_tax_detail"] * 4,
            "tax_unit_role_input": roles * 2,
            "person_tax_unit_id": [1] * 4 + [2] * 4,
            "person_weight": np.arange(1.0, 9.0),
        },
        index=np.arange(10, 18),
    )
    for predictor in operation.parameters["predictors"]:
        people[f"{name}_predictor_{predictor}"] = 1.0
    for column in columns:
        amount = 7 if name == "weeks_unemployed" else 2400
        if column == "self_employment_income_last_year":
            amount = -300
        people[column] = [amount, 3.0, 0.0, 4.0] * 2

    def draw(size, offset):
        values = np.arange(11.0, 11.0 + size) + offset * 10
        return values if name == "weeks_unemployed" else np.nextafter(values, np.inf)

    def run(frame):
        class Forest:
            def __init__(self, *, n_estimators, seed):
                assert seed == 0
                assert n_estimators == operation.parameters["n_estimators"]

            def fit(self, training, predictors, outputs, *, weights):
                survey = frame["person_support_channel"].eq("asec")
                assert training.index.equals(frame.index[survey])
                np.testing.assert_array_equal(
                    weights, frame.loc[survey, "person_weight"]
                )
                assert set(outputs) == set(columns)
                return self

            def predict(self, test):
                copies = frame["person_support_channel"].eq("puf_tax_detail")
                assert test.index.equals(frame.index[copies])
                return pd.DataFrame(
                    {col: draw(len(test), i) for i, col in enumerate(columns)}
                )

        monkeypatch.setattr(module, "QRF", Forest)
        return impute(frame, operation, None)

    return people, columns, draw, run


@pytest.mark.parametrize("shuffled", [False, True])
@pytest.mark.parametrize("dependents", [True, False])
def test_original_draw_positions(stage, shuffled, dependents):
    people, columns, draw, run = stage
    if not dependents:
        people = people.drop(index=[10, 12, 14, 16])
    if shuffled:
        people = people.sample(frac=1, random_state=71)
    original = people.copy()
    expected = people.copy()
    copies = people.index[people.person_support_channel == "puf_tax_detail"]
    for i, column in enumerate(columns):
        # The old write assigned every draw in order, including positions
        # occupied by dependents. Filers must still receive those exact bits.
        for row, value in zip(copies, draw(len(copies), i), strict=True):
            if row in (15, 17):
                expected.loc[row, column] = value
    pd.testing.assert_frame_equal(run(people), expected, check_exact=True)
    pd.testing.assert_frame_equal(people, original, check_exact=True)


@pytest.mark.parametrize("bad", ["absent", None, "OTHER"])
def test_requires_known_roles(stage, bad):
    people, _, _, run = stage
    if bad == "absent":
        del people["tax_unit_role_input"]
    else:
        people.loc[14, "tax_unit_role_input"] = bad
    with pytest.raises(SourceRuntimeError, match="tax_unit_role_input"):
        run(people)


def test_blank_dependent_output_fails_like_blank_training_target(stage):
    people, columns, _, run = stage
    for row in (10, 14):
        broken = people.copy()
        broken.loc[row, columns[-1]] = np.nan
        with pytest.raises(SourceRuntimeError, match="(?i)nonfinite"):
            run(broken)


def test_detects_corruption_after_write(stage, monkeypatch):
    people, columns, _, run = stage
    indexer = type(people.loc)
    write = indexer.__setitem__

    def corrupt(loc, key, value):
        write(loc, key, value)
        if isinstance(key, tuple) and key[1] == columns[-1]:
            write(loc, ([14, 16], columns[-1]), 19.0)

    monkeypatch.setattr(indexer, "__setitem__", corrupt)
    with pytest.raises(SourceRuntimeError, match="changed on 2 copied dependent"):
        run(people)


@pytest.mark.parametrize("make_frame", [_gate_frame, _stacked_gate_frame])
def test_reported_weeks_without_benefits_still_have_a_limit(make_frame):
    frame = make_frame()
    person = frame.table("person").copy()
    row = 1000 if make_frame is _gate_frame else 500
    person.loc[row, "tax_unit_role_input"] = "DEPENDENT"
    person.loc[row, "unemployment_compensation"] = 0
    person.loc[row, ["LKWEEKS", "weeks_unemployed"]] = 52
    summary = us_weeks_unemployed_summary(frame.replace_tables(person=person))
    assert summary["uc_constraint_mismatch_count"] == 0
    assert summary["source_mismatch_count"] == 0
    assert summary["out_of_range"] == 0
    person.loc[row, "weeks_unemployed"] = 53
    summary = us_weeks_unemployed_summary(frame.replace_tables(person=person))
    assert summary["out_of_range"] == 1
    assert summary["source_mismatch_count"] == 1


def test_pre_clone_pass_needs_no_roles(stage):
    people, _, _, run = stage
    survey = people.iloc[:4].drop(columns=["tax_unit_role_input"])
    # The pre-clone pass has no support metadata or tax-unit roles.
    raw = survey.drop(columns=["person_support_channel"])
    pd.testing.assert_frame_equal(run(raw), raw, check_exact=True)
