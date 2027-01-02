"""The survey's Medicaid answer anchors take-up and nothing else (microcosm#2474).

``has_medicaid_health_coverage_at_interview`` is an input policyengine-us reads.
The release tool takes it off the frame before its first engine pass, hands it
to the steps that read the answer itself, and never writes it.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
from functools import cache
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.medicaid_take_up import (
    US_MEDICAID_TAKE_UP_ANCHOR as ANSWER,
)
from microcosm.build.us_runtime.medicaid_take_up import (
    US_MEDICAID_TAKE_UP_VARIABLE as FLAG,
)
from microcosm.build.us_runtime.parity_reference import load_ecps_parity_known_gaps
from microcosm.build.us_runtime.release_input_coverage import (
    load_release_input_coverage_manifest,
    us_release_input_coverage_gate,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_post_calibration_take_up_inputs import (
    main_frame_assignments,
)
from test_support.paths import paths_for

N = 200
RAW = "NOW_CAID"


@cache
def _builder():
    path = (
        paths_for("microcosm-build").repository
        / "tools"
        / "build_us_fiscal_refresh_release.py"
    )
    spec = importlib.util.spec_from_file_location("us_reported_medicaid_tool", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _frame(answer: np.ndarray) -> Frame:
    """One-person Texas households whose ids are not their row numbers."""
    ids = np.arange(len(answer)) * 7 + 1_000
    person = pd.DataFrame(
        {
            "person_id": ids,
            "age": 30,
            ANSWER: answer,
            # The Census field behind the answer, which stays: 1 is yes, 2 is no.
            RAW: np.where(np.asarray(answer, dtype=bool), 1, 2),
            "source_year": 2023,
            "source_household_id": ids,
            "source_person_id": ids,
            **{f"person_{entity}_id": ids for entity in US_SCHEMA.group_entities},
        }
    )
    tables = {
        entity: pd.DataFrame({f"{entity}_id": ids})
        for entity in US_SCHEMA.group_entities
    }
    tables["household"]["state_fips"] = 48
    return Frame(
        {"person": person, **tables},
        US_SCHEMA,
        {"household": Weights(np.full(len(answer), 100.0), WeightKind.DESIGN)},
    )


def _answers() -> np.ndarray:
    return np.random.default_rng(3).random(N) < 0.2


def _eligible() -> np.ndarray:
    return np.random.default_rng(4).random(N) < 0.6


SPECS = (
    SimpleNamespace(
        name="cms_medicaid.month2024_12.state_enrollment.tx.total_medicaid_enrollment",
        value=7_000.0,
        metadata={
            "ledger_geography_level": "state",
            "state_fips": "48",
            "target_role": "medicaid_enrollment",
        },
    ),
)


def test_the_answer_leaves_the_frame_and_the_given_frame_keeps_it():
    frame = _frame(_answers())
    taken, answer = _builder()._take_reported_medicaid_answer(frame)
    before = frame.table("person")
    assert ANSWER in before
    pd.testing.assert_frame_equal(taken.table("person"), before.drop(columns=ANSWER))
    for entity in US_SCHEMA.group_entities:
        pd.testing.assert_frame_equal(taken.table(entity), frame.table(entity))
    assert answer.index.tolist() == before["person_id"].tolist()
    assert answer.dtype == before[ANSWER].dtype
    assert answer.tolist() == before[ANSWER].tolist()
    assert (taken.table("person")[RAW] == 1).tolist() == _answers().tolist()


@pytest.mark.parametrize("dtype", ["bool", "boolean"])
def test_a_view_gives_each_remaining_person_their_own_answer(dtype):
    frame = _frame(pd.array(_answers(), dtype=dtype))
    taken, answer = _builder()._take_reported_medicaid_answer(frame)
    kept = np.random.default_rng(5).random(N) < 0.5
    view = _builder()._with_reported_medicaid_answer(taken.select(kept), answer)
    pd.testing.assert_series_equal(
        view.table("person")[ANSWER], frame.select(kept).table("person")[ANSWER]
    )
    assert (view.table("person")[RAW] == 1).tolist() == _answers()[kept].tolist()


def test_a_person_without_an_answer_on_record_is_refused():
    taken, answer = _builder()._take_reported_medicaid_answer(_frame(_answers()))
    with pytest.raises(RuntimeError, match=r"^2 person\(s\) have no survey Medicaid"):
        _builder()._with_reported_medicaid_answer(taken, answer.iloc[2:])


def test_a_base_frame_without_the_answer_is_refused():
    taken, _ = _builder()._take_reported_medicaid_answer(_frame(_answers()))
    with pytest.raises(RuntimeError, match=f"no person.{ANSWER}"):
        _builder()._take_reported_medicaid_answer(taken)


def test_take_up_is_the_same_and_the_eligibility_pass_never_sees_the_answer(
    monkeypatch,
):
    """Taking the answer off changes what the engine reads, not who takes up."""
    builder, frame = _builder(), _frame(_answers())
    seen = []

    def eligibility(given, **_kwargs):
        seen.append(ANSWER in given.table("person"))
        return _eligible()

    monkeypatch.setattr(builder, "_medicaid_person_eligibility", eligibility)
    recorded = []
    with_answer, expected = builder._with_medicaid_take_up_outputs(frame, SPECS, seed=7)
    taken, answer = builder._take_reported_medicaid_answer(frame)
    without, diagnostics = builder._with_medicaid_take_up_outputs(
        taken,
        SPECS,
        seed=7,
        reported_medicaid=answer,
        eligibility_recorder=lambda given, _: recorded.append(
            ANSWER in given.table("person")
        ),
    )
    assert seen == [True, False]
    assert recorded == [False]
    assert ANSWER not in without.table("person")
    pd.testing.assert_frame_equal(
        without.table("person"), with_answer.table("person").drop(columns=ANSWER)
    )
    assert diagnostics == expected
    assert (without.table("person")[RAW] == 1).tolist() == _answers().tolist()
    takes_up = without.table("person")[FLAG].to_numpy()
    assert takes_up[_answers()].all()
    assert 0 < takes_up[~_answers()].sum() < (~_answers()).sum()

    final = builder._medicaid_diagnostics_for_existing_output
    assert final(
        without, SPECS, seed=7, eligibility=_eligible(), reported_medicaid=answer
    ) == final(with_answer, SPECS, seed=7, eligibility=_eligible())


def test_main_takes_the_answer_before_its_first_engine_pass():
    builder = _builder()
    assignments = main_frame_assignments(builder)
    (taken_line,) = (
        line
        for line, called in assignments.base_frame_calls
        if called == "_take_reported_medicaid_answer"
    )
    assert taken_line < assignments.first_ssi_pass_line
    later = [
        called for line, called in assignments.base_frame_calls if line > taken_line
    ]
    assert later.index("_with_aca_marketplace_source_outputs") < later.index(
        "_with_medicaid_take_up_outputs"
    )
    # Nothing in ``_main`` keeps a frame with the answer back on it: its one
    # view goes straight into the evidence of the export's coverage check.
    source = inspect.getsource(builder._main)
    (view,) = (
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "EvidenceContext"
        and any(
            isinstance(keyword.value, ast.Call)
            and getattr(keyword.value.func, "id", None)
            == "_with_reported_medicaid_answer"
            for keyword in node.keywords
        )
    )
    assert source.count("_with_reported_medicaid_answer(") == 1
    assert [keyword.arg for keyword in view.keywords] == ["frame"]


def test_the_release_checks_fail_if_the_answer_comes_back():
    manifest = load_release_input_coverage_manifest()
    assert ANSWER not in manifest.required_columns
    assert "microcosm#2474" in manifest.reviewed_exclusions[ANSWER]
    (gap,) = (gap for gap in load_ecps_parity_known_gaps() if gap.variable == ANSWER)
    assert gap.issue == "PolicyEngine/microcosm#2474"

    class Engine:
        def default_values(self, names):
            return dict.fromkeys(names, False)

    frame = _frame(_answers())
    taken, _ = _builder()._take_reported_medicaid_answer(frame)

    def naming_it(candidate):
        gate = us_release_input_coverage_gate(candidate, Engine(), manifest=manifest)
        return [failure for failure in gate.failures if ANSWER in failure]

    assert naming_it(taken) == []
    assert len(naming_it(frame)) == 1


@pytest.mark.parametrize("stored", [(), (RAW,), (RAW, ANSWER)])
def test_a_written_file_that_stores_the_answer_is_refused(
    monkeypatch, tmp_path, stored
):
    """By name, so an answer that is False for everybody is refused too."""
    builder = _builder()
    monkeypatch.setattr(
        builder,
        "installed_us_engine",
        lambda: SimpleNamespace(variables={ANSWER, "age"}, label="policyengine-us"),
    )
    monkeypatch.setattr(
        builder, "h5_stored_tables", lambda _path: {"person": ("age", *stored)}
    )
    found = builder._written_stored_input_verdict_mismatch(
        tmp_path / "written.h5", {"evaluated": True, "refused": []}
    )
    if ANSWER in stored:
        assert found is not None and f"stores {ANSWER}" in found
    else:
        assert found is None
