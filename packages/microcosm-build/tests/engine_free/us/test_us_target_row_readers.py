"""Readers of the US target rows return what they returned from columns.

Target compilation stores the values it computes as target rows only
(decision 1.1 · 3). Each reader here runs on the fake engine of
``test_support.microcosm_build.us_batched_target_materialization`` and is
checked two ways: it receives the target rows, and its output equals, byte for
byte, the output computed from the columns target compilation computed, which
``_record_computed_columns`` records as it runs.
"""

from __future__ import annotations

import importlib.util
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from microcosm.calibrate import TargetRegistry, score_targets
from test_support.microcosm_build.us_batched_target_materialization import (
    _REFORMS,
    _TARGETS,
    _TEST_PATHS,
    _install_fake_engine,
    _load_builder_module,
    _nested_frame,
    _record_computed_columns,
)


def _load_tool(name: str):
    tools_path = str(_TEST_PATHS.repository / "tools")
    if tools_path not in sys.path:
        sys.path.insert(0, tools_path)
    spec = importlib.util.spec_from_file_location(
        name, _TEST_PATHS.repository / "tools" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _score_bytes(result) -> bytes:
    """Everything a score returns that a reader can see, as bytes."""

    problem = result.problem
    return pickle.dumps(
        (
            problem.matrix.data.tobytes(),
            np.asarray(problem.matrix.indices, dtype=np.int64).tobytes(),
            np.asarray(problem.matrix.indptr, dtype=np.int64).tobytes(),
            problem.target_vector.tobytes(),
            problem.names,
            tuple((skipped.target.name, skipped.reason) for skipped in result.skipped),
            np.asarray(result.weights).tobytes(),
            np.asarray(result.initial_weights).tobytes(),
            tuple(
                (
                    diagnostic.name,
                    diagnostic.target,
                    diagnostic.initial_estimate,
                    diagnostic.final_estimate,
                )
                for diagnostic in result.diagnostics
            ),
            result.loss_trajectory.tobytes(),
            result.closing_loss,
            result.target_loss_weights.tobytes(),
            result.target_loss_scales.tobytes(),
            result.n_nonzero,
            sorted(result.options.items()),
        )
    )


class _ScoreCalls:
    """``score_targets``, keeping the frame, targets and arguments of each call."""

    def __init__(self) -> None:
        self.calls: list[tuple[object, object, dict[str, object]]] = []

    def __call__(self, frame, targets, **kwargs):
        self.calls.append((frame, targets, kwargs))
        return score_targets(frame, targets, **kwargs)


def _passing_gate(*args, **kwargs):
    return SimpleNamespace(passed=True, failures=(), details={})


def _stub_scorer_inputs(release, monkeypatch, frame) -> None:
    """The scorers' inputs: the fixture frame and targets, no ledger or files."""

    monkeypatch.setattr(release, "_sha256", lambda path: "0" * 64)
    monkeypatch.setattr(
        release, "_assert_cd_vintage_support_matches", lambda h5, metadata: None
    )
    monkeypatch.setattr(
        release,
        "load_ledger_consumer_artifact",
        lambda path: SimpleNamespace(facts=()),
    )
    monkeypatch.setattr(
        release, "load_congressional_district_vintage_crosswalk", lambda path: None
    )
    monkeypatch.setattr(
        release,
        "compile_us_fiscal_target_registry",
        lambda facts, **kwargs: TargetRegistry(list(_TARGETS), country="us"),
    )
    monkeypatch.setattr(release, "target_profile_coverage_gate", _passing_gate)
    monkeypatch.setattr(release, "_load_frame", lambda path: frame)
    monkeypatch.setattr(
        release,
        "_with_base_population_mass_repair",
        lambda base_frame: (base_frame, {"mode": "fixture"}),
    )
    monkeypatch.setattr(release, "_base_population_scale_gate", _passing_gate)
    monkeypatch.setattr(release, "_health_input_signal_gate", _passing_gate)


def _assert_scored_as_the_columns(score_calls: _ScoreCalls, result, computed):
    """One score, from the target rows, equal to the score of the columns."""

    ((target_frame, targets, kwargs),) = score_calls.calls
    assert kwargs.get("target_rows") is not None
    column_kwargs = {
        name: value for name, value in kwargs.items() if name != "target_rows"
    }
    from_columns = score_targets(
        computed.column_target_frame(target_frame), targets, **column_kwargs
    )
    assert not from_columns.skipped
    assert _score_bytes(result) == _score_bytes(from_columns)


@pytest.mark.parametrize("batch_size", [1, 3, 0])
def test_fiscal_scorer_scores_the_target_rows_as_it_scored_the_columns(
    monkeypatch, tmp_path, batch_size
) -> None:
    scorer = _load_tool("score_us_fiscal_targets")
    release = scorer.release
    frame = _nested_frame()
    _install_fake_engine(release, monkeypatch, reform_specs=_REFORMS)
    computed = _record_computed_columns(release, monkeypatch)
    _stub_scorer_inputs(release, monkeypatch, frame)
    score_calls = _ScoreCalls()
    monkeypatch.setattr(scorer, "score_targets", score_calls)

    result, _, compilation, _ = scorer.score_frame(
        h5=tmp_path / "base.h5",
        ledger_facts=tmp_path / "facts.jsonl",
        congressional_district_vintage_crosswalk=tmp_path / "crosswalk.parquet",
        maximum_microsim_batch_size=batch_size,
    )

    assert compilation["dropped_target_names"] == []
    _assert_scored_as_the_columns(score_calls, result, computed)


@pytest.mark.parametrize("batch_size", [1, 3, 0])
def test_state_file_scorer_scores_the_target_rows_as_it_scored_the_columns(
    monkeypatch, tmp_path, batch_size
) -> None:
    fiscal_scorer = _load_tool("score_us_fiscal_targets")
    state_scorer = _load_tool("score_us_state_files")
    release = fiscal_scorer.release
    frame = _nested_frame()
    _install_fake_engine(release, monkeypatch, reform_specs=_REFORMS)
    computed = _record_computed_columns(release, monkeypatch)
    _stub_scorer_inputs(release, monkeypatch, frame)
    score_calls = _ScoreCalls()
    monkeypatch.setattr(
        state_scorer,
        "_load_runtime",
        lambda: (release, fiscal_scorer, score_calls, None),
    )
    monkeypatch.setattr(
        state_scorer, "required_state_file_inventory", lambda directory: None
    )
    monkeypatch.setattr(
        state_scorer, "assert_required_state_files_present", lambda inventory: None
    )
    monkeypatch.setattr(
        state_scorer,
        "_load_state_collection",
        lambda directory, **kwargs: (frame, [], "0" * 64),
    )

    result, _, compilation, _ = state_scorer.score_state_files(
        state_h5_dir=tmp_path,
        ledger_facts=tmp_path / "facts.jsonl",
        maximum_microsim_batch_size=batch_size,
    )

    assert compilation["dropped_target_names"] == []
    _assert_scored_as_the_columns(score_calls, result, computed)


@pytest.mark.parametrize("batch_size", [1, 3, 0])
def test_export_audit_reads_the_target_rows_and_matches_the_columns_exactly(
    monkeypatch, tmp_path, batch_size
) -> None:
    """``--audit-export-targets`` materializes the exported file again and
    compares each target's value with the calibration's final estimate. It
    takes the values from the target rows. With no tolerance it accepts final
    estimates equal to each target's ``achieved_value`` on the computed
    columns, and refuses one estimate a single float step away."""

    builder = _load_builder_module()
    frame = _nested_frame()
    _install_fake_engine(builder, monkeypatch, reform_specs=_REFORMS)
    computed = _record_computed_columns(builder, monkeypatch)
    materialize = builder._materialize_target_frame_and_rows
    target_frame, _, registry, _ = materialize(
        frame, _TARGETS, maximum_microsim_batch_size=batch_size
    )
    column_frame = computed.column_target_frame(target_frame)
    weights = column_frame.weights_for("household").values
    targets = tuple(registry.to_target_set())
    exact = {
        target.row_name: target.achieved_value(column_frame, weights)
        for target in targets
    }
    materialize_calls = []

    def counting_materialize(*args, **kwargs):
        materialize_calls.append(kwargs["maximum_microsim_batch_size"])
        return materialize(*args, **kwargs)

    monkeypatch.setattr(
        builder, "_materialize_target_frame_and_rows", counting_materialize
    )
    monkeypatch.setattr(builder, "_load_frame", lambda path: frame)
    monkeypatch.setattr(builder, "POST_EXPORT_RELATIVE_TOLERANCE", 0.0)
    monkeypatch.setattr(builder, "POST_EXPORT_ABSOLUTE_TOLERANCE", 0.0)

    def calibration_result(final_estimates):
        return SimpleNamespace(
            diagnostics=tuple(
                SimpleNamespace(name=name, final_estimate=value)
                for name, value in final_estimates.items()
            )
        )

    builder._assert_export_matches_calibration(
        tmp_path / "candidate.h5",
        calibration_result(exact),
        _TARGETS,
        maximum_microsim_batch_size=batch_size,
    )
    assert materialize_calls == [batch_size]

    jct_name = next(name for name in exact if name.startswith("jct_mock_credit@"))
    assert exact[jct_name] != 0.0
    one_step_away = {**exact, jct_name: np.nextafter(exact[jct_name], np.inf)}
    with pytest.raises(RuntimeError, match=rf"{jct_name} exported value"):
        builder._assert_export_matches_calibration(
            tmp_path / "candidate.h5",
            calibration_result(one_step_away),
            _TARGETS,
            maximum_microsim_batch_size=batch_size,
        )
