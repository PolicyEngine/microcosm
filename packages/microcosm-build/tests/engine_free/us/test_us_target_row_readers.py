"""Readers of the US target rows return what they returned from columns.

Target compilation stores the values it computes as target rows only
(decision 1.1 · 3). Each reader here runs on the fake engine of
``test_support.microcosm_build.us_batched_target_materialization`` and is
checked two ways: it receives the target rows, and its output equals, byte for
byte, the output computed from the columns target compilation computed, which
``_record_computed_columns`` records as it runs. Each check also runs with a NaN,
an infinite value and a -0.0 in computed columns (``_with_non_finite_values``).
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import pickle
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from microcosm.calibrate import TargetRegistry, score_targets
from microcosm.data.us_engine_variables import ACA_PRICE_RESPONSE_INPUTS
from microcosm.frame import Frame
from test_support.microcosm_build.us_batched_target_materialization import (
    _REFORMS,
    _TARGETS,
    _TEST_PATHS,
    _install_fake_engine,
    _load_builder_module,
    _nested_frame,
    _record_computed_columns,
    _soi,
    _spec,
    _with_non_finite_values,
)

_VALUES = pytest.mark.parametrize(
    "non_finite", [False, True], ids=["finite values", "NaN, infinite and -0.0"]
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


def _install_engine_recording_columns(module, monkeypatch, *, non_finite: bool):
    """The fake engine, with NaN, infinite and -0.0 values when ``non_finite``,
    and a record of every column target compilation computes."""

    _install_fake_engine(module, monkeypatch, reform_specs=_REFORMS)
    if non_finite:
        monkeypatch.setattr(
            module,
            "_base_simulation_household_columns",
            _with_non_finite_values(module._base_simulation_household_columns),
        )
    return _record_computed_columns(module, monkeypatch)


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


def _assert_scored_as_the_columns(
    score_calls: _ScoreCalls, result, computed, *, non_finite: bool
):
    """One score, from the target rows, equal to the score of the columns.

    The targets whose columns hold a NaN or infinite value are skipped."""

    ((target_frame, targets, kwargs),) = score_calls.calls
    assert kwargs.get("target_rows") is not None
    column_kwargs = {
        name: value for name, value in kwargs.items() if name != "target_rows"
    }
    from_columns = score_targets(
        computed.column_target_frame(target_frame), targets, **column_kwargs
    )
    assert bool(from_columns.skipped) == non_finite
    assert _score_bytes(result) == _score_bytes(from_columns)


@_VALUES
@pytest.mark.parametrize("batch_size", [1, 3, 0])
def test_fiscal_scorer_scores_the_target_rows_as_it_scored_the_columns(
    monkeypatch, tmp_path, batch_size, non_finite
) -> None:
    scorer = _load_tool("score_us_fiscal_targets")
    release = scorer.release
    frame = _nested_frame()
    computed = _install_engine_recording_columns(
        release, monkeypatch, non_finite=non_finite
    )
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
    _assert_scored_as_the_columns(score_calls, result, computed, non_finite=non_finite)


@_VALUES
@pytest.mark.parametrize("batch_size", [1, 3, 0])
def test_state_file_scorer_scores_the_target_rows_as_it_scored_the_columns(
    monkeypatch, tmp_path, batch_size, non_finite
) -> None:
    fiscal_scorer = _load_tool("score_us_fiscal_targets")
    state_scorer = _load_tool("score_us_state_files")
    release = fiscal_scorer.release
    frame = _nested_frame()
    computed = _install_engine_recording_columns(
        release, monkeypatch, non_finite=non_finite
    )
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
    _assert_scored_as_the_columns(score_calls, result, computed, non_finite=non_finite)


def _calibration_result(final_estimates):
    return SimpleNamespace(
        diagnostics=tuple(
            SimpleNamespace(name=name, final_estimate=value)
            for name, value in final_estimates.items()
        )
    )


class _ExportedValues:
    """``_exported_target_values``, keeping what each call returns."""

    def __init__(self, builder) -> None:
        self.real = builder._exported_target_values
        self.returned: list[tuple[float, ...]] = []

    def __call__(self, *args, **kwargs):
        values = self.real(*args, **kwargs)
        self.returned.append(values)
        return values


@_VALUES
@pytest.mark.parametrize("batch_size", [1, 3, 0])
def test_export_audit_reads_the_target_rows_and_matches_the_columns_exactly(
    monkeypatch, tmp_path, batch_size, non_finite
) -> None:
    """``--audit-export-targets`` materializes the exported file again and
    compares each target's value with the calibration's final estimate. It
    takes the values from the target rows, and they equal each target's
    ``achieved_value`` on the computed columns. With no tolerance it accepts
    exact finite estimates and refuses one estimate a single float step
    away. Non-finite values are refused even when both sides agree."""

    builder = _load_builder_module()
    frame = _nested_frame()
    computed = _install_engine_recording_columns(
        builder, monkeypatch, non_finite=non_finite
    )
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
    exported = _ExportedValues(builder)
    monkeypatch.setattr(builder, "_exported_target_values", exported)

    def audit_exact():
        builder._assert_export_matches_calibration(
            tmp_path / "candidate.h5",
            _calibration_result(exact),
            _TARGETS,
            maximum_microsim_batch_size=batch_size,
        )

    if non_finite:
        with pytest.raises(RuntimeError) as error:
            audit_exact()
        expected = {name for name, value in exact.items() if not np.isfinite(value)}
        assert {name for name in exact if name in str(error.value)} == expected
    else:
        audit_exact()
    assert materialize_calls == [batch_size]
    (exported_values,) = exported.returned
    np.testing.assert_array_equal(
        np.asarray(exported_values), np.asarray(list(exact.values()))
    )
    assert np.isnan(exported_values).any() == non_finite

    jct_name = next(name for name in exact if name.startswith("jct_mock_credit@"))
    assert exact[jct_name] != 0.0
    one_step_away = {**exact, jct_name: np.nextafter(exact[jct_name], np.inf)}
    with pytest.raises(RuntimeError, match=rf"{jct_name} exported value"):
        builder._assert_export_matches_calibration(
            tmp_path / "candidate.h5",
            _calibration_result(one_step_away),
            _TARGETS,
            maximum_microsim_batch_size=batch_size,
        )


def _with_staged_flag(frame) -> Frame:
    """``frame`` with a staged 0/1 household column, ``fixture_flag``."""

    tables = {entity: frame.table(entity) for entity in frame.entities}
    tables["household"] = tables["household"].assign(
        fixture_flag=np.asarray([1, 0, 1, 1, 0], dtype=np.int64)
    )
    return Frame(tables, frame.schema, {"household": frame.weights_for("household")})


_STAGED_MEASURE_AND_FILTER = dataclasses.replace(
    _spec("household_input_of_flagged", "fixture", measure="household_input"),
    filter="fixture_flag",
)
_ROW_MEASURE_WITH_A_STAGED_FILTER = dataclasses.replace(
    _spec("flagged_agi_amount", "fixture", measure="agi_amount"),
    filter="fixture_flag",
)


def test_export_audit_evaluates_targets_no_row_holds_on_the_staged_columns(
    monkeypatch, tmp_path
) -> None:
    """Calibration compiles a target whose measure and filter are staged
    columns from the target frame, so the export audit evaluates it there, as
    ``achieved_value`` evaluated every target before. A target that reads a
    stored row and has a filter is refused, as calibration refuses it."""

    builder = _load_builder_module()
    frame = _with_staged_flag(_nested_frame())
    _install_fake_engine(builder, monkeypatch, reform_specs=_REFORMS)
    computed = _record_computed_columns(builder, monkeypatch)
    specs = (*_TARGETS, _STAGED_MEASURE_AND_FILTER)
    target_frame, _, registry, _ = builder._materialize_target_frame_and_rows(
        frame, specs, maximum_microsim_batch_size=2
    )
    column_frame = computed.column_target_frame(target_frame)
    exact = {
        target.row_name: target.achieved_value(
            column_frame, column_frame.weights_for(target.entity).values
        )
        for target in registry.to_target_set()
    }
    staged_name = next(
        name for name in exact if name.startswith("household_input_of_flagged")
    )
    assert exact[staged_name] != 0.0
    monkeypatch.setattr(builder, "_load_frame", lambda path: frame)
    monkeypatch.setattr(builder, "POST_EXPORT_RELATIVE_TOLERANCE", 0.0)
    monkeypatch.setattr(builder, "POST_EXPORT_ABSOLUTE_TOLERANCE", 0.0)

    try:
        builder._assert_export_matches_calibration(
            tmp_path / "candidate.h5",
            _calibration_result(exact),
            specs,
            maximum_microsim_batch_size=2,
        )
    except ValueError as error:
        pytest.fail(f"The export audit refused a target calibration compiles: {error}")
    with pytest.raises(RuntimeError, match=rf"{staged_name} exported value"):
        builder._assert_export_matches_calibration(
            tmp_path / "candidate.h5",
            _calibration_result(
                {**exact, staged_name: np.nextafter(exact[staged_name], np.inf)}
            ),
            specs,
            maximum_microsim_batch_size=2,
        )
    with pytest.raises(ValueError, match="flagged_agi_amount"):
        builder._assert_export_matches_calibration(
            tmp_path / "candidate.h5",
            _calibration_result(exact),
            (*specs, _ROW_MEASURE_WITH_A_STAGED_FILTER),
            maximum_microsim_batch_size=2,
        )


def _fiscal_soi_scorer(monkeypatch, frame):
    from microcosm.calibrate.hierarchy import (
        CalibrationHierarchy,
        HierarchyCategory,
        HierarchyGeography,
        HierarchyNode,
    )
    from test_support.microcosm_build import (
        us_batched_target_materialization as helpers,
    )

    target = dataclasses.replace(
        helpers._soi("returns", "count"),
        hierarchy=CalibrationHierarchy(
            provider=HierarchyNode("irs_soi", "IRS SOI"),
            category=HierarchyCategory("irs_soi.returns", "Returns", "irs_soi"),
            geography=HierarchyGeography("0100000US", "United States", "country"),
            dimensions=(),
            target=HierarchyNode("returns", "Returns"),
        ),
    )
    scorer = _load_tool("score_us_fiscal_targets")
    release = scorer.release
    _stub_scorer_inputs(release, monkeypatch, frame)
    _install_fake_engine(release, monkeypatch, reform_specs=())
    monkeypatch.setattr(
        release,
        "compile_us_fiscal_target_registry",
        lambda *args, **kwargs: TargetRegistry([target], country="us"),
    )
    original = helpers._record_value

    def value(variable, record_id):
        if variable == "files_return_for_aca_ptc":
            return record_id == 11
        return original(variable, record_id)

    monkeypatch.setattr(helpers, "_record_value", value)
    return scorer


def _write_legacy_frame(scorer, monkeypatch, path, frame):
    entities = {}
    with h5py.File(path, "w") as h5:
        for entity in frame.entities:
            for name, column in frame.table(entity).items():
                entities[name] = entity
                h5[f"{name}/2024"] = column.to_numpy()
        # Non-ACA columns still accept a single child for another year.
        h5["household_weight/2023"] = frame.weights_for("household").values
    monkeypatch.setattr(scorer, "_policyengine_variable_entity_map", lambda: entities)


def _score_legacy(scorer, path, population):
    return scorer.score_frame(
        h5=path,
        ledger_facts=path.with_suffix(".jsonl"),
        congressional_district_vintage_crosswalk=path.with_suffix(".parquet"),
        legacy_pe_flat_h5=True,
        soi_population=population,
    )


@pytest.mark.parametrize("population", ["filers", "all-tax-units"])
@pytest.mark.parametrize("years", [(), (2023,), (2022, 2023)])
def test_legacy_aca_inputs_absent_for_scoring_year(
    monkeypatch, tmp_path, population, years
):
    frame = _nested_frame()
    scorer = _fiscal_soi_scorer(monkeypatch, frame)
    path = tmp_path / "legacy.h5"
    _write_legacy_frame(scorer, monkeypatch, path, frame)
    with h5py.File(path, "a") as h5:
        for name in ACA_PRICE_RESPONSE_INPUTS:
            group = h5[name]
            for year in years:
                group[str(year)] = group["2024"]
            del group["2024"]

    result, _, compilation, _ = _score_legacy(scorer, path, population)
    assert result.diagnostics[0].final_estimate == (1 if population == "filers" else 24)
    layout = compilation["legacy_pe_flat_h5"]
    assert layout["absent_aca_price_response_inputs"] == sorted(
        ACA_PRICE_RESPONSE_INPUTS
    )
    assert layout["unreadable_aca_price_response_inputs"] == []
    assert layout["skipped_columns"] == []
    assert set(ACA_PRICE_RESPONSE_INPUTS).isdisjoint(
        layout["loaded_columns_by_entity"]["tax_unit"]
    )


@pytest.mark.parametrize("population", ["filers", "all-tax-units"])
def test_legacy_aca_draw_root_soft_link(monkeypatch, tmp_path, population):
    frame = _nested_frame()
    scorer = _fiscal_soi_scorer(monkeypatch, frame)
    path = tmp_path / "legacy.h5"
    _write_legacy_frame(scorer, monkeypatch, path, frame)
    name = "aca_take_up_draw"
    with h5py.File(path, "a") as h5:
        del h5[name]
        # The fixture's zero coshares also make valid draws.
        h5[name] = h5py.SoftLink("/aca_take_up_reference_coshare/2024")

    result, _, compilation, _ = _score_legacy(scorer, path, population)
    assert result.diagnostics[0].final_estimate == (1 if population == "filers" else 24)
    layout = compilation["legacy_pe_flat_h5"]
    assert name in layout["loaded_columns_by_entity"]["tax_unit"]
    assert layout["absent_aca_price_response_inputs"] == []
    assert layout["unreadable_aca_price_response_inputs"] == []
    assert layout["skipped_columns"] == []


@pytest.mark.parametrize("population", ["filers", "all-tax-units"])
@pytest.mark.parametrize(
    "draw",
    [
        "other_year",
        "matrix",
        "group",
        "broken_link",
        "datatype",
        "dangling_root_link",
        "open_error",
        "read_error",
        "wrong_length",
    ],
)
def test_legacy_aca_draw_missing_or_unreadable(monkeypatch, tmp_path, population, draw):
    frame = _nested_frame()
    scorer = _fiscal_soi_scorer(monkeypatch, frame)
    path = tmp_path / "legacy.h5"
    _write_legacy_frame(scorer, monkeypatch, path, frame)
    name = "aca_take_up_draw"
    with h5py.File(path, "a") as h5:
        group = h5[name]
        if draw not in ("open_error", "read_error"):
            group.move("2024", "2023")
        if draw == "matrix":
            group["2024"] = np.zeros((frame.n("tax_unit"), 1))
        elif draw == "wrong_length":
            group["2024"] = np.zeros(frame.n("tax_unit") + 1)
        elif draw == "group":
            group.create_group("2024")
        elif draw == "broken_link":
            group["2024"] = h5py.SoftLink("/missing")
        elif draw == "datatype":
            del h5[name]
            h5[name] = np.dtype("float64")
        elif draw == "dangling_root_link":
            del h5[name]
            h5[name] = h5py.SoftLink("/missing")

    if draw == "open_error":
        getitem = h5py.File.__getitem__

        def open_root(h5, key):
            if key == name:
                raise OSError("cannot open draw object")
            return getitem(h5, key)

        monkeypatch.setattr(h5py.File, "__getitem__", open_root)
    elif draw == "read_error":
        getitem = h5py.Dataset.__getitem__

        def read_dataset(dataset, key):
            if dataset.name == "/aca_take_up_draw/2024":
                raise OSError("cannot read draw values")
            return getitem(dataset, key)

        monkeypatch.setattr(h5py.Dataset, "__getitem__", read_dataset)

    if population == "filers":
        if draw == "other_year":
            with pytest.raises(
                RuntimeError, match="or none; it lacks aca_take_up_draw"
            ):
                _score_legacy(scorer, path, population)
        else:
            with pytest.raises(ValueError, match="cannot be read: aca_take_up_draw"):
                _score_legacy(scorer, path, population)
        # Refused scores have no compilation report.
        _, layout = scorer._load_legacy_pe_flat_frame(path)
    else:
        result, _, compilation, _ = _score_legacy(scorer, path, population)
        assert result.diagnostics[0].final_estimate == 24
        layout = compilation["legacy_pe_flat_h5"]

    assert name not in layout["loaded_columns_by_entity"]["tax_unit"]
    if draw == "other_year":
        assert layout["absent_aca_price_response_inputs"] == [name]
        assert layout["unreadable_aca_price_response_inputs"] == []
        assert layout["skipped_columns"] == []
    else:
        assert layout["absent_aca_price_response_inputs"] == []
        assert layout["unreadable_aca_price_response_inputs"] == [name]
        [skipped] = layout["skipped_columns"]
        assert skipped["column"] == name
        assert skipped["reason"]
        if draw == "matrix":
            assert "not one-dimensional" in skipped["reason"]
        elif draw == "group":
            assert "not a dataset" in skipped["reason"]
        elif draw == "datatype":
            assert "not a dataset or group" in skipped["reason"]
        elif draw == "open_error":
            assert skipped["reason"] == "cannot open draw object"
        elif draw == "read_error":
            assert skipped["reason"] == "cannot read draw values"
        elif draw == "wrong_length":
            expected = frame.n("tax_unit")
            assert f"expects {expected} rows, found {expected + 1}" in skipped["reason"]


def test_legacy_unreadable_draw_is_not_an_absent_price_response(monkeypatch, tmp_path):
    from test_support.microcosm_build.us_release_head_to_head_scorer import (
        _fixture_yardstick,
        _load_head_to_head_module,
    )

    comparison = _load_head_to_head_module()
    frame = _nested_frame()
    scorer = _fiscal_soi_scorer(monkeypatch, frame)
    path = tmp_path / "legacy.h5"
    _write_legacy_frame(scorer, monkeypatch, path, frame)
    draw = "aca_take_up_draw"
    absent = sorted(set(ACA_PRICE_RESPONSE_INPUTS) - {draw})
    with h5py.File(path, "a") as h5:
        for name in absent:
            del h5[name]
        del h5[draw]
        h5[f"{draw}/2024"] = np.zeros((frame.n("tax_unit"), 1))

    with pytest.raises(ValueError, match="cannot be read: aca_take_up_draw"):
        _score_legacy(scorer, path, "filers")
    result, _, compilation, _ = _score_legacy(scorer, path, "all-tax-units")
    assert result.diagnostics[0].final_estimate == 24
    layout = compilation["legacy_pe_flat_h5"]
    assert layout["absent_aca_price_response_inputs"] == absent
    assert layout["unreadable_aca_price_response_inputs"] == [draw]

    monkeypatch.setattr(comparison, "fiscal_scorer", scorer)
    monkeypatch.setattr(
        comparison, "_drop_historical_formula_owned_columns", lambda frame: (frame, {})
    )
    registry = TargetRegistry([_soi("returns", "count")], country="us")
    report, _ = comparison.score_loaded_artifact(
        artifact=comparison.load_artifact(path),
        artifact_name="incumbent",
        yardstick=_fixture_yardstick(comparison, registry),
        maximum_microsim_batch_size=None,
        soi_population="all-tax-units",
    )
    assert report["fiscal"]["targets"][0]["actual"] == 24
    assert report["loader"]["layout_receipt"] == layout


def test_other_filer_scorers_refuse_unreadable_legacy_aca_inputs(monkeypatch, tmp_path):
    from test_support.microcosm_build.us_release_head_to_head_scorer import (
        _fixture_yardstick,
        _load_head_to_head_module,
    )

    comparison = _load_head_to_head_module()
    scorer = comparison.fiscal_scorer
    state = _load_tool("score_us_state_files")
    path = tmp_path / "legacy.h5"
    _write_legacy_frame(scorer, monkeypatch, path, _nested_frame())
    with h5py.File(path, "a") as h5:
        del h5["aca_take_up_draw/2024"]
        h5["aca_take_up_draw/2024"] = [[0.1]]

    monkeypatch.setattr(
        comparison, "_drop_historical_formula_owned_columns", lambda frame: (frame, {})
    )
    artifact = comparison.load_artifact(path)
    with pytest.raises(ValueError, match="cannot be read: aca_take_up_draw"):
        comparison.score_loaded_artifact(
            artifact=artifact,
            artifact_name="incumbent",
            yardstick=_fixture_yardstick(comparison),
            maximum_microsim_batch_size=None,
        )
    with pytest.raises(ValueError, match="cannot be read: aca_take_up_draw"):
        state._load_state_frame(
            path,
            release=scorer.release,
            fiscal_scorer=scorer,
            state_abbreviation="CA",
            legacy_pe_flat_h5=True,
        )


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize(
    "flag", ["would_file_taxes_voluntarily", "takes_up_aca_if_eligible"]
)
def test_state_scorer_requires_filer_flags_per_file(
    monkeypatch, tmp_path, legacy, flag
):
    state = _load_tool("score_us_state_files")
    frame = _nested_frame()
    frame = frame.replace_tables(tax_unit=frame.table("tax_unit").drop(columns=flag))
    scorer = _fiscal_soi_scorer(monkeypatch, frame)
    path = tmp_path / "CA.h5"
    if legacy:
        _write_legacy_frame(scorer, monkeypatch, path, frame)
    with pytest.raises(RuntimeError, match=f"scores filers only.*{flag}") as error:
        state._load_state_frame(
            path,
            release=scorer.release,
            fiscal_scorer=scorer,
            state_abbreviation="CA",
            legacy_pe_flat_h5=legacy,
        )
    assert str(path) in str(error.value)
    assert "--soi-population" not in str(error.value)


@pytest.mark.parametrize("legacy", [False, True])
def test_fiscal_soi_population(monkeypatch, tmp_path, capsys, legacy):
    from test_support.microcosm_build import (
        us_batched_target_materialization as helpers,
    )

    frame = _nested_frame()
    scorer = _fiscal_soi_scorer(monkeypatch, frame)
    args = dict(
        h5=tmp_path / "base.h5",
        ledger_facts=tmp_path / "facts.jsonl",
        congressional_district_vintage_crosswalk=tmp_path / "crosswalk.parquet",
        legacy_pe_flat_h5=legacy,
    )
    if legacy:
        _write_legacy_frame(scorer, monkeypatch, args["h5"], frame)
    result, _, compilation, _ = scorer.score_frame(**args)
    assert result.diagnostics[0].final_estimate == 1
    assert compilation["soi_population"] == "filers"
    frame = frame.replace_tables(
        tax_unit=frame.table("tax_unit").drop(
            columns=["would_file_taxes_voluntarily", *helpers.ACA_INPUTS]
        )
    )
    if legacy:
        _write_legacy_frame(scorer, monkeypatch, args["h5"], frame)
    else:
        monkeypatch.setattr(scorer.release, "_load_frame", lambda path: frame)
    with pytest.raises(
        RuntimeError,
        match="would_file_taxes_voluntarily.*--soi-population all-tax-units",
    ):
        scorer.score_frame(**args)
    result, _, compilation, _ = scorer.score_frame(
        **args, soi_population="all-tax-units"
    )
    assert result.diagnostics[0].final_estimate == 2 + 2 + 3 + 4 * 3 + 5
    assert compilation["soi_population"] == "all-tax-units"

    argv = [
        "score",
        "--h5",
        str(args["h5"]),
        "--ledger-facts",
        str(args["ledger_facts"]),
        "--congressional-district-vintage-crosswalk",
        str(args["congressional_district_vintage_crosswalk"]),
        "--no-target-materialization-cache",
        "--out",
        str(tmp_path),
        "--soi-population",
        "all-tax-units",
    ]
    if legacy:
        argv.append("--legacy-pe-flat-h5")
    monkeypatch.setattr(sys, "argv", argv)
    capsys.readouterr()
    scorer.main()
    summary = json.loads((tmp_path / "score_summary.json").read_text())
    diagnostics = json.loads((tmp_path / "calibration_diagnostics.json").read_text())
    assert summary["soi_population"] == "all-tax-units"
    assert (
        diagnostics["build"]["target_compilation"]["soi_population"] == "all-tax-units"
    )
    assert json.loads(capsys.readouterr().out) == summary


def _ctc_audit(
    monkeypatch, population, *, targets=(("ctc_amount", 0), ("ctc_claims", 1))
):
    audit = _load_tool("audit_us_ctc_line19_proxies")
    frame = _nested_frame()
    ids = frame.table("tax_unit").tax_unit_id.to_numpy()
    if population == "all-tax-units":
        frame = frame.replace_tables(
            tax_unit=frame.table("tax_unit").drop(
                columns="would_file_taxes_voluntarily"
            )
        )
    monkeypatch.setattr(audit, "_load_frame", lambda path: frame)
    monkeypatch.setattr(audit, "_dataset_from_frame", lambda frame: frame)
    system = SimpleNamespace(variables={"files_return_for_aca_ptc", "ctc"})
    amounts = np.select([ids == 10, ids == 20], [900.0, 25.0])
    ctc = amounts.copy()

    def calculate(variable, period):
        if variable == "files_return_for_aca_ptc":
            assert population == "filers"
            return ids == 20
        return ctc if variable == "ctc" else amounts

    monkeypatch.setitem(
        sys.modules,
        "policyengine_us",
        SimpleNamespace(
            Microsimulation=lambda dataset: SimpleNamespace(
                tax_benefit_system=system, calculate=calculate
            )
        ),
    )
    facts = [
        {
            "source": {"source_name": "irs_soi"},
            "geography": {"level": "country"},
            "layout": {"groupby_value_id": "all", "measure_id": measure},
            "lineage": {"source_record_id": f"national-{measure}"},
            "value": value,
        }
        for measure, value in targets
    ]
    monkeypatch.setattr(
        audit,
        "load_ledger_consumer_artifact",
        lambda path: SimpleNamespace(facts=facts),
    )
    return audit, ctc


def test_ctc_audit_preserves_previous_outputs_on_nonfinite_estimate(
    monkeypatch, tmp_path
):
    audit, ctc = _ctc_audit(monkeypatch, "filers")
    args = (tmp_path / "base.h5", tmp_path / "facts", tmp_path)
    audit.audit(*args)
    outputs = [
        tmp_path / "ctc_line19_proxy_by_agi.csv",
        tmp_path / "ctc_line19_components.csv",
        tmp_path / "summary.json",
    ]
    before = [path.read_bytes() for path in outputs]

    ctc[ctc == 25] = np.nan  # The filer's AGI stays in the national bin.
    with pytest.raises(ValueError) as error:
        audit.audit(*args)
    assert [path.read_bytes() for path in outputs] == before
    assert "national[0].estimate" in str(error.value)


def test_ctc_audit_rejects_nonfinite_component_for_claims_only(monkeypatch, tmp_path):
    audit, ctc = _ctc_audit(monkeypatch, "filers", targets=(("ctc_claims", 1),))
    # NaN > 0 is false, so the claims estimate stays finite.
    ctc[ctc == 25] = np.nan
    with pytest.raises(ValueError, match=r"component_totals\[\d+\]\.weighted_amount"):
        audit.audit(tmp_path / "base.h5", tmp_path / "facts", tmp_path)


@pytest.mark.parametrize("previous", [False, True])
def test_ctc_audit_unencodable_id_leaves_outputs_untouched(
    monkeypatch, tmp_path, previous
):
    import pandas as pd

    audit, _ = _ctc_audit(monkeypatch, "filers")
    out = tmp_path / "audit"
    args = (tmp_path / "base.h5", tmp_path / "facts", out)
    if previous:
        audit.audit(*args)
    before = {path.name: path.read_bytes() for path in out.glob("*")}
    # Fail on the second target, after the first would have reached disk.
    facts = audit.load_ledger_consumer_artifact(args[1]).facts
    facts[1]["lineage"]["source_record_id"] = "bad-\ud800"
    # Arrow strings would reject the surrogate when building the DataFrame,
    # before CSV serialization gets a chance to touch either file.
    with pd.option_context("mode.string_storage", "python"):
        with pytest.raises(UnicodeEncodeError):
            audit.audit(*args)
    assert {path.name: path.read_bytes() for path in out.glob("*")} == before


@pytest.mark.parametrize("value", [None, "invalid", np.nan])
def test_ctc_audit_rejects_invalid_national_target(monkeypatch, tmp_path, value):
    audit, _ = _ctc_audit(monkeypatch, "filers", targets=(("ctc_amount", value),))
    with pytest.raises(ValueError, match="national-ctc_amount"):
        audit.audit(tmp_path / "base.h5", tmp_path / "facts", tmp_path)


@pytest.mark.parametrize(
    "population,total,count", [("filers", 50, 2), ("all-tax-units", 950, 3)]
)
def test_ctc_audit_soi_population(
    monkeypatch, tmp_path, capsys, population, total, count
):
    import pandas as pd

    audit, _ = _ctc_audit(monkeypatch, population)
    argv = [
        "audit",
        "--base-h5",
        "base.h5",
        "--ledger-facts",
        "facts",
        "--out-dir",
        str(tmp_path),
    ]
    if population != "filers":
        argv.extend(["--soi-population", population])
    monkeypatch.setattr(sys, "argv", argv)
    audit.main()
    summary = json.loads(
        (tmp_path / "summary.json").read_text(), parse_constant=pytest.fail
    )
    full_ctc = [row for row in summary["national"] if row["proxy"] == "full_ctc"]
    assert [row["estimate"] for row in full_ctc] == [total, count]
    assert [row["relative_error"] for row in full_ctc] == [None, count - 1]
    [component] = [
        row for row in summary["component_totals"] if row["variable"] == "ctc"
    ]
    assert component["weighted_amount"] == total
    assert component["weighted_positive_count"] == count
    assert summary["soi_population"] == population
    captured = capsys.readouterr()
    assert json.loads(captured.out, parse_constant=pytest.fail) == {
        "soi_population": population,
        "national": summary["national"],
    }
    assert captured.err == f"Wrote {summary['outputs']['by_agi_csv']}\n"
    for path in summary["outputs"].values():
        rows = pd.read_csv(path)
        assert set(rows.soi_population) == {population}
    components = pd.read_csv(summary["outputs"]["components_csv"])
    ctc = components.loc[components.variable == "ctc"].iloc[0]
    assert (ctc.weighted_amount, ctc.weighted_positive_count) == (total, count)
