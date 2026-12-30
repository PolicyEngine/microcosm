"""Pooled post-export scoring (tracker task 1.4 · 7).

``_PooledPostExportScorer`` scores the requests the engine-free dry run
recorded in the shared worker pool and serves each consumer, when it runs
again in the parent, from the results. These tests run the shipped consumers
through it on the scoring tests' fake engine, in spawned workers, and require:

- every file post-export scoring writes, and the manifests' scoring block, to
  be byte-identical to the serial scorer's, at one and at three workers
  (``assert_identical_across_worker_counts``), with only the block's
  ``execution`` record (run metadata) apart;
- every baseline pass to run in the certifying process, as the serial scorer
  runs it, before the pool starts, and the pool to run only reform passes
  (Anthony's decision of 27 November: a worker's memory cap is sized for
  reform passes, and a baseline pass over one batch went over it in the 5%
  export probe);
- the serial scorer's refusals to happen in the workers, with the serial
  error's class name and text: a population aggregate in a multi-batch pass,
  a baseline-branch reader in a reform pass, a reform that moves a
  behavioral-response parameter;
- the merged baseline pass's failure to fall back to each consumer's own pass,
  as the serial scorer does, a changed batch file to stop scoring, and a
  request the dry run did not record to be refused;
- certification (``_certify_us_build``) to close the scorer when an error
  stops it during scoring (tracker task 1.4 · 8): the reform-coverage check's
  reform units run first, and its refusal, or any stage's error, kills the
  units still running and removes the batch files, even when closing fails
  partway, while a failed check that certification goes on past cancels
  nothing.
"""

# The ``builder`` fixture is imported, and each test takes it by name.
# ruff: noqa: F401, F811
from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing
import os
import sys
import time
import types
from collections import defaultdict
from pathlib import Path

import pytest

from microcosm.build import stage_cost_model
from microcosm.build.stage_cost_model import read_stage_cost_model_document
from microcosm.build.termination import BuildTerminatedError
from microcosm.build.us_runtime.household_batch_files import HouseholdBatchFileError
from microcosm.build.us_runtime.post_export_requests import (
    RECORDS_REQUESTS_ONLY,
    ParameterChangesReform,
)
from microcosm.build.us_runtime.reform_validation import US_RELEASE_SPM_SELECTION
from microcosm.build.worker_pool import (
    WorkerPoolError,
    WorkerPoolSettings,
    WorkerPoolUnitError,
)
from microcosm.calibrate import TargetRegistry
from test_support.microcosm_build import us_post_export_pool as fake_engines
from test_support.microcosm_build.us_post_export_pool import (
    COMPUTES,
    ENGINE_LOG,
    FAIL_ON,
    FAIL_ON_HOUSEHOLDS,
    MEMORY_KEYS,
    MEMORY_ON_HOUSEHOLDS,
    SLOW,
    WAIT_FOR,
    WAIT_FOR_OTHER_REFORMS,
    FakeMicrosimulation,
    build_fake_parameter_reform,
    build_fake_reform,
    engine_log,
    identity_dataset,
)
from test_support.microcosm_build.us_post_export_scoring import (
    ReformValidationSpec,
    _full_in_sample_fit,
    _nested_frame,
    _plan_args,
    _written_h5,
    builder,
    reform_validation_module,
    smoke_module,
)
from test_support.microcosm_build.worker_pool_identity import (
    assert_identical_across_worker_counts,
    canonical_result_bytes,
)

N_HOUSEHOLDS = 7
BATCH_SIZE = 3


@pytest.fixture
def pooled_reforms(monkeypatch, builder):
    """The parent builds the fake reforms the workers build from descriptions,
    and the demographics writer reads no H5 for its geography counts."""
    monkeypatch.setattr(smoke_module, "_build_reform", build_fake_reform)
    monkeypatch.setattr(ReformValidationSpec, "build_reform", build_fake_reform)
    monkeypatch.setattr(
        reform_validation_module, "_build_parameter_reform", build_fake_parameter_reform
    )
    monkeypatch.setattr(
        builder, "geography_coverage_payload", lambda path: {"h5": Path(path).name}
    )
    for name in (
        FAIL_ON,
        COMPUTES,
        ENGINE_LOG,
        MEMORY_KEYS,
        SLOW,
        WAIT_FOR,
        WAIT_FOR_OTHER_REFORMS,
        FAIL_ON_HOUSEHOLDS,
        MEMORY_ON_HOUSEHOLDS,
    ):
        monkeypatch.delenv(name, raising=False)


def _release_plan(builder):
    """The plan ``_main`` records for the nested frame, with a full fit."""
    fit = _full_in_sample_fit(builder.PERIOD)
    plan = builder._record_post_export_scoring_plan(
        _plan_args(),
        n_households=N_HOUSEHOLDS,
        result=fit,
        release_id="fixture-release",
    )
    assert plan.error is None
    return plan, fit


def _pooling(builder, workers: int, **settings):
    return builder._PostExportPooling(
        WorkerPoolSettings(workers=workers, **settings),
        chosen_by="test",
        microsimulation_cls=FakeMicrosimulation,
        dataset_from_frame=identity_dataset,
        reform_builder=build_fake_reform,
    )


def _load(frame):
    def load_frame(path, *, expected_sha256=None):
        return frame

    return load_frame


def _serial_scorer(builder, plan, directory: Path, *, batch_parent=None):
    return builder._HouseholdBatchedPostExportScorer(
        _written_h5(directory),
        maximum_microsim_batch_size=BATCH_SIZE,
        batch_parent=batch_parent,
        expected_n_households=N_HOUSEHOLDS,
        microsimulation_cls=FakeMicrosimulation,
        dataset_from_frame=identity_dataset,
        load_frame=_load(_nested_frame()),
        baseline_plans=plan.baseline_plans,
    )


def _pooled_scorer(
    builder, plan, directory: Path, workers: int, *, batch_parent=None, **settings
):
    return builder._PooledPostExportScorer(
        _written_h5(directory),
        maximum_microsim_batch_size=BATCH_SIZE,
        batch_parent=batch_parent,
        expected_n_households=N_HOUSEHOLDS,
        consumer_requests=plan.consumer_requests,
        pooling=_pooling(builder, workers, **settings),
        load_frame=_load(_nested_frame()),
    )


def _certify_outputs(builder, scorer, plan, fit, release_dir: Path):
    """Run every post-export stage as ``_certify_us_build`` does.

    Returns the files written and the manifests' scoring block, and, apart,
    that block's ``execution`` record (run metadata).
    """
    release_dir.mkdir(parents=True)
    try:
        smoke = scorer.open_consumer(
            "reform_coverage_smoke",
            plan.baseline_plan("reform_coverage_smoke"),
            planned_reform_passes=plan.planned_reform_passes("reform_coverage_smoke"),
        )
        gate = builder.us_reform_coverage_smoke_gate(
            simulate=smoke.simulate, period=builder.PERIOD
        )
        smoke_record = scorer.finish_consumer(smoke)
        (release_dir / "reform_coverage_smoke.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "enforced": True,
                    "reform_coverage_smoke": {
                        "passed": gate.passed,
                        "failures": list(gate.failures),
                        "details": dict(gate.details),
                    },
                    "post_export_scoring": smoke_record,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        builder._write_reform_validation(
            release_dir=release_dir,
            dataset_path=scorer.dataset_path,
            result=fit,
            registry=TargetRegistry((), country="us"),
            release_id="fixture-release",
            simulate_out_of_sample=True,
            post_export_scorer=scorer,
            baseline_plan=plan.baseline_plan("reform_validation"),
            planned_reform_passes=plan.planned_reform_passes("reform_validation"),
        )
        common = dict(
            release_dir=release_dir,
            dataset_path=scorer.dataset_path,
            release_id="fixture-release",
            post_export_scorer=scorer,
        )
        builder._write_demographics(
            **common, baseline_plan=plan.baseline_plan("demographics")
        )
        builder._write_ssi_social_security_holdout(
            **common, baseline_plan=plan.baseline_plan("ssi_social_security_holdout")
        )
        builder._write_medicare_irmaa_holdout(
            **common, baseline_plan=plan.baseline_plan("medicare_irmaa_holdout")
        )
        block = builder._post_export_scoring_manifest_block(scorer)
    finally:
        builder._close_post_export_scorer(scorer)
    execution = block.pop("execution")
    files = {path.name: path.read_bytes() for path in sorted(release_dir.iterdir())}
    return {"files": files, "block": block}, execution


def _reform_unit_count(plan) -> int:
    return sum(
        len(recorded.simulations) for recorded in plan.consumer_requests.values()
    )


def _record_pool_starts(monkeypatch, builder) -> list[dict[str, int]]:
    """Each pool the scorer creates, with how many fake engines this process
    had built by then and how many of those were not yet released."""
    starts: list[dict[str, int]] = []
    pool_class = builder.WorkerPool

    def recording_pool(*arguments, **options):
        starts.append(
            {
                "built_here": len(fake_engines._ENGINES),
                "unreleased_here": sum(
                    engine.dataset is not None for engine in fake_engines._ENGINES
                ),
            }
        )
        return pool_class(*arguments, **options)

    monkeypatch.setattr(builder, "WorkerPool", recording_pool)
    return starts


def _baseline_pass_records(execution) -> list[tuple[str, int, str | None]]:
    """The execution record's baseline passes: label, keys and error."""
    passes = execution["baseline_passes"]
    assert all(
        record["wall_seconds"] >= 0 and record["cpu_seconds"] >= 0 for record in passes
    )
    return [(record["label"], record["keys"], record["error"]) for record in passes]


def test_pooled_scoring_writes_the_serial_scorers_bytes_at_any_worker_count(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
) -> None:
    """Every output file and the manifests' block, scored in spawned workers,
    are byte-identical to the serial scorer's at one and three workers. Each
    worker engine is built as the serial scorer builds it: one batch at a
    time, released before the next, with the SPM selection, a reform's
    system alone, and its keys in ascending period order."""
    from microcosm.build.us_runtime import take_up_contract

    # Keep the fake engine's worker environment independent of installed engines.
    monkeypatch.setattr(
        take_up_contract, "us_engine_abi_lock_check_environment", lambda: {}
    )
    plan, fit = _release_plan(builder)
    serial, serial_execution = _certify_outputs(
        builder,
        _serial_scorer(builder, plan, tmp_path / "serial"),
        plan,
        fit,
        tmp_path / "serial" / "release",
    )
    assert serial_execution == {"mode": "serial"}
    assert set(serial["files"]) == {
        "demographics.json",
        "reform_coverage_smoke.json",
        "reform_validation.json",
        "us_medicare_irmaa_holdout.json",
        "us_ssi_social_security_holdout.json",
    }
    executions, logs = {}, {}

    def run(workers: int):
        directory = tmp_path / f"pooled-{workers}"
        logs[workers] = directory / "engines"
        logs[workers].mkdir(parents=True)
        monkeypatch.setenv(ENGINE_LOG, str(logs[workers]))
        outputs, executions[workers] = _certify_outputs(
            builder,
            _pooled_scorer(builder, plan, directory, workers),
            plan,
            fit,
            directory / "release",
        )
        return outputs

    pooled = assert_identical_across_worker_counts(run, worker_counts=(1, 3))
    assert canonical_result_bytes(pooled) == canonical_result_bytes(serial)

    reform_units = _reform_unit_count(plan)
    merged_keys = len(
        builder._ascending_period_plan(
            key for keys in plan.baseline_plans.values() for key in keys
        )
    )
    for workers, execution in executions.items():
        report = execution.pop("report")
        assert _baseline_pass_records(execution) == [
            ("merged baseline plan", merged_keys, None)
        ]
        del execution["baseline_passes"]
        assert execution.pop("certifying_process_footprint_bytes_at_pool_start") > 0
        assert execution == {
            "mode": "pooled",
            "chosen_by": "test",
            "requested_workers": workers,
            "workers": workers,
            "memory_cap_bytes": None,
            "max_units_per_worker": None,
            "max_attempts": 2,
            "max_units_ahead": None,
            "planned_worker_peak_bytes": None,
            "worker_environment_variables": [],
            "units": {"reform": reform_units},
            "merged_baseline_fallback": None,
        }
        assert report["units_completed"] == reform_units
        assert report["failed_attempts"] == []
        assert 1 <= report["max_live_workers"] <= workers

    events = engine_log(logs[3])
    constructions = [event for event in events if event["event"] == "construct"]
    # The merged baseline pass ran here, one engine per batch; the workers
    # built reform engines only.
    here = [event for event in constructions if event["pid"] == os.getpid()]
    assert len(here) == 3
    assert all(event["system_reform"] is None for event in here)
    in_workers = [event for event in constructions if event["pid"] != os.getpid()]
    assert len({event["pid"] for event in in_workers}) > 1
    assert all(event["system_reform"] is not None for event in in_workers)
    assert all(
        event["spm"] == dict(US_RELEASE_SPM_SELECTION) for event in constructions
    )
    assert all(not event["reform_argument"] for event in constructions)
    assert all(event["unreleased"] == 0 for event in constructions)
    assert all(len(event["households"]) <= BATCH_SIZE for event in constructions)
    periods = defaultdict(list)
    for event in events:
        if event["event"] == "calculate":
            periods[(event["pid"], event["engine"])].append(event["period"])
    assert periods and all(found == sorted(found) for found in periods.values())


def test_a_pool_held_for_free_memory_writes_the_serial_scorers_bytes(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    """Tracker task 2.6 · 3: with the machine's free memory below one
    worker's planned peak, the pool holds new units while one runs, so the
    reform units run one at a time. Every output and the manifests' block
    are still the serial scorer's bytes; the execution record (run metadata)
    holds the hold's figures, and a line is printed when the hold starts and
    when it ends."""
    from microcosm.build import worker_pool as worker_pool_module

    plan, fit = _release_plan(builder)
    serial, _ = _certify_outputs(
        builder,
        _serial_scorer(builder, plan, tmp_path / "serial"),
        plan,
        fit,
        tmp_path / "serial" / "release",
    )
    monkeypatch.setattr(worker_pool_module, "_free_memory_bytes", lambda: 1 * GIB)
    capsys.readouterr()
    held, execution = _certify_outputs(
        builder,
        _pooled_scorer(
            builder,
            plan,
            tmp_path / "held",
            3,
            planned_worker_peak_bytes=8 * GIB,
        ),
        plan,
        fit,
        tmp_path / "held" / "release",
    )
    printed = capsys.readouterr().out

    assert canonical_result_bytes(held) == canonical_result_bytes(serial)
    reform_units = _reform_unit_count(plan)
    assert execution.get("planned_worker_peak_bytes") == 8 * GIB
    report = execution["report"]
    assert report["units_completed"] == reform_units
    assert report["max_live_workers"] == 1
    assert {
        name: report.get(name)
        for name in ("holds", "units_sent_while_held", "lowest_free_memory_bytes")
    } == {
        "holds": 1,
        "units_sent_while_held": reform_units,
        "lowest_free_memory_bytes": 1 * GIB,
    }
    assert report.get("held_seconds", 0) > 0
    held_lines = [line for line in printed.splitlines() if "free memory" in line]
    assert len(held_lines) == 2, printed
    assert "1.00 GiB free" in held_lines[0]
    assert "8.00 GiB" in held_lines[0]
    assert "run ended" in held_lines[1]


def test_the_execution_record_adds_up_every_pools_holds(builder) -> None:
    """A scorer that replaced its pool reports both pools' holds: their
    counts and times added, and the lowest free memory either read."""
    from microcosm.build.worker_pool import WorkerPoolReport

    def report(holds, seconds, lowest, sent):
        return WorkerPoolReport(
            worker_starts=1,
            units_completed=1,
            failed_attempts=(),
            max_live_workers=1,
            peak_worker_memory_bytes=None,
            workers_stopped_over_cap=0,
            holds=holds,
            held_seconds=seconds,
            lowest_free_memory_bytes=lowest,
            units_sent_while_held=sent,
        )

    record = builder._worker_pool_reports_record(
        [
            report(1, 2.5, 3 * GIB, 2),
            report(2, 1.0, 2 * GIB, 1),
            report(0, 0.0, None, 0),
        ]
    )
    assert {
        name: record.get(name)
        for name in (
            "holds",
            "held_seconds",
            "lowest_free_memory_bytes",
            "units_sent_while_held",
        )
    } == {
        "holds": 3,
        "held_seconds": 3.5,
        "lowest_free_memory_bytes": 2 * GIB,
        "units_sent_while_held": 3,
    }
    unheld = builder._worker_pool_reports_record([report(0, 0.0, None, 0)])
    assert unheld.get("lowest_free_memory_bytes", "absent") is None


def _fixture_consumer(asks):
    """A consumer that reads the baseline, opens one reformed simulation per
    description in ``asks`` and asks it for its keys."""

    def consumer(simulate):
        records_only = getattr(simulate, RECORDS_REQUESTS_ONLY, False) is True
        baseline = simulate(None)
        totals = [baseline.calculate("age", 2024).sum()]
        for description, keys in asks(totals[0]):
            reformed = simulate(
                description if records_only else build_fake_reform(description)
            )
            for variable, period in keys:
                totals.append(reformed.calculate(variable, period).sum())
        return totals

    return consumer


def _fixture_plan(builder, consumer):
    return builder._post_export_scoring_plan(
        n_households=N_HOUSEHOLDS,
        maximum_microsim_batch_size=BATCH_SIZE,
        consumers={"fixture": consumer},
    )


FIXTURE_REFORM = ParameterChangesReform({"gov.irs.fixture": {"2024-01-01": 1}})
OTHER_REFORM = ParameterChangesReform({"gov.irs.other": {"2024-01-01": 2}})


def test_a_reform_request_the_dry_run_did_not_record_is_refused(
    builder,
    pooled_reforms,
    tmp_path,
) -> None:
    """The dry run sees zeros; a consumer that then asks for another key
    would be served values scored for no recorded request."""

    def asks(total):
        return [(FIXTURE_REFORM, [("income_tax" if total == 0 else "snap", 2024)])]

    plan = _fixture_plan(builder, _fixture_consumer(asks))
    scorer = _pooled_scorer(builder, plan, tmp_path, 1)
    try:
        scoring = scorer.open_consumer("fixture", plan.baseline_plan("fixture"))
        with pytest.raises(
            RuntimeError, match="not the next reform pass its engine-free dry run"
        ):
            _fixture_consumer(asks)(scoring.simulate)
    finally:
        scorer.close()


def test_a_consumer_that_skips_a_recorded_reform_pass_is_refused(
    builder,
    pooled_reforms,
    tmp_path,
) -> None:
    def asks(total):
        first = [(FIXTURE_REFORM, [("income_tax", 2024)])]
        return first + [(OTHER_REFORM, [("snap", 2024)])] if total == 0 else first

    consumer = _fixture_consumer(asks)
    plan = _fixture_plan(builder, consumer)
    assert plan.planned_reform_passes("fixture") == 2
    scorer = _pooled_scorer(builder, plan, tmp_path, 2)
    try:
        scoring = scorer.open_consumer("fixture", plan.baseline_plan("fixture"))
        consumer(scoring.simulate)
        with pytest.raises(RuntimeError, match=r"reformed simulation\(s\) \[1\]"):
            scorer.finish_consumer(scoring)
    finally:
        scorer.close()


def test_a_baseline_key_outside_the_plan_is_refused(
    builder,
    pooled_reforms,
    tmp_path,
) -> None:
    def consumer(simulate):
        baseline = simulate(None)
        total = baseline.calculate("age", 2024).sum()
        return baseline.calculate("age" if total == 0 else "snap", 2024).sum()

    plan = _fixture_plan(builder, consumer)
    scorer = _pooled_scorer(builder, plan, tmp_path, 1)
    try:
        scoring = scorer.open_consumer("fixture", plan.baseline_plan("fixture"))
        with pytest.raises(RuntimeError, match="which its recorded plan does not hold"):
            consumer(scoring.simulate)
    finally:
        scorer.close()


def test_only_recorded_consumers_open_each_once(
    builder, pooled_reforms, tmp_path
) -> None:
    plan = _fixture_plan(builder, _fixture_consumer(lambda total: []))
    scorer = _pooled_scorer(builder, plan, tmp_path, 1)
    try:
        with pytest.raises(ValueError, match="has no recorded requests"):
            scorer.open_consumer("demographics", ())
        scoring = scorer.open_consumer("fixture", plan.baseline_plan("fixture"))
        scorer.finish_consumer(scoring)
        with pytest.raises(ValueError, match="opened on this scorer already"):
            scorer.open_consumer("fixture", plan.baseline_plan("fixture"))
    finally:
        scorer.close()


RESPONSE_REFORM = ParameterChangesReform(
    {"gov.simulation.labor_supply_responses.elasticities.income": {"2024-01-01": 0.25}}
)


@pytest.mark.parametrize(
    ("description", "variable", "computes", "counts"),
    [
        # A population aggregate, computed in a multi-batch pass.
        (
            FIXTURE_REFORM,
            "medicaid",
            {"medicaid": ["medicaid_slcsp_state_average_cost_index"]},
            (1, 1),
        ),
        # A baseline-branch reader, computed by a reform engine.
        (
            FIXTURE_REFORM,
            "income_tax",
            {"income_tax": ["relative_income_change"]},
            (1, 1),
        ),
        # A reform that moves a behavioral-response parameter: refused before
        # its pass, as the serial scorer refuses it.
        (RESPONSE_REFORM, "income_tax", {}, (1, 0)),
    ],
    ids=["population_aggregate", "baseline_branch_reader", "behavioral_response"],
)
def test_the_workers_refuse_what_the_serial_scorer_refuses(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
    description,
    variable,
    computes,
    counts,
) -> None:
    """The refusal reaches the consumer as the serial scorer's error, with its
    class name and text, and the consumer's counts move as the serial
    scorer's: (reform systems, reform passes)."""
    monkeypatch.setenv(COMPUTES, json.dumps(computes))

    def asks(total):
        return [(description, [(variable, 2024)])]

    consumer = _fixture_consumer(asks)
    plan = _fixture_plan(builder, consumer)
    errors, observed = {}, {}
    for mode in ("serial", "pooled"):
        scorer = (
            _serial_scorer(builder, plan, tmp_path / mode)
            if mode == "serial"
            else _pooled_scorer(builder, plan, tmp_path / mode, 1)
        )
        try:
            scoring = scorer.open_consumer("fixture", plan.baseline_plan("fixture"))
            with pytest.raises(RuntimeError) as raised:
                consumer(scoring.simulate)
            errors[mode] = raised.value
            observed[mode] = (scoring.reform_systems, scoring.reform_passes)
        finally:
            scorer.close()
    assert type(errors["pooled"]).__name__ == type(errors["serial"]).__name__
    assert str(errors["pooled"]) == str(errors["serial"])
    assert observed == {"serial": counts, "pooled": counts}
    assert "Traceback" in errors["pooled"].worker_traceback


def test_a_failed_merged_pass_falls_back_as_the_serial_scorer_does(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    """A key only the Medicare holdout planned fails the merged pass; every
    consumer then scores its own plan, and only that holdout records itself
    unavailable, with the error the serial scorer records."""
    monkeypatch.setenv(FAIL_ON, "medicare_enrolled")
    plan, fit = _release_plan(builder)
    serial, _ = _certify_outputs(
        builder,
        _serial_scorer(builder, plan, tmp_path / "serial"),
        plan,
        fit,
        tmp_path / "serial" / "release",
    )
    capsys.readouterr()
    pooled, execution = _certify_outputs(
        builder,
        _pooled_scorer(builder, plan, tmp_path / "pooled", 2),
        plan,
        fit,
        tmp_path / "pooled" / "release",
    )
    assert "merged baseline plan failed" in capsys.readouterr().out
    assert canonical_result_bytes(pooled) == canonical_result_bytes(serial)
    holdout = json.loads(pooled["files"]["us_medicare_irmaa_holdout.json"])
    assert holdout["status"] == "unavailable"
    assert holdout["error"] == "RuntimeError: fixture engine refuses medicare_enrolled"
    planned = [name for name, keys in plan.baseline_plans.items() if keys]
    assert [label for label, _, _ in _baseline_pass_records(execution)] == [
        "merged baseline plan",
        *(f"{name} baseline plan" for name in planned),
    ]
    assert execution["report"]["units_completed"] == _reform_unit_count(plan)


def test_a_changed_batch_file_stops_pooled_scoring(
    builder,
    pooled_reforms,
    tmp_path,
) -> None:
    plan, _ = _release_plan(builder)
    scorer = _pooled_scorer(builder, plan, tmp_path, 2)
    try:
        path, _ = scorer._batches().files[1]
        Path(path).write_bytes(Path(path).read_bytes() + b"changed")
        with pytest.raises(HouseholdBatchFileError, match="has SHA-256"):
            scorer.open_consumer(
                "reform_coverage_smoke", plan.baseline_plan("reform_coverage_smoke")
            )
        # Nothing more is served, and no consumer falls back to its own pass:
        # scoring that could not start (here its merged baseline pass, run in
        # this process) refuses every later consumer with a WorkerPoolError,
        # which the held-out reports pass on.
        with pytest.raises(builder.PostExportPoolStoppedError, match="could not start"):
            scorer.open_consumer(
                "reform_validation", plan.baseline_plan("reform_validation")
            )
    finally:
        scorer.close()


def test_a_worker_batch_file_failure_is_raised_as_the_tools_own_error(builder) -> None:
    from microcosm.build.us_runtime.post_export_pool import PostExportUnitFailure

    try:
        raise HouseholdBatchFileError("batch 2 changed")
    except HouseholdBatchFileError as error:
        failure = builder._post_export_unit_failure("scoring", error)
    assert failure.batch_file_error
    with pytest.raises(HouseholdBatchFileError, match="batch 2 changed"):
        builder._raise_post_export_worker_failure(failure)
    other = PostExportUnitFailure.from_exception("scoring", KeyError("snap"))
    with pytest.raises(KeyError) as raised:
        builder._raise_post_export_worker_failure(other)
    assert isinstance(raised.value.__cause__, builder._PostExportWorkerTracebackError)


@pytest.mark.parametrize(
    "writer", ["_write_ssi_social_security_holdout", "_write_medicare_irmaa_holdout"]
)
def test_the_holdouts_stop_on_a_pool_failure(builder, tmp_path, writer) -> None:
    """A pool that cannot score the H5 is not an unavailable measurement."""

    class FailingScorer:
        def open_consumer(self, *args, **kwargs):
            raise WorkerPoolError("a worker could not be started")

    with pytest.raises(WorkerPoolError, match="could not be started"):
        getattr(builder, writer)(
            release_dir=tmp_path,
            dataset_path=tmp_path / "populace_us_2024.h5",
            release_id="fixture-release",
            post_export_scorer=FailingScorer(),
            baseline_plan=(("age", builder.PERIOD, None),),
        )
    assert not list(tmp_path.iterdir())


class _ParentOnly:
    """A value whose class a spawned worker cannot import."""


def test_a_reform_a_worker_cannot_unpickle_stops_the_run_and_names_its_unit(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
) -> None:
    module = types.ModuleType("parent_only_post_export_values")
    _ParentOnly.__module__ = module.__name__
    module._ParentOnly = _ParentOnly
    monkeypatch.setitem(sys.modules, module.__name__, module)
    description = ParameterChangesReform(
        {"gov.irs.fixture": {"2024-01-01": _ParentOnly()}}
    )

    def asks(total):
        return [(description, [("income_tax", 2024)])]

    consumer = _fixture_consumer(asks)
    plan = _fixture_plan(builder, consumer)
    scorer = _pooled_scorer(builder, plan, tmp_path, 1)
    try:
        scoring = scorer.open_consumer("fixture", plan.baseline_plan("fixture"))
        with pytest.raises(
            WorkerPoolUnitError, match=r"fixture reformed simulation 0 .*all 3 batch"
        ):
            consumer(scoring.simulate)
    finally:
        scorer.close()


def test_the_pool_starts_no_more_workers_than_reform_units(
    builder,
    pooled_reforms,
    tmp_path,
) -> None:
    def asks(total):
        return [
            (FIXTURE_REFORM, [("income_tax", 2024)]),
            (OTHER_REFORM, [("income_tax", 2024)]),
        ]

    consumer = _fixture_consumer(asks)
    plan = _fixture_plan(builder, consumer)
    scorer = _pooled_scorer(builder, plan, tmp_path, 8)
    try:
        scoring = scorer.open_consumer("fixture", plan.baseline_plan("fixture"))
        consumer(scoring.simulate)
        scorer.finish_consumer(scoring)
        execution = scorer.execution_record()
    finally:
        scorer.close()
    assert execution["units"] == {"reform": 2}
    assert (execution["requested_workers"], execution["workers"]) == (8, 2)
    assert execution["report"]["max_live_workers"] <= 2
    # What this process held when the workers started, after its baselines.
    assert execution["certifying_process_footprint_bytes_at_pool_start"] > 0


def test_pooled_reform_units_report_the_pools_workers(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
) -> None:
    """Tracker task 2.6 · 1: the per-stage cost model reads a worker's peak
    only from a run whose scoring progress says the pool's workers ran. Each
    reform unit's progress names them; the baseline passes, which run in the
    certifying process, name none."""
    reports: list[tuple[str, dict[str, object]]] = []

    class RecordingEmitter:
        def progress(self, stage_id, **details) -> None:
            reports.append((stage_id, details))

    monkeypatch.setattr(builder, "_ACTIVE_EMITTER", RecordingEmitter())

    def asks(total):
        return [
            (FIXTURE_REFORM, [("income_tax", 2024)]),
            (OTHER_REFORM, [("income_tax", 2024)]),
        ]

    consumer = _fixture_consumer(asks)
    plan = _fixture_plan(builder, consumer)
    scorer = _pooled_scorer(builder, plan, tmp_path, 8)
    try:
        scoring = scorer.open_consumer("fixture", plan.baseline_plan("fixture"))
        consumer(scoring.simulate)
        scorer.finish_consumer(scoring)
    finally:
        scorer.close()
    scoring_reports = [
        details for stage_id, details in reports if stage_id == "post_export_scoring"
    ]
    with_workers = [details for details in scoring_reports if "workers" in details]
    assert len(with_workers) == 2, scoring_reports
    assert {details["workers"] for details in with_workers} == {2}


def test_a_consumer_without_reforms_starts_no_pool(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
) -> None:
    starts = _record_pool_starts(monkeypatch, builder)
    plan = _fixture_plan(builder, _fixture_consumer(lambda total: []))
    scorer = _pooled_scorer(builder, plan, tmp_path, 8)
    try:
        scoring = scorer.open_consumer("fixture", plan.baseline_plan("fixture"))
        scorer.finish_consumer(scoring)
        execution = scorer.execution_record()
    finally:
        scorer.close()
    assert starts == []
    assert (execution["units"], execution["workers"], execution["report"]) == (
        {"reform": 0},
        0,
        None,
    )
    assert execution["certifying_process_footprint_bytes_at_pool_start"] is None


def test_workers_get_the_lock_check_record_and_the_set_environment(
    builder,
    monkeypatch,
) -> None:
    from microcosm.build.us_runtime import take_up_contract

    monkeypatch.setattr(
        take_up_contract,
        "us_engine_abi_lock_check_environment",
        lambda: {"MICROCOSM_ENGINE_ABI_LOCK_CHECK_RECORD": "fixture record"},
    )
    pooling = _pooling(
        builder, 6, worker_environment={"OMP_NUM_THREADS": "1"}, memory_cap_bytes=2**30
    )
    settings = builder._post_export_worker_settings(pooling, workers=4)
    assert settings.workers == 4
    assert settings.memory_cap_bytes == 2**30
    assert settings.worker_environment == {
        "OMP_NUM_THREADS": "1",
        "MICROCOSM_ENGINE_ABI_LOCK_CHECK_RECORD": "fixture record",
    }
    assert builder._post_export_worker_settings(pooling, workers=9).workers == 6
    monkeypatch.setattr(
        take_up_contract, "us_engine_abi_lock_check_environment", lambda: {}
    )
    inherited = builder._post_export_worker_settings(_pooling(builder, 2), workers=2)
    assert inherited.worker_environment is None


def test_the_plan_records_each_consumers_requests_and_passes(builder) -> None:
    """The reform passes hold every reform request, in order, and the
    pre-OBBBA state's two keys are one pass, as the serial scorer runs it."""
    plan, _ = _release_plan(builder)
    assert set(plan.consumer_requests) == set(plan.baseline_plans)
    for name, recorded in plan.consumer_requests.items():
        assert recorded.baseline_plan == plan.baseline_plans[name]
        assert len(recorded.reform_passes) == plan.planned_reform_passes(name)
        reform_keys = [
            (request.reformed_simulation, request.key)
            for request in recorded.descriptors
            if request.reform is not None
        ]
        assert reform_keys == [
            (simulation, key)
            for simulation, keys in recorded.reform_passes
            for key in keys
        ]
    validation = plan.consumer_requests["reform_validation"]
    assert max(len(keys) for _, keys in validation.reform_passes) == 2
    assert "consumer_requests" not in json.dumps(plan.record())


# ---------------------------------------------------------------------------
# Pooled scoring is certification's default (1.4 · 6's settings, approved by
# Anthony on 27 November), planned by the pooled-stage planner (tracker task
# 2.6 · 2)
# ---------------------------------------------------------------------------

GIB = 2**30
WORKERS_VARIABLE = "MICROCOSM_POST_EXPORT_WORKERS"


def _unmeasured_cost_model():
    """A per-stage cost model in which no run has measured post-export
    scoring, so the planner uses its interim figures (tracker decision
    1.4 · 6) whatever the packaged model holds after a refresh."""
    return read_stage_cost_model_document(
        {
            "kind": stage_cost_model.MODEL_KIND,
            "schema_version": stage_cost_model.SCHEMA_VERSION,
            "runs_kept": stage_cost_model.RUNS_KEPT,
            "entries": [
                {
                    "pipeline": "us_fiscal_refresh",
                    "run_kind": "certification",
                    "stage": "post_export_scoring",
                    "sample_fraction": 1.0,
                    "survey_years": None,
                    "household_copies": None,
                    "batch_band": band,
                    "pooled": True,
                    "unmeasured": "No run in this test measured it.",
                    "readings": [],
                }
                for band in stage_cost_model.BATCH_BANDS
            ],
        }
    )


def test_the_environment_chooses_pooled_or_serial_scoring(builder, capsys) -> None:
    resources = {
        "total_memory_bytes": 32 * GIB,
        "usable_cores": 10,
        "cost_model": _unmeasured_cost_model(),
    }
    plan = builder._post_export_worker_plan_from_environment({}, **resources)
    assert plan.planned_peak_bytes == 22 * GIB
    pooling = builder._post_export_pooling(plan)
    assert pooling.chosen_by == "planner"
    settings = pooling.settings
    assert (settings.workers, settings.max_units_per_worker) == (2, 2)
    assert settings.memory_cap_bytes == 9 * GIB
    assert settings.worker_environment is None
    assert "2 pool workers" in capsys.readouterr().out
    named = builder._post_export_pooling(
        builder._post_export_worker_plan_from_environment(
            {WORKERS_VARIABLE: "6"}, **resources
        )
    )
    assert (named.settings.workers, named.chosen_by) == (6, f"{WORKERS_VARIABLE}=6")
    # A serial plan is still a plan, which the resource plan records; it
    # starts no pool.
    serial = builder._post_export_worker_plan_from_environment(
        {WORKERS_VARIABLE: "serial"}, **resources
    )
    assert serial.serial
    assert builder._post_export_pooling(serial) is None
    assert "in this process" in capsys.readouterr().out
    for environment, machine in (
        ({WORKERS_VARIABLE: "lots"}, resources),
        ({}, {**resources, "total_memory_bytes": 8 * GIB}),
    ):
        with pytest.raises(SystemExit, match=WORKERS_VARIABLE):
            builder._post_export_worker_plan_from_environment(environment, **machine)


def test_the_execution_record_holds_what_the_pool_did_not_the_plan(
    builder,
    pooled_reforms,
    tmp_path,
) -> None:
    """The worker plan is the run's resource plan's (tracker task 1.8 · 4,
    Anthony, 2 December: "Move it"); the execution record keeps what the
    pool did."""
    plan = _fixture_plan(builder, _fixture_consumer(lambda total: []))
    pooling = builder._PostExportPooling(
        WorkerPoolSettings(workers=2),
        chosen_by="planner",
        microsimulation_cls=FakeMicrosimulation,
        dataset_from_frame=identity_dataset,
        reform_builder=build_fake_reform,
    )
    scorer = builder._PooledPostExportScorer(
        _written_h5(tmp_path),
        maximum_microsim_batch_size=BATCH_SIZE,
        consumer_requests=plan.consumer_requests,
        pooling=pooling,
        load_frame=_load(_nested_frame()),
    )
    scorer.close()
    record = scorer.execution_record()
    assert record["chosen_by"] == "planner"
    assert "resources" not in record


def test_certification_plans_each_worker_for_the_build_s_batch_size(
    builder,
    capsys,
) -> None:
    """Certification reads the batch size the build recorded in its scoring
    plan; a plan that could not be built, or a record without one, gives no
    size, which plans the larger figure."""
    from types import SimpleNamespace

    def record(payload):
        return SimpleNamespace(payload=payload)

    plan = {"method": builder.POST_EXPORT_SCORING_METHOD, "maximum_batch_size": 2000}
    failed = {"method": builder.POST_EXPORT_SCORING_METHOD, "error": "fixture"}
    assert (
        builder._recorded_maximum_batch_size(record({"post_export_scoring_plan": plan}))
        == 2000
    )
    for payload in ({"post_export_scoring_plan": failed}, {}):
        assert builder._recorded_maximum_batch_size(record(payload)) is None
    plan = builder._post_export_worker_plan_from_environment(
        {},
        total_memory_bytes=128 * GIB,
        usable_cores=18,
        maximum_batch_size=2000,
        cost_model=_unmeasured_cost_model(),
    )
    pooling = builder._post_export_pooling(plan)
    assert pooling.settings.workers == 15
    assert pooling.settings.memory_cap_bytes == 6 * GIB
    assert plan.record()["worker_peak_bytes"] == 6 * GIB
    assert "6.00 GiB per worker" in capsys.readouterr().out


def test_certification_chooses_its_workers_before_it_places_the_build(
    builder,
) -> None:
    """A bad setting or a machine too small for one worker stops
    certification before it copies the build's files or loads the H5, and
    the pool settings reach the post-export scorer."""
    import ast
    import inspect
    import textwrap

    source = inspect.getsource(builder._certify_main_with_close_out)
    chosen = source.index(
        "post_export_workers = _post_export_worker_plan_from_environment("
    )
    assert chosen < source.index("_place_build_for_certification(")
    tree = ast.parse(textwrap.dedent(source))

    def assigned(name: str) -> str:
        (assignment,) = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and [ast.unparse(target) for target in node.targets] == [name]
        ]
        return ast.unparse(assignment.value)

    # Each worker's figure follows the batch size the build recorded.
    assert assigned("post_export_workers") == (
        "_post_export_worker_plan_from_environment("
        "maximum_batch_size=_recorded_maximum_batch_size(record))"
    )
    assert assigned("post_export_pooling") == (
        "_post_export_pooling(post_export_workers)"
    )
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "_certify_us_build"
    ]
    assert [ast.unparse(call) for call in calls] == [
        "_certify_us_build(record, certification=certification, "
        "telemetry=telemetry, post_export_pooling=post_export_pooling, "
        "resource_plan=resource_plans)"
    ]


def test_the_probe_command_scores_as_certification_does(builder) -> None:
    """The export probe's command reads the same setting, before it loads
    the export, so it times pooled scoring by default."""
    import ast
    import inspect

    from test_support.microcosm_build.us_export_subsample import _load_tool

    probe_tool = _load_tool("probe_us_post_export", "probe_us_post_export.py")
    source = inspect.getsource(probe_tool.main)
    tree = ast.parse(source)

    def assignment(name: str) -> ast.Assign:
        (node,) = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and [ast.unparse(target) for target in node.targets] == [name]
        ]
        return node

    workers, pooling, report = (
        assignment(name)
        for name in ("post_export_workers", "post_export_pooling", "report")
    )
    assert ast.unparse(workers.value) == (
        "post_export_worker_plan_for(stages, maximum_batch_size=args.batch_size)"
    )
    assert ast.unparse(pooling.value) == "post_export_pool_for(post_export_workers)"
    assert workers.lineno < pooling.lineno < report.lineno
    # Only a run with an engine stage reads the setting, so a probe of the
    # frame-based stages alone runs on any machine; one that does plans each
    # worker for the largest batch it asked for.
    calls = []

    class Recording:
        def _post_export_worker_plan_from_environment(self, **options):
            calls.append(options)
            return "plan"

        def _post_export_pooling(self, plan):
            calls.append(plan)
            return "pooling"

    assert (
        probe_tool.post_export_worker_plan_for(
            ("stored_inputs", "qrf_tail_concentration"), Recording()
        )
        is None
    )
    assert probe_tool.post_export_pool_for(None, Recording()) is None
    assert calls == []
    assert (
        probe_tool.post_export_worker_plan_for(
            ("demographics",), Recording(), maximum_batch_size=2_000
        )
        == "plan"
    )
    assert probe_tool.post_export_pool_for("plan", Recording()) == "pooling"
    assert calls == [{"maximum_batch_size": 2_000}, "plan"]
    (call,) = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "probe_export"
    ]
    keywords = {keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords}
    assert keywords["post_export_pooling"] == "post_export_pooling"
    # The report records the probe's resource plan (tracker task 1.8 · 4).
    assert keywords.get("resource_plan") == (
        "probe_resource_plan(post_export_workers, batch_size=args.batch_size)"
    )


def test_the_probe_s_resource_plan_holds_its_batch_size_and_workers(builder) -> None:
    from test_support.microcosm_build.us_export_subsample import _load_tool

    probe_tool = _load_tool("probe_us_post_export", "probe_us_post_export.py")
    workers = builder._post_export_worker_plan_from_environment(
        {WORKERS_VARIABLE: "serial"},
        total_memory_bytes=32 * GIB,
        usable_cores=6,
        maximum_batch_size=2_000,
    )
    plan = probe_tool.probe_resource_plan(workers, batch_size=2_000)
    assert plan.get("batch_size") == {"option": "--batch-size", "value": 2_000}
    assert plan["machine"]["total_memory_bytes"] == 32 * GIB
    assert plan["post_export_workers"] == workers.record()
    # A probe of the frame-based stages alone chooses no workers.
    frames_only = probe_tool.probe_resource_plan(None, batch_size=None)
    assert "post_export_workers" not in frames_only
    assert frames_only["batch_size"] == {"option": "--batch-size", "value": None}


def test_a_frame_only_probe_records_a_budget_it_cannot_read(monkeypatch) -> None:
    """A probe of the frame-based stages alone never read the budget before
    tracker task 1.8 · 4, so a budget it cannot read is recorded in its plan
    and stops nothing (review round 1)."""
    from test_support.microcosm_build.us_export_subsample import _load_tool

    probe_tool = _load_tool("probe_us_post_export", "probe_us_post_export.py")
    monkeypatch.setenv("MICROCOSM_MEMORY_BUDGET", "1000000GiB")
    try:
        plan = probe_tool.probe_resource_plan(None, batch_size=7)
    except SystemExit as error:
        pytest.fail(f"the frame-only probe stopped on its budget: {error}")
    assert "memory budget" in plan.get("error", "")
    assert plan["batch_size"] == {"option": "--batch-size", "value": 7}
    assert "post_export_workers" not in plan


# ---------------------------------------------------------------------------
# Review round 1
# ---------------------------------------------------------------------------


def _reform_consumer(*opened):
    """A consumer that reads the baseline, then opens each reform of the
    dry run's order (``opened(total)`` picks the real run's order) and asks
    each for income tax."""

    (choose,) = opened

    def consumer(simulate):
        records_only = getattr(simulate, RECORDS_REQUESTS_ONLY, False) is True
        total = simulate(None).calculate("age", 2024).sum()
        totals = []
        for description in choose(total):
            reformed = simulate(
                description if records_only else build_fake_reform(description)
            )
            totals.append(reformed.calculate("income_tax", 2024).sum())
        return totals

    return consumer


def test_a_reform_other_than_the_recorded_one_is_refused(
    builder,
    pooled_reforms,
    tmp_path,
) -> None:
    """The dry run opened A then B; the real run opens B then A with the
    same keys. Served by position alone, B would get A's values."""

    def opened(total):
        return (
            [FIXTURE_REFORM, OTHER_REFORM]
            if total == 0
            else [OTHER_REFORM, FIXTURE_REFORM]
        )

    consumer = _reform_consumer(opened)
    plan = _fixture_plan(builder, consumer)
    scorer = _pooled_scorer(builder, plan, tmp_path, 1)
    try:
        scoring = scorer.open_consumer("fixture", plan.baseline_plan("fixture"))
        with pytest.raises(
            RuntimeError, match="reformed simulation 0 with a reform other than"
        ):
            consumer(scoring.simulate)
    finally:
        scorer.close()


def test_a_reform_without_its_description_or_beyond_the_recorded_ones_is_refused(
    builder,
    pooled_reforms,
    tmp_path,
) -> None:
    def consumer(simulate):
        records_only = getattr(simulate, RECORDS_REQUESTS_ONLY, False) is True
        simulate(None).calculate("age", 2024)
        if records_only:
            simulate(FIXTURE_REFORM).calculate("income_tax", 2024)
        return simulate

    plan = _fixture_plan(builder, consumer)
    scorer = _pooled_scorer(builder, plan, tmp_path, 1)
    try:
        scoring = scorer.open_consumer("fixture", plan.baseline_plan("fixture"))
        with pytest.raises(RuntimeError, match="carries no description"):
            scoring.simulate(object())
        built = build_fake_reform(FIXTURE_REFORM)
        with pytest.raises(RuntimeError, match="more reformed simulations"):
            scoring.simulate(built)
    finally:
        scorer.close()


def _baseline_consumer(*variables):
    def consumer(simulate):
        baseline = simulate(None)
        return [baseline.calculate(variable, 2024).sum() for variable in variables]

    return consumer


def test_a_merged_pass_that_runs_out_of_memory_falls_back_here_before_the_pool(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    """An engine runs out of memory on the merged pass's three keys but not
    on any consumer's own plan. As the serial scorer does, every consumer then
    scores its own plan in this process; all of them are scored before the
    pool starts, so no baseline engine is built here while workers run."""
    monkeypatch.setenv(MEMORY_KEYS, "2")
    consumers = {
        "first": _baseline_consumer("age", "snap"),
        "second": _baseline_consumer("age", "income_tax"),
        "third": _fixture_consumer(
            lambda total: [(FIXTURE_REFORM, [("income_tax", 2024)])]
        ),
    }
    plan = builder._post_export_scoring_plan(
        n_households=N_HOUSEHOLDS,
        maximum_microsim_batch_size=BATCH_SIZE,
        consumers=consumers,
    )

    executions = []

    def run(scorer):
        try:
            outputs = {}
            for name, consumer in consumers.items():
                scoring = scorer.open_consumer(name, plan.baseline_plan(name))
                outputs[name] = consumer(scoring.simulate)
                scorer.finish_consumer(scoring)
            block = scorer.manifest_record()
        finally:
            scorer.close()
        executions.append(block.pop("execution"))
        return outputs, block

    serial = run(_serial_scorer(builder, plan, tmp_path / "serial"))
    assert "merged baseline plan failed" in capsys.readouterr().out
    starts = _record_pool_starts(monkeypatch, builder)
    before = len(fake_engines._ENGINES)
    pooled = run(_pooled_scorer(builder, plan, tmp_path / "pooled", 1))
    assert "merged baseline plan failed" in capsys.readouterr().out
    assert canonical_result_bytes(pooled) == canonical_result_bytes(serial)
    # One engine for the merged pass (it fails in the first batch), then
    # three batches for each consumer's own plan, all before the pool starts.
    built_here = len(fake_engines._ENGINES) - before
    assert built_here == 1 + 3 * 3
    assert [start["built_here"] - before for start in starts] == [built_here]
    assert [start["unreleased_here"] for start in starts] == [0]
    execution = executions[1]
    assert execution["merged_baseline_fallback"] == (
        "MemoryError: fixture engine holds more than 2 keys"
    )
    assert _baseline_pass_records(execution) == [
        (
            "merged baseline plan",
            3,
            "MemoryError: fixture engine holds more than 2 keys",
        ),
        ("first baseline plan", 2, None),
        ("second baseline plan", 2, None),
        ("third baseline plan", 1, None),
    ]
    assert execution["units"] == {"reform": 1}
    report = execution["report"]
    assert (report["pools"], report["failed_attempts"]) == (1, [])
    assert report["units_completed"] == 1


def test_a_unit_the_pool_cannot_finish_fails_its_own_consumer_alone(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
) -> None:
    """A reform unit that fails on every attempt fails the consumer that asks
    for it, with the pool's error, which the held-out reports pass on instead
    of recording an unavailable measurement. The pool then goes on in fresh
    workers: a consumer served from the merged pass and one with a reform
    unit of its own are served what the serial scorer serves them."""
    monkeypatch.setenv(MEMORY_KEYS, "2")

    def prefetching(simulate):
        records_only = getattr(simulate, RECORDS_REQUESTS_ONLY, False) is True
        simulate(None).calculate("age", 2024)
        reformed = simulate(
            FIXTURE_REFORM if records_only else build_fake_reform(FIXTURE_REFORM)
        )
        reformed.prefetch((("income_tax", 2024), ("snap", 2024), ("ssi", 2024)))
        return reformed.calculate("income_tax", 2024).sum()

    consumers = {
        "first": prefetching,
        "second": _baseline_consumer("age"),
        "third": _fixture_consumer(
            lambda total: [(OTHER_REFORM, [("income_tax", 2024)])]
        ),
    }
    plan = builder._post_export_scoring_plan(
        n_households=N_HOUSEHOLDS,
        maximum_microsim_batch_size=BATCH_SIZE,
        consumers=consumers,
    )
    serial = _serial_scorer(builder, plan, tmp_path / "serial")
    try:
        with pytest.raises(MemoryError):
            prefetching(
                serial.open_consumer("first", plan.baseline_plan("first")).simulate
            )
        expected = {
            name: consumers[name](
                serial.open_consumer(name, plan.baseline_plan(name)).simulate
            )
            for name in ("second", "third")
        }
    finally:
        serial.close()
    scorer = _pooled_scorer(builder, plan, tmp_path / "pooled", 1)
    try:
        first = scorer.open_consumer("first", plan.baseline_plan("first"))
        first.simulate(None).calculate("age", 2024)
        reformed = first.simulate(build_fake_reform(FIXTURE_REFORM))
        keys = (("income_tax", 2024), ("snap", 2024), ("ssi", 2024))
        with pytest.raises(WorkerPoolUnitError, match="MemoryError") as failed:
            reformed.prefetch(keys)
        # Asked again, the unit's own error again, not a refusal of the order.
        with pytest.raises(WorkerPoolUnitError) as again:
            reformed.prefetch(keys)
        assert str(again.value) == str(failed.value)
        for name in ("second", "third"):
            scoring = scorer.open_consumer(name, plan.baseline_plan(name))
            assert consumers[name](scoring.simulate) == expected[name], name
            scorer.finish_consumer(scoring)
        report = scorer.execution_record()["report"]
    finally:
        scorer.close()
    assert report["pools"] == 2
    assert len(report["failed_attempts"]) == 2
    assert [attempt["pool"] for attempt in report["failed_attempts"]] == [0, 0]


def test_a_later_units_failure_waits_for_its_own_consumer(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
) -> None:
    """Workers run ahead of the consumers. A later consumer's unit that fails
    on every attempt while an earlier unit is still running is that later
    consumer's failure, not the earlier one's: the earlier unit's engine
    waits until the later unit has failed twice, then runs again in a fresh
    pool, and the stored error holds none of the stopped run's frames."""
    import threading

    monkeypatch.setenv(MEMORY_KEYS, "2")

    def prefetching(simulate):
        records_only = getattr(simulate, RECORDS_REQUESTS_ONLY, False) is True
        simulate(None).calculate("age", 2024)
        reformed = simulate(
            OTHER_REFORM if records_only else build_fake_reform(OTHER_REFORM)
        )
        reformed.prefetch((("income_tax", 2024), ("ssi", 2024), ("wic", 2024)))
        return reformed.calculate("income_tax", 2024).sum()

    consumers = {
        "slow": _fixture_consumer(lambda total: [(FIXTURE_REFORM, [("snap", 2024)])]),
        "failing": prefetching,
    }
    plan = builder._post_export_scoring_plan(
        n_households=N_HOUSEHOLDS,
        maximum_microsim_batch_size=BATCH_SIZE,
        consumers=consumers,
    )
    serial = _serial_scorer(builder, plan, tmp_path / "serial")
    try:
        expected = consumers["slow"](
            serial.open_consumer("slow", plan.baseline_plan("slow")).simulate
        )
    finally:
        serial.close()
    released = tmp_path / "released"
    monkeypatch.setenv(WAIT_FOR, json.dumps({"snap": str(released)}))
    scorer = _pooled_scorer(builder, plan, tmp_path / "pooled", 2)
    stop = threading.Event()
    try:
        slow = scorer.open_consumer("slow", plan.baseline_plan("slow"))
        first_pool = scorer._pool

        def release_once_the_later_unit_failed():
            while not stop.wait(0.2):
                if len(first_pool.report().failed_attempts) >= 2:
                    released.touch()
                    return

        watcher = threading.Thread(target=release_once_the_later_unit_failed)
        watcher.start()
        assert consumers["slow"](slow.simulate) == expected
        scorer.finish_consumer(slow)
        assert all(
            error.__traceback__ is None for error in scorer._unit_errors.values()
        )
        failing = scorer.open_consumer("failing", plan.baseline_plan("failing"))
        with pytest.raises(WorkerPoolUnitError, match="failing reformed simulation 0"):
            prefetching(failing.simulate)
        report = scorer.execution_record()["report"]
    finally:
        stop.set()
        scorer.close()
    assert released.exists()
    assert report["pools"] == 2


def test_a_pool_that_cannot_start_refuses_every_consumer(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
) -> None:
    """Workers start only with the parent's release tool: given another
    digest, none starts, and every consumer is refused with a WorkerPoolError
    that names the refusal."""
    monkeypatch.setattr(builder, "_RELEASE_TOOL_SHA256", "0" * 64)
    consumers = {
        "first": _fixture_consumer(
            lambda total: [(FIXTURE_REFORM, [("income_tax", 2024)])]
        ),
        "second": _fixture_consumer(
            lambda total: [(OTHER_REFORM, [("income_tax", 2024)])]
        ),
    }
    plan = builder._post_export_scoring_plan(
        n_households=N_HOUSEHOLDS,
        maximum_microsim_batch_size=BATCH_SIZE,
        consumers=consumers,
    )
    scorer = _pooled_scorer(builder, plan, tmp_path, 1)
    try:
        # The baseline passes run here, so a consumer opens; its first reform
        # request needs the workers.
        first = scorer.open_consumer("first", plan.baseline_plan("first"))
        with pytest.raises(WorkerPoolError, match="SHA-256"):
            consumers["first"](first.simulate)
        second = scorer.open_consumer("second", plan.baseline_plan("second"))
        with pytest.raises(builder.PostExportPoolStoppedError):
            consumers["second"](second.simulate)
    finally:
        scorer.close()


def test_asking_again_after_a_failed_pass_raises_what_the_serial_scorer_raises(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(COMPUTES, json.dumps({"income_tax": ["relative_income_change"]}))

    def consumer(simulate):
        records_only = getattr(simulate, RECORDS_REQUESTS_ONLY, False) is True
        simulate(None).calculate("age", 2024)
        reformed = simulate(
            FIXTURE_REFORM if records_only else build_fake_reform(FIXTURE_REFORM)
        )
        errors = []
        for period in (2024, 2024, 2025, 2024):
            try:
                reformed.calculate("income_tax", period)
            except RuntimeError as error:
                errors.append(f"{type(error).__name__}: {error}")
        return errors

    plan = _fixture_plan(builder, consumer)
    observed = {}
    for mode in ("serial", "pooled"):
        scorer = (
            _serial_scorer(builder, plan, tmp_path / mode)
            if mode == "serial"
            else _pooled_scorer(builder, plan, tmp_path / mode, 1)
        )
        try:
            scoring = scorer.open_consumer("fixture", plan.baseline_plan("fixture"))
            errors = consumer(scoring.simulate)
            observed[mode] = (errors, scoring.reform_systems, scoring.reform_passes)
        finally:
            scorer.close()
    assert len(observed["serial"][0]) == 4
    assert observed["pooled"] == observed["serial"]


def test_the_execution_record_names_the_environment_workers_got(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
) -> None:
    from microcosm.build.us_runtime import take_up_contract

    monkeypatch.setattr(
        take_up_contract,
        "us_engine_abi_lock_check_environment",
        lambda: {"MICROCOSM_TEST_HANDED_DOWN": "handed down"},
    )
    consumer = _fixture_consumer(
        lambda total: [(FIXTURE_REFORM, [("income_tax", 2024)])]
    )
    plan = _fixture_plan(builder, consumer)
    scorer = _pooled_scorer(builder, plan, tmp_path, 1)
    try:
        scoring = scorer.open_consumer("fixture", plan.baseline_plan("fixture"))
        consumer(scoring.simulate)
        scorer.finish_consumer(scoring)
        execution = scorer.execution_record()
    finally:
        scorer.close()
    assert execution["worker_environment_variables"] == ["MICROCOSM_TEST_HANDED_DOWN"]


def test_the_consumers_builders_mark_each_reform_with_its_description(
    monkeypatch,
) -> None:
    """The smoke check's and reform validation's own builders mark every
    reform they build with the description they built it from, which pooled
    scoring compares with the reform its dry run recorded."""
    from microcosm.build.us_runtime.post_export_requests import reform_description

    class StubReform:
        @classmethod
        def from_dict(cls, changes, country_id):
            return type("FromDict", (cls,), {"changes": dict(changes)})

    core = types.ModuleType("policyengine_core")
    reforms = types.ModuleType("policyengine_core.reforms")
    reforms.Reform = StubReform
    core.reforms = reforms
    monkeypatch.setitem(sys.modules, "policyengine_core", core)
    monkeypatch.setitem(sys.modules, "policyengine_core.reforms", reforms)
    from microcosm.build.us_runtime.release_input_coverage import (
        us_release_reform_coverage_probes,
    )

    probes = us_release_reform_coverage_probes()
    neutralizing = next(probe for probe in probes if probe.neutralized_variable)
    changing = next(
        probe
        for probe in probes
        if not probe.neutralized_variable and not probe.list_edits
    )
    for probe in (neutralizing, changing):
        assert reform_description(smoke_module._build_reform(probe)) == probe
    specs = reform_validation_module.load_default_reform_specs(period=2024)
    for spec in (
        next(spec for spec in specs if spec.neutralized_variable),
        next(spec for spec in specs if spec.parameter_changes),
    ):
        assert reform_description(spec.build_reform()) == spec
    changes = {"gov.irs.fixture": {"2024-01-01": 1}}
    assert reform_description(
        reform_validation_module._build_parameter_reform(changes)
    ) == ParameterChangesReform(changes)
    # Two builds are two reforms, each with its own description.
    assert smoke_module._build_reform(changing) is not smoke_module._build_reform(
        changing
    )


def test_workers_check_they_run_the_parents_release_tool(builder) -> None:
    import hashlib

    tool = Path(builder.__file__)
    assert builder._RELEASE_TOOL_SHA256 == hashlib.sha256(tool.read_bytes()).hexdigest()


def test_a_stage_whose_own_baseline_failed_raises_that_error_when_it_opens(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
) -> None:
    """After the merged pass fails, every stage's own baseline pass runs here
    before the pool starts. One that raises is kept, without its traceback's
    frames, and raised when that stage opens, with the error the serial
    scorer raises then; the original traceback is a note on it."""
    monkeypatch.setenv(FAIL_ON_HOUSEHOLDS, json.dumps({"snap": [1]}))
    consumers = {
        "first": _baseline_consumer("age", "income_tax"),
        "second": _baseline_consumer("age", "snap"),
        "third": _baseline_consumer("age"),
    }
    plan = builder._post_export_scoring_plan(
        n_households=N_HOUSEHOLDS,
        maximum_microsim_batch_size=BATCH_SIZE,
        consumers=consumers,
    )

    def run(scorer, kept=None):
        observed = {}
        try:
            for name, consumer in consumers.items():
                if kept is not None and name == "second":
                    # Before it is raised again, which gives it a traceback.
                    kept.extend(
                        value.__traceback__
                        for value in scorer._own_baselines.values()
                        if isinstance(value, BaseException)
                    )
                try:
                    scoring = scorer.open_consumer(name, plan.baseline_plan(name))
                except RuntimeError as error:
                    observed[name] = f"{type(error).__name__}: {error}"
                    notes = getattr(error, "__notes__", [])
                    observed[f"{name} notes"] = any(
                        "Traceback" in note for note in notes
                    )
                    continue
                observed[name] = consumer(scoring.simulate)
        finally:
            scorer.close()
        return observed

    serial = run(_serial_scorer(builder, plan, tmp_path / "serial"))
    assert serial["second"] == "RuntimeError: fixture engine refuses snap"
    kept: list = []
    pooled = run(_pooled_scorer(builder, plan, tmp_path / "pooled", 2), kept)
    assert pooled.pop("second notes") is True
    serial.pop("second notes")
    assert pooled == serial
    assert kept == [None]


# ---------------------------------------------------------------------------
# Baseline passes in the certifying process: review round 1
# ---------------------------------------------------------------------------


def _fallback_plan(builder):
    """Two consumers whose merged plan (three keys) runs out of memory under
    ``MEMORY_KEYS=2`` while each one's own plan (two keys) fits."""
    consumers = {
        "first": _baseline_consumer("age", "snap"),
        "second": _baseline_consumer("age", "income_tax"),
    }
    plan = builder._post_export_scoring_plan(
        n_households=N_HOUSEHOLDS,
        maximum_microsim_batch_size=BATCH_SIZE,
        consumers=consumers,
    )
    return consumers, plan


def test_closing_drops_the_baselines_of_stages_that_never_opened(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
) -> None:
    """After a failed merged pass every stage's own baseline is scored when
    the first stage opens; a stage that never opens (the probe's held-out
    reports, or every stage after one that stopped certification) must not
    keep its values alive once the scorer closes."""
    monkeypatch.setenv(MEMORY_KEYS, "2")
    consumers, plan = _fallback_plan(builder)
    scorer = _pooled_scorer(builder, plan, tmp_path, 1)
    try:
        scoring = scorer.open_consumer("first", plan.baseline_plan("first"))
        consumers["first"](scoring.simulate)
        assert set(scorer._own_baselines) == {"second"}
    finally:
        scorer.close()
    assert scorer._own_baselines == {}


def test_a_kept_baseline_error_leaves_the_callers_exception_alone(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
) -> None:
    """A stage's own baseline error is kept until that stage opens, with its
    traceback as a note. The tracebacks raised inside its pass are dropped; a
    caller's own exception, which it was raised while handling, keeps its
    traceback: here the first stage opens while its caller handles one."""
    monkeypatch.setenv(FAIL_ON_HOUSEHOLDS, json.dumps({"snap": [1]}))
    consumers = {
        "first": _baseline_consumer("age"),
        "second": _baseline_consumer("age", "snap"),
    }
    plan = builder._post_export_scoring_plan(
        n_households=N_HOUSEHOLDS,
        maximum_microsim_batch_size=BATCH_SIZE,
        consumers=consumers,
    )
    scorer = _pooled_scorer(builder, plan, tmp_path, 1)
    try:
        try:
            raise LookupError("the caller's own exception")
        except LookupError as handled:
            callers_exception = handled
            scorer.open_consumer("first", plan.baseline_plan("first"))
        kept = scorer._own_baselines["second"]
        assert kept.__traceback__ is None
        assert kept.__context__ is callers_exception
        assert callers_exception.__traceback__ is not None
        (note,) = kept.__notes__
        assert "Traceback" in note and "fixture engine refuses snap" in note
        with pytest.raises(RuntimeError, match="fixture engine refuses snap"):
            scorer.open_consumer("second", plan.baseline_plan("second"))
    finally:
        scorer.close()


# ---------------------------------------------------------------------------
# Baseline passes in the certifying process: review round 2
# ---------------------------------------------------------------------------


def _three_baseline_consumers(builder):
    consumers = {
        "first": _baseline_consumer("age"),
        "second": _baseline_consumer("age", "snap"),
        "third": _baseline_consumer("age", "income_tax"),
    }
    plan = builder._post_export_scoring_plan(
        n_households=N_HOUSEHOLDS,
        maximum_microsim_batch_size=BATCH_SIZE,
        consumers=consumers,
    )
    return consumers, plan


def _failing_passes(monkeypatch, builder, failures):
    """Make ``_score_post_export_batches`` raise for some pass labels:
    ``failures`` maps a label to a function that raises. Returns every label
    scored, in order."""
    original = builder._score_post_export_batches
    labels: list[str] = []

    def scoring(*arguments, label, **options):
        labels.append(label)
        if label in failures:
            failures[label]()
        return original(*arguments, label=label, **options)

    monkeypatch.setattr(builder, "_score_post_export_batches", scoring)
    return labels


def _raise_merged_out_of_memory():
    raise MemoryError("fixture merged pass out of memory")


def _raise_while_terminated():
    from microcosm.build.termination import BuildTerminatedError

    try:
        raise BuildTerminatedError()
    except BuildTerminatedError:
        # Raised while handling it, so the termination is its context.
        raise RuntimeError("fixture cleanup failed while stopping")  # noqa: B904


def test_a_kept_baseline_error_keeps_what_the_run_outcome_reads(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
) -> None:
    """The build's run outcome reads an error's cause chain: a failure raised
    while a MemoryError unwinds is out of memory. A kept own-baseline error
    keeps that chain, without its tracebacks, as the serial scorer raises it."""
    from microcosm.build.run_outcome import classify_failure

    def raise_during_out_of_memory():
        try:
            raise MemoryError("fixture batch engine out of memory")
        except MemoryError:
            # Raised while handling it, so the MemoryError is its context.
            raise RuntimeError("fixture release after the engine failed")  # noqa: B904

    consumers, plan = _three_baseline_consumers(builder)
    _failing_passes(
        monkeypatch,
        builder,
        {
            "merged baseline plan": _raise_merged_out_of_memory,
            "second baseline plan": raise_during_out_of_memory,
        },
    )
    scorer = _pooled_scorer(builder, plan, tmp_path, 1)
    try:
        scorer.open_consumer("first", plan.baseline_plan("first"))
        kept = scorer._own_baselines["second"]
        assert isinstance(kept.__context__, MemoryError)
        assert (kept.__traceback__, kept.__context__.__traceback__) == (None, None)
        assert classify_failure(kept).error_code == "OUT_OF_MEMORY"
        with pytest.raises(RuntimeError, match="fixture release") as raised:
            scorer.open_consumer("second", plan.baseline_plan("second"))
        assert classify_failure(raised.value).error_code == "OUT_OF_MEMORY"
    finally:
        scorer.close()


def test_a_baseline_pass_stopped_by_a_termination_stops_scoring_at_once(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
) -> None:
    """An error raised while SIGTERM (``BuildTerminatedError``) or an
    interrupt unwinds is not kept for its stage: it stops scoring at once,
    before any later stage's own pass runs, as the build must stop."""
    from microcosm.build.run_outcome import classify_failure

    consumers, plan = _three_baseline_consumers(builder)
    labels = _failing_passes(
        monkeypatch,
        builder,
        {
            "merged baseline plan": _raise_merged_out_of_memory,
            "second baseline plan": _raise_while_terminated,
        },
    )
    scorer = _pooled_scorer(builder, plan, tmp_path, 1)
    try:
        with pytest.raises(RuntimeError, match="fixture cleanup") as raised:
            scorer.open_consumer("first", plan.baseline_plan("first"))
        assert classify_failure(raised.value).error_code == "TERMINATED"
        assert labels == [
            "merged baseline plan",
            "first baseline plan",
            "second baseline plan",
        ]
    finally:
        scorer.close()


def test_a_kept_baseline_error_whose_traceback_cannot_be_formatted_is_kept(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
) -> None:
    """Formatting the kept error's traceback can itself run out of memory;
    the error is then kept with a note that says so, and its stage gets it
    as the serial scorer raises it, instead of every stage being refused."""
    import traceback

    monkeypatch.setenv(FAIL_ON_HOUSEHOLDS, json.dumps({"snap": [1]}))
    consumers, plan = _three_baseline_consumers(builder)

    def out_of_memory(*arguments, **options):
        raise MemoryError("fixture formatting out of memory")

    scorer = _pooled_scorer(builder, plan, tmp_path, 1)
    try:
        monkeypatch.setattr(traceback, "format_exception", out_of_memory)
        scorer.open_consumer("first", plan.baseline_plan("first"))
        monkeypatch.undo()
        (note,) = scorer._own_baselines["second"].__notes__
        assert "could not be formatted" in note
        with pytest.raises(RuntimeError, match="fixture engine refuses snap"):
            scorer.open_consumer("second", plan.baseline_plan("second"))
        scorer.open_consumer("third", plan.baseline_plan("third"))
    finally:
        scorer.close()


# ---------------------------------------------------------------------------
# Baseline passes in the certifying process: review round 3
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["serial", "pooled"])
def test_a_merged_pass_stopped_by_a_termination_stops_scoring_at_once(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
    mode,
) -> None:
    """An error raised while SIGTERM unwinds the merged baseline pass is not a
    failed merged pass to fall back from: in either scorer it stops scoring
    at once, and the run outcome reads it as a termination."""
    from microcosm.build.run_outcome import classify_failure

    consumers, plan = _three_baseline_consumers(builder)
    labels = _failing_passes(
        monkeypatch, builder, {"merged baseline plan": _raise_while_terminated}
    )
    scorer = (
        _serial_scorer(builder, plan, tmp_path)
        if mode == "serial"
        else _pooled_scorer(builder, plan, tmp_path, 1)
    )
    try:
        with pytest.raises(RuntimeError, match="fixture cleanup") as raised:
            scorer.open_consumer("first", plan.baseline_plan("first"))
        assert classify_failure(raised.value).error_code == "TERMINATED"
        assert labels == ["merged baseline plan"]
        assert not scorer._merged_baseline_failed
    finally:
        scorer.close()


# ---------------------------------------------------------------------------
# Certification stops the pool when scoring stops it (tracker task 1.4 · 8)
# ---------------------------------------------------------------------------


class _ScoringFinishedError(Exception):
    """Raised in place of the population-structure holdout, which certification
    writes after it has closed the scorer, so a test ends there."""


def _use_probes(monkeypatch, *, passing: bool):
    """Three of the shipped reform-coverage probes, each made to pass or to
    fail on the fake engine, in place of the shipped set: the plan's dry run,
    the check in the certifying process and the workers' units all use them."""
    probes = tuple(
        dataclasses.replace(
            probe,
            expected_sign="either",
            min_abs_effect=1e-6 if passing else 1e18,
        )
        for probe in smoke_module.us_release_reform_coverage_probes()[:3]
    )
    monkeypatch.setattr(
        smoke_module, "us_release_reform_coverage_probes", lambda: probes
    )
    return probes


class _SmokeStageError(RuntimeError):
    """The error a test's smoke stage raises in place of its result.

    No smoke result stops certification (microcosm#2088), so a test that
    needs certification stopped at the smoke's place raises this from it, as
    an engine error there would."""


def _stop_certification_at_the_smoke(builder, monkeypatch) -> None:
    """Make the smoke stage raise :class:`_SmokeStageError` once it has
    scored. Install it after the plan's dry run, which runs the check on a
    recording seam."""
    checked_gate = builder.us_reform_coverage_smoke_gate

    def stopping_gate(**arguments):
        checked_gate(**arguments)
        raise _SmokeStageError("the smoke stage stopped")

    monkeypatch.setattr(builder, "us_reform_coverage_smoke_gate", stopping_gate)


def _record_for_certification(builder, plan, fit, tmp_path: Path, **settings):
    """What ``_certify_us_build`` reads of a build record, for the fixture plan.

    The record's options are the build's: every stage on, the fixture's
    batching, and ``settings`` on top. Everything the manifests alone read is
    empty, since these tests end before the manifests.
    """
    artifact_root = tmp_path / "build" / "artifacts"
    artifact_root.mkdir(parents=True)
    options = {name: False for name in builder.US_BUILD_RECORD_SETTINGS}
    options.update(checks="enforce", maximum_microsim_batch_size=BATCH_SIZE, **settings)

    def empty():
        return defaultdict(lambda: None)

    return types.SimpleNamespace(
        build="fixture-build",
        # The record's own digest names certification's failed attempts in
        # the build's register (_record_certification_failures).
        payload={"record_sha256": "f" * 64},
        certify_args=lambda *, evidence_release: argparse.Namespace(
            **options, evidence_release=evidence_release
        ),
        artifact_root=artifact_root,
        release_root=tmp_path / "build",
        dataset_key=builder.DATASET_KEY,
        dataset_filename=builder.DATASET_FILENAME,
        calibration_key=builder.CALIBRATION_KEY,
        calibration_filename=builder.CALIBRATION_FILENAME,
        terminal_gate_failures=(),
        timing={},
        calibration_result=lambda: fit,
        registry_summary=lambda: TargetRegistry((), country="us"),
        post_export_scoring_plan=lambda args, *, result: plan,
        manifest_inputs=defaultdict(lambda: None, release_gate_failures=[]),
        gates=empty,
        diagnostics_outcome=lambda release_dir: None,
        source_coverage=empty(),
        take_up=empty(),
    )


def _certification(builder, tmp_path: Path, *, evidence_release: bool, owners=()):
    release_dir = tmp_path / "release"
    release_dir.mkdir()
    return builder._Certification(
        evidence_release=evidence_release,
        owner_patterns=owners,
        owners_file=None,
        owners_file_sha256=None,
        release_dir=release_dir,
        build="fixture-release",
        commit="c" * 40,
        changed_since_build=(),
    )


def _certify_with(builder, monkeypatch, make_scorer, record, certification, opened):
    """Run ``_certify_us_build`` with ``make_scorer(batch_parent)`` as the
    scorer it opens, in the batch parent certification passes (the scorer
    holds the fixture frame). Each scorer opened is added to ``opened``."""

    def open_scorer(plan, dataset_path, *, batch_parent=None, pooling=None):
        opened.append(make_scorer(batch_parent))
        return opened[-1]

    monkeypatch.setattr(builder, "_open_post_export_scorer", open_scorer)
    # The comparison with the national release reads the Hub; these tests
    # end before it is scored (microcosm#1889).
    monkeypatch.setattr(
        builder, "_prepare_certification_comparison", lambda record, certification: None
    )
    builder._certify_us_build(record, certification=certification, telemetry=None)


def _close_opened(builder, opened) -> None:
    for scorer in opened:
        builder._close_post_export_scorer(scorer)


def _child_processes() -> set[int]:
    """The process IDs of this process's live ``multiprocessing`` children."""
    return {process.pid for process in multiprocessing.active_children()}


def _engine_events(log: Path) -> list[dict]:
    """The engine log so far; a line a worker is still writing is skipped."""
    events = []
    for path in sorted(log.glob("*.jsonl")):
        for text in path.read_text().splitlines():
            try:
                events.append({"pid": int(path.stem), **json.loads(text)})
            except ValueError:
                continue
    return events


@pytest.mark.parametrize(
    "evidence_release", [False, True], ids=["certified", "evidence"]
)
def test_an_error_that_stops_certification_stops_the_pools_workers(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
    evidence_release,
) -> None:
    """The reform-coverage check's reform units are the first units the pool
    runs, after the baseline passes, which run in the certifying process
    before the pool starts. When the check's stage raises as its last result
    comes back, which stops certification at either tier, certification
    closes the scorer before the error leaves ``_certify_us_build``: the
    reform-validation unit a worker had already started is killed at once,
    not left to run until the process exits, and the scorer's batch files and
    the batch parent it made are removed. A probe below its floor stops
    nothing (microcosm#2088), so here the stage raises."""
    probes = _use_probes(monkeypatch, passing=True)
    probe_ids = [probe.id for probe in probes]
    plan, fit = _release_plan(builder)
    log = tmp_path / "engine-log"
    log.mkdir()
    monkeypatch.setenv(ENGINE_LOG, str(log))
    # Every reform other than the check's waits for a file nobody writes, so
    # reform validation's first unit is still running when the check's stage
    # raises.
    monkeypatch.setenv(
        WAIT_FOR_OTHER_REFORMS,
        json.dumps({"file": str(tmp_path / "never-written"), "except": probe_ids}),
    )
    checked_gate = builder.us_reform_coverage_smoke_gate
    decided: list[float] = []

    def gate_once_reform_validation_started(**arguments):
        # The pool hands reform validation's first unit to the worker as the
        # check's last result comes back; wait until the worker has built
        # that unit's first engine before the check's stage raises.
        checked_gate(**arguments)
        deadline = time.monotonic() + 60
        while not any(
            event["event"] == "construct" and event["reform"] not in (None, *probe_ids)
            for event in _engine_events(log)
        ):
            assert time.monotonic() < deadline, "reform validation never started"
            time.sleep(0.05)
        decided.append(time.monotonic())
        raise _SmokeStageError("the smoke stage stopped")

    # After the plan's dry run, which runs the check on a recording seam.
    monkeypatch.setattr(
        builder, "us_reform_coverage_smoke_gate", gate_once_reform_validation_started
    )
    children_before = _child_processes()
    opened: list = []
    try:
        with pytest.raises(_SmokeStageError, match="the smoke stage stopped"):
            _certify_with(
                builder,
                monkeypatch,
                lambda batch_parent: _pooled_scorer(
                    builder, plan, tmp_path / "scoring", 1, batch_parent=batch_parent
                ),
                _record_for_certification(builder, plan, fit, tmp_path),
                _certification(builder, tmp_path, evidence_release=evidence_release),
                opened,
            )
        # The busy worker was killed: the pool waits 10 seconds for a worker
        # it has told to stop, and the unit it ran waits two minutes.
        assert time.monotonic() - decided[0] < 8.0
        assert _child_processes() - children_before == set()
        [scorer] = opened
        assert not scorer.batch_directory.exists()
        assert not (
            tmp_path / "build" / builder.US_POST_EXPORT_BATCH_DIRECTORY
        ).exists()

        # The certifying process built only the baseline engines, and one
        # worker the reform engines, in the order the pool handed out their
        # units: the check's reformed simulations, then reform validation's
        # first, which never finished.
        events = _engine_events(log)
        here = os.getpid()
        assert {
            event["reform"]
            for event in events
            if event["pid"] == here and event["event"] == "construct"
        } == {None}
        in_workers = [event for event in events if event["pid"] != here]
        assert len({event["pid"] for event in in_workers}) == 1
        built = [
            event["reform"] for event in in_workers if event["event"] == "construct"
        ]
        assert None not in built
        started = [
            reform
            for index, reform in enumerate(built)
            if index == 0 or built[index - 1] != reform
        ]
        assert started[: len(probes)] == probe_ids
        assert len(started) == len(probes) + 1
        execution = scorer.execution_record()
        assert execution["report"]["units_completed"] == len(probes)
        release_dir = tmp_path / "release"
        # The stage raised before it wrote its file.
        assert not (release_dir / "reform_coverage_smoke.json").exists()
        assert not (release_dir / "reform_validation.json").exists()
    finally:
        _close_opened(builder, opened)


@pytest.mark.parametrize(
    ("pooled", "error_type"),
    [
        (True, RuntimeError),
        (False, RuntimeError),
        (True, BuildTerminatedError),
    ],
    ids=["pooled", "serial", "pooled_sigterm"],
)
def test_any_error_during_scoring_closes_the_scorer(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
    pooled,
    error_type,
) -> None:
    """An error in any post-export stage, not only the check's refusal, stops
    certification with the scorer closed: no worker is left running and the
    batch files are removed. That includes a SIGTERM, which certification
    raises as ``BuildTerminatedError`` (a ``KeyboardInterrupt``, not an
    ``Exception``). The serial scorer is closed the same way."""
    _use_probes(monkeypatch, passing=True)
    plan, fit = _release_plan(builder)
    error = error_type("the demographics writer broke")

    def make_scorer(batch_parent):
        if pooled:
            return _pooled_scorer(
                builder, plan, tmp_path / "scoring", 1, batch_parent=batch_parent
            )
        return _serial_scorer(
            builder, plan, tmp_path / "scoring", batch_parent=batch_parent
        )

    def broken_demographics(**arguments):
        raise error

    monkeypatch.setattr(builder, "_write_demographics", broken_demographics)
    children_before = _child_processes()
    opened: list = []
    try:
        with pytest.raises(type(error)) as raised:
            _certify_with(
                builder,
                monkeypatch,
                make_scorer,
                _record_for_certification(builder, plan, fit, tmp_path),
                _certification(builder, tmp_path, evidence_release=False),
                opened,
            )
        assert raised.value is error
        assert (tmp_path / "release" / "reform_validation.json").exists()
        [scorer] = opened
        assert not scorer.batch_directory.exists()
        assert not (
            tmp_path / "build" / builder.US_POST_EXPORT_BATCH_DIRECTORY
        ).exists()
        assert _child_processes() - children_before == set()
    finally:
        _close_opened(builder, opened)


class _UnprintableError(Exception):
    def __str__(self) -> str:
        raise ValueError("this error cannot be printed")


@pytest.mark.parametrize(
    ("close_error_type", "close_error_arguments", "printed"),
    [
        (
            OSError,
            ("the batch directory is gone",),
            "OSError: the batch directory is gone",
        ),
        (_UnprintableError, (), "_UnprintableError"),
    ],
    ids=["ordinary", "unprintable"],
)
def test_an_error_closing_the_scorer_does_not_replace_the_one_that_stopped_it(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
    capsys,
    close_error_type,
    close_error_arguments,
    printed,
) -> None:
    """If closing the scorer after an error raises an ``Exception`` too,
    certification prints that second error, even one that cannot be turned
    into text, and raises the first, the stage's error."""
    _use_probes(monkeypatch, passing=True)
    plan, fit = _release_plan(builder)
    _stop_certification_at_the_smoke(builder, monkeypatch)

    def failing_close():
        raise close_error_type(*close_error_arguments)

    def make_scorer(batch_parent):
        scorer = _serial_scorer(
            builder, plan, tmp_path / "scoring", batch_parent=batch_parent
        )
        monkeypatch.setattr(scorer, "close", failing_close)
        return scorer

    opened: list = []
    try:
        with pytest.raises(_SmokeStageError, match="the smoke stage stopped"):
            _certify_with(
                builder,
                monkeypatch,
                make_scorer,
                _record_for_certification(builder, plan, fit, tmp_path),
                _certification(builder, tmp_path, evidence_release=False),
                opened,
            )
        assert printed in capsys.readouterr().err
    finally:
        for scorer in opened:
            type(scorer).close(scorer)


class _BrokenStream:
    """A standard error stream whose reader has gone."""

    def write(self, text):
        raise BrokenPipeError("standard error is closed")

    def flush(self):
        raise BrokenPipeError("standard error is closed")


def test_a_warning_that_cannot_be_written_does_not_replace_the_error(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
) -> None:
    """If closing the scorer after an error raises, and the warning about it
    cannot be written either (standard error's reader has gone), the error
    that stopped certification is still the one raised."""
    _use_probes(monkeypatch, passing=True)
    plan, fit = _release_plan(builder)
    _stop_certification_at_the_smoke(builder, monkeypatch)

    def failing_close():
        raise OSError("the batch directory is gone")

    def make_scorer(batch_parent):
        scorer = _serial_scorer(
            builder, plan, tmp_path / "scoring", batch_parent=batch_parent
        )
        monkeypatch.setattr(scorer, "close", failing_close)
        return scorer

    opened: list = []
    try:
        with monkeypatch.context() as broken:
            broken.setattr(sys, "stderr", _BrokenStream())
            with pytest.raises(_SmokeStageError, match="the smoke stage stopped"):
                _certify_with(
                    builder,
                    monkeypatch,
                    make_scorer,
                    _record_for_certification(builder, plan, fit, tmp_path),
                    _certification(builder, tmp_path, evidence_release=False),
                    opened,
                )
    finally:
        for scorer in opened:
            type(scorer).close(scorer)


def test_an_interrupt_while_closing_the_scorer_is_raised(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
) -> None:
    """An interrupt while closing the scorer after an error (Ctrl-C, or a
    first SIGTERM) is raised in place of that error, which it carries as its
    context: certification then ends as an interrupted run. The batch files
    the interrupted close left are removed before the interrupt is raised."""
    _use_probes(monkeypatch, passing=True)
    plan, fit = _release_plan(builder)
    _stop_certification_at_the_smoke(builder, monkeypatch)

    def interrupted_close():
        raise BuildTerminatedError()

    def make_scorer(batch_parent):
        scorer = _serial_scorer(
            builder, plan, tmp_path / "scoring", batch_parent=batch_parent
        )
        monkeypatch.setattr(scorer, "close", interrupted_close)
        return scorer

    opened: list = []
    try:
        with pytest.raises(BuildTerminatedError) as raised:
            _certify_with(
                builder,
                monkeypatch,
                make_scorer,
                _record_for_certification(builder, plan, fit, tmp_path),
                _certification(builder, tmp_path, evidence_release=False),
                opened,
            )
        assert isinstance(raised.value.__context__, _SmokeStageError)
        [scorer] = opened
        assert not scorer.batch_directory.exists()
        assert not (
            tmp_path / "build" / builder.US_POST_EXPORT_BATCH_DIRECTORY
        ).exists()
    finally:
        for scorer in opened:
            type(scorer).close(scorer)


def test_a_stage_error_kills_the_units_still_running(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
) -> None:
    """A stage's own error while workers are still running its later units
    stops certification with those units killed at once: here reform
    validation fails as it builds its second reform, while the worker runs
    that reformed simulation's unit."""
    probes = _use_probes(monkeypatch, passing=True)
    plan, fit = _release_plan(builder)
    validation = plan.consumer_requests["reform_validation"]
    assert len(validation.simulations) >= 2
    first_validation = build_fake_reform(
        validation.reforms[validation.simulations[0]]
    ).label
    held = [probe.id for probe in probes] + [first_validation]
    log = tmp_path / "engine-log"
    log.mkdir()
    monkeypatch.setenv(ENGINE_LOG, str(log))
    # Every reform after reform validation's first waits for a file nobody
    # writes, so its second unit is still running when the stage fails.
    monkeypatch.setenv(
        WAIT_FOR_OTHER_REFORMS,
        json.dumps({"file": str(tmp_path / "never-written"), "except": held}),
    )
    built: list[object] = []
    failed: list[float] = []

    def failing_on_the_second(build):
        def build_reform(*arguments, **options):
            built.append(build)
            if len(built) < 2:
                return build(*arguments, **options)
            # Wait until the worker has started the second unit's engine.
            deadline = time.monotonic() + 60
            while not any(
                event["event"] == "construct" and event["reform"] not in (None, *held)
                for event in _engine_events(log)
            ):
                assert time.monotonic() < deadline, "the second unit never started"
                time.sleep(0.05)
            failed.append(time.monotonic())
            raise RuntimeError("reform validation broke")

        return build_reform

    # Reform validation builds a spec's reform or a parameter reform.
    monkeypatch.setattr(
        ReformValidationSpec,
        "build_reform",
        failing_on_the_second(ReformValidationSpec.build_reform),
    )
    monkeypatch.setattr(
        reform_validation_module,
        "_build_parameter_reform",
        failing_on_the_second(reform_validation_module._build_parameter_reform),
    )
    children_before = _child_processes()
    opened: list = []
    try:
        with pytest.raises(RuntimeError, match="reform validation broke"):
            _certify_with(
                builder,
                monkeypatch,
                lambda batch_parent: _pooled_scorer(
                    builder, plan, tmp_path / "scoring", 1, batch_parent=batch_parent
                ),
                _record_for_certification(builder, plan, fit, tmp_path),
                _certification(builder, tmp_path, evidence_release=False),
                opened,
            )
        # The busy worker was killed: the pool waits 10 seconds for a worker
        # it has told to stop, and the unit it ran waits two minutes.
        assert time.monotonic() - failed[0] < 8.0
        assert _child_processes() - children_before == set()
        [scorer] = opened
        assert not scorer.batch_directory.exists()
        assert not (
            tmp_path / "build" / builder.US_POST_EXPORT_BATCH_DIRECTORY
        ).exists()
        execution = scorer.execution_record()
        assert execution["report"]["units_completed"] == len(probes) + 1
        assert not (tmp_path / "release" / "reform_validation.json").exists()
    finally:
        _close_opened(builder, opened)


@pytest.mark.parametrize(
    ("evidence_release", "settings"),
    [
        (False, {}),
        (True, {}),
    ],
    ids=["certified", "evidence_with_no_owner"],
)
def test_no_smoke_result_stops_certification(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
    evidence_release,
    settings,
) -> None:
    """The reform-coverage smoke is a diagnostic at either tier
    (microcosm#2088). With every probe below its floor and no owner for any,
    certification goes on and cancels nothing: every later stage is scored in
    the pool and writes its file, the smoke's file lists each probe below its
    floor with ``enforced`` false, and the build's register of certification
    failures gains nothing."""
    probes = _use_probes(monkeypatch, passing=False)
    plan, fit = _release_plan(builder)

    def finished(**arguments):
        raise _ScoringFinishedError

    monkeypatch.setattr(builder, "_write_population_structure_holdout", finished)
    opened: list = []
    try:
        with pytest.raises(_ScoringFinishedError):
            _certify_with(
                builder,
                monkeypatch,
                lambda batch_parent: _pooled_scorer(
                    builder, plan, tmp_path / "scoring", 1, batch_parent=batch_parent
                ),
                _record_for_certification(builder, plan, fit, tmp_path, **settings),
                _certification(builder, tmp_path, evidence_release=evidence_release),
                opened,
            )
        release_dir = tmp_path / "release"
        assert {path.name for path in release_dir.iterdir()} == {
            "demographics.json",
            "reform_coverage_smoke.json",
            "reform_validation.json",
            "us_medicare_irmaa_holdout.json",
            "us_snap_caseload_composition_holdout.json",
            "us_ssi_social_security_holdout.json",
        }
        smoke = json.loads((release_dir / "reform_coverage_smoke.json").read_text())
        assert smoke["reform_coverage_smoke"]["passed"] is False
        assert smoke["enforced"] is False
        assert len(smoke["reform_coverage_smoke"]["failures"]) == len(probes)
        assert not (
            tmp_path / "build" / builder.US_CERTIFICATION_FAILURES_FILENAME
        ).exists()
        # One worker ran every unit once: none was killed and run again.
        [scorer] = opened
        report = scorer.execution_record()["report"]
        assert report["pools"] == 1
        assert report["worker_starts"] == 1
        assert report["failed_attempts"] == []
    finally:
        _close_opened(builder, opened)


# ---------------------------------------------------------------------------
# Batch files a failed close left are removed at once (issue #1787)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pooled", [False, True], ids=["serial", "pooled"])
def test_batch_files_a_failed_close_left_are_removed_at_once(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
    capsys,
    pooled,
) -> None:
    """``close()`` removes the batch files last, after finishing the reform
    still open. When finishing it raises, certification prints that error,
    removes the batch files and the batch folder before raising the error
    that stopped it, and leaves no worker running; it does not leave them
    for the exit handler."""
    _use_probes(monkeypatch, passing=True)
    plan, fit = _release_plan(builder)
    _stop_certification_at_the_smoke(builder, monkeypatch)

    def unfinishable_reform():
        raise OSError("the open reform could not be finished")

    def make_scorer(batch_parent):
        if pooled:
            scorer = _pooled_scorer(
                builder, plan, tmp_path / "scoring", 1, batch_parent=batch_parent
            )
        else:
            scorer = _serial_scorer(
                builder, plan, tmp_path / "scoring", batch_parent=batch_parent
            )
        real_close = scorer.close

        def close_with_an_unfinishable_reform():
            # Scoring itself finishes reforms as it opens the next one, so
            # finishing fails only from here on.
            scorer._finish_open_reform = unfinishable_reform
            try:
                real_close()
            finally:
                del scorer._finish_open_reform

        monkeypatch.setattr(scorer, "close", close_with_an_unfinishable_reform)
        return scorer

    children_before = _child_processes()
    opened: list = []
    try:
        with pytest.raises(_SmokeStageError, match="the smoke stage stopped"):
            _certify_with(
                builder,
                monkeypatch,
                make_scorer,
                _record_for_certification(builder, plan, fit, tmp_path),
                _certification(builder, tmp_path, evidence_release=False),
                opened,
            )
        assert (
            "OSError: the open reform could not be finished" in capsys.readouterr().err
        )
        [scorer] = opened
        assert not scorer.batch_directory.exists()
        assert not (
            tmp_path / "build" / builder.US_POST_EXPORT_BATCH_DIRECTORY
        ).exists()
        assert _child_processes() - children_before == set()
    finally:
        for scorer in opened:
            type(scorer).close(scorer)


@pytest.mark.parametrize(
    ("close_error_type", "raised_type"),
    [(OSError, RuntimeError), (BuildTerminatedError, BuildTerminatedError)],
    ids=["ordinary_close_error", "interrupted_close"],
)
def test_an_error_removing_the_batch_files_does_not_replace_the_raised_one(
    builder,
    pooled_reforms,
    tmp_path,
    monkeypatch,
    capsys,
    close_error_type,
    raised_type,
) -> None:
    """If removing the batch files after a failed close raises an
    ``Exception`` as well, certification prints it and still raises what it
    would have raised: the error that stopped it after an ordinary close
    error, the interrupt after an interrupted close."""
    _use_probes(monkeypatch, passing=True)
    plan, fit = _release_plan(builder)
    _stop_certification_at_the_smoke(builder, monkeypatch)

    def failing_close():
        raise close_error_type()

    def failing_removal():
        raise OSError("the batch folder cannot be removed")

    real_removals: list = []

    def make_scorer(batch_parent):
        scorer = _serial_scorer(
            builder, plan, tmp_path / "scoring", batch_parent=batch_parent
        )
        real_removals.append(scorer._remove_batch_files)
        monkeypatch.setattr(scorer, "close", failing_close)
        scorer._remove_batch_files = failing_removal
        return scorer

    opened: list = []
    try:
        with pytest.raises(raised_type) as raised:
            _certify_with(
                builder,
                monkeypatch,
                make_scorer,
                _record_for_certification(builder, plan, fit, tmp_path),
                _certification(builder, tmp_path, evidence_release=False),
                opened,
            )
        stopping_error = (
            raised.value if raised_type is RuntimeError else raised.value.__context__
        )
        assert isinstance(stopping_error, _SmokeStageError)
        assert "OSError: the batch folder cannot be removed" in capsys.readouterr().err
    finally:
        for scorer, real_removal in zip(opened, real_removals, strict=True):
            scorer._remove_batch_files = real_removal
            type(scorer).close(scorer)


def test_independent_repeals_in_pool(builder, pooled_reforms, tmp_path):
    fit = _full_in_sample_fit(builder.PERIOD)
    release = builder._record_post_export_scoring_plan(
        _plan_args(),
        n_households=N_HOUSEHOLDS,
        result=fit,
        release_id="test",
        include_repeals=True,
    )
    assert release.planned_reform_passes("reform_validation") == 53 + 8
    consumer = builder._reform_validation_consumer(
        result=fit, release_id="test", include_repeals=release.include_repeals
    )
    plan = _fixture_plan(builder, consumer)
    reports = []
    for scorer in (
        _serial_scorer(builder, plan, tmp_path / "single"),
        _pooled_scorer(builder, plan, tmp_path / "pool", 2),
    ):
        try:
            scoring = scorer.open_consumer("fixture", plan.baseline_plan("fixture"))
            reports.append(consumer(scoring.simulate)["repeal_revenue"])
        finally:
            scorer.close()
    assert reports[0]["simulated"]
    assert reports[0] == reports[1]
