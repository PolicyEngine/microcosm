"""Target compilation in the shared worker pool (tracker task 2.3 · 1).

``_materialize_target_frame_and_rows`` with a ``target_compilation_workers``
request writes each household batch of the base frame once to its own file,
then runs each batch in spawned workers, one unit per batch: the batch's base
pass, and each JCT reform the reform cache does not hold in a branch of the
batch's simulation. The build process places each unit's values at its
households' positions, in unit order. These tests run it on the compilation tests' fake
engine, which each worker installs on the tool it loads
(``test_support.microcosm_build.us_pooled_target_compilation``), and
require:

- the target frame, the target rows, the registry and the compilation
  record to be byte-identical to the serial loop's, at one and at two
  workers, apart from the record's ``target_compilation_workers`` block
  (run metadata);
- a refusal in a worker to be raised with the serial loop's class and
  message, the first one in unit order, and the batch files to be removed;
- a worker that ran out of memory to have its unit run again;
- each worker to build no reform rules, and to make each reform's branch of
  the batch's simulation;
- reform values the cache holds to make no branch;
- the target values stored as sparse rows (tracker task 2.4 · 1) to be
  the serial loop's, and the target frame to hold only the staged columns
  (tracker task 2.4 · 4);
- ``serial``, a machine with no room for one worker, and every caller that
  does not ask for the pool to compile in the build process, as before.
"""

from __future__ import annotations

import gc
import json
import pickle
import shutil
import weakref
from pathlib import Path

import numpy as np
import pytest

from microcosm.build import stage_cost_model, stage_cost_readings
from microcosm.build.stage_cost_model import read_stage_cost_model_document
from microcosm.build.worker_pool import WorkerPoolReport, WorkerPoolSettings
from test_support.microcosm_build.us_batched_target_materialization import (
    _AGGREGATE_PROBE_TARGETS,
    _install_fake_engine,
    _load_builder_module,
    _nested_frame,
)
from test_support.microcosm_build.us_pooled_target_compilation import (
    ENGINE_LOG,
    FAKE_OPTIONS,
    MEMORY_ONCE,
    POOLED_REFORMS,
    POOLED_TARGETS,
    engine_log,
    fake_options,
    install_fake_engine_in_worker,
)
from test_support.microcosm_build.worker_pool_identity import (
    assert_identical_across_worker_counts,
    canonical_result_bytes,
)

VARIABLE = "MICROCOSM_BUILD_ENGINE_WORKERS"
BATCH_SIZE = 1  # five batches of the five fixture households
GIB = 2**30
PLENTY_OF_FREE_MEMORY = 1024 * GIB
#: A stage cost model with no entries: the planner plans these pools with
#: their interim figures, so these tests do not change when a refresh records
#: a pooled build in the packaged model.
UNMEASURED_MODEL = read_stage_cost_model_document(
    {
        "kind": stage_cost_model.MODEL_KIND,
        "schema_version": stage_cost_model.SCHEMA_VERSION,
        "runs_kept": stage_cost_model.RUNS_KEPT,
        "entries": [],
    }
)


@pytest.fixture(scope="module")
def builder():
    return _load_builder_module()


@pytest.fixture(autouse=True)
def _clean_fake_environment(monkeypatch):
    from microcosm.build import worker_pool as worker_pool_module

    for name in (FAKE_OPTIONS, ENGINE_LOG, MEMORY_ONCE, VARIABLE):
        monkeypatch.delenv(name, raising=False)
    # Pools whose settings carry a planned worker peak read this machine's
    # free memory before each unit and worker start (tracker task 2.6 · 3);
    # psutil, which reads it, is not installed here. A reading far above any
    # worker's peak holds nothing.
    monkeypatch.setattr(
        worker_pool_module, "_free_memory_bytes", lambda: PLENTY_OF_FREE_MEMORY
    )


def _pooling(builder, out: Path, setting: str, **overrides):
    overrides.setdefault("model", UNMEASURED_MODEL)
    return builder._TargetCompilationPooling(
        out / builder.US_TARGET_COMPILATION_BATCH_DIRECTORY,
        environment={VARIABLE: setting, **overrides.pop("environment", {})},
        worker_setup=install_fake_engine_in_worker,
        **overrides,
    )


def _compile(
    builder,
    monkeypatch,
    *,
    pooling=None,
    options=None,
    targets=POOLED_TARGETS,
    cache_dir=None,
    batch_size=BATCH_SIZE,
):
    """``_materialize_target_frame_and_rows``'s result: the target frame, the
    target rows, the registry and the compilation record."""
    monkeypatch.setenv(FAKE_OPTIONS, json.dumps(options or {}))
    _install_fake_engine(
        builder, monkeypatch, reform_specs=POOLED_REFORMS, **fake_options()
    )
    cache = (
        {}
        if cache_dir is None
        else {
            "target_materialization_cache_dir": cache_dir,
            "target_materialization_cache_context": {
                "fixture": "pooled",
                # A producer that is not a release build declares no
                # materializer identity, explicitly.
                "target_frame_materializer_identity_sha256": None,
            },
        }
    )
    return builder._materialize_target_frame_and_rows(
        _nested_frame(),
        targets,
        maximum_microsim_batch_size=batch_size,
        target_compilation_workers=pooling,
        **cache,
    )


def _row_contents(target_rows) -> dict[str, object]:
    """The stored rows' names, household IDs and sparse matrix arrays."""
    return {
        "names": target_rows.row_names,
        "household_ids": target_rows.record_ids,
        "values": target_rows.matrix.data,
        "indices": target_rows.matrix.indices,
        "offsets": target_rows.matrix.indptr,
    }


def _outputs(compiled) -> dict[str, object]:
    """What a pooled and a serial compilation must agree on byte for byte."""
    target_frame, target_rows, registry, compilation = compiled
    return {
        "tables": {
            entity: target_frame.table(entity) for entity in target_frame.entities
        },
        "weights": target_frame.weights_for("household").values,
        "rows": _row_contents(target_rows),
        "registry": tuple(spec.name for spec in registry.specs),
        "compilation": {
            key: value
            for key, value in compilation.items()
            if key != "target_compilation_workers"
        },
    }


def _batch_directories(out: Path, builder) -> list[Path]:
    parent = out / builder.US_TARGET_COMPILATION_BATCH_DIRECTORY
    return sorted(parent.iterdir()) if parent.is_dir() else []


def test_pooled_compilation_matches_the_serial_loop_at_one_and_two_workers(
    builder, monkeypatch, tmp_path
) -> None:
    serial = _outputs(_compile(builder, monkeypatch))
    records: dict[int, dict] = {}
    reports: dict[int, list[dict]] = {}

    def run(workers: int):
        out = tmp_path / f"out-{workers}"
        # A directory an attempt that was killed left behind.
        leftover = (
            out
            / builder.US_TARGET_COMPILATION_BATCH_DIRECTORY
            / f"{builder._TARGET_COMPILATION_BATCH_DIRECTORY_PREFIX}killed"
        )
        leftover.mkdir(parents=True)
        (leftover / "batch-00000.pickle").write_bytes(b"left by a killed attempt")
        log = tmp_path / f"log-{workers}"
        log.mkdir()
        monkeypatch.setenv(ENGINE_LOG, str(log))
        reports[workers] = []
        compiled = _compile(
            builder,
            monkeypatch,
            pooling=_pooling(
                builder, out, str(workers), report=reports[workers].append
            ),
        )
        monkeypatch.delenv(ENGINE_LOG)
        records[workers] = compiled[3]["target_compilation_workers"]
        assert records[workers]["plan"]["mode"] == "pooled"
        # The batch files, the leftover's too, are gone. (The test made the
        # parent directory for the leftover, so it stays.)
        assert not leftover.exists()
        assert _batch_directories(out, builder) == []
        if workers == 1:
            # One worker reads variables from the fake engine's shared
            # system and builds no system and no reform rules. It builds one
            # simulation per batch, and makes each reform's branch of it, in
            # the reforms' order.
            (events,) = engine_log(log).values()
            systems = [
                event["reform"] for event in events if event["event"] == "system"
            ]
            assert systems == []
            assert [
                (event["event"], event["households"], event.get("variable"))
                for event in events
                if event["event"] != "system"
            ] == [
                (event, [household], variable)
                for household in (1, 2, 3, 4, 5)
                for event, variable in (
                    ("engine", None),
                    ("branch", "mock_credit"),
                    ("branch", "eitc"),
                )
            ]
            assert all(
                event["reform"] is None
                for event in events
                if event["event"] == "engine"
            )
        return _outputs(compiled)

    pooled = assert_identical_across_worker_counts(run, worker_counts=(1, 2))
    assert canonical_result_bytes(pooled) == canonical_result_bytes(serial)
    assert (
        pooled["compilation"]["target_materialization_batching"]
        == (serial["compilation"]["target_materialization_batching"])
    )
    for workers, record in records.items():
        plan = record["plan"]
        assert plan["mode"] == "pooled"
        assert plan["chosen_by"] == f"{VARIABLE}={workers}"
        assert plan["workers"] == workers
        # One unit per batch.
        assert record["units"] == {"batches": 5}
        pool = record["pool"]
        assert pool["units_completed"] == 5
        assert pool["failed_attempts"] == []
        assert pool["worker_starts"] == workers
        assert pool["max_live_workers"] == workers
        assert pool["workers_stopped_over_cap"] == 0
        # The plan reached telemetry before any unit ran, then the plan, the
        # units and the pool's report once the pool had closed.
        assert reports[workers] == [{"plan": plan}, record]


def test_pooled_compilation_builds_the_serial_loop_s_sparse_rows(
    builder, monkeypatch, tmp_path
) -> None:
    """Every household column written, base batch by base batch and then one
    per JCT reform, is a sparse row, and the rows are the serial loop's byte
    for byte also when the units run in the pool."""
    _, serial_rows, _, _ = _compile(builder, monkeypatch)
    _, pooled_rows, _, compilation = _compile(
        builder,
        monkeypatch,
        pooling=_pooling(builder, tmp_path / "out", "2"),
    )
    assert compilation["target_compilation_workers"]["plan"]["mode"] == "pooled"
    assert serial_rows.matrix.nnz > 0
    assert {reform.measure for reform in POOLED_REFORMS} <= set(serial_rows.row_names)
    assert pooled_rows.row_names == serial_rows.row_names
    np.testing.assert_array_equal(pooled_rows.record_ids, serial_rows.record_ids)
    for part in ("data", "indices", "indptr"):
        serial_part = getattr(serial_rows.matrix, part)
        pooled_part = getattr(pooled_rows.matrix, part)
        assert pooled_part.dtype == serial_part.dtype
        assert pooled_part.tobytes() == serial_part.tobytes()


@pytest.mark.parametrize(
    ("options", "targets", "match"),
    [
        # The engines of household 4's batch compute a population aggregate in
        # the base pass and a baseline-branch reader in the reforms' branches:
        # the base pass's refusal comes first, as in the serial loop.
        (
            {
                "aggregate_reads": {
                    "aggregate_probe": ["medicaid_slcsp_state_denominator"],
                    "income_tax": ["relative_income_change"],
                },
                "aggregate_household": 4,
            },
            (*POOLED_TARGETS, *_AGGREGATE_PROBE_TARGETS),
            r"^Target materialization is not batch-invariant: the engine for "
            r"household batch 4/5 computed medicaid_slcsp_state_denominator@",
        ),
        # Only the reforms' branches read the baseline branch.
        (
            {
                "aggregate_reads": {"income_tax": ["relative_income_change"]},
                "aggregate_household": 3,
                "aggregate_reform_only": True,
            },
            POOLED_TARGETS,
            r"^Target materialization of JCT reform jct_mock_credit: the branch "
            r"of household batch 3/5 computed relative_income_change@",
        ),
        # No batch simulation calculates the first reform's variable: the
        # first batch refuses to branch for it.
        (
            {"income_tax_reads": ["eitc"]},
            POOLED_TARGETS,
            r"^Target materialization of JCT reform jct_mock_credit: the simulation "
            r"of household batch 1/5 has not calculated mock_credit at ",
        ),
    ],
    ids=["first_in_unit_order", "baseline_branch_reader", "unread_variable"],
)
def test_a_refusal_in_a_worker_is_the_serial_loop_s(
    builder, monkeypatch, tmp_path, options, targets, match
) -> None:
    with pytest.raises(Exception, match=match) as serial_refusal:
        _compile(builder, monkeypatch, options=options, targets=targets)
    out = tmp_path / "out"
    with pytest.raises(Exception, match=match) as pooled_refusal:
        _compile(
            builder,
            monkeypatch,
            options=options,
            targets=targets,
            pooling=_pooling(builder, out, "2"),
        )
    assert type(pooled_refusal.value) is type(serial_refusal.value)
    assert str(pooled_refusal.value) == str(serial_refusal.value)
    cause = pooled_refusal.value.__cause__
    assert cause is not None and "in a pool worker" in str(cause)
    assert _batch_directories(out, builder) == []


def test_a_worker_that_ran_out_of_memory_has_its_unit_run_again(
    builder, monkeypatch, tmp_path
) -> None:
    serial = _outputs(_compile(builder, monkeypatch))
    marker = tmp_path / "ran-out-of-memory"
    monkeypatch.setenv(MEMORY_ONCE, json.dumps({"household": 3, "marker": str(marker)}))
    compiled = _compile(builder, monkeypatch, pooling=_pooling(builder, tmp_path, "1"))
    assert marker.exists()
    assert canonical_result_bytes(_outputs(compiled)) == canonical_result_bytes(serial)
    pool = compiled[3]["target_compilation_workers"]["pool"]
    assert len(pool["failed_attempts"]) == 1
    assert "MemoryError" in pool["failed_attempts"][0]["cause"]
    assert pool["worker_starts"] == 2


def test_pooled_compilation_adds_no_target_column_to_the_target_frame(
    builder, monkeypatch, tmp_path
) -> None:
    """In the pool as in the serial loop, target compilation keeps each
    column it computes only as a target row (tracker task 2.4 · 4): the
    target frame's household table holds only the staged columns, and the
    base pass's columns and each reform are rows."""

    staged_columns = tuple(_nested_frame().table("household").columns)
    target_frame, target_rows, _, compilation = _compile(
        builder, monkeypatch, pooling=_pooling(builder, tmp_path / "out", "2")
    )
    # The pool ran the five batches.
    assert compilation["target_compilation_workers"]["units"] == {"batches": 5}
    assert tuple(target_frame.table("household").columns) == staged_columns
    reform_measures = tuple(spec.measure for spec in POOLED_REFORMS)
    assert len(target_rows.row_names) > len(reform_measures)
    assert target_rows.row_names[-len(reform_measures) :] == reform_measures


def test_reform_values_the_cache_holds_make_no_branch(
    builder, monkeypatch, tmp_path
) -> None:
    serial = _outputs(_compile(builder, monkeypatch))
    cache = tmp_path / "cache"
    written = _compile(
        builder, monkeypatch, cache_dir=cache, pooling=_pooling(builder, tmp_path, "1")
    )
    assert written[3]["target_materialization_cache"]["writes"] == 2
    # The serial loop reads what the pool wrote and compiles the same frame.
    from_cache = _outputs(_compile(builder, monkeypatch, cache_dir=cache))
    assert canonical_result_bytes(from_cache["tables"]) == canonical_result_bytes(
        serial["tables"]
    )
    log = tmp_path / "log"
    log.mkdir()
    monkeypatch.setenv(ENGINE_LOG, str(log))
    hits = _compile(
        builder, monkeypatch, cache_dir=cache, pooling=_pooling(builder, tmp_path, "1")
    )
    assert hits[3]["target_materialization_cache"]["hits"] == 2
    record = hits[3]["target_compilation_workers"]
    assert record["units"] == {"batches": 5}
    assert record["pool"]["units_completed"] == 5
    (events,) = engine_log(log).values()
    # The worker reads the fake engine's shared system and builds none.
    assert [event["event"] for event in events] == ["engine"] * 5


def test_serial_compiles_in_the_build_process(builder, monkeypatch, tmp_path) -> None:
    def no_pool(*args, **kwargs):
        raise AssertionError("serial target compilation starts no pool")

    monkeypatch.setattr(builder, "WorkerPool", no_pool)
    serial = _outputs(_compile(builder, monkeypatch))
    reports: list[dict] = []
    compiled = _compile(
        builder,
        monkeypatch,
        pooling=_pooling(builder, tmp_path, "serial", report=reports.append),
    )
    assert canonical_result_bytes(_outputs(compiled)) == canonical_result_bytes(serial)
    record = compiled[3]["target_compilation_workers"]
    assert record["plan"]["mode"] == "serial"
    assert record["units"] is None
    assert record["pool"] is None
    assert reports == [{"plan": record["plan"]}]
    assert _batch_directories(tmp_path, builder) == []


def test_the_build_s_sample_fraction_reaches_compilation_s_plan(
    builder, monkeypatch, tmp_path
) -> None:
    """A sample build plans its compilation from its fraction's cost model
    entry (review round 2); a receipt of the whole base is no sample, as the
    build's resource plan records it."""
    assert builder._planning_sample_fraction(None) == 1.0
    assert builder._planning_sample_fraction({"fraction": 0.05}) == 0.05
    assert builder._planning_sample_fraction({"fraction": 1.0}) == 1.0
    compiled = _compile(
        builder,
        monkeypatch,
        pooling=_pooling(builder, tmp_path, "serial", sample_fraction=0.05),
    )
    plan = compiled[3]["target_compilation_workers"]["plan"]
    assert plan["figures"]["sample_fraction"] == 0.05


def test_compilation_s_plan_sets_aside_one_income_tax_column_per_requested_reform(
    builder, monkeypatch, tmp_path
) -> None:
    """The build process keeps the base household ``income_tax`` and each
    requested JCT reform's until compilation ends, and 1 GiB for the target
    rows (Anthony, 10 December 2026): the plan sets those aside, counted
    from the reforms the targets request."""
    households = 5
    for targets, requested_reforms in (
        (POOLED_TARGETS, 2),
        (
            tuple(
                spec for spec in POOLED_TARGETS if spec.measure != "jct_second_credit"
            ),
            1,
        ),
    ):
        compiled = _compile(
            builder,
            monkeypatch,
            pooling=_pooling(builder, tmp_path, "serial"),
            targets=targets,
        )
        plan = compiled[3]["target_compilation_workers"]["plan"]
        assert plan["parent_at_start"]["reserved_bytes"] == {
            "the base and JCT reform income_tax columns": (1 + requested_reforms)
            * households
            * 8,
            "the target rows": 2**30,
            "results waiting": 2**30,
        }, requested_reforms


def test_no_room_for_a_worker_compiles_in_the_build_process_and_says_why(
    builder, monkeypatch, tmp_path, capsys
) -> None:
    monkeypatch.setattr(
        builder,
        "WorkerPool",
        lambda *args, **kwargs: pytest.fail("no room for a worker starts no pool"),
    )
    compiled = _compile(
        builder,
        monkeypatch,
        pooling=_pooling(
            builder,
            tmp_path,
            "auto",
            total_memory_bytes=2 * 2**30,
            usable_cores=4,
        ),
    )
    plan = compiled[3]["target_compilation_workers"]["plan"]
    assert plan["mode"] == "serial"
    assert plan["chosen_by"] == "planner"
    assert "no room for one pool worker" in plan["reason"]
    assert f"Target compilation runs in this process: {plan['reason']}" in (
        capsys.readouterr().out
    )


def test_a_caller_that_does_not_ask_for_the_pool_compiles_as_before(
    builder, monkeypatch
) -> None:
    monkeypatch.setattr(
        builder,
        "WorkerPool",
        lambda *args, **kwargs: pytest.fail("only a request starts a pool"),
    )
    monkeypatch.setenv(VARIABLE, "4")
    compiled = _compile(builder, monkeypatch)
    assert "target_compilation_workers" not in compiled[3]


def test_the_pool_settings_add_only_the_lock_check_record(
    builder, monkeypatch, tmp_path
) -> None:
    """Workers inherit the build process's environment, thread variables
    included; the pool adds the policyengine-us lock-check record, as
    post-export scoring's does, and replaces a worker only over its cap."""

    import microcosm.build.us_runtime.take_up_contract as take_up_contract

    monkeypatch.setattr(
        take_up_contract,
        "us_engine_abi_lock_check_environment",
        lambda: {"MICROCOSM_FIXTURE_LOCK_CHECK": "passed"},
    )
    seen: list[WorkerPoolSettings] = []
    real_pool = builder.WorkerPool

    def recording_pool(settings, **kwargs):
        seen.append(settings)
        return real_pool(settings, **kwargs)

    monkeypatch.setattr(builder, "WorkerPool", recording_pool)
    _compile(builder, monkeypatch, pooling=_pooling(builder, tmp_path, "2"))
    (settings,) = seen
    assert settings.workers == 2
    assert settings.worker_environment == {"MICROCOSM_FIXTURE_LOCK_CHECK": "passed"}
    assert settings.max_units_per_worker is None
    assert settings.memory_cap_bytes is not None
    # The plan's worker peak, for one-household batches.
    assert settings.planned_worker_peak_bytes == 6 * GIB


def test_a_compilation_held_for_free_memory_gives_the_serial_loop_s_bytes(
    builder, monkeypatch, tmp_path, capsys
) -> None:
    """With less free memory than one worker's planned peak, the pool holds
    new units and worker starts while a unit runs, so one worker compiles
    every unit, one at a time. The outputs are still the serial loop's bytes;
    the pool's record holds the hold's figures, and a line is printed when the
    hold starts and when it ends."""

    from microcosm.build import worker_pool as worker_pool_module

    serial = _outputs(_compile(builder, monkeypatch))
    monkeypatch.setattr(worker_pool_module, "_free_memory_bytes", lambda: 1 * GIB)
    capsys.readouterr()
    compiled = _compile(builder, monkeypatch, pooling=_pooling(builder, tmp_path, "2"))
    printed = capsys.readouterr().out

    assert canonical_result_bytes(_outputs(compiled)) == canonical_result_bytes(serial)
    record = compiled[3]["target_compilation_workers"]
    assert record["plan"]["worker_peak_bytes"] == 6 * GIB
    pool = record["pool"]
    # One unit per batch, each with both JCT reforms.
    assert pool["units_completed"] == 5
    assert pool["worker_starts"] == 1
    assert pool["max_live_workers"] == 1
    assert {
        name: pool.get(name)
        for name in ("holds", "units_sent_while_held", "lowest_free_memory_bytes")
    } == {"holds": 1, "units_sent_while_held": 5, "lowest_free_memory_bytes": GIB}
    assert pool.get("held_seconds", 0) > 0
    # The printed plan also names free memory; these are the hold's lines.
    held_lines = [
        line
        for line in printed.splitlines()
        if line.startswith(
            ("Target compilation holds ", "Target compilation stopped holding ")
        )
    ]
    assert len(held_lines) == 2, printed
    assert held_lines[0] == (
        "Target compilation holds new units and worker starts: 1.00 GiB free "
        "memory, less 0.00 GiB that busy workers may still grow by, is below "
        "one worker's planned peak of 6.00 GiB."
    )
    assert held_lines[1].startswith(
        "Target compilation stopped holding for free memory after "
    )
    assert held_lines[1].endswith(" s: the run ended.")


def test_a_release_compilation_refuses_another_soi_population(
    builder, tmp_path
) -> None:
    """The refusal comes before the worker plan picks the pool or this process."""
    request = builder._target_compilation_pooling(
        tmp_path, telemetry=None, stage="post_export_audit"
    )
    with pytest.raises(ValueError, match="requires SOI filers"):
        builder._materialize_target_frame_and_rows(
            "frame",
            (),
            target_compilation_workers=request,
            soi_population="all-tax-units",
        )


def test_the_build_and_the_export_audit_ask_for_the_pool(
    builder, monkeypatch, tmp_path
) -> None:
    """The build's compilation and its export audit compile through the
    request ``_target_compilation_pooling`` makes for the build's ``--out``;
    every other caller keeps the function's default, no request."""

    calls: list[dict] = []

    def recording_materialize(frame, target_specs, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("recorded")

    monkeypatch.setattr(
        builder, "_materialize_target_frame_and_rows", recording_materialize
    )
    monkeypatch.setattr(builder, "_load_frame", lambda path: "frame")
    request = builder._target_compilation_pooling(
        tmp_path, telemetry=None, stage="post_export_audit"
    )
    with pytest.raises(RuntimeError, match="recorded"):
        builder._assert_export_matches_calibration(
            tmp_path / "candidate.h5",
            None,
            (),
            target_compilation_workers=request,
        )
    # A real frame: on a checkpoint miss the build first makes the target
    # rows' assembler from the frame's household IDs (tracker task 2.4 · 2).
    with pytest.raises(RuntimeError, match="recorded"):
        builder._load_or_materialize_target_frame(
            "frame", (), target_compilation_workers=request
        )
    assert [call["target_compilation_workers"] for call in calls] == [
        request,
        request,
    ]
    assert request.batch_parent == (
        tmp_path / builder.US_TARGET_COMPILATION_BATCH_DIRECTORY
    )
    assert request.environment is builder.os.environ


def test_the_plan_reaches_the_build_s_telemetry_stage(
    builder, tmp_path, capsys
) -> None:
    events: list[tuple] = []

    class Telemetry:
        def stage(self, stage, **details):
            events.append((stage, details))

    request = builder._target_compilation_pooling(
        tmp_path, telemetry=Telemetry(), stage="target_compilation"
    )
    planned = {"plan": {"mode": "pooled", "workers": 3}}
    finished = {**planned, "units": {"base": 5}, "pool": {"units_completed": 5}}
    request.report(planned)
    request.report(finished)
    # The plan before any unit runs, then the plan, the units and the pool's
    # report once the pool has closed, at compilation's stage, which is still
    # the current stage, so the second event is progress within it; the
    # stage cost model's reader reads the pool's report from it.
    assert events == [
        (
            "target_compilation",
            {
                "message": "Planned target compilation's pool workers.",
                "pool_records": {"pooled_target_compilation": planned},
            },
        ),
        (
            "target_compilation",
            {
                "message": "Target compilation's pool finished.",
                "pool_records": {"pooled_target_compilation": finished},
            },
        ),
    ]
    # Under the detail every US pool reports under, by the pooled-stage
    # planner's name for the stage (tracker task 3.1 · 2).
    assert stage_cost_readings.POOL_RECORDS_DETAIL == "pool_records"
    record = planned

    class BrokenTelemetry:
        def stage(self, stage, **details):
            raise OSError("collector down")

    broken = builder._target_compilation_pooling(
        tmp_path, telemetry=BrokenTelemetry(), stage="target_compilation"
    )
    broken.report(record)
    assert "did not reach telemetry: collector down" in capsys.readouterr().out
    assert (
        builder._target_compilation_pooling(tmp_path, telemetry=None, stage="x").report
        is None
    )


def test_a_value_that_is_not_a_setting_stops_the_build_at_its_request(
    builder, tmp_path
) -> None:
    """The build makes its requests as it starts, before it compiles any
    target, so a value that is not a setting stops it there rather than at
    compilation."""

    with pytest.raises(SystemExit, match=VARIABLE):
        builder._TargetCompilationPooling(tmp_path, environment={VARIABLE: "two"})


def test_a_cost_model_that_cannot_be_read_stops_the_build_at_its_request(
    builder, monkeypatch, tmp_path
) -> None:
    """The pooled-stage planner plans target compilation's pools from the packaged stage
    cost model; one that cannot be read stops the build as it makes its
    requests, before its first stage."""
    from microcosm.build.stage_cost_model import StageCostModelError

    def unreadable_model():
        raise StageCostModelError("the packaged stage cost model is not one")

    monkeypatch.setattr(builder, "load_stage_cost_model", unreadable_model)
    with pytest.raises(SystemExit, match="the packaged stage cost model is not one"):
        builder._TargetCompilationPooling(tmp_path, environment={VARIABLE: "auto"})


def test_targets_with_no_jct_reform_run_only_base_units(
    builder, monkeypatch, tmp_path
) -> None:
    targets = tuple(spec for spec in POOLED_TARGETS if spec.family != "jct")
    serial = _outputs(_compile(builder, monkeypatch, targets=targets))
    compiled = _compile(
        builder,
        monkeypatch,
        targets=targets,
        pooling=_pooling(builder, tmp_path, "1"),
    )
    assert canonical_result_bytes(_outputs(compiled)) == canonical_result_bytes(serial)
    record = compiled[3]["target_compilation_workers"]
    assert record["units"] == {"batches": 5}
    assert record["pool"]["units_completed"] == 5


def test_the_build_process_frees_each_result_before_it_takes_the_next(
    builder, monkeypatch, tmp_path
) -> None:
    """The pool takes in finished results while the build process asks it for
    the next one, so the build process frees each unit's result, and every
    array in it, before it asks: the results it holds are then only those the
    pool's window lets wait. A pool that runs the units in this process, and
    hands back a pickled copy of each result as a worker would, records
    which earlier results are still alive each time it is asked."""

    alive_when_asked: list[int] = []
    handed_out: list[weakref.ref] = []

    def watch(result) -> None:
        # A function of its own, so that no name in the pool's loop keeps a
        # part of the result: the batch's base columns and its reforms'
        # income tax.
        handed_out.append(weakref.ref(result))
        for values in result.values:
            handed_out.extend(
                weakref.ref(array)
                for array in values.values()
                if isinstance(array, np.ndarray)
            )

    class InProcessPool:
        def __init__(self, settings, *, unit_function, initializer, initargs, **kwargs):
            self.unit_function = unit_function
            self.initargs = initargs
            self.units_completed = 0

        def __enter__(self):
            return self

        def __exit__(self, *exception):
            return False

        def map(self, units):
            worker_class, *worker_arguments = self.initargs[4:]
            worker = getattr(builder, worker_class)(*worker_arguments)
            for unit in units:
                gc.collect()
                alive_when_asked.append(sum(ref() is not None for ref in handed_out))
                # Pickled and read back, as a worker's result reaches the
                # build process, so the worker keeps no part of it.
                result = pickle.loads(pickle.dumps(self.unit_function(worker, unit)))
                watch(result)
                self.units_completed += 1
                yield result
                del result

        def report(self):
            return WorkerPoolReport(
                worker_starts=1,
                units_completed=self.units_completed,
                failed_attempts=(),
                max_live_workers=1,
                peak_worker_memory_bytes=None,
                workers_stopped_over_cap=0,
            )

    serial = _outputs(_compile(builder, monkeypatch))
    monkeypatch.setattr(builder, "WorkerPool", InProcessPool)
    compiled = _compile(builder, monkeypatch, pooling=_pooling(builder, tmp_path, "1"))
    assert canonical_result_bytes(_outputs(compiled)) == canonical_result_bytes(serial)
    # One unit per batch.
    assert alive_when_asked == [0] * 5


def test_one_batch_of_every_household_matches_the_serial_loop(
    builder, monkeypatch, tmp_path
) -> None:
    """With no batch size, one unit compiles every household (from the base
    frame itself, as the serial loop does), its reforms included."""

    serial = _outputs(_compile(builder, monkeypatch, batch_size=None))
    compiled = _compile(
        builder,
        monkeypatch,
        batch_size=None,
        pooling=_pooling(builder, tmp_path, "2"),
    )
    assert canonical_result_bytes(_outputs(compiled)) == canonical_result_bytes(serial)
    record = compiled[3]["target_compilation_workers"]
    assert record["units"] == {"batches": 1}
    assert record["pool"]["units_completed"] == 1
    # The compilation made the parent directory for its batch files, and
    # removed it with them.
    assert not (tmp_path / builder.US_TARGET_COMPILATION_BATCH_DIRECTORY).exists()


def test_the_cache_record_is_the_serial_loop_s_entry_by_entry(
    builder, monkeypatch, tmp_path
) -> None:
    """With the cache on, the compilation record, the cache's counts and
    entries included, is the serial loop's when every reform is written, when
    every reform is read, and when one is read and the other written."""

    cache = tmp_path / "cache"

    def three_runs(pooling) -> list[dict[str, object]]:
        runs = [
            _outputs(_compile(builder, monkeypatch, cache_dir=cache, pooling=pooling))
        ]
        runs.append(
            _outputs(_compile(builder, monkeypatch, cache_dir=cache, pooling=pooling))
        )
        first_entry = runs[-1]["compilation"]["target_materialization_cache"][
            "entries"
        ][0]
        assert first_entry["status"] == "hit"
        Path(first_entry["path"]).unlink()
        runs.append(
            _outputs(_compile(builder, monkeypatch, cache_dir=cache, pooling=pooling))
        )
        return runs

    serial_runs = three_runs(None)
    shutil.rmtree(cache)
    pooled_runs = three_runs(_pooling(builder, tmp_path, "2"))
    statuses = [
        [
            entry["status"]
            for entry in run["compilation"]["target_materialization_cache"]["entries"]
        ]
        for run in serial_runs
    ]
    assert statuses == [
        ["miss_written", "miss_written"],
        ["hit", "hit"],
        ["miss_written", "hit"],
    ]
    for serial, pooled in zip(serial_runs, pooled_runs, strict=True):
        assert canonical_result_bytes(pooled) == canonical_result_bytes(serial)
