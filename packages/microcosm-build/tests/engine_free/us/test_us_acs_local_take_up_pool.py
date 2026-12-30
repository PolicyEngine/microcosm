"""The take-up steps' engine runs, in the step's process and in the shared
worker pool (tracker tasks 2.5 · 2, 3.1 · 5 and 3.1 · 7): the SSI and
Medicaid step's, the ACA step's, and the SNAP step's (microcosm#1712 part B).

Before materialize's chunks, ``_with_local_ssi_medicaid_take_up``
(``tools/build_us_acs_local_release.py``) runs policyengine-us four times:
``uncapped_ssi`` and ``is_medicaid_eligible`` over the donor households, then
over the ACS households. ``_with_local_aca_take_up`` runs the ACA source
inputs twice and ``_with_local_snap_take_up`` the SNAP month share twice, with
a value per SPM unit, over the same two groups of households. The three steps
run their eight engine runs in one context (``_TakeUpEngineRuns``), each step
handing it its frame (``with_frame``).

Since tracker task 3.1 · 7 the steps' first run reads the staging H5 once and
writes two sets of household batch files
(:class:`~microcosm.build.us_runtime.household_batch_files.HouseholdBatchFiles`),
each in a directory of its own: one for the households of its person mask and
one for the other households, each batch holding every column the staging H5
stores, with the frame's cells for the frame's columns. All eight runs read
the set of their mask, and leaving the context removes both sets. Each run's
units carry, in each batch's row order, the take-up columns the steps assign
as the frame the step handed the run holds them, so a later run reads what an
earlier step assigned, not the cells the files hold. With materialize's
worker plan a run's batches run in the national release tool's pooled runner
(``_run_input_batches_in_pool``), in pool workers of the local-area tool's
``_StagingBatchWorker``, which runs the national input runs' worker
(``_InputRunWorker``) over the files; without a plan, or when the plan keeps
the run in the step's process, the same worker runs each batch there, one at
a time. These tests cover:

- that the shared pooled-stage planner plans each run
  (:data:`microcosm.build.pool_planner.LOCAL_AREA_STAGES`, tracker task
  3.1 · 2), and that a run of one batch, or with no room for one worker,
  runs in the step's process;
- the assignment file's bytes, its digest and the take-up columns of a pooled
  step against a serial step, at one, two and three workers;
- that each run's batches run in the national runner and the local-area
  tool's workers, and that each run's units carry the take-up columns as the
  step handed them;
- that the first run writes both batch file sets, which every later run
  reads and leaving the context removes, also with a serial setting, and that
  the Medicaid run over the ACS households sees the SSI take-up the step
  assigned;
- that each worker runs only its own batches, and the step's process none;
- the run records, a failing batch, a refused batch and a batch file write
  that fails;
- that new batches and worker starts wait for free memory, and a run held
  for it still gives the serial step's assignment;
- that the context refuses a call after its step, a person mask neither set
  holds and a frame whose persons are not the first run's;
- that the national release tool's batch loops compute each batch with the
  per-batch functions the workers run;
- the SNAP take-up step's runs (``_with_local_snap_take_up``, microcosm#1712
  part B), whose values are placed by SPM unit;
- the three steps' eight runs in one context: pooled against serial, in the
  national runner, all reading the two batch file sets the first run wrote,
  the ACA and SNAP runs with the SSI take-up the first step assigned, and an
  ACA run's table and a SNAP run's values equal to the national release
  tool's runs of the same pass.

Each test writes the frame its steps are given as the staging H5 the context
reads (``write_staging_file``). Stand-ins
(:mod:`test_support.microcosm_build.us_pool_stand_ins`) replace the
per-batch functions in each worker and in this process, so no test here needs
policyengine-us. Their values come from a digest of each batch they are
handed, so a pooled step gives the serial step's assignment only when each
worker is handed the batch the serial step hands its own per-batch function.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build import stage_cost_model
from microcosm.build.stage_cost_model import read_stage_cost_model_document
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.household_batch_files import HouseholdBatchFiles
from microcosm.build.us_runtime.input_run_pool import SNAP_ELIGIBILITY_RUN
from microcosm.build.us_runtime.take_up_engine_view import take_up_engine_view
from microcosm.build.us_runtime.target_compilation_pool import (
    run_release_tool_unit,
    start_release_tool_worker,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_acs_local_release_tool import (
    no_formula_outputs_or_reviewed_nulls,
    open_local_check_run,
    write_staging_file,
)
from test_support.microcosm_build.us_acs_local_reviewed_nulls import load_tool_module
from test_support.microcosm_build.us_pool_stand_ins import (
    CALL_LOG,
    FAIL_ON_HOUSEHOLD,
    REFUSE_ON_HOUSEHOLD,
    call_log,
    install_stand_ins,
    install_stand_ins_in_worker,
)
from test_support.microcosm_build.worker_pool_identity import (
    assert_identical_across_worker_counts,
    canonical_result_bytes,
)

_GIB = 2**30
_PLENTY_OF_FREE_MEMORY = 1024 * _GIB
#: The setting the materialize stage's pools read (``workers_setting`` of
#: ``pool_planner.LOCAL_AREA_STAGES``).
SETTING = "MICROCOSM_LOCAL_MATERIALIZE_WORKERS"
#: A cost model with no entry for the take-up runs: the planner plans each
#: with its interim figures, so these tests do not change when a refresh
#: records a pooled local-area build in the packaged model.
EMPTY_MODEL = read_stage_cost_model_document(
    {
        "kind": stage_cost_model.MODEL_KIND,
        "schema_version": stage_cost_model.SCHEMA_VERSION,
        "runs_kept": stage_cost_model.RUNS_KEPT,
        "entries": [],
    }
)
_SSI = "takes_up_ssi_if_eligible"
_MEDICAID = "takes_up_medicaid_if_eligible"
#: The SSI and Medicaid step's runs, in the order it runs them, and each
#: run's records (``engine_runs``) name: the national input run of its pass.
_SSI_MEDICAID_RUNS = [
    "december_ssi_amounts",
    "medicaid_eligibility",
    "december_ssi_amounts",
    "medicaid_eligibility",
]


@pytest.fixture(autouse=True)
def _plenty_of_free_memory(monkeypatch):
    """A pooled run reads this machine's free memory when its pool is made
    and before each batch and worker start, once its settings carry a planned
    worker peak (tracker task 2.6 · 3); psutil, which reads it, is not
    installed where the engine-free tests run. A reading far above any
    worker's peak holds nothing back."""

    from microcosm.build import worker_pool as worker_pool_module

    monkeypatch.setattr(
        worker_pool_module, "_free_memory_bytes", lambda: _PLENTY_OF_FREE_MEMORY
    )


def test_a_run_s_pool_hands_on_the_lock_check_and_a_worker_s_planned_peak(
    monkeypatch,
) -> None:
    """A run's pool starts no more workers than its batches, each worker is
    handed this process's policyengine-us lock-check record and replaced
    after two batches, and new batches and worker starts wait while free
    memory, less what busy workers may still grow by, is below one worker's
    planned peak, as in the build's other pools (tracker task 2.6 · 3)."""
    import microcosm.build.us_runtime.take_up_contract as take_up_contract

    monkeypatch.setattr(
        take_up_contract,
        "us_engine_abi_lock_check_environment",
        lambda: {"MICROCOSM_TEST_LOCK_CHECK": "checked"},
    )
    module = load_tool_module()
    planning = module._LocalPoolPlanning(
        {}, model=EMPTY_MODEL, total_memory_bytes=128 * _GIB, usable_cores=18
    )
    plan = planning.plan("december_ssi_amounts", units=9, maximum_batch_size=40_000)
    settings = module._local_pool_settings(plan, units=9)
    assert settings.workers == plan.workers
    assert settings.memory_cap_bytes == plan.memory_cap_bytes
    assert settings.max_units_per_worker == 2
    assert settings.planned_worker_peak_bytes == 16 * _GIB
    assert settings.worker_environment == {"MICROCOSM_TEST_LOCK_CHECK": "checked"}
    assert module._local_pool_settings(plan, units=2).workers == min(2, plan.workers)


def test_a_mask_with_no_persons_plans_no_pool(monkeypatch, tmp_path) -> None:
    """A run with no households plans no pool (review round 1 of tracker
    task 3.1 · 2). Since tracker task 3.1 · 5 each run builds its view from
    the step's mask, and a mask with no persons makes no view
    (``Frame.select`` refuses an empty selection), so the run stops before
    it reads the staging H5, writes a batch file, computes a batch, sends a
    plan to ``report_pool`` or records a run."""
    module = load_tool_module()
    import build_us_fiscal_refresh_release as release

    batch_calls: list[int] = []

    def per_batch(batch_frame, **options):
        batch_calls.append(batch_frame.n("household"))
        return batch_frame.table("person")["person_id"].to_numpy(), np.zeros(0)

    monkeypatch.setattr(release, "_december_ssi_batch", per_batch)
    reports: list[str] = []
    frame = _batch_loop_frame()
    batch_parent = tmp_path / "batches"
    # A staging H5 that does not exist, under a digest no file has: reading
    # it would stop the run with another error.
    with (
        module._TakeUpEngineRuns(
            staging_h5=tmp_path / "unread-staging.h5",
            staging_sha256="0" * 64,
            summary_path=tmp_path / "staging.summary.json",
            hh_chunk=_HH_CHUNK,
            workers=_planning(module, "2"),
            batch_parent=batch_parent,
            report_pool=lambda stage_name, record: reports.append(stage_name),
        ) as engine,
        engine.with_frame(frame) as runs,
    ):
        with pytest.raises(ValueError, match="empty bundle"):
            runs.values("december_ssi_amounts")(
                np.zeros(frame.n("person"), dtype=bool), {}
            )
    assert batch_calls == []
    assert reports == []
    assert runs.records == []
    assert not batch_parent.exists()


# ---------------------------------------------------------------------------
# A pooled step against a serial step
# ---------------------------------------------------------------------------

#: Households per engine run: the 200 donor households in two batches, the
#: 600 ACS households in six. A run of one batch runs in the step's process
#: (tracker task 3.1 · 2), so each view has more than one.
_HH_CHUNK = 100
_DONOR_HOUSEHOLDS, _ACS_HOUSEHOLDS = 200, 600
#: The national input run each variable's batches run as, which is also the
#: planner stage that plans the run, and how the national runner names it in
#: its lines.
_RUNS = {
    "uncapped_ssi": "december_ssi_amounts",
    "is_medicaid_eligible": "medicaid_eligibility",
}
#: The engine variable each stand-in run computes, by the run's name.
_VARIABLE_OF_RUN = {run: variable for variable, run in _RUNS.items()}
_RUN_LABELS = {
    "december_ssi_amounts": "December SSI",
    "medicaid_eligibility": "Medicaid eligibility",
    "aca_source_inputs": "ACA source-input",
}
#: The start of the name of each batch file set's directory.
_BATCH_DIRECTORY_PREFIX = "take_up_batches"


class _RecordedNationalRunner:
    """Records what a step hands the national release tool's pooled runner,
    and the settings and options each of its pools is started with, and runs
    them."""

    def __init__(self, release, monkeypatch) -> None:
        self.runs: list[tuple] = []
        self.pools: list[dict] = []
        own_runner = release._run_input_batches_in_pool
        own_pool = release.WorkerPool

        def recorded_runner(files, units, place, **options):
            self.runs.append(
                (options["run"], len(files), [unit.columns for unit in units])
            )
            return own_runner(files, units, place, **options)

        def recorded_pool(settings, **options):
            self.pools.append({"settings": settings, **options})
            return own_pool(settings, **options)

        monkeypatch.setattr(release, "_run_input_batches_in_pool", recorded_runner)
        monkeypatch.setattr(release, "WorkerPool", recorded_pool)


def _take_up_fixtures():
    """The take-up step's own test frames and targets."""

    spec = importlib.util.spec_from_file_location(
        "acs_local_ssi_medicaid_take_up_fixtures",
        Path(__file__).with_name("test_us_acs_local_ssi_medicaid_take_up.py"),
    )
    fixtures = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(fixtures)
    return fixtures


def _planning(module, value: str | None = None, *, memory_gib: int = 64):
    """The materialize stage's request to plan each pool when it starts, on
    a machine of ``memory_gib`` and 8 cores."""
    return module._LocalPoolPlanning(
        {} if value is None else {SETTING: value},
        model=EMPTY_MODEL,
        total_memory_bytes=memory_gib * _GIB,
        usable_cores=8,
    )


class _TakeUpRuns:
    """The SSI and Medicaid step on the stand-in engine, serial or pooled,
    over the step's own test frame, which is written once as the staging H5
    the step's engine runs read."""

    def __init__(self, monkeypatch, tmp_path) -> None:
        self.module = load_tool_module()
        import build_us_fiscal_refresh_release as release

        self.release = release
        self.monkeypatch = monkeypatch
        self.tmp_path = tmp_path
        self.fixtures = _take_up_fixtures()
        frame = self.frame()
        ssi, medicaid = self.fixtures._targets(frame)
        # The fixture's counts come from its stub columns, which the stand-ins
        # do not read, so each SSI band is set far above any capacity: every
        # candidate takes SSI up and the band's delivery check holds whatever
        # the stand-ins return. The other ACS persons still draw.
        ssi = dict.fromkeys(ssi, 1.0e12)
        self.targets = {
            "ssi_band_targets": ssi,
            "medicaid_state_targets": medicaid,
            "medicaid_substitutions": [],
        }
        # The step's own tests' preparation: no formula-owned column, no
        # reviewed null to fill.
        no_formula_outputs_or_reviewed_nulls(self.module, monkeypatch)
        # This process's per-batch functions, which a run in this process
        # calls.
        install_stand_ins(release, monkeypatch)
        self.staging_h5 = tmp_path / "staging.h5"
        self.staging_sha256 = write_staging_file(self.staging_h5, frame)

    def frame(self) -> Frame:
        return self.fixtures._frame(
            n_donor=_DONOR_HOUSEHOLDS, n_acs_households=_ACS_HOUSEHOLDS
        )

    def engine(
        self,
        *,
        batch_parent: Path,
        workers=None,
        hh_chunk: int = _HH_CHUNK,
        engine_version: str | None = None,
        report_pool=None,
    ):
        """The take-up steps' context over the staging H5, with its batch
        directories in ``batch_parent``."""

        return self.module._TakeUpEngineRuns(
            staging_h5=self.staging_h5,
            staging_sha256=self.staging_sha256,
            summary_path=self.tmp_path / "staging.summary.json",
            hh_chunk=hh_chunk,
            batch_parent=batch_parent,
            workers=workers,
            worker_setup=install_stand_ins_in_worker,
            engine_version=engine_version,
            report_pool=report_pool,
        )

    def run(
        self,
        *,
        label: str,
        workers=None,
        batch_parent=None,
        hh_chunk: int = _HH_CHUNK,
        report_pool=None,
    ):
        """The step in a context of its own, with each process's stand-in
        calls, each with the engine variable it computed. The context's batch
        directories go in ``batch_parent``, by default ``batches-<label>``;
        when the context made that parent, leaving the context removes it."""

        if batch_parent is None:
            batch_parent = self.tmp_path / f"batches-{label}"
        parent_existed = batch_parent.exists()
        log_directory = self.tmp_path / f"engine-log-{label}"
        log_directory.mkdir()
        self.monkeypatch.setenv(CALL_LOG, str(log_directory))
        # Materialize opens the check run the step's signal check goes
        # through (microcosm#2172); each run here opens its own.
        with (
            open_local_check_run(self.module, self.tmp_path / f"gates-{label}"),
            self.engine(
                batch_parent=batch_parent,
                workers=workers,
                hh_chunk=hh_chunk,
                report_pool=report_pool,
            ) as engine,
        ):
            result, receipt = self.module._with_local_ssi_medicaid_take_up(
                self.frame(), seed=5, targets=self.targets, engine=engine
            )
        if not parent_existed:
            assert not batch_parent.exists(), label
        engines = call_log(log_directory)
        for events in engines.values():
            for event in events:
                event["variable"] = _VARIABLE_OF_RUN[event["run"]]
                event["ssi_dtype"] = event["dtypes"].get(f"person.{_SSI}")
        return result, receipt, engines

    def pooled(
        self,
        workers: int,
        *,
        label: str,
        hh_chunk: int = _HH_CHUNK,
        report_pool=None,
    ):
        """The step with ``workers`` pool workers requested; its batch
        directories go in ``batches-<label>``."""

        return self.run(
            label=label,
            workers=_planning(self.module, str(workers)),
            hh_chunk=hh_chunk,
            report_pool=report_pool,
        )

    def outputs(self, result, receipt, *, label: str) -> dict:
        """What the step hands on, without run metadata: the assignment file's
        bytes, its digest and the take-up columns."""

        path = self.tmp_path / f"assignment-{label}.npz"
        self.module._write_ssi_medicaid_take_up(result, path)
        person = result.table("person")
        return {
            "assignment_file": path.read_bytes(),
            "assigned_sha256": receipt["assigned_sha256"],
            "take_up": person[
                ["person_id", *self.module.ACS_LOCAL_SSI_MEDICAID_TAKE_UP_COLUMNS]
            ],
        }


def test_pooled_runs_give_the_serial_assignment_at_any_worker_count(
    monkeypatch, tmp_path
) -> None:
    """One, two and three workers give the serial step's assignment file, byte
    for byte, its digest and the take-up columns; no engine ran in this
    process."""

    runs = _TakeUpRuns(monkeypatch, tmp_path)
    serial_result, serial_receipt, serial_engines = runs.run(label="serial")
    assert set(serial_engines) == {os.getpid()}
    serial = runs.outputs(serial_result, serial_receipt, label="serial")

    def run(workers: int) -> dict:
        result, receipt, engines = runs.pooled(workers, label=str(workers))
        assert os.getpid() not in engines, workers
        return runs.outputs(result, receipt, label=f"pooled-{workers}")

    pooled = assert_identical_across_worker_counts(run, worker_counts=(1, 2, 3))
    assert canonical_result_bytes(pooled) == canonical_result_bytes(serial)


def test_views_that_fit_in_one_batch_run_in_this_process(monkeypatch, tmp_path) -> None:
    """With ``--hh-chunk`` above each view's households each batch file set
    is one batch, and the shared planner runs a run of one batch in this
    process (tracker task 3.1 · 2): no worker starts, the plan says why, and
    the assignment is the serial step's."""
    runs = _TakeUpRuns(monkeypatch, tmp_path)
    serial_result, serial_receipt, _ = runs.run(label="serial", hh_chunk=1_000)
    serial = runs.outputs(serial_result, serial_receipt, label="serial")
    result, receipt, engines = runs.pooled(2, label="two", hh_chunk=1_000)
    assert set(engines) == {os.getpid()}
    engine_runs = receipt["engine_prepass"].get("engine_runs")
    assert engine_runs is not None
    for entry in engine_runs:
        plan = entry["plan"]
        assert plan["mode"] == "serial"
        assert plan["units"] == 1
        assert "it has one household batch" in plan["reason"]
        assert entry["batches"] == 1
        assert "pool" not in entry
    pooled = runs.outputs(result, receipt, label="pooled")
    assert canonical_result_bytes(pooled) == canonical_result_bytes(serial)


def test_each_run_is_planned_by_the_shared_planner_when_it_starts(
    monkeypatch, tmp_path
) -> None:
    """Each engine run's plan is the pooled-stage planner's local-area stage
    of its pass, with 1 GiB reserved for the run's results beside this
    process's footprint, one unit per batch, its largest batch's
    households, the stage's interim worker figure, the setting the
    materialize stage reads, and the run's sample fraction. (When the
    footprint is read is not checked here.)"""
    runs = _TakeUpRuns(monkeypatch, tmp_path)
    _result, receipt, _engines = runs.pooled(2, label="two")
    engine_runs = receipt["engine_prepass"]["engine_runs"]
    assert [entry["run"] for entry in engine_runs] == _SSI_MEDICAID_RUNS
    for entry in engine_runs:
        plan = entry["plan"]
        assert plan["stage"] == entry["run"]
        assert plan["mode"] == "pooled"
        assert plan["chosen_by"] == f"{SETTING}=2"
        assert plan["workers"] == 2
        assert plan["units"] == entry["batches"]
        assert plan["maximum_batch_size"] == _HH_CHUNK
        assert plan["worker_peak_bytes"] == 6 * _GIB
        assert plan["max_units_per_worker"] == 2
        assert plan["parent_at_start"]["reserved_bytes"] == {"its results": _GIB}
        assert plan["figures"]["sample_fraction"] == 1.0


def test_no_room_for_one_worker_runs_the_take_up_runs_in_this_process(
    monkeypatch, tmp_path
) -> None:
    """A 4 GiB machine's 3 GiB budget has no room for a 6 GiB worker beside
    this process and the run's results, so each run computes its batches in
    this process, as before the pool, and the plan says why."""
    runs = _TakeUpRuns(monkeypatch, tmp_path)
    batch_parent = tmp_path / "batches-small"
    result, receipt, engines = runs.run(
        label="small",
        workers=_planning(runs.module, memory_gib=4),
        batch_parent=batch_parent,
    )
    assert set(engines) == {os.getpid()}
    assert not batch_parent.exists()
    for entry in receipt["engine_prepass"]["engine_runs"]:
        assert entry["plan"]["mode"] == "serial"
        assert entry["plan"]["chosen_by"] == "planner"
        assert "no room for one pool worker of 6.00 GiB" in entry["plan"]["reason"]
    serial_result, serial_receipt, _ = runs.run(label="serial")
    assert canonical_result_bytes(
        runs.outputs(result, receipt, label="small")
    ) == canonical_result_bytes(
        runs.outputs(serial_result, serial_receipt, label="none")
    )


def test_the_first_run_writes_both_batch_file_sets_and_each_worker_runs_its_own(
    monkeypatch, tmp_path
) -> None:
    """The step's first run, the December SSI run over the donor households,
    writes the donor households' batch files and then the ACS households',
    once each, each set in a directory of its own in the context's parent;
    the other three runs read them. Each worker runs whole batches of one
    set, and every batch of every run runs once, in a worker."""

    runs = _TakeUpRuns(monkeypatch, tmp_path)
    writes: list[tuple[Path, int]] = []
    own_init = HouseholdBatchFiles.__init__

    def counted_init(self, directory, batches, **options):
        own_init(self, directory, batches, **options)
        writes.append((Path(directory), len(self)))

    monkeypatch.setattr(HouseholdBatchFiles, "__init__", counted_init)
    _result, receipt, engines = runs.pooled(3, label="three")

    assert [count for _directory, count in writes] == [
        _DONOR_HOUSEHOLDS // _HH_CHUNK,
        _ACS_HOUSEHOLDS // _HH_CHUNK,
    ]
    assert [
        entry["batch_files"] for entry in receipt["engine_prepass"]["engine_runs"]
    ] == ["written", "reused", "reused", "reused"]
    # Each set's files are in a directory of their own in the context's
    # parent.
    batch_parent = tmp_path / "batches-three"
    assert len({directory for directory, _count in writes}) == 2
    for directory, _count in writes:
        assert directory.parent == batch_parent
        assert directory.name.startswith(_BATCH_DIRECTORY_PREFIX)
    assert os.getpid() not in engines
    frame = runs.frame()
    household_ids = frame.table("household")["household_id"].to_numpy()
    donor = household_ids[:_DONOR_HOUSEHOLDS]
    acs = household_ids[_DONOR_HOUSEHOLDS:]
    expected = Counter()
    for view in (donor, acs):
        batches = len(view) // _HH_CHUNK
        for variable in ("uncapped_ssi", "is_medicaid_eligible"):
            for batch in range(batches):
                households = view[batch * _HH_CHUNK : (batch + 1) * _HH_CHUNK]
                expected[
                    (
                        variable,
                        batch + 1,
                        batches,
                        tuple(int(value) for value in households),
                    )
                ] += 1
    ran = Counter(
        (
            event["variable"],
            event["batch"],
            event["batches"],
            tuple(event["households"]),
        )
        for events in engines.values()
        for event in events
    )
    assert ran == expected
    # A worker is replaced after two batches.
    assert max(len(events) for events in engines.values()) <= 2


def test_each_run_s_batches_run_in_the_national_runner_and_its_workers(
    monkeypatch, tmp_path
) -> None:
    """Each run hands its batch file set and its units to the national
    release tool's pooled runner, named as the national run of its variable.
    The pool's workers are the local-area tool's ``_StagingBatchWorker``,
    built by the shared worker loader, which calls the stand-in setup in
    each worker; each runs the national input runs' worker
    (``_InputRunWorker``) over the files. Every run's units carry, in the
    batch's person order, the SSI and Medicaid take-up columns as the frame
    the step handed the run holds them (tracker task 3.1 · 7): the donor
    households' stored flags for the donor runs; for the ACS SSI run every
    cell read as True, as the step hands a missing cell; and for the ACS
    Medicaid run the SSI take-up the step assigned, with the Medicaid
    take-up read as True. Each pool is started with its run's planned limits
    and this process's policyengine-us lock-check record."""

    import microcosm.build.us_runtime.take_up_contract as take_up_contract

    lock_check = {"MICROCOSM_TEST_LOCK_CHECK": "checked"}
    monkeypatch.setattr(
        take_up_contract, "us_engine_abi_lock_check_environment", lambda: lock_check
    )
    runs = _TakeUpRuns(monkeypatch, tmp_path)
    release = runs.release
    recorded = _RecordedNationalRunner(release, monkeypatch)
    result, receipt, _engines = runs.pooled(2, label="two")
    handed, pools = recorded.runs, recorded.pools

    variables = ["uncapped_ssi", "is_medicaid_eligible"] * 2
    assert [run for run, _batches, _columns in handed] == [
        _RUNS[variable] for variable in variables
    ]
    assert [batches for _run, batches, _columns in handed] == [2, 2, 6, 6]
    for options in pools:
        initargs = options["initargs"]
        assert options["initializer"] is start_release_tool_worker
        assert options["unit_function"] is run_release_tool_unit
        assert initargs[0] == runs.module.__name__
        assert initargs[3] is None
        assert initargs[4] == "_StagingBatchWorker"
        assert initargs[8] is install_stand_ins_in_worker
    assert [options["initargs"][6] for options in pools] == [
        _RUNS[variable] for variable in variables
    ]
    for options, entry in zip(
        pools, receipt["engine_prepass"]["engine_runs"], strict=True
    ):
        settings, plan = options["settings"], entry["plan"]
        assert settings.workers == plan["workers"] == 2
        assert settings.memory_cap_bytes == plan["memory_cap_bytes"] > 0
        assert settings.max_units_per_worker == plan["max_units_per_worker"] == 2
        assert settings.planned_worker_peak_bytes == plan["worker_peak_bytes"]
        assert settings.worker_environment == lock_check

    person = result.table("person")
    household_persons = person.groupby("person_household_id")["person_id"].apply(list)
    take_up_of_person = {
        column: dict(
            zip(
                person["person_id"].to_numpy().tolist(),
                [bool(value) for value in person[column]],
                strict=True,
            )
        )
        for column in (_SSI, _MEDICAID)
    }
    household_ids = runs.frame().table("household")["household_id"].to_numpy()
    views = (
        household_ids[:_DONOR_HOUSEHOLDS],
        household_ids[_DONOR_HOUSEHOLDS:],
    )
    # The columns each run's units carry as True for every person, in run
    # order; the others carry the step's result: the donor households'
    # stored flags, and the ACS households' SSI take-up the step assigned.
    read_as_true = [set(), set(), {_SSI, _MEDICAID}, {_MEDICAID}]
    for position, (_run, _batches, columns) in enumerate(handed):
        view = views[position // 2]
        for batch, cells in enumerate(columns):
            assert list(cells) == ["person"], (position, batch)
            assert list(cells["person"]) == [_SSI, _MEDICAID], (position, batch)
            households = view[batch * _HH_CHUNK : (batch + 1) * _HH_CHUNK]
            persons = [
                person_id
                for household in households
                for person_id in household_persons[household]
            ]
            for column in (_SSI, _MEDICAID):
                expected = [
                    True
                    if column in read_as_true[position]
                    else take_up_of_person[column][person_id]
                    for person_id in persons
                ]
                assert [bool(value) for value in cells["person"][column]] == expected, (
                    position,
                    batch,
                    column,
                )


@pytest.mark.parametrize("setting", ["serial", "2"])
def test_a_take_up_worker_made_on_another_engine_computes_nothing(
    setting, monkeypatch, tmp_path
) -> None:
    """A worker compares the policyengine-us version materialize started on
    with the one installed when the worker is made, in a pool's process or in
    this one, and refuses another before its first batch, naming both."""

    runs = _TakeUpRuns(monkeypatch, tmp_path)
    log_directory = tmp_path / "engine-log"
    log_directory.mkdir()
    monkeypatch.setenv(CALL_LOG, str(log_directory))
    installed = runs.module._installed_engine_version()
    with (
        runs.engine(
            batch_parent=tmp_path / "batches",
            workers=_planning(runs.module, setting),
            engine_version="0.0.1",
        ) as engine,
        pytest.raises(
            RuntimeError, match=f"changed from 0.0.1 to {installed} while this"
        ),
    ):
        runs.module._with_local_ssi_medicaid_take_up(
            runs.frame(), seed=5, targets=runs.targets, engine=engine
        )
    assert call_log(log_directory) == {}


@pytest.mark.parametrize("method", ["run", "compute"])
def test_a_take_up_worker_refuses_a_batch_computed_on_another_engine(
    method, monkeypatch
) -> None:
    """A pool's worker is made before its process loads the engine, so one
    that another version answered is refused after its batch, though the
    version the stage started on is the one installed at both checks. A pool
    calls ``run``, and a run in this process ``compute``."""

    module = load_tool_module()
    import build_us_fiscal_refresh_release as release

    class _LoadsAnotherEngine:
        def __init__(self, *_arguments, **_options) -> None:
            pass

        def run(self, _unit) -> None:
            engine = SimpleNamespace(__version__="0.0.2")
            monkeypatch.setitem(sys.modules, "policyengine_us", engine)

        compute = run

    monkeypatch.setattr(release, "_InputRunWorker", _LoadsAnotherEngine)
    installed = module._installed_engine_version()
    worker = module._StagingBatchWorker(
        (), "december_ssi_amounts", {}, None, {}, None, installed
    )
    with pytest.raises(RuntimeError, match=f"changed from {installed} to 0.0.2 while"):
        getattr(worker, method)(None)


def test_the_acs_medicaid_run_sees_the_ssi_take_up_the_step_assigned(
    monkeypatch, tmp_path
) -> None:
    """Its batches are the ACS households' batch files the step's first run
    wrote; each of its units carries the batch's SSI take-up as the step
    assigned it, which the worker sets on the batch, with the dtype a serial
    step's batch has. The ACS SSI run's units carry every SSI cell as True,
    as the step hands a missing cell."""

    runs = _TakeUpRuns(monkeypatch, tmp_path)
    _serial_result, _serial_receipt, serial_engines = runs.run(label="serial")
    acs_households = {
        int(household)
        for household in runs.frame()
        .table("household")["household_id"]
        .to_numpy()[_DONOR_HOUSEHOLDS:]
    }
    serial_dtypes = {
        event["variable"]: event["ssi_dtype"]
        for event in serial_engines[os.getpid()]
        if event["households"][0] in acs_households
    }
    assert set(serial_dtypes) == {"uncapped_ssi", "is_medicaid_eligible"}
    result, _receipt, engines = runs.pooled(2, label="two")
    person = result.table("person")
    assigned = dict(
        zip(
            person["person_id"].to_numpy().tolist(),
            [bool(value) for value in person[_SSI]],
            strict=True,
        )
    )
    household_persons = person.groupby("person_household_id")["person_id"].apply(list)
    acs_runs = {"uncapped_ssi": [], "is_medicaid_eligible": []}
    for events in engines.values():
        for event in events:
            if event["households"][0] in acs_households:
                acs_runs[event["variable"]].append(event)
    assert len(acs_runs["is_medicaid_eligible"]) == _ACS_HOUSEHOLDS // _HH_CHUNK
    for variable, events in acs_runs.items():
        assert {event["ssi_dtype"] for event in events} == {serial_dtypes[variable]}
    for event in acs_runs["uncapped_ssi"]:
        assert all(event["ssi_take_up"]), event["batch"]
    saw_false = False
    for event in acs_runs["is_medicaid_eligible"]:
        persons = [
            person_id
            for household in event["households"]
            for person_id in household_persons[household]
        ]
        assert event["ssi_take_up"] == [assigned[person_id] for person_id in persons]
        saw_false = saw_false or not all(event["ssi_take_up"])
    assert saw_false


def test_the_receipt_records_each_runs_plan_batches_and_pool(
    monkeypatch, tmp_path
) -> None:
    """Each run's record holds its households, its batches, whether it wrote
    the batch file sets (the step's first run) or read the ones the first
    run wrote, its plan and its pool's report."""
    runs = _TakeUpRuns(monkeypatch, tmp_path)
    _result, receipt, _engines = runs.pooled(2, label="two")
    engine_runs = receipt["engine_prepass"].get("engine_runs")
    assert engine_runs is not None
    assert [entry["run"] for entry in engine_runs] == _SSI_MEDICAID_RUNS
    assert [entry["households"] for entry in engine_runs] == [
        _DONOR_HOUSEHOLDS,
        _DONOR_HOUSEHOLDS,
        _ACS_HOUSEHOLDS,
        _ACS_HOUSEHOLDS,
    ]
    assert [entry["batches"] for entry in engine_runs] == [2, 2, 6, 6]
    assert [entry["batch_files"] for entry in engine_runs] == [
        "written",
        "reused",
        "reused",
        "reused",
    ]
    for entry in engine_runs:
        assert entry["plan"]["mode"] == "pooled"
        assert entry["plan"]["workers"] == 2
        assert entry["plan"]["maximum_batch_size"] == _HH_CHUNK
        assert entry["plan"]["worker_peak_bytes"] == 6 * _GIB
        assert entry["pool_workers"] == min(2, entry["batches"])
        assert entry["pool"]["units_completed"] == entry["batches"]
        assert list(entry["pool"]["failed_attempts"]) == []
        assert 1 <= entry["pool"]["worker_starts"] <= entry["batches"]
        # The pool's report holds the workers' largest footprint; the take-up
        # runs keep no figures of their own for each batch or worker (tracker
        # task 3.1 · 4a).
        assert entry["pool"]["peak_worker_memory_bytes"] is None or (
            entry["pool"]["peak_worker_memory_bytes"] > 0
        )
        assert "batch_stats" not in entry
        assert "worker_peak_gb" not in entry


def test_each_run_reports_its_plan_then_its_pool_under_its_pool_s_name(
    monkeypatch, tmp_path
) -> None:
    """Tracker task 3.1 · 2: each engine run hands ``report_pool`` its plan
    before any of its batches runs, and its plan and pool's report once the
    pool has closed, under the name the release build gives the run of the
    same pass. The report is the planner's pool record
    (``pool_report_record``), with the largest footprint read from any
    worker. The step's first run writes both batch file sets before it is
    planned (tracker task 3.1 · 7), and they stay until the context closes,
    so every report arrives with all eight files on disk."""

    from microcosm.build import worker_pool
    from microcosm.build.pool_planner import LOCAL_AREA_STAGES

    pool_report_record = worker_pool.pool_report_record

    runs = _TakeUpRuns(monkeypatch, tmp_path)
    batch_parent = tmp_path / "batches-two"
    log_directory = tmp_path / "engine-log-two"
    reports: list[tuple[str, dict, int, int]] = []

    def report_pool(pool_name: str, record: dict) -> None:
        # Each set's files are in a directory of their own (tracker task
        # 3.1 · 4a).
        files = len(list(batch_parent.glob("*/*.pickle")))
        batches_run = sum(len(events) for events in call_log(log_directory).values())
        reports.append((pool_name, record, files, batches_run))

    _result, receipt, _engines = runs.pooled(2, label="two", report_pool=report_pool)

    engine_runs = receipt["engine_prepass"]["engine_runs"]
    assert set(_SSI_MEDICAID_RUNS) <= set(LOCAL_AREA_STAGES)
    expected_names = []
    for entry in engine_runs:
        expected_names += [entry["run"]] * 2
    assert [name for name, _record, _files, _ran in reports] == expected_names
    report_keys = set(pool_report_record(_a_pool_report()))
    for index, entry in enumerate(engine_runs):
        planned, closed = (
            record for _name, record, _files, _ran in reports[2 * index : 2 * index + 2]
        )
        assert planned == {"plan": entry["plan"]}
        assert closed["plan"] == entry["plan"]
        assert set(closed["pool"]) == report_keys
        assert closed["pool"]["units_completed"] == entry["batches"]
        assert closed["pool"]["peak_worker_memory_bytes"] > 0
    assert {files for _name, _record, files, _ran in reports} == {8}
    # Each plan arrives once the runs before it have run all their batches,
    # and before any batch of its own.
    assert [ran for _name, record, _files, ran in reports if "pool" not in record] == [
        0,
        2,
        4,
        10,
    ]


def test_a_run_planned_in_this_process_reports_only_its_plan(
    monkeypatch, tmp_path
) -> None:
    runs = _TakeUpRuns(monkeypatch, tmp_path)
    reports: list[tuple[str, dict]] = []
    runs.run(
        label="serial-setting",
        workers=_planning(runs.module, "serial"),
        batch_parent=tmp_path / "batches-serial",
        report_pool=lambda pool_name, record: reports.append((pool_name, record)),
    )
    assert [name for name, _record in reports] == [
        "december_ssi_amounts",
        "medicaid_eligibility",
        "december_ssi_amounts",
        "medicaid_eligibility",
    ]
    assert all(set(record) == {"plan"} for _name, record in reports)
    assert {record["plan"]["mode"] for _name, record in reports} == {"serial"}


def _a_pool_report():
    from microcosm.build.worker_pool import WorkerPoolReport

    return WorkerPoolReport(
        worker_starts=1,
        units_completed=1,
        failed_attempts=(),
        max_live_workers=1,
        peak_worker_memory_bytes=1,
        workers_stopped_over_cap=0,
    )


def test_a_step_held_for_free_memory_gives_the_serial_assignment(
    monkeypatch, tmp_path, capsys
) -> None:
    """With less free memory than one worker's planned peak (6 GiB for these
    100-household batches), each run's pool holds new batches and worker
    starts while a batch runs, so its batches run one at a time: each worker
    runs two batches in turn before its replacement starts. The assignment is
    still the serial step's, each run's pool record holds the hold's figures,
    and a line naming the run is printed when its hold starts and one when it
    ends."""

    from microcosm.build import worker_pool as worker_pool_module

    runs = _TakeUpRuns(monkeypatch, tmp_path)
    serial_result, serial_receipt, _engines = runs.run(label="serial")
    serial = runs.outputs(serial_result, serial_receipt, label="serial")
    monkeypatch.setattr(worker_pool_module, "_free_memory_bytes", lambda: 1 * _GIB)
    capsys.readouterr()
    held_result, held_receipt, held_engines = runs.pooled(3, label="held")
    printed = capsys.readouterr().out

    assert os.getpid() not in held_engines
    held = runs.outputs(held_result, held_receipt, label="held")
    assert canonical_result_bytes(held) == canonical_result_bytes(serial)
    engine_runs = held_receipt["engine_prepass"].get("engine_runs")
    assert engine_runs is not None
    run_names = [entry["run"] for entry in engine_runs]
    assert run_names == _SSI_MEDICAID_RUNS
    for entry in engine_runs:
        label = f"{entry['run']} over {entry['households']} households"
        pool = entry["pool"]
        assert pool["units_completed"] == entry["batches"], label
        assert {
            name: pool[name]
            for name in ("holds", "units_sent_while_held", "lowest_free_memory_bytes")
        } == {
            "holds": 1,
            "units_sent_while_held": entry["batches"],
            "lowest_free_memory_bytes": _GIB,
        }, label
        assert pool["held_seconds"] > 0, label
        # Two batches per worker, one worker at work at a time: batches 1
        # and 2 in the first worker, 3 and 4 in its replacement, and so on.
        # A worker leaving after its second batch is still in the pool's
        # count until its exit is handled (up to the pool's stop timeout), so
        # a replacement's replacement can start while it is exiting: only the
        # run's worker count bounds the processes alive at once. The batch
        # order above shows that no two of them ran batches at the same time.
        worker_by_batch = {
            event["batch"]: pid
            for pid, events in held_engines.items()
            for event in events
            if event["run"] == entry["run"] and event["batches"] == entry["batches"]
        }
        worker_pids = [
            worker_by_batch[batch] for batch in range(1, entry["batches"] + 1)
        ]
        assert (
            worker_pids
            == [pid for pid in dict.fromkeys(worker_pids) for _batch in range(2)][
                : entry["batches"]
            ]
        ), label
        assert pool["worker_starts"] == (entry["batches"] + 1) // 2, label
        assert pool["max_live_workers"] <= entry["pool_workers"], label
    hold_lines = [
        line
        for line in printed.splitlines()
        if " holds new units and worker starts: " in line
        or " stopped holding for free memory after " in line
    ]
    assert len(hold_lines) == 2 * len(run_names), printed
    for position, run_name in enumerate(run_names):
        started, stopped = hold_lines[2 * position : 2 * position + 2]
        assert started == (
            f"The {_RUN_LABELS[run_name]} run holds new units and worker starts: "
            "1.00 GiB free memory, less 0.00 GiB that busy workers may still "
            "grow by, is below one worker's planned peak of 6.00 GiB."
        )
        assert stopped.startswith(
            f"The {_RUN_LABELS[run_name]} run stopped holding for free memory after "
        )
        assert stopped.endswith(" s: the run ended.")


def test_a_serial_setting_runs_the_step_here_from_the_batch_files(
    monkeypatch, tmp_path
) -> None:
    """With the setting's ``serial`` every run computes its batches in this
    process from the batch files a pooled step reads: the first run writes
    the donor and ACS households' sets in the context's parent, the other
    runs read them, and leaving the context removes them. The assignment is
    the step's with no request to plan pools."""
    runs = _TakeUpRuns(monkeypatch, tmp_path)
    batch_parent = tmp_path / "batches-serial"
    directories: list[Path] = []
    own_init = HouseholdBatchFiles.__init__

    def recorded_init(self, directory, batches, **options):
        directories.append(Path(directory))
        own_init(self, directory, batches, **options)

    monkeypatch.setattr(HouseholdBatchFiles, "__init__", recorded_init)
    result, receipt, engines = runs.run(
        label="serial-setting",
        workers=_planning(runs.module, "serial"),
        batch_parent=batch_parent,
    )
    assert set(engines) == {os.getpid()}
    assert len(directories) == 2
    assert {directory.parent for directory in directories} == {batch_parent}
    assert not batch_parent.exists()
    engine_runs = receipt["engine_prepass"].get("engine_runs")
    assert engine_runs is not None
    assert [entry["batch_files"] for entry in engine_runs] == [
        "written",
        "reused",
        "reused",
        "reused",
    ]
    assert [entry["batches"] for entry in engine_runs] == [2, 2, 6, 6]
    assert [entry["plan"]["mode"] for entry in engine_runs] == ["serial"] * 4
    assert {entry["plan"]["chosen_by"] for entry in engine_runs} == {
        f"{SETTING}=serial"
    }
    assert {entry["plan"]["reason"] for entry in engine_runs} == {None}
    serial_result, serial_receipt, _ = runs.run(label="serial")
    assert canonical_result_bytes(
        runs.outputs(result, receipt, label="setting")
    ) == canonical_result_bytes(
        runs.outputs(serial_result, serial_receipt, label="none")
    )


def test_a_batch_that_fails_in_a_worker_stops_the_step_and_its_files_are_removed(
    monkeypatch, tmp_path
) -> None:
    """A batch that raises in a worker comes back as the batch's failure, as
    in the national input runs: this process raises it with its own class
    and message, as the step raises it in this process, chained to the
    worker's traceback. The batch files are removed."""

    runs = _TakeUpRuns(monkeypatch, tmp_path)
    failing = int(runs.frame().table("household")["household_id"].iloc[-1])
    monkeypatch.setenv(FAIL_ON_HOUSEHOLD, str(failing))
    with pytest.raises(Exception) as serial:
        runs.run(label="serial-failing")
    with pytest.raises(Exception) as caught:
        runs.pooled(2, label="failing")
    assert type(caught.value) is type(serial.value) is RuntimeError
    assert (
        str(caught.value)
        == str(serial.value)
        == (f"the stand-in engine refuses household {failing}")
    )
    cause = caught.value.__cause__
    assert cause is not None and "in a pool worker" in str(cause)
    assert not (tmp_path / "batches-failing").exists()


def test_a_refusal_in_a_worker_stops_the_step_as_it_does_in_this_process(
    monkeypatch, tmp_path
) -> None:
    """A batch the engine refuses with ``ValueError`` (an engine that computed
    a population-wide sum, for example) ends a pooled step with the serial
    step's ``SystemExit`` and message, and the batch files are removed."""

    runs = _TakeUpRuns(monkeypatch, tmp_path)
    refused = int(runs.frame().table("household")["household_id"].iloc[-1])
    monkeypatch.setenv(REFUSE_ON_HOUSEHOLD, str(refused))
    with pytest.raises(SystemExit) as serial:
        runs.run(label="serial-refused")
    assert f"the stand-in engine refuses household {refused}" in str(serial.value)
    batch_parent = tmp_path / "batches-refused"
    with pytest.raises(BaseException) as pooled:
        runs.run(
            label="pooled-refused",
            workers=_planning(runs.module, "2"),
            batch_parent=batch_parent,
        )
    assert isinstance(pooled.value, SystemExit), repr(pooled.value)
    assert str(pooled.value) == str(serial.value)
    assert not batch_parent.exists()


def test_each_batch_file_set_asks_for_half_again_the_disk_its_files_take(
    monkeypatch, tmp_path
) -> None:
    """Before its first file, each of the two batch file sets asks the disk
    for one and a half times the bytes its files then take, estimated from
    its first batch as written (a batch file is the batch pickled), within a
    tenth of that: the batches of a set differ only in their households."""

    runs = _TakeUpRuns(monkeypatch, tmp_path)
    store = runs.module.HouseholdBatchFiles
    asked: list[int] = []
    written: list[int] = []

    def recording_store(directory, frames, **options):
        asked.append(options["required_free_bytes"])
        files = store(directory, frames, **options)
        written.append(sum(Path(path).stat().st_size for path, _digest in files.files))
        return files

    monkeypatch.setattr(runs.module, "HouseholdBatchFiles", recording_store)
    runs.run(label="serial-disk")
    assert len(asked) == len(written) == 2
    for asked_bytes, written_bytes in zip(asked, written, strict=True):
        ratio = asked_bytes / (1.5 * written_bytes)
        assert 0.9 <= ratio <= 1.1, (asked_bytes, written_bytes)


def test_pool_workers_refuse_a_national_tool_other_than_this_process_s(
    monkeypatch, tmp_path
) -> None:
    """A take-up run's pool workers compute every batch with the national
    release tool's per-batch functions, so each worker loads that tool only
    if its bytes are those this process loaded (its ``_RELEASE_TOOL_SHA256``),
    as the national input runs' workers do: given another digest, no worker
    starts and the step stops with the loader's refusal."""

    from microcosm.build.worker_pool import WorkerPoolError

    runs = _TakeUpRuns(monkeypatch, tmp_path)
    # Importable once the local-area tool has put tools/ on the path.
    import build_us_fiscal_refresh_release as release_tool

    monkeypatch.setattr(release_tool, "_RELEASE_TOOL_SHA256", "0" * 64)
    batch_parent = tmp_path / "batches-other-national-tool"
    with pytest.raises(WorkerPoolError, match="has SHA-256"):
        runs.run(
            label="other-national-tool",
            workers=_planning(runs.module, "2"),
            batch_parent=batch_parent,
        )
    assert not batch_parent.exists()


def test_a_run_in_this_process_raises_the_batch_s_own_exception(
    monkeypatch, tmp_path
) -> None:
    """A run without pool workers computes its batches in this process, so a
    batch's exception reaches the step as raised: the step's ``SystemExit``
    is chained to it directly, and nothing in the chain is a pool worker's
    traceback or says it came from one."""

    from microcosm.build.us_runtime.target_compilation_pool import (
        WorkerTracebackError,
    )

    runs = _TakeUpRuns(monkeypatch, tmp_path)
    refused = int(runs.frame().table("household")["household_id"].iloc[-1])
    monkeypatch.setenv(REFUSE_ON_HOUSEHOLD, str(refused))
    with pytest.raises(SystemExit) as serial:
        runs.run(label="serial-refused-here")
    cause = serial.value.__cause__
    assert type(cause) is ValueError, repr(cause)
    assert f"the stand-in engine refuses household {refused}" in str(cause)
    chained, seen = [cause], []
    while chained:
        error = chained.pop()
        if error is None or any(error is earlier for earlier in seen):
            continue
        seen.append(error)
        assert not isinstance(error, WorkerTracebackError), repr(error)
        assert "pool worker" not in str(error), repr(error)
        chained += [error.__cause__, error.__context__]


@pytest.mark.skipif(
    importlib.util.find_spec("tables") is None, reason="pytables is not installed"
)
def test_a_refused_batch_plan_keeps_no_reference_to_the_staging_reader(
    monkeypatch, tmp_path
) -> None:
    """A batch file set whose batch plan the national checks refuse keeps the
    refusal for its first run to raise, without the refusal's traceback,
    whose frames would keep the closed staging reader (every decoded text
    column of every row) and the set's view in memory while the other set's
    runs run."""

    import gc
    import weakref

    from test_support.microcosm_build import us_pool_stand_ins as stand_ins

    module = load_tool_module()
    no_formula_outputs_or_reviewed_nulls(module, monkeypatch)
    staging_h5 = stand_ins.write_staging(
        tmp_path / "staging", stand_ins.staging_frame(households_per_stratum=20)
    )
    staging_sha256 = module._sha256(staging_h5)
    loaded = module._load_staging_columns(
        staging_h5, module._materialize_columns(), expected_sha256=staging_sha256
    )
    rules = module.read_reviewed_null_rules(staging_h5.with_suffix(".summary.json"))

    def refusing_plan(view, hh_chunk, **options):
        raise ValueError("the batch plan refuses this view")

    monkeypatch.setattr(module, "household_batch_plan", refusing_plan)
    person = loaded.table("person")
    acs_mask = person[module.spine_column("person")].eq(ACS_2024_1YR_SPINE).to_numpy()
    with module._open_staging_households(
        staging_h5, expected_sha256=staging_sha256
    ) as staging:
        reader = weakref.ref(staging)
        staging_set = module._StagingBatchFiles(
            staging,
            loaded.select(acs_mask),
            staging_h5=staging_h5,
            mask=acs_mask,
            hh_chunk=10,
            batch_parent=tmp_path / "batches",
            formula_owned=set(),
            rules=rules,
            work="the test's run",
        )
    del staging
    gc.collect()
    try:
        assert str(staging_set.plan_refusal) == "the batch plan refuses this view"
        assert staging_set.plan_refusal.__traceback__ is None
        assert reader() is None
    finally:
        staging_set.remove()


def test_leaving_the_context_removes_its_batch_directories_and_nothing_else(
    monkeypatch, tmp_path
) -> None:
    """In a parent that exists, such as the checkpoint directory, leaving the
    context removes the batch directories its first run made and leaves
    everything else. (Directories a killed run left are removed by
    ``do_materialize`` before its first run.)"""

    runs = _TakeUpRuns(monkeypatch, tmp_path)
    batch_parent = tmp_path / "checkpoint"
    batch_parent.mkdir()
    kept = batch_parent / "kept.json"
    kept.write_text("{}")
    _result, receipt, _engines = runs.run(
        label="checkpoint",
        workers=_planning(runs.module, "2"),
        batch_parent=batch_parent,
    )
    engine_runs = receipt["engine_prepass"].get("engine_runs")
    assert engine_runs is not None
    assert [entry["batch_files"] for entry in engine_runs] == [
        "written",
        "reused",
        "reused",
        "reused",
    ]
    assert sorted(batch_parent.iterdir()) == [kept]


def test_the_log_gives_the_bytes_each_batch_file_set_takes(
    monkeypatch, tmp_path, capsys
) -> None:
    """The batch files are removed when the steps end, so a build's log is
    where the disk they took can be read afterwards."""

    runs = _TakeUpRuns(monkeypatch, tmp_path)
    remove_directory = runs.module.remove_household_batch_directory
    bytes_on_disk: dict[str, int] = {}

    def measure_then_remove(directory, *made) -> None:
        bytes_on_disk[str(directory)] = sum(
            path.stat().st_size for path in Path(directory).iterdir()
        )
        remove_directory(directory, *made)

    monkeypatch.setattr(
        runs.module, "remove_household_batch_directory", measure_then_remove
    )
    runs.run(label="logged-bytes")
    logged = {
        directory: int(count.replace(",", ""))
        for count, directory in re.findall(
            r"take-up engine pre-pass: wrote .*, ([\d,]+) bytes, to (.+) \(peakRSS",
            capsys.readouterr().out,
        )
    }
    assert bytes_on_disk and all(bytes_on_disk.values())
    assert logged == bytes_on_disk


# ---------------------------------------------------------------------------
# microcosm#1712 part B: the SNAP take-up step
# ---------------------------------------------------------------------------


def _snap_fixtures():
    """The SNAP take-up step's own test frames (microcosm#1712 part B)."""

    spec = importlib.util.spec_from_file_location(
        "acs_local_snap_take_up_fixtures",
        Path(__file__).with_name("test_us_acs_local_snap_take_up.py"),
    )
    fixtures = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(fixtures)
    return fixtures


class _SnapTakeUpRuns:
    """The SNAP take-up step on the stand-in engine, serial or pooled, over
    the step's own test frame, which is written once as the staging H5 its
    engine runs read. Its engine runs return a value per SPM unit, placed by
    SPM unit."""

    def __init__(self, monkeypatch, tmp_path) -> None:
        self.module = load_tool_module()
        import build_us_fiscal_refresh_release as release

        self.monkeypatch = monkeypatch
        self.tmp_path = tmp_path
        self.fixtures = _snap_fixtures()
        frame = self.frame()
        self.targets = {
            "state_targets": self.fixtures._targets(frame),
            "fill_propensity": self.fixtures._propensity(),
            "fill_propensity_source": dict(self.fixtures.SOURCE),
        }
        no_formula_outputs_or_reviewed_nulls(self.module, monkeypatch)
        # This process's engine, for a run in this process, which calls the
        # per-batch function the workers run.
        install_stand_ins(release, monkeypatch)
        self.release = release
        self.staging_h5 = tmp_path / "snap-staging.h5"
        self.staging_sha256 = write_staging_file(self.staging_h5, frame)

    def frame(self) -> Frame:
        return self.fixtures._frame(
            n_donor=_DONOR_HOUSEHOLDS, n_acs_households=_ACS_HOUSEHOLDS
        )

    def run(self, *, label: str, workers=None, batch_parent=None, report_pool=None):
        """The step in a context of its own, with each process's stand-in
        calls. The context's batch directories go in ``batch_parent``, by
        default ``snap-batches-<label>``; when the context made that parent,
        leaving the context removes it."""

        if batch_parent is None:
            batch_parent = self.tmp_path / f"snap-batches-{label}"
        parent_existed = batch_parent.exists()
        log_directory = self.tmp_path / f"snap-engine-log-{label}"
        log_directory.mkdir()
        self.monkeypatch.setenv(CALL_LOG, str(log_directory))
        # Materialize opens the check run the step's signal check goes
        # through (microcosm#2172); each run here opens its own.
        with (
            open_local_check_run(self.module, self.tmp_path / f"snap-gates-{label}"),
            self.module._TakeUpEngineRuns(
                staging_h5=self.staging_h5,
                staging_sha256=self.staging_sha256,
                summary_path=self.tmp_path / "staging.summary.json",
                hh_chunk=_HH_CHUNK,
                batch_parent=batch_parent,
                workers=workers,
                worker_setup=install_stand_ins_in_worker,
                report_pool=report_pool,
            ) as engine,
        ):
            result, receipt = self.module._with_local_snap_take_up(
                self.frame(), seed=5, targets=self.targets, engine=engine
            )
        if not parent_existed:
            assert not batch_parent.exists(), label
        return result, receipt, call_log(log_directory)

    def pooled(self, workers: int, *, label: str, report_pool=None):
        """The step with ``workers`` pool workers requested; its batch
        directories go in ``snap-batches-<label>``."""

        return self.run(
            label=label,
            workers=_planning(self.module, str(workers)),
            report_pool=report_pool,
        )

    def outputs(self, result, receipt, *, label: str) -> dict:
        path = self.tmp_path / f"snap-assignment-{label}.npz"
        self.module._write_snap_take_up(result, path)
        column = self.module.ACS_LOCAL_SNAP_TAKE_UP_COLUMN
        return {
            "assignment_file": path.read_bytes(),
            "assigned_sha256": receipt["assigned_sha256"],
            "take_up": result.table("spm_unit")[["spm_unit_id", column]],
        }


def test_pooled_snap_runs_give_the_serial_assignment_by_spm_unit(
    monkeypatch, tmp_path
) -> None:
    """microcosm#1712 part B: the SNAP month share is a value per SPM unit,
    and a housing unit may hold two. One, two and three workers give the
    serial step's assignment file, byte for byte, its digest and the take-up
    column; no engine ran in this process."""

    runs = _SnapTakeUpRuns(monkeypatch, tmp_path)
    serial_result, serial_receipt, serial_engines = runs.run(label="serial")
    assert set(serial_engines) == {os.getpid()}
    serial = runs.outputs(serial_result, serial_receipt, label="serial")

    def run(workers: int) -> dict:
        result, receipt, engines = runs.pooled(workers, label=str(workers))
        assert os.getpid() not in engines, workers
        return runs.outputs(result, receipt, label=f"pooled-{workers}")

    pooled = assert_identical_across_worker_counts(run, worker_counts=(1, 2, 3))
    assert canonical_result_bytes(pooled) == canonical_result_bytes(serial)


def test_the_snap_runs_batches_run_in_the_national_runner_and_its_workers(
    monkeypatch, tmp_path
) -> None:
    """Each SNAP run hands its batch file set and its units to the national
    release tool's pooled runner as the national SNAP eligibility run, whose
    workers (the local-area tool's ``_StagingBatchWorker``) are passed the
    month-share option. The SNAP test frame holds none of the take-up columns
    the steps assign and the step hands its runs no column, so the units
    carry no cells. The donor run writes both sets, each in a directory of
    its own in the context's parent, named as the other take-up steps' are."""

    runs = _SnapTakeUpRuns(monkeypatch, tmp_path)
    recorded = _RecordedNationalRunner(runs.release, monkeypatch)
    directories: list[Path] = []
    own_init = HouseholdBatchFiles.__init__

    def recorded_init(self, directory, batches, **options):
        directories.append(Path(directory))
        own_init(self, directory, batches, **options)

    monkeypatch.setattr(HouseholdBatchFiles, "__init__", recorded_init)
    runs.pooled(2, label="two")
    assert recorded.runs == [
        ("snap_eligibility", 2, [{}] * 2),
        ("snap_eligibility", 6, [{}] * 6),
    ]
    for options in recorded.pools:
        initargs = options["initargs"]
        assert options["initializer"] is start_release_tool_worker
        assert options["unit_function"] is run_release_tool_unit
        assert initargs[0] == runs.module.__name__
        assert initargs[3] is None
        assert initargs[4] == "_StagingBatchWorker"
        assert initargs[6:9] == (
            "snap_eligibility",
            {"benefit_month_share": True},
            install_stand_ins_in_worker,
        )
    assert len(set(directories)) == 2
    for directory in directories:
        assert directory.parent == tmp_path / "snap-batches-two"
        assert directory.name.startswith(_BATCH_DIRECTORY_PREFIX)


def test_the_snap_runs_record_their_spm_units(monkeypatch, tmp_path) -> None:
    runs = _SnapTakeUpRuns(monkeypatch, tmp_path)
    frame = runs.frame()
    result, receipt, engines = runs.pooled(2, label="two")
    engine_runs = receipt["engine_prepass"]["engine_runs"]
    assert [entry["run"] for entry in engine_runs] == [SNAP_ELIGIBILITY_RUN] * 2
    tag = frame.table("spm_unit")[runs.fixtures.UNIT_TAG]
    donor_units = int((tag != runs.fixtures.ACS_2024_1YR_SPINE).sum())
    assert [entry["spm_units"] for entry in engine_runs] == [
        donor_units,
        len(tag) - donor_units,
    ]
    assert [entry["households"] for entry in engine_runs] == [
        _DONOR_HOUSEHOLDS,
        _ACS_HOUSEHOLDS,
    ]
    assert [entry["batches"] for entry in engine_runs] == [2, 6]
    assert [entry["batch_files"] for entry in engine_runs] == ["written", "reused"]
    for entry in engine_runs:
        assert entry["entity"] == "spm_unit"
        assert entry["pool_workers"] == min(2, entry["batches"])
        assert entry["pool"]["units_completed"] == entry["batches"]
        assert "batch_stats" not in entry
        assert "worker_peak_gb" not in entry
    # Every worker batch read the month share, with the option the national
    # tool's SNAP stage passes.
    events = [event for batches in engines.values() for event in batches]
    assert {event["run"] for event in events} == {SNAP_ELIGIBILITY_RUN}
    assert {event["benefit_month_share"] for event in events} == {True}
    assert len(events) == 8


def test_the_snap_runs_are_planned_and_reported_as_the_snap_eligibility_stage(
    monkeypatch, tmp_path
) -> None:
    """Tracker task 3.1 · 2: the SNAP take-up step's engine runs are planned
    by the pooled-stage planner's local-area stage ``snap_eligibility``,
    named as the national build names its run of the same pass, at the
    take-up stages' interim worker figure, and each hands ``report_pool``
    its plan and then its plan and pool's report under that name."""

    from microcosm.build.pool_planner import LOCAL_AREA_STAGES

    runs = _SnapTakeUpRuns(monkeypatch, tmp_path)
    reports: list[tuple[str, dict]] = []
    _result, receipt, _engines = runs.pooled(
        2,
        label="two",
        report_pool=lambda stage_name, record: reports.append((stage_name, record)),
    )
    assert "snap_eligibility" in LOCAL_AREA_STAGES
    engine_runs = receipt["engine_prepass"]["engine_runs"]
    assert len(engine_runs) == 2
    for entry in engine_runs:
        plan = entry["plan"]
        assert plan["stage"] == "snap_eligibility"
        assert plan["mode"] == "pooled"
        assert plan["chosen_by"] == f"{SETTING}=2"
        assert plan["units"] == entry["batches"]
        assert plan["maximum_batch_size"] == _HH_CHUNK
        assert plan["worker_peak_bytes"] == 6 * _GIB
    assert [stage_name for stage_name, _record in reports] == ["snap_eligibility"] * 4
    for index, entry in enumerate(engine_runs):
        (_name, planned), (_same, closed) = reports[2 * index : 2 * index + 2]
        assert planned == {"plan": entry["plan"]}
        assert closed["plan"] == entry["plan"]
        assert closed["pool"]["units_completed"] == entry["batches"]


def test_a_refusal_in_a_snap_worker_stops_the_step_as_it_does_in_this_process(
    monkeypatch, tmp_path
) -> None:
    """A batch the engine refuses with ``ValueError`` ends a pooled SNAP step
    with the serial step's ``SystemExit`` and message, as it ends the SSI and
    Medicaid step, and the batch files are removed."""

    runs = _SnapTakeUpRuns(monkeypatch, tmp_path)
    refused = int(runs.frame().table("household")["household_id"].iloc[-1])
    monkeypatch.setenv(REFUSE_ON_HOUSEHOLD, str(refused))
    with pytest.raises(SystemExit) as serial:
        runs.run(label="serial-refused")
    assert f"the stand-in engine refuses household {refused}" in str(serial.value)
    batch_parent = tmp_path / "snap-batches-refused"
    with pytest.raises(BaseException) as pooled:
        runs.run(
            label="pooled-refused",
            workers=_planning(runs.module, "2"),
            batch_parent=batch_parent,
        )
    assert isinstance(pooled.value, SystemExit), repr(pooled.value)
    assert str(pooled.value) == str(serial.value)
    assert not batch_parent.exists()


# ---------------------------------------------------------------------------
# The three steps' runs in one context (tracker task 3.1 · 5)
# ---------------------------------------------------------------------------

#: The staging fixture of the materialize test with 100 households in each
#: stratum (two source populations times two states): 200 donor households
#: and 200 ACS households, each view in two batches of ``--hh-chunk``.
_STAGING_HOUSEHOLDS_PER_STRATUM = 100
_STAGING_HH_CHUNK = 100
_STAGING_BATCHES = 2
_ACA_RUN = "aca_source_inputs"
#: Each step's runs, in the order the steps and their runs run.
_RUNS_OF_STEP = {
    "ssi_medicaid": _SSI_MEDICAID_RUNS,
    "aca": [_ACA_RUN, _ACA_RUN],
    "snap": [SNAP_ELIGIBILITY_RUN, SNAP_ELIGIBILITY_RUN],
}
#: The take-up receipts' entries that describe the run rather than its
#: result, as the materialize output test leaves them out.
_TAKE_UP_RUN_METADATA = ("engine_runs", "stage_wall_s", "peak_rss_gb")


class _AllSteps:
    """The three take-up steps, the SSI and Medicaid step, the ACA step and
    the SNAP step, in one context, on the materialize test's staging fixture
    with the stand-in engines and the stand-in policyengine-us system. The
    fixture is written as the staging H5 the context reads, and the steps
    are given it with the take-up inputs materialize assigns first."""

    def __init__(self, monkeypatch, tmp_path) -> None:
        from test_support.microcosm_build import us_pool_stand_ins as stand_ins

        self.stand_ins = stand_ins
        self.module = load_tool_module()
        import build_us_fiscal_refresh_release as release

        self.release = release
        self.monkeypatch = monkeypatch
        self.tmp_path = tmp_path
        stand_ins.install_policyengine_us(monkeypatch)
        install_stand_ins(release, monkeypatch)
        staging = stand_ins.staging_frame(
            households_per_stratum=_STAGING_HOUSEHOLDS_PER_STRATUM
        )
        # The staging summary's register of the reviewed nulls, which the
        # preparation of each view fills (as ``write_staging`` writes it,
        # without the staging H5).
        self.summary_path = tmp_path / "staging.summary.json"
        self.summary_path.write_text(
            json.dumps(
                {
                    "reviewed_engine_input_nulls": [
                        {
                            "entity": entity,
                            "column": column,
                            "missing_rows": int(
                                staging.table(entity)[column].isna().sum()
                            ),
                        }
                        for entity, column in (
                            ("person", stand_ins.REGISTERED_FLAG),
                            ("household", stand_ins.REGISTERED_AMOUNT),
                        )
                    ]
                }
            )
        )
        # The steps' engine runs read every column the staging H5 stores for
        # their households (tracker task 3.1 · 7).
        self.staging_h5 = tmp_path / "staging.h5"
        self.staging_sha256 = write_staging_file(self.staging_h5, staging)
        # Materialize assigns the ACS take-up inputs to every staging row
        # before the take-up steps (``_checked_staging_rung``); their views'
        # preparation refuses to default those inputs.
        self.staging, _ = self.module._with_local_take_up(staging, seed=5)

    def frame(self) -> Frame:
        return self.staging.replace_tables(
            **{
                entity: self.staging.table(entity).copy()
                for entity in self.staging.entities
            }
        )

    def engine(self, *, batch_parent: Path, workers=None, report_pool=None):
        """The three steps' context over the staging H5, with its batch
        directories in ``batch_parent``."""

        return self.module._TakeUpEngineRuns(
            staging_h5=self.staging_h5,
            staging_sha256=self.staging_sha256,
            summary_path=self.summary_path,
            hh_chunk=_STAGING_HH_CHUNK,
            batch_parent=batch_parent,
            workers=workers,
            worker_setup=install_stand_ins_in_worker,
            report_pool=report_pool,
        )

    def run(
        self, *, label: str, workers=None, batch_parent=None, report_pool=None
    ) -> tuple[Frame, dict, dict]:
        """The three steps in one context: the frame they hand on, each
        step's receipt, and each process's stand-in calls. The context's
        batch directories go in ``batch_parent``, by default
        ``all-steps-batches-<label>``; when the context made that parent,
        leaving the context removes it."""

        if batch_parent is None:
            batch_parent = self.tmp_path / f"all-steps-batches-{label}"
        parent_existed = batch_parent.exists()
        log_directory = self.tmp_path / f"all-steps-log-{label}"
        log_directory.mkdir()
        self.monkeypatch.setenv(CALL_LOG, str(log_directory))
        frame = self.frame()
        receipts = {}
        # Materialize opens the check run each step's signal check goes
        # through (microcosm#2172). A check run runs each stage once, so
        # each run here opens its own.
        with (
            open_local_check_run(
                self.module, self.tmp_path / f"all-steps-gates-{label}"
            ),
            self.engine(
                batch_parent=batch_parent, workers=workers, report_pool=report_pool
            ) as engine,
        ):
            for step, assign, targets in (
                (
                    "ssi_medicaid",
                    self.module._with_local_ssi_medicaid_take_up,
                    self.stand_ins.SSI_MEDICAID_TARGETS,
                ),
                (
                    "aca",
                    self.module._with_local_aca_take_up,
                    self.stand_ins.ACA_TARGET_TABLES,
                ),
                (
                    "snap",
                    self.module._with_local_snap_take_up,
                    self.stand_ins.SNAP_TARGETS,
                ),
            ):
                frame, receipts[step] = assign(
                    frame, seed=5, targets=copy.deepcopy(targets), engine=engine
                )
        if not parent_existed:
            assert not batch_parent.exists(), label
        return frame, receipts, call_log(log_directory)

    def outputs(self, frame, receipts, *, label: str) -> dict:
        """What the steps hand on, without run metadata: each step's
        assignment file's bytes and receipt."""

        outputs = {}
        for name, write in (
            ("ssi_medicaid", self.module._write_ssi_medicaid_take_up),
            ("aca", self.module._write_aca_take_up),
            ("snap", self.module._write_snap_take_up),
        ):
            path = self.tmp_path / f"{name}-{label}.npz"
            write(frame, path)
            result = copy.deepcopy(receipts[name])
            for entry in _TAKE_UP_RUN_METADATA:
                result["engine_prepass"].pop(entry, None)
            outputs[name] = {
                "assignment_file": path.read_bytes(),
                "receipt": json.dumps(result, sort_keys=True, default=str),
            }
        return outputs


def test_the_three_steps_share_one_context_and_give_the_serial_outputs_in_the_pool(
    monkeypatch, tmp_path
) -> None:
    """The three steps in one context with two pool workers give the serial
    steps' assignment files and receipts, run metadata aside, byte for byte.
    All eight runs use the pool: every batch of each run's view, the donor
    households' then the ACS households', runs once, in a pool worker. The
    first run writes the two batch file sets, which the other seven read.
    Each step's receipt records its own runs only, each with its plan,
    batches and pool, planned by the pooled-stage planner's local-area stage
    of the run, and each run reports its plan and then its pool under that
    name."""

    steps = _AllSteps(monkeypatch, tmp_path)
    serial_frame, serial_receipts, serial_calls = steps.run(label="serial")
    assert set(serial_calls) == {os.getpid()}
    for step, receipt in serial_receipts.items():
        assert "engine_runs" not in receipt["engine_prepass"], step
    serial = steps.outputs(serial_frame, serial_receipts, label="serial")
    batch_parent = tmp_path / "batches-two"
    reports: list[tuple[str, dict]] = []
    frame, receipts, calls = steps.run(
        label="two",
        workers=_planning(steps.module, "2"),
        batch_parent=batch_parent,
        report_pool=lambda stage_name, record: reports.append((stage_name, record)),
    )
    assert not batch_parent.exists()
    pooled = steps.outputs(frame, receipts, label="two")
    assert canonical_result_bytes(pooled) == canonical_result_bytes(serial)

    runs_of_step = {
        step: receipt["engine_prepass"]["engine_runs"]
        for step, receipt in receipts.items()
    }
    assert {
        step: [record["run"] for record in records]
        for step, records in runs_of_step.items()
    } == _RUNS_OF_STEP
    assert {
        step: [record["batch_files"] for record in records]
        for step, records in runs_of_step.items()
    } == {
        "ssi_medicaid": ["written", "reused", "reused", "reused"],
        "aca": ["reused", "reused"],
        "snap": ["reused", "reused"],
    }
    records = [record for runs in runs_of_step.values() for record in runs]
    assert len(records) == 8
    for record in records:
        assert record["plan"]["stage"] == record["run"]
        assert record["plan"]["mode"] == "pooled", record["run"]
        assert record["plan"]["workers"] == 2
        assert record["plan"]["worker_peak_bytes"] == 6 * _GIB
        assert record["households"] == 200
        assert record["batches"] == _STAGING_BATCHES
        assert record["pool"]["units_completed"] == _STAGING_BATCHES
    assert [stage_name for stage_name, _record in reports] == [
        run for runs in _RUNS_OF_STEP.values() for run in runs for _report in range(2)
    ]
    for index, record in enumerate(records):
        (_name, planned), (_same, closed) = reports[2 * index : 2 * index + 2]
        assert planned == {"plan": record["plan"]}
        assert closed["plan"] == record["plan"]
        assert closed["pool"]["units_completed"] == _STAGING_BATCHES

    assert os.getpid() not in calls
    ran = Counter(
        (event["run"], event["batch"], event["batches"], tuple(event["households"]))
        for events in calls.values()
        for event in events
    )
    households = steps.frame().table("household")
    household_ids = households["household_id"].to_numpy()
    acs = households["household_spine"].astype(str).eq(ACS_2024_1YR_SPINE).to_numpy()
    expected = Counter(
        (
            run,
            batch + 1,
            _STAGING_BATCHES,
            tuple(
                int(value)
                for value in view[
                    batch * _STAGING_HH_CHUNK : (batch + 1) * _STAGING_HH_CHUNK
                ]
            ),
        )
        for run in dict.fromkeys(run for runs in _RUNS_OF_STEP.values() for run in runs)
        for view in (household_ids[~acs], household_ids[acs])
        for batch in range(_STAGING_BATCHES)
    )
    assert ran == expected


def test_all_eight_runs_read_the_two_batch_file_sets_the_first_run_wrote(
    monkeypatch, tmp_path
) -> None:
    """The three steps' views of the donor households hold the same persons
    and households, as do their views of the ACS households. The steps' first
    run writes the donor households' batch file set and then the ACS
    households', each in a directory of its own, and every run reads the set
    of its households: no later run writes a file. Each run's units carry the
    take-up columns as the frame its step was given holds them, so the ACA
    and SNAP runs see the SSI take-up the first step assigned, not the cells
    the files hold. The national pooled runner is handed each run's arguments
    for every batch: an ACA run's target tables (the step's tables for the
    donor households, the residual tables for the ACS households) and a SNAP
    run's month-share option."""

    steps = _AllSteps(monkeypatch, tmp_path)
    writes: list[tuple[Path, int, list[str]]] = []
    own_init = HouseholdBatchFiles.__init__

    def counted_init(self, directory, batches, **options):
        others = sorted(
            path.name
            for path in Path(directory).parent.iterdir()
            if path != Path(directory)
        )
        own_init(self, directory, batches, **options)
        writes.append((Path(directory), len(self), others))

    monkeypatch.setattr(HouseholdBatchFiles, "__init__", counted_init)
    handed: list[tuple] = []
    own_runner = steps.release._run_input_batches_in_pool

    def recorded_runner(files, units, place, **options):
        handed.append((options["run"], files.directory, dict(options["arguments"])))
        return own_runner(files, units, place, **options)

    monkeypatch.setattr(steps.release, "_run_input_batches_in_pool", recorded_runner)
    batch_parent = tmp_path / "batches-two"
    frame, receipts, calls = steps.run(
        label="two", workers=_planning(steps.module, "2"), batch_parent=batch_parent
    )
    assert not batch_parent.exists()

    # The donor households' set, then the ACS households' beside it.
    assert [count for _directory, count, _others in writes] == [_STAGING_BATCHES] * 2
    (donor_directory, _, donor_others), (acs_directory, _, acs_others) = writes
    assert donor_others == []
    assert acs_others == [donor_directory.name]
    for directory in (donor_directory, acs_directory):
        assert directory.parent == batch_parent
        assert directory.name.startswith(_BATCH_DIRECTORY_PREFIX)
    assert [run for run, _directory, _arguments in handed] == [
        run for runs in _RUNS_OF_STEP.values() for run in runs
    ]
    # Each step runs over the donor households, then the ACS households.
    assert [directory for _run, directory, _arguments in handed] == [
        donor_directory,
        donor_directory,
        acs_directory,
        acs_directory,
        donor_directory,
        acs_directory,
        donor_directory,
        acs_directory,
    ]
    for run, _directory, arguments in handed[:4]:
        assert arguments == {}, run
    for run, _directory, arguments in handed[6:]:
        assert arguments == {"benefit_month_share": True}, run

    donor_arguments, acs_arguments = (arguments for _, _, arguments in handed[4:6])
    tables = steps.stand_ins.ACA_TARGET_TABLES["target_tables"]
    assert set(donor_arguments) == set(acs_arguments) == {"target_tables"}
    assert sorted(donor_arguments["target_tables"]) == sorted(tables)
    for name, table in tables.items():
        pd.testing.assert_frame_equal(donor_arguments["target_tables"][name], table)
    residuals = {
        row["state_fips"]: row["residual"]
        for row in receipts["aca"]["tables"]["cms_aca_aptc_recipients_by_state"][
            "states"
        ]
    }
    acs_aptc = acs_arguments["target_tables"]["cms_aca_aptc_recipients_by_state"]
    assert dict(
        zip(acs_aptc["state_fips"], acs_aptc["target"], strict=True)
    ) == pytest.approx(residuals)

    # The ACA and SNAP runs' batches hold the SSI take-up the first step
    # assigned, which the frame the steps were given does not hold.
    person = frame.table("person")
    given_ssi = steps.frame().table("person")[_SSI]
    assert not given_ssi.equals(person[_SSI])
    later_runs = {_ACA_RUN, SNAP_ELIGIBILITY_RUN}
    later_events = [
        event
        for events in calls.values()
        for event in events
        if event["run"] in later_runs
    ]
    assert len(later_events) == 4 * _STAGING_BATCHES
    for event in later_events:
        in_batch = person["person_household_id"].isin(event["households"])
        assert event["ssi_take_up"] == [
            None if pd.isna(value) else bool(value)
            for value in person.loc[in_batch, _SSI]
        ], (event["run"], event["batch"])


def test_the_context_refuses_calls_it_cannot_serve(monkeypatch, tmp_path) -> None:
    """A step's engine callable refuses a call after the step has ended, when
    the context no longer holds the step's frame; the refused calls write no
    batch file."""

    steps = _AllSteps(monkeypatch, tmp_path)
    frame = steps.frame()
    batch_parent = tmp_path / "batches"
    everyone = np.ones(frame.n("person"), dtype=bool)
    with steps.engine(batch_parent=batch_parent) as engine:
        with engine.with_frame(frame) as runs:
            callables = (
                (runs.values("december_ssi_amounts"), ()),
                (runs.aca_tax_units(), ({},)),
            )
        for function, arguments in callables:
            with pytest.raises(RuntimeError, match="after its step"):
                function(everyone, {}, *arguments)
    assert not batch_parent.exists()


@pytest.mark.parametrize("workers", [None, "2"])
def test_a_run_whose_batches_return_other_ids_than_its_view_is_refused(
    monkeypatch, tmp_path, workers
) -> None:
    """A batch that returns an ID that is not in the view stops the step,
    with its batches in this process or in pool workers."""

    from test_support.microcosm_build.us_pool_stand_ins import UNKNOWN_IDS

    runs = _SnapTakeUpRuns(monkeypatch, tmp_path)
    monkeypatch.setenv(UNKNOWN_IDS, SNAP_ELIGIBILITY_RUN)
    with pytest.raises(
        RuntimeError,
        match="SNAP eligibility take-up batch returned spm_unit_id values not present",
    ):
        runs.run(
            label="unknown",
            workers=None if workers is None else _planning(runs.module, workers),
            batch_parent=tmp_path / "batches-unknown",
        )
    assert not (tmp_path / "batches-unknown").exists()


def test_a_run_whose_batches_leave_rows_without_a_value_is_refused(
    monkeypatch, tmp_path
) -> None:
    """A batch that returns no value for one of its rows stops the step: the
    row's value would otherwise stay at 0."""

    runs = _SnapTakeUpRuns(monkeypatch, tmp_path)
    own_batch = runs.release._snap_eligibility_batch

    def short_batch(batch_frame, **options):
        unit_ids, month_shares = own_batch(batch_frame, **options)
        if options["batch"] == 1:
            return unit_ids[1:], month_shares[1:]
        return unit_ids, month_shares

    monkeypatch.setattr(runs.release, "_snap_eligibility_batch", short_batch)
    with pytest.raises(
        RuntimeError,
        match="SNAP eligibility take-up batches returned no value for 1 of the",
    ):
        runs.run(label="short")


def test_an_aca_run_whose_batches_leave_tax_units_without_a_row_is_refused(
    monkeypatch, tmp_path
) -> None:
    """An ACA batch that returns no row for one of its tax units stops the
    run, as a batch of any other run does for a row it gives no value: the
    tax unit would otherwise keep the values the ACA table starts with, as
    ineligible (review of PR #2236)."""

    steps = _AllSteps(monkeypatch, tmp_path)
    with (
        open_local_check_run(steps.module, tmp_path / "gates"),
        steps.engine(batch_parent=tmp_path / "batches-step") as engine,
    ):
        frame, _ = steps.module._with_local_ssi_medicaid_take_up(
            steps.frame(),
            seed=5,
            targets=copy.deepcopy(steps.stand_ins.SSI_MEDICAID_TARGETS),
            engine=engine,
        )
    own_batch = steps.release._aca_source_input_batch

    def short_batch(batch_frame, **options):
        tax_units = own_batch(batch_frame, **options)
        return tax_units.iloc[1:] if options["batch"] == 1 else tax_units

    monkeypatch.setattr(steps.release, "_aca_source_input_batch", short_batch)
    tables = steps.stand_ins.ACA_TARGET_TABLES["target_tables"]
    everyone = np.ones(frame.n("person"), dtype=bool)
    with (
        steps.engine(batch_parent=tmp_path / "batches-aca") as engine,
        engine.with_frame(frame) as runs,
        pytest.raises(
            RuntimeError,
            match="ACA source-input take-up batches returned no value for 1 of the",
        ),
    ):
        runs.aca_tax_units()(everyone, {}, tables)


def test_a_batch_file_set_serves_only_the_frame_and_masks_it_was_written_from(
    monkeypatch, tmp_path
) -> None:
    """The steps' first run writes the batch file set of its person mask and
    the set of the other persons; a later run over the same frame reads the
    set of its mask. A run whose mask is neither the first run's nor its
    complement, or over a frame whose persons are not the first run's
    frame's, is refused: no set holds its households. Leaving the context
    removes both sets."""

    runs = _TakeUpRuns(monkeypatch, tmp_path)
    frame = runs.frame()
    person = frame.table("person")
    acs = person[runs.fixtures.TAG].eq(ACS_2024_1YR_SPINE).to_numpy()
    donor = ~acs
    in_first_household = (
        person["person_household_id"]
        .eq(frame.table("household")["household_id"].iloc[0])
        .to_numpy()
    )
    # The ACS persons' take-up cells are missing; as the step does, the ACS
    # run is handed them, each read as True.
    acs_take_up = {
        column: pd.Series(True, index=person.loc[acs, "person_id"].to_numpy())
        for column in (_SSI, _MEDICAID)
    }
    batch_parent = tmp_path / "batches"
    with runs.engine(batch_parent=batch_parent) as engine:
        with engine.with_frame(frame) as frame_runs:
            frame_runs.values("december_ssi_amounts")(donor, {})
            frame_runs.values("medicaid_eligibility")(acs, acs_take_up)
            with pytest.raises(
                RuntimeError, match="neither the steps' first run's nor its complement"
            ):
                frame_runs.values("medicaid_eligibility")(
                    donor & ~in_first_household, {}
                )
        assert [record["batch_files"] for record in frame_runs.records] == [
            "written",
            "reused",
        ]
        assert len(list(batch_parent.iterdir())) == 2
        fewer_persons = frame.select(~in_first_household)
        with engine.with_frame(fewer_persons) as fewer_runs:
            with pytest.raises(
                RuntimeError, match="a frame whose persons are not those"
            ):
                fewer_runs.values("december_ssi_amounts")(
                    donor[~in_first_household], {}
                )
        assert fewer_runs.records == []
    assert not batch_parent.exists()


def test_local_snap_runs_give_the_national_run_s_values(monkeypatch, tmp_path) -> None:
    """In this process, a SNAP run over a view gives each SPM unit the value
    the national release tool's SNAP run (``_snap_spm_unit_eligibility`` with
    ``benefit_month_share``) gives it over the same prepared view, in the
    view's SPM-unit order. The frame is the one the three steps hand on:
    preparing a SNAP view refuses rows whose SSI and Medicaid take-up is not
    assigned."""

    steps = _AllSteps(monkeypatch, tmp_path)
    frame, _receipts, _calls = steps.run(label="assigned")
    everyone = np.ones(frame.n("person"), dtype=bool)
    view = take_up_engine_view(frame, everyone, {}, entity="spm_unit")
    view = steps.module._prepass_view_contract(view, summary_path=steps.summary_path)
    with (
        steps.engine(batch_parent=tmp_path / "batches-local") as engine,
        engine.with_frame(frame) as runs,
    ):
        local = runs.values(SNAP_ELIGIBILITY_RUN)(everyone, {})
    [record] = runs.records
    assert (record["run"], record["plan"]) == (SNAP_ELIGIBILITY_RUN, None)
    assert record["spm_units"] == frame.n("spm_unit")
    national = steps.release._snap_spm_unit_eligibility(
        view,
        maximum_microsim_batch_size=_STAGING_HH_CHUNK,
        refuse_population_aggregates=True,
        benefit_month_share=True,
    )
    assert local.dtype == national.dtype == np.float64
    np.testing.assert_array_equal(
        local.index.to_numpy(), frame.table("spm_unit")["spm_unit_id"].to_numpy()
    )
    np.testing.assert_array_equal(local.to_numpy(), national)


def test_a_local_aca_run_gives_the_national_aca_source_input_table(
    monkeypatch, tmp_path
) -> None:
    """In this process, an ACA run over a view gives the table the national
    release tool's ACA source-input run (``_aca_source_tax_unit_table_batched``)
    gives over the same prepared view, byte for byte: the local tool sets the
    table up, places each batch's columns by tax-unit ID and adds the state
    take-up rates with the national tool's helpers, and runs each batch with
    its per-batch function. The frame is the one the ACA step is given, after
    the SSI and Medicaid step."""

    steps = _AllSteps(monkeypatch, tmp_path)
    with (
        open_local_check_run(steps.module, tmp_path / "gates"),
        steps.engine(batch_parent=tmp_path / "batches-step") as engine,
    ):
        frame, _ = steps.module._with_local_ssi_medicaid_take_up(
            steps.frame(),
            seed=5,
            targets=copy.deepcopy(steps.stand_ins.SSI_MEDICAID_TARGETS),
            engine=engine,
        )
    tables = steps.stand_ins.ACA_TARGET_TABLES["target_tables"]
    everyone = np.ones(frame.n("person"), dtype=bool)
    with (
        steps.engine(batch_parent=tmp_path / "batches-local") as engine,
        engine.with_frame(frame) as runs,
    ):
        local = runs.aca_tax_units()(everyone, {}, tables)
    [record] = runs.records
    assert (record["run"], record["plan"]) == (_ACA_RUN, None)
    view = take_up_engine_view(frame, everyone, {}, entity="tax_unit")
    view = steps.module._prepass_view_contract(view, summary_path=steps.summary_path)
    national = steps.release._aca_source_tax_unit_table_batched(
        view,
        tables,
        maximum_microsim_batch_size=_STAGING_HH_CHUNK,
        refuse_population_aggregates=True,
    )
    pd.testing.assert_frame_equal(local, national)
    assert canonical_result_bytes(local) == canonical_result_bytes(national)


# ---------------------------------------------------------------------------
# The national release tool's batch loops and per-batch functions
# ---------------------------------------------------------------------------


def test_the_snap_batch_loop_places_each_batch_by_spm_unit(monkeypatch) -> None:
    """The national SNAP loop hands each household batch, with the month
    share option, to the per-batch function a pool worker runs, and places
    its values by SPM unit id."""

    load_tool_module()
    import build_us_fiscal_refresh_release as release

    calls: list[tuple] = []

    def per_batch(
        batch_frame,
        *,
        refuse_population_aggregates,
        batch,
        batches,
        benefit_month_share,
    ):
        unit = batch_frame.table("spm_unit")
        calls.append((tuple(unit["spm_unit_id"]), benefit_month_share, batch, batches))
        return unit["spm_unit_id"].to_numpy(), unit["spm_unit_id"].to_numpy() / 10.0

    monkeypatch.setattr(release, "_snap_eligibility_batch", per_batch)
    values = release._snap_spm_unit_eligibility(
        _batch_loop_frame(),
        maximum_microsim_batch_size=2,
        refuse_population_aggregates=True,
        benefit_month_share=True,
    )
    assert calls == [((1, 2), True, 1, 3), ((3, 4), True, 2, 3), ((5,), True, 3, 3)]
    assert values.dtype == np.float64
    np.testing.assert_array_equal(values, np.arange(1, 6) / 10.0)


def _batch_loop_frame() -> Frame:
    """Five households of one or two persons, persons out of household order."""

    person_household = np.asarray([3, 1, 1, 2, 5, 4, 4], dtype=np.int64)
    person = pd.DataFrame(
        {
            "person_id": np.asarray([70, 10, 11, 20, 50, 40, 41], dtype=np.int64),
            "person_household_id": person_household,
            "value": np.asarray([7.0, 1.0, 1.5, 2.0, 5.0, 4.0, 4.5]),
        }
    )
    tables = {"person": person}
    for entity in US_SCHEMA.entities:
        if entity in ("person", "household"):
            continue
        person[f"person_{entity}_id"] = person_household
        tables[entity] = pd.DataFrame({f"{entity}_id": np.arange(1, 6)})
    tables["household"] = pd.DataFrame({"household_id": np.arange(1, 6)})
    return Frame(
        tables, US_SCHEMA, {"household": Weights(np.ones(5), WeightKind.DESIGN)}
    )


def test_a_write_that_fails_partway_removes_both_batch_directories(
    monkeypatch, tmp_path
) -> None:
    """A batch file write that fails partway (a full disk, at the second
    batch of the ACS households' set, which the step's first run writes after
    the donor households' set) stops the step with its error and leaves no
    batch directory: neither the failing set's, with the one file written
    before the failure, nor the donor households' set's. Everything else in
    the parent stays."""

    runs = _TakeUpRuns(monkeypatch, tmp_path)
    batch_parent = tmp_path / "checkpoint"
    batch_parent.mkdir()
    kept = batch_parent / "kept.json"
    kept.write_text("{}")
    files_before_failure: list[list[str]] = []
    sets_written: list[Path] = []
    own_files = runs.module.HouseholdBatchFiles

    class _DiskFillsAtTheSecondSetsSecondBatch(own_files):
        def __init__(self, directory, batches, **options) -> None:
            sets_written.append(Path(directory))

            def written_until_the_disk_fills():
                for position, batch in enumerate(batches):
                    if len(sets_written) == 2 and position == 1:
                        files_before_failure.append(
                            sorted(path.name for path in Path(directory).iterdir())
                        )
                        raise OSError(28, "No space left on device")
                    yield batch

            super().__init__(directory, written_until_the_disk_fills(), **options)

    monkeypatch.setattr(
        runs.module, "HouseholdBatchFiles", _DiskFillsAtTheSecondSetsSecondBatch
    )
    with pytest.raises(OSError, match="No space left on device"):
        runs.run(
            label="disk-fills",
            workers=_planning(runs.module, "2"),
            batch_parent=batch_parent,
        )
    assert len(sets_written) == 2
    assert files_before_failure == [["batch-00000.pickle"]]
    assert sorted(batch_parent.iterdir()) == [kept]


@pytest.mark.parametrize(
    ("loop_name", "batch_name", "dtype"),
    [
        ("_ssi_person_uncapped_amount", "_december_ssi_batch", np.float64),
        ("_medicaid_person_eligibility", "_medicaid_eligibility_batch", np.bool_),
    ],
)
def test_each_batch_loop_computes_each_batch_with_its_per_batch_function(
    monkeypatch, loop_name, batch_name, dtype
) -> None:
    """The loop hands each household batch, numbered, with the refusal
    setting, to the per-batch function a pool worker runs, and places its
    values by person id."""

    # Loading the local tool puts the tools directory on ``sys.path``, so
    # the test runs on its own as well as after the step's tests.
    load_tool_module()
    import build_us_fiscal_refresh_release as release

    assert callable(getattr(release, batch_name, None)), batch_name
    calls: list[tuple] = []

    def per_batch(batch_frame, *, refuse_population_aggregates, batch, batches):
        person = batch_frame.table("person")
        calls.append(
            (
                tuple(batch_frame.table("household")["household_id"]),
                tuple(person["person_id"]),
                refuse_population_aggregates,
                batch,
                batches,
            )
        )
        return person["person_id"].to_numpy(), (
            person["value"].to_numpy() > 4.2
            if dtype is np.bool_
            else (person["value"].to_numpy() * 10.0)
        )

    monkeypatch.setattr(release, batch_name, per_batch)
    values = getattr(release, loop_name)(
        _batch_loop_frame(),
        maximum_microsim_batch_size=2,
        refuse_population_aggregates=True,
    )
    assert calls == [
        ((1, 2), (10, 11, 20), True, 1, 3),
        ((3, 4), (70, 40, 41), True, 2, 3),
        ((5,), (50,), True, 3, 3),
    ]
    raw = np.asarray([7.0, 1.0, 1.5, 2.0, 5.0, 4.0, 4.5])
    expected = raw > 4.2 if dtype is np.bool_ else raw * 10.0
    assert values.dtype == dtype
    assert np.array_equal(values, expected)


@pytest.mark.parametrize("setting", ["serial", "2"])
def test_take_up_worker_refuses_another_core(setting, monkeypatch, tmp_path):
    runs = _TakeUpRuns(monkeypatch, tmp_path)
    with (
        runs.engine(
            batch_parent=tmp_path / "batches",
            workers=_planning(runs.module, setting),
            engine_version=(runs.module._installed_engine_version(), "wrong-core"),
        ) as engine,
        pytest.raises(
            RuntimeError, match="uv.lock: expected policyengine-core .*wrong-core"
        ),
    ):
        runs.module._with_local_ssi_medicaid_take_up(
            runs.frame(), seed=5, targets=runs.targets, engine=engine
        )
