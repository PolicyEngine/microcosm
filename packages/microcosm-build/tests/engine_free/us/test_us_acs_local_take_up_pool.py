"""The SSI and Medicaid take-up step's engine runs in the shared worker pool
(tracker task 2.5 · 2).

Before materialize's chunks, ``_with_local_ssi_medicaid_take_up``
(``tools/build_us_acs_local_release.py``) runs policyengine-us four times:
``uncapped_ssi`` and ``is_medicaid_eligible`` over the donor households, then
over the ACS households. With materialize's worker plan each run writes its
view's household batches to files, once per view, and runs them in workers
of the shared pool (:mod:`microcosm.build.worker_pool`). These tests cover:

- that the shared pooled-stage planner plans each run when it starts
  (:data:`microcosm.build.pool_planner.LOCAL_AREA_STAGES`, tracker task
  3.1 · 2), and that a run of one batch, or with no room for one worker,
  runs in the step's process;
- the assignment file's bytes, its digest and the take-up columns of a pooled
  step against a serial step, at one, two and three workers;
- that the batch files are written once per view, and that the Medicaid run
  over the ACS households sees the SSI take-up the step assigned;
- that each worker runs only its own batches, and the step's process none;
- the run records, a serial setting, a failing batch, and the batch files an
  earlier run left;
- that new batches and worker starts wait for free memory, and a run held
  for it still gives the serial step's assignment;
- that the national release tool's batch loops compute each batch with the
  per-batch functions the workers run;
- the SNAP take-up step's runs (``_with_local_snap_take_up``, microcosm#1712
  part B), whose values are placed by SPM unit.

Stand-ins (:mod:`test_support.microcosm_build.us_pool_stand_ins`) replace the
per-batch functions in each worker and in this process, so no test here needs
policyengine-us. Their values come from a digest of each batch they are
handed, so a pooled step gives the serial step's assignment only when each
worker is handed the batch the serial step's batch loop hands its own
per-batch function.
"""

from __future__ import annotations

import importlib.util
import os
import re
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build import stage_cost_model
from microcosm.build.stage_cost_model import read_stage_cost_model_document
from microcosm.build.us_runtime import local_take_up_pool
from microcosm.build.us_runtime.input_run_pool import SNAP_ELIGIBILITY_RUN
from microcosm.build.us_runtime.local_materialize_pool import MaterializeChunkFiles
from microcosm.build.us_runtime.local_take_up_pool import FootprintPeakSampler
from microcosm.build.worker_pool import WorkerPoolUnitError
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_acs_local_release_tool import (
    armed_local_gate_battery,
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
_SSI = "takes_up_ssi_if_eligible"
#: The engine variable of each stand-in run the step calls.
_VARIABLE_OF_RUN = {
    "december_ssi_amounts": "uncapped_ssi",
    "medicaid_eligibility": "is_medicaid_eligible",
}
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


def test_the_footprint_sampler_reads_while_entered_and_stops_its_thread(
    monkeypatch,
) -> None:
    """It reads on entry, from its thread while the batch runs, and on exit;
    its thread stops when the batch raises; with no reading it has no peak."""

    readings = iter(range(1, 1_000_000))
    monkeypatch.setattr(
        local_take_up_pool, "process_memory_bytes", lambda _pid: next(readings)
    )
    with pytest.raises(RuntimeError, match="the batch failed"):
        with FootprintPeakSampler(interval_seconds=0.01) as sampler:
            deadline = time.monotonic() + 30
            while sampler.peak_bytes < 3 and time.monotonic() < deadline:
                time.sleep(0.01)
            during = sampler.peak_bytes
            raise RuntimeError("the batch failed")
    # The entry reading is 1; the thread's readings came after it.
    assert during >= 3
    # Each reading is larger than the one before, so the exit reading, the
    # last, is the peak.
    assert sampler.peak_bytes > during
    assert not [
        thread
        for thread in threading.enumerate()
        if thread.name == "take-up-footprint-reader"
    ]
    monkeypatch.setattr(local_take_up_pool, "process_memory_bytes", lambda _pid: None)
    with FootprintPeakSampler(interval_seconds=0.01) as unreadable:
        time.sleep(0.05)
    assert unreadable.peak_bytes is None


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


class _ViewWithNoHouseholds:
    """A prepared view with no households, as far as a take-up engine run
    reads it."""

    entities = ()

    def n(self, entity: str) -> int:
        return 0


def test_a_view_with_no_households_plans_no_pool(monkeypatch, tmp_path) -> None:
    """A view with no households has no batch to plan (review round 1 of
    tracker task 3.1 · 2): the run computes it in this process, sends no
    plan to ``report_pool`` and records none, rather than a plan of one
    batch that never existed."""
    module = load_tool_module()
    import build_us_fiscal_refresh_release as release

    monkeypatch.setattr(
        module, "_prepass_view_contract", lambda view, *, summary_path: None
    )
    loop_calls: list[int] = []

    def empty_loop(view, **options):
        loop_calls.append(view.n("household"))
        return np.zeros(0, dtype=np.float64)

    monkeypatch.setattr(release, "_ssi_person_uncapped_amount", empty_loop)
    reports: list[str] = []
    with module._TakeUpEngineRuns(
        summary_path=tmp_path / "staging.summary.json",
        hh_chunk=_HH_CHUNK,
        workers=_planning(module, "2"),
        batch_directory=tmp_path / "batches",
        report_pool=lambda stage_name, record: reports.append(stage_name),
    ) as engine:
        values = engine.values(_ViewWithNoHouseholds(), variable="uncapped_ssi")
    assert len(values) == 0
    assert loop_calls == [0]
    assert reports == []
    [record] = engine.records
    assert record["plan"] is None
    assert (record["households"], record["persons"]) == (0, 0)
    assert "batches" not in record


# ---------------------------------------------------------------------------
# A pooled step against a serial step
# ---------------------------------------------------------------------------

#: Households per engine run: the 200 donor households in two batches, the
#: 600 ACS households in six. A run of one batch runs in the step's process
#: (tracker task 3.1 · 2), so each view has more than one.
_HH_CHUNK = 100
_DONOR_HOUSEHOLDS, _ACS_HOUSEHOLDS = 200, 600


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
    """The stand-in engine shared by a serial step and pooled steps."""

    def __init__(self, monkeypatch, tmp_path) -> None:
        self.module = load_tool_module()
        import build_us_fiscal_refresh_release as release

        self.release = release
        self.monkeypatch = monkeypatch
        self.tmp_path = tmp_path
        self.fixtures = _take_up_fixtures()
        frame = self.fixtures._frame(
            n_donor=_DONOR_HOUSEHOLDS, n_acs_households=_ACS_HOUSEHOLDS
        )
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
        monkeypatch.setattr(self.module, "_formula_owned_columns", lambda view: set())
        monkeypatch.setattr(
            self.module, "fill_reviewed_nulls", lambda frame, path, **options: None
        )
        # This process's per-batch functions, which a serial step's batch
        # loops call.
        install_stand_ins(release, monkeypatch)

    def frame(self) -> Frame:
        return self.fixtures._frame(
            n_donor=_DONOR_HOUSEHOLDS, n_acs_households=_ACS_HOUSEHOLDS
        )

    def run(
        self,
        *,
        label: str,
        workers=None,
        batch_directory=None,
        hh_chunk: int = _HH_CHUNK,
        report_pool=None,
    ):
        """The step, with each process's stand-in calls, each with the engine
        variable it computed."""

        log_directory = self.tmp_path / f"engine-log-{label}"
        log_directory.mkdir()
        self.monkeypatch.setenv(CALL_LOG, str(log_directory))
        # Materialize arms the gate battery the step's signal check goes
        # through (microcosm#1585 item 11); each run here arms its own.
        with armed_local_gate_battery(self.module, self.tmp_path / f"gates-{label}"):
            result, receipt = self.module._with_local_ssi_medicaid_take_up(
                self.frame(),
                seed=5,
                targets=self.targets,
                summary_path=self.tmp_path / "staging.summary.json",
                hh_chunk=hh_chunk,
                workers=workers,
                batch_directory=batch_directory,
                worker_setup=install_stand_ins_in_worker,
                **({} if report_pool is None else {"report_pool": report_pool}),
            )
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
        batch_directory = self.tmp_path / f"batches-{label}"
        result, receipt, engines = self.run(
            label=label,
            workers=_planning(self.module, str(workers)),
            batch_directory=batch_directory,
            hh_chunk=hh_chunk,
            report_pool=report_pool,
        )
        assert not batch_directory.exists(), label
        return result, receipt, engines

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
    """With ``--hh-chunk`` above each view's households every run is one
    batch, and the shared planner runs a run of one batch in this process
    (tracker task 3.1 · 2): no batch file is written, no worker starts, the
    plan says why, and the assignment is the serial step's."""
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
        assert "batches" not in entry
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
    stages = {
        "uncapped_ssi": "december_ssi_amounts",
        "is_medicaid_eligible": "medicaid_eligibility",
    }
    for entry in engine_runs:
        plan = entry["plan"]
        assert plan["stage"] == stages[entry["variable"]]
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
    batch_directory = tmp_path / "batches-small"
    result, receipt, engines = runs.run(
        label="small",
        workers=_planning(runs.module, memory_gib=4),
        batch_directory=batch_directory,
    )
    assert set(engines) == {os.getpid()}
    assert not batch_directory.exists()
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


def test_each_view_is_written_once_and_each_worker_runs_only_its_batches(
    monkeypatch, tmp_path
) -> None:
    """The donor batches are written once for both donor runs, and the ACS
    batches once for both ACS runs. Each worker runs whole batches of one
    view, and every batch of every run runs once, in a worker."""

    runs = _TakeUpRuns(monkeypatch, tmp_path)
    writes: list[int] = []
    own_write = MaterializeChunkFiles.write.__func__

    def counted_write(cls, directory, chunks):
        files = own_write(cls, directory, chunks)
        writes.append(len(files))
        return files

    monkeypatch.setattr(MaterializeChunkFiles, "write", classmethod(counted_write))
    _result, _receipt, engines = runs.pooled(3, label="three")

    assert writes == [_DONOR_HOUSEHOLDS // _HH_CHUNK, _ACS_HOUSEHOLDS // _HH_CHUNK]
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


def test_the_acs_medicaid_run_sees_the_ssi_take_up_the_step_assigned(
    monkeypatch, tmp_path
) -> None:
    """Its batches are the files the ACS SSI run wrote, with each missing SSI
    cell read as True; each of its jobs carries the batch's SSI take-up as
    the step assigned it, and the worker reads that, with the dtype a serial
    step's engine reads."""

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
    runs = _TakeUpRuns(monkeypatch, tmp_path)
    _result, receipt, _engines = runs.pooled(2, label="two")
    engine_runs = receipt["engine_prepass"].get("engine_runs")
    assert engine_runs is not None
    assert [entry["variable"] for entry in engine_runs] == [
        "uncapped_ssi",
        "is_medicaid_eligible",
        "uncapped_ssi",
        "is_medicaid_eligible",
    ]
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
        "written",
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
        stats = entry["batch_stats"]
        assert [stat["batch"] for stat in stats] == list(range(1, entry["batches"] + 1))
        assert sum(stat["persons"] for stat in stats) == entry["persons"]
        assert os.getpid() not in {stat["worker_pid"] for stat in stats}


def test_each_run_reports_its_plan_then_its_pool_under_its_pool_s_name(
    monkeypatch, tmp_path
) -> None:
    """Tracker task 3.1 · 2: each engine run hands ``report_pool`` its plan
    before any batch file is written, and its plan and pool's report once
    the pool has closed, under the name the release build gives the run of
    the same pass. The report is the planner's pool record
    (``pool_report_record``), with the largest footprint read from any
    worker."""

    from microcosm.build import worker_pool
    from microcosm.build.pool_planner import LOCAL_AREA_STAGES

    pool_report_record = worker_pool.pool_report_record

    runs = _TakeUpRuns(monkeypatch, tmp_path)
    batch_directory = tmp_path / "batches-two"
    reports: list[tuple[str, dict, int]] = []

    def report_pool(pool_name: str, record: dict) -> None:
        files = len(list(batch_directory.iterdir())) if batch_directory.exists() else 0
        reports.append((pool_name, record, files))

    _result, receipt, _engines = runs.pooled(2, label="two", report_pool=report_pool)

    engine_runs = receipt["engine_prepass"]["engine_runs"]
    names = {
        "uncapped_ssi": "december_ssi_amounts",
        "is_medicaid_eligible": "medicaid_eligibility",
    }
    assert set(names.values()) <= set(LOCAL_AREA_STAGES)
    expected_names = []
    for entry in engine_runs:
        expected_names += [names[entry["variable"]]] * 2
    assert [name for name, _record, _files in reports] == expected_names
    report_keys = set(pool_report_record(_a_pool_report()))
    for index, entry in enumerate(engine_runs):
        (_name, planned, _files_then), (_same, closed, _files_after) = reports[
            2 * index : 2 * index + 2
        ]
        assert planned == {"plan": entry["plan"]}
        assert closed["plan"] == entry["plan"]
        assert set(closed["pool"]) == report_keys
        assert closed["pool"]["units_completed"] == entry["batches"]
        assert closed["pool"]["peak_worker_memory_bytes"] > 0
    # Each plan arrives before its run writes any batch file: the donor SSI
    # run's before the donor view's two files, and the ACS SSI run's while
    # the donor view's files are still there, before the ACS view's six.
    assert [files for _name, record, files in reports if "pool" not in record] == [
        0,
        2,
        2,
        6,
    ]


def test_a_run_planned_in_this_process_reports_only_its_plan(
    monkeypatch, tmp_path
) -> None:
    runs = _TakeUpRuns(monkeypatch, tmp_path)
    reports: list[tuple[str, dict]] = []
    runs.run(
        label="serial-setting",
        workers=_planning(runs.module, "serial"),
        batch_directory=tmp_path / "batches-serial",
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


def test_the_receipt_records_each_workers_peak(monkeypatch, tmp_path) -> None:
    """Each batch records the largest footprint its worker reached while the
    batch ran, and each run records each worker's peak, the largest over its
    batches (Anthony, 7 December 2026)."""

    runs = _TakeUpRuns(monkeypatch, tmp_path)
    _result, receipt, _engines = runs.pooled(2, label="two")
    engine_runs = receipt["engine_prepass"].get("engine_runs")
    assert engine_runs is not None
    for entry in engine_runs:
        peaks = entry.get("worker_peak_gb")
        assert peaks is not None, entry["variable"]
        batch_peaks: dict[str, list[float]] = {}
        for stat in entry["batch_stats"]:
            assert stat["worker_peak_gb"] >= stat["worker_footprint_gb"] > 0
            batch_peaks.setdefault(str(stat["worker_pid"]), []).append(
                stat["worker_peak_gb"]
            )
        assert peaks == {pid: max(values) for pid, values in batch_peaks.items()}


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
    variables = [entry["variable"] for entry in engine_runs]
    assert variables == [
        "uncapped_ssi",
        "is_medicaid_eligible",
        "uncapped_ssi",
        "is_medicaid_eligible",
    ]
    for entry in engine_runs:
        label = f"{entry['variable']} over {entry['households']} households"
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
        worker_pids = [stat["worker_pid"] for stat in entry["batch_stats"]]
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
    assert len(hold_lines) == 2 * len(variables), printed
    for position, variable in enumerate(variables):
        started, stopped = hold_lines[2 * position : 2 * position + 2]
        assert started == (
            f"Engine pre-pass {variable} holds new units and worker starts: "
            "1.00 GiB free memory, less 0.00 GiB that busy workers may still "
            "grow by, is below one worker's planned peak of 6.00 GiB."
        )
        assert stopped.startswith(
            f"Engine pre-pass {variable} stopped holding for free memory after "
        )
        assert stopped.endswith(" s: the run ended.")


def test_a_serial_setting_runs_the_step_here_with_no_batch_file(
    monkeypatch, tmp_path
) -> None:
    runs = _TakeUpRuns(monkeypatch, tmp_path)
    batch_directory = tmp_path / "batches-serial"
    batch_directory.mkdir()
    left = batch_directory / "chunk-00000.pickle"
    left.write_bytes(b"an earlier run's batch file")
    result, receipt, engines = runs.run(
        label="serial-setting",
        workers=_planning(runs.module, "serial"),
        batch_directory=batch_directory,
    )
    assert set(engines) == {os.getpid()}
    assert not batch_directory.exists()
    engine_runs = receipt["engine_prepass"].get("engine_runs")
    assert engine_runs is not None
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
    runs = _TakeUpRuns(monkeypatch, tmp_path)
    failing = int(runs.frame().table("household")["household_id"].iloc[-1])
    monkeypatch.setenv(FAIL_ON_HOUSEHOLD, str(failing))
    with pytest.raises(Exception) as caught:
        runs.pooled(2, label="failing")
    # A worker's failure, not this process's.
    assert isinstance(caught.value, WorkerPoolUnitError), repr(caught.value)
    assert re.search(
        r"Engine pre-pass uncapped_ssi batch 6/6 failed in worker \d+: .*"
        f"the stand-in engine refuses household {failing}",
        str(caught.value),
    )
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
    batch_directory = tmp_path / "batches-refused"
    with pytest.raises(BaseException) as pooled:
        runs.run(
            label="pooled-refused",
            workers=_planning(runs.module, "2"),
            batch_directory=batch_directory,
        )
    assert isinstance(pooled.value, SystemExit), repr(pooled.value)
    assert str(pooled.value) == str(serial.value)
    assert not batch_directory.exists()


def test_batch_files_an_earlier_run_left_are_removed_before_the_step(
    monkeypatch, tmp_path
) -> None:
    runs = _TakeUpRuns(monkeypatch, tmp_path)
    batch_directory = tmp_path / "batches-two"
    batch_directory.mkdir()
    (batch_directory / "chunk-00007.pickle").write_bytes(b"an earlier run's file")
    _result, receipt, _engines = runs.pooled(2, label="two")
    engine_runs = receipt["engine_prepass"].get("engine_runs")
    assert engine_runs is not None
    assert engine_runs[0]["batch_files"] == "written"
    assert not batch_directory.exists()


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
    """The SNAP take-up step on the stand-in engine, serial or pooled. Its
    engine runs return a value per SPM unit, placed by SPM unit."""

    def __init__(self, monkeypatch, tmp_path) -> None:
        self.module = load_tool_module()
        import build_us_fiscal_refresh_release as release

        self.monkeypatch = monkeypatch
        self.tmp_path = tmp_path
        self.fixtures = _snap_fixtures()
        self.targets = {
            "state_targets": self.fixtures._targets(self.frame()),
            "fill_propensity": self.fixtures._propensity(),
            "fill_propensity_source": dict(self.fixtures.SOURCE),
        }
        monkeypatch.setattr(self.module, "_formula_owned_columns", lambda view: set())
        monkeypatch.setattr(
            self.module, "fill_reviewed_nulls", lambda frame, path, **options: None
        )
        # This process's engine, for a serial step: the national batch loop
        # calls the per-batch function the workers run.
        install_stand_ins(release, monkeypatch)

    def frame(self) -> Frame:
        return self.fixtures._frame(
            n_donor=_DONOR_HOUSEHOLDS, n_acs_households=_ACS_HOUSEHOLDS
        )

    def run(self, *, label: str, workers=None, batch_directory=None, report_pool=None):
        log_directory = self.tmp_path / f"snap-engine-log-{label}"
        log_directory.mkdir()
        self.monkeypatch.setenv(CALL_LOG, str(log_directory))
        # Materialize arms the gate battery the step's signal check goes
        # through (microcosm#1585 item 11); each run here arms its own.
        with armed_local_gate_battery(
            self.module, self.tmp_path / f"snap-gates-{label}"
        ):
            result, receipt = self.module._with_local_snap_take_up(
                self.frame(),
                seed=5,
                targets=self.targets,
                summary_path=self.tmp_path / "staging.summary.json",
                hh_chunk=_HH_CHUNK,
                workers=workers,
                batch_directory=batch_directory,
                worker_setup=install_stand_ins_in_worker,
                **({} if report_pool is None else {"report_pool": report_pool}),
            )
        return result, receipt, call_log(log_directory)

    def pooled(self, workers: int, *, label: str, report_pool=None):
        batch_directory = self.tmp_path / f"snap-batches-{label}"
        result, receipt, engines = self.run(
            label=label,
            workers=_planning(self.module, str(workers)),
            batch_directory=batch_directory,
            report_pool=report_pool,
        )
        assert not batch_directory.exists(), label
        return result, receipt, engines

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


def test_the_snap_runs_record_their_spm_units(monkeypatch, tmp_path) -> None:
    runs = _SnapTakeUpRuns(monkeypatch, tmp_path)
    frame = runs.frame()
    result, receipt, engines = runs.pooled(2, label="two")
    engine_runs = receipt["engine_prepass"]["engine_runs"]
    assert [entry["variable"] for entry in engine_runs] == [
        "snap_benefit_month_share",
        "snap_benefit_month_share",
    ]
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
    for entry in engine_runs:
        assert entry["entity"] == "spm_unit"
        assert entry["batch_files"] == "written"
        stats = entry["batch_stats"]
        assert sum(stat["spm_units"] for stat in stats) == entry["spm_units"]
        assert sum(stat["persons"] for stat in stats) == entry["persons"]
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
