"""The SSI and Medicaid take-up step's engine runs in the shared worker pool
(tracker task 2.5 · 2).

Before materialize's chunks, ``_with_local_ssi_medicaid_take_up``
(``tools/build_us_acs_local_release.py``) runs policyengine-us four times:
``uncapped_ssi`` and ``is_medicaid_eligible`` over the donor households, then
over the ACS households. With materialize's worker plan each run writes its
view's household batches to files, once per view, and runs them in workers
of the shared pool (:mod:`microcosm.build.worker_pool`). These tests cover:

- how many workers each run plans, and their limits
  (:func:`~microcosm.build.us_runtime.local_take_up_pool.plan_local_take_up_workers`);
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

from microcosm.build.us_runtime import local_take_up_pool
from microcosm.build.us_runtime.input_run_pool import SNAP_ELIGIBILITY_RUN
from microcosm.build.us_runtime.local_materialize_pool import (
    LOCAL_MATERIALIZE_WORKERS_VARIABLE,
    MaterializeChunkFiles,
    plan_local_materialize_workers,
)
from microcosm.build.us_runtime.local_take_up_pool import (
    FootprintPeakSampler,
    LocalTakeUpWorkerPlan,
    plan_local_take_up_workers,
    take_up_worker_peak_bytes,
)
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


def _materialize_plan(value: str | None = None, *, memory_gib=128, cores=18):
    environment = {}
    if value is not None:
        environment[LOCAL_MATERIALIZE_WORKERS_VARIABLE] = value
    return plan_local_materialize_workers(
        environment,
        total_memory_bytes=memory_gib * _GIB,
        usable_cores=cores,
        batch_size=5_000,
    )


# ---------------------------------------------------------------------------
# How many workers, and their limits
# ---------------------------------------------------------------------------


def test_one_workers_planned_peak_follows_the_engine_run_size() -> None:
    """6 GiB for runs of up to 2,000 households and 8 GiB up to 5,000, as
    materialize's chunks plan; 16 GiB for more, for one run of every
    household and for a size not known (Anthony, 7 December 2026)."""

    assert [
        take_up_worker_peak_bytes(size) // _GIB
        for size in (1, 2_000, 2_001, 5_000, 5_001, 40_000, 0, None)
    ] == [6, 6, 8, 8, 16, 16, 16, 16]


def test_the_formula_counts_this_process_at_its_measured_footprint() -> None:
    """On the 128 GiB, 18-core build Mac the budget is 96 GiB. With this
    process at 20 GiB, 76 GiB remain: four workers of 16 GiB for runs of
    40,000 households, each capped at 19 GiB. With 4 cores (Modal's heavy
    class) the cores bound the count at three, capped at a third of 76 GiB."""

    plan = plan_local_take_up_workers(
        _materialize_plan(),
        parent_footprint_bytes=20 * _GIB,
        batch_size=40_000,
    )
    assert isinstance(plan, LocalTakeUpWorkerPlan)
    assert (plan.serial, plan.workers, plan.chosen_by) == (False, 4, "formula")
    assert plan.worker_peak_bytes == 16 * _GIB
    assert plan.memory_cap_bytes == 19 * _GIB
    assert plan.max_units_per_worker == 2
    assert plan.planned_peak_bytes == (20 + 4 * 16) * _GIB
    assert plan.record() == {
        "mode": "pooled",
        "chosen_by": "formula",
        "serial_reason": None,
        "workers": 4,
        "batch_size": 40_000,
        "worker_peak_bytes": 16 * _GIB,
        "memory_budget_bytes": 96 * _GIB,
        "parent_footprint_bytes": 20 * _GIB,
        "parent_planned_bytes": 20 * _GIB,
        "planned_peak_bytes": 84 * _GIB,
        "memory_cap_bytes": 19 * _GIB,
        "max_units_per_worker": 2,
    }
    line = plan.describe("Engine pre-pass uncapped_ssi")
    assert line.startswith("Engine pre-pass uncapped_ssi: up to 4 pool workers")
    assert "capped at 19.00 GiB and replaced after 2 batches" in line

    modal = plan_local_take_up_workers(
        _materialize_plan(cores=4),
        parent_footprint_bytes=20 * _GIB,
        batch_size=40_000,
    )
    assert (modal.workers, modal.memory_cap_bytes) == (3, 76 * _GIB // 3)

    small = plan_local_take_up_workers(
        _materialize_plan(),
        parent_footprint_bytes=20 * _GIB,
        batch_size=2_000,
    )
    assert (small.workers, small.worker_peak_bytes) == (12, 6 * _GIB)
    assert small.memory_cap_bytes == 76 * _GIB // 12


def test_no_room_for_one_worker_runs_the_batches_in_this_process() -> None:
    """On 32 GiB the budget is 24 GiB; beside a 20 GiB process there is no
    room for a 16 GiB worker, so the run is serial, as before the pool."""

    plan = plan_local_take_up_workers(
        _materialize_plan(memory_gib=32, cores=10),
        parent_footprint_bytes=20 * _GIB,
        batch_size=40_000,
    )
    assert plan.serial is True
    assert plan.workers is None
    assert plan.serial_reason == "no_room"
    assert plan.record()["mode"] == "serial"
    assert "batches run in this process alone (no room for one worker" in (
        plan.describe("Engine pre-pass is_medicaid_eligible")
    )
    with pytest.raises(ValueError, match="serial take-up plan starts no pool"):
        plan.pool_settings(batches=3)


def test_the_operators_count_or_serial_applies_to_the_take_up_runs() -> None:
    counted = plan_local_take_up_workers(
        _materialize_plan("3", memory_gib=32, cores=10),
        parent_footprint_bytes=30 * _GIB,
        batch_size=40_000,
    )
    assert (counted.serial, counted.workers) == (False, 3)
    assert counted.chosen_by == f"{LOCAL_MATERIALIZE_WORKERS_VARIABLE}=3"
    # No room within the budget: each worker is capped at its planned peak.
    assert counted.memory_cap_bytes == 16 * _GIB

    serial = plan_local_take_up_workers(
        _materialize_plan("serial"),
        parent_footprint_bytes=1 * _GIB,
        batch_size=100,
    )
    assert (serial.serial, serial.serial_reason) == (True, "setting")
    assert serial.chosen_by == f"{LOCAL_MATERIALIZE_WORKERS_VARIABLE}=serial"


def test_a_footprint_that_cannot_be_read_is_planned_at_six_gib() -> None:
    plan = plan_local_take_up_workers(
        _materialize_plan(), parent_footprint_bytes=None, batch_size=40_000
    )
    assert plan.parent_planned_bytes == 6 * _GIB
    assert plan.parent_footprint_bytes is None
    assert plan.workers == 5
    assert plan.memory_cap_bytes == 18 * _GIB


def test_the_printed_plan_says_whether_its_planned_peak_is_within_the_budget() -> None:
    """An operator's count can plan above the budget, and the printed plan
    says so, as materialize's does; the formula's plan is within it. A run
    size that is not known is printed as such, and a size of 0 or below, one
    batch of every household, as that."""

    operator = plan_local_take_up_workers(
        _materialize_plan("3", memory_gib=32),
        parent_footprint_bytes=20 * _GIB,
        batch_size=40_000,
    )
    assert operator.planned_peak_bytes > operator.memory_budget_bytes
    assert "above the budget of" in operator.describe("Engine pre-pass uncapped_ssi")
    formula = plan_local_take_up_workers(
        _materialize_plan(), parent_footprint_bytes=20 * _GIB, batch_size=40_000
    )
    assert formula.planned_peak_bytes <= formula.memory_budget_bytes
    assert "within the budget of" in formula.describe("Engine pre-pass uncapped_ssi")
    size_not_known = plan_local_take_up_workers(
        _materialize_plan(), parent_footprint_bytes=20 * _GIB, batch_size=None
    )
    assert "of a size not known" in size_not_known.describe(
        "Engine pre-pass uncapped_ssi"
    )
    for every_household in (0, -1):
        one_batch = plan_local_take_up_workers(
            _materialize_plan(),
            parent_footprint_bytes=20 * _GIB,
            batch_size=every_household,
        )
        assert "engine runs of every household" in one_batch.describe(
            "Engine pre-pass uncapped_ssi"
        ), every_household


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


def test_the_pool_starts_no_more_workers_than_batches_and_hands_on_the_lock_check(
    monkeypatch,
) -> None:
    import microcosm.build.us_runtime.take_up_contract as take_up_contract

    monkeypatch.setattr(
        take_up_contract,
        "us_engine_abi_lock_check_environment",
        lambda: {"MICROCOSM_TEST_LOCK_CHECK": "checked"},
    )
    plan = plan_local_take_up_workers(
        _materialize_plan(), parent_footprint_bytes=20 * _GIB, batch_size=40_000
    )
    settings = plan.pool_settings(batches=2)
    assert settings.workers == 2
    assert settings.memory_cap_bytes == 19 * _GIB
    assert settings.max_units_per_worker == 2
    assert settings.worker_environment == {"MICROCOSM_TEST_LOCK_CHECK": "checked"}
    assert plan.pool_settings(batches=9).workers == 4


def test_new_batches_and_worker_starts_wait_for_a_worker_s_peak_of_free_memory(
    monkeypatch,
) -> None:
    """The pool's settings carry one worker's planned peak for the run's
    batch size, 6 GiB up to 2,000 households, 8 GiB up to 5,000 and 16 GiB
    above, so new batches and worker starts wait while free memory, less what
    busy workers may still grow by, is below it, as in materialize's pool and
    the build's other pools (tracker task 2.6 · 3; Anthony, 11 December 2026).
    The printed plan says so; a serial plan starts no pool."""

    import microcosm.build.us_runtime.take_up_contract as take_up_contract

    monkeypatch.setattr(
        take_up_contract, "us_engine_abi_lock_check_environment", lambda: {}
    )
    for batch_size, peak_gib in ((2_000, 6), (5_000, 8), (40_000, 16)):
        plan = plan_local_take_up_workers(
            _materialize_plan(),
            parent_footprint_bytes=20 * _GIB,
            batch_size=batch_size,
        )
        settings = plan.pool_settings(batches=7)
        assert settings.planned_worker_peak_bytes == peak_gib * _GIB, batch_size
    assert plan.describe("Engine pre-pass uncapped_ssi").endswith(
        " New batches and worker starts wait while this machine's free memory, "
        "less what busy workers may still grow by to reach 16.00 GiB each, is "
        "below 16.00 GiB."
    )
    serial = plan_local_take_up_workers(
        _materialize_plan("serial"),
        parent_footprint_bytes=20 * _GIB,
        batch_size=40_000,
    )
    assert "free memory" not in serial.describe("Engine pre-pass uncapped_ssi")


# ---------------------------------------------------------------------------
# A pooled step against a serial step
# ---------------------------------------------------------------------------

#: Households per engine run: the 40 donor households in one batch, the 600
#: ACS households in six.
_HH_CHUNK = 100
_DONOR_HOUSEHOLDS, _ACS_HOUSEHOLDS = 40, 600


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


def _pooled_plan(value: str):
    return plan_local_materialize_workers(
        {LOCAL_MATERIALIZE_WORKERS_VARIABLE: value},
        total_memory_bytes=64 * _GIB,
        usable_cores=8,
        batch_size=5_000,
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
            )
        engines = call_log(log_directory)
        for events in engines.values():
            for event in events:
                event["variable"] = _VARIABLE_OF_RUN[event["run"]]
                event["ssi_dtype"] = event["dtypes"].get(f"person.{_SSI}")
        return result, receipt, engines

    def pooled(self, workers: int, *, label: str, hh_chunk: int = _HH_CHUNK):
        batch_directory = self.tmp_path / f"batches-{label}"
        result, receipt, engines = self.run(
            label=label,
            workers=_pooled_plan(str(workers)),
            batch_directory=batch_directory,
            hh_chunk=hh_chunk,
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


def test_views_that_fit_in_one_batch_give_the_serial_assignment(
    monkeypatch, tmp_path
) -> None:
    """With ``--hh-chunk`` above each view's households every run is one
    batch: a worker computes a selection of all the view's households, where
    the serial loop computes the view itself. The assignment is the same."""

    runs = _TakeUpRuns(monkeypatch, tmp_path)
    serial_result, serial_receipt, _ = runs.run(label="serial", hh_chunk=1_000)
    serial = runs.outputs(serial_result, serial_receipt, label="serial")
    result, receipt, engines = runs.pooled(2, label="two", hh_chunk=1_000)
    assert os.getpid() not in engines
    engine_runs = receipt["engine_prepass"].get("engine_runs")
    assert engine_runs is not None
    assert [entry["batches"] for entry in engine_runs] == [1, 1, 1, 1]
    pooled = runs.outputs(result, receipt, label="pooled")
    assert canonical_result_bytes(pooled) == canonical_result_bytes(serial)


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

    assert writes == [1, _ACS_HOUSEHOLDS // _HH_CHUNK]
    assert os.getpid() not in engines
    frame = runs.frame()
    household_ids = frame.table("household")["household_id"].to_numpy()
    donor = household_ids[:_DONOR_HOUSEHOLDS]
    acs = household_ids[_DONOR_HOUSEHOLDS:]
    expected = Counter()
    for variable in ("uncapped_ssi", "is_medicaid_eligible"):
        expected[(variable, 1, 1, tuple(int(value) for value in donor))] += 1
    batches = len(acs) // _HH_CHUNK
    for variable in ("uncapped_ssi", "is_medicaid_eligible"):
        for batch in range(batches):
            households = acs[batch * _HH_CHUNK : (batch + 1) * _HH_CHUNK]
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
            if event["batches"] > 1:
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
    assert [entry["batches"] for entry in engine_runs] == [1, 1, 6, 6]
    assert [entry["batch_files"] for entry in engine_runs] == [
        "written",
        "reused",
        "written",
        "reused",
    ]
    for entry in engine_runs:
        assert entry["plan"]["mode"] == "pooled"
        assert entry["plan"]["workers"] == 2
        assert entry["plan"]["batch_size"] == _HH_CHUNK
        assert entry["plan"]["worker_peak_bytes"] == 6 * _GIB
        assert entry["pool_workers"] == min(2, entry["batches"])
        assert entry["pool"]["units_completed"] == entry["batches"]
        assert list(entry["pool"]["failed_attempts"]) == []
        stats = entry["batch_stats"]
        assert [stat["batch"] for stat in stats] == list(range(1, entry["batches"] + 1))
        assert sum(stat["persons"] for stat in stats) == entry["persons"]
        assert os.getpid() not in {stat["worker_pid"] for stat in stats}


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
        workers=_pooled_plan("serial"),
        batch_directory=batch_directory,
    )
    assert set(engines) == {os.getpid()}
    assert not batch_directory.exists()
    engine_runs = receipt["engine_prepass"].get("engine_runs")
    assert engine_runs is not None
    assert [entry["plan"]["mode"] for entry in engine_runs] == ["serial"] * 4
    assert {entry["plan"]["serial_reason"] for entry in engine_runs} == {"setting"}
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
            workers=_pooled_plan("2"),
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

    def run(self, *, label: str, workers=None, batch_directory=None):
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
            )
        return result, receipt, call_log(log_directory)

    def pooled(self, workers: int, *, label: str):
        batch_directory = self.tmp_path / f"snap-batches-{label}"
        result, receipt, engines = self.run(
            label=label,
            workers=_pooled_plan(str(workers)),
            batch_directory=batch_directory,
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
    assert [entry["batches"] for entry in engine_runs] == [1, 6]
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
    assert len(events) == 7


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
