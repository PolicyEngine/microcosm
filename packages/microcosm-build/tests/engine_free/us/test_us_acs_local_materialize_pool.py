"""Materialize's household chunks in the shared worker pool (tracker task 2.5 · 1).

``prepare_materialize_chunks`` (``tools/build_us_acs_local_release.py``)
writes each household chunk, prepared as a serial run prepares it, to a file
of its own, and runs the chunks in workers of the shared pool
(:mod:`microcosm.build.worker_pool`); each worker reads only the files of its
chunks. These tests cover:

- how many workers run and their limits
  (:func:`~microcosm.build.us_runtime.local_materialize_pool.plan_local_materialize_workers`);
- the chunk files: a round trip, and the refusal of a file whose bytes changed;
- the target matrix and the district split counts of a pooled run against a
  serial run, at one and three workers, byte for byte, with the fake engine of
  ``test_us_acs_local_sparse_cd.py`` installed in each worker;
- that each worker's engines run over the households of its own chunks only,
  and the materialize process's over none;
- a chunk that fails in a worker, and what the run leaves behind;
- the frame the materialize stage keeps for its later steps.
"""

from __future__ import annotations

import importlib.util
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.local_materialize_pool import (
    LOCAL_MATERIALIZE_WORKERS_VARIABLE,
    LocalMaterializeChunk,
    LocalMaterializeWorkersError,
    MaterializeChunkFileError,
    MaterializeChunkFiles,
    plan_local_materialize_workers,
)
from microcosm.build.worker_pool import WorkerPoolUnitError
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_local_materialize_chunks import (
    assert_same_surface,
)
from test_support.microcosm_build.us_local_materialize_pool import (
    ENGINE_LOG,
    FAIL_ON_HOUSEHOLD,
    FRACTIONAL_VALUES,
    engine_log,
    install_fake_engine,
    with_fractional_fake_values,
)
from test_support.microcosm_build.worker_pool_identity import (
    assert_identical_across_worker_counts,
    canonical_result_bytes,
)

_GIB = 2**30
_PLENTY_OF_FREE_MEMORY = 1024 * _GIB


@pytest.fixture(autouse=True)
def _plenty_of_free_memory(monkeypatch):
    """A pooled run reads this machine's free memory when its pool is made
    and before each chunk and worker start, since its settings carry a planned
    worker peak (tracker task 2.6 · 3); psutil, which reads it, is not
    installed where the engine-free tests run. A reading far above any
    worker's peak holds nothing back."""

    from microcosm.build import worker_pool as worker_pool_module

    monkeypatch.setattr(
        worker_pool_module, "_free_memory_bytes", lambda: _PLENTY_OF_FREE_MEMORY
    )


def _load_sparse_cd_tests():
    """The sparse-matrix tests, for their fake engine, frame and surface."""

    spec = importlib.util.spec_from_file_location(
        "acs_local_sparse_cd_tests",
        Path(__file__).with_name("test_us_acs_local_sparse_cd.py"),
    )
    tests = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(tests)
    return tests


# ---------------------------------------------------------------------------
# How many workers, and their limits
# ---------------------------------------------------------------------------


def _plan(value: str | None = None, *, memory_gib=32, cores=10, batch=5_000, **extra):
    environment = dict(extra)
    if value is not None:
        environment[LOCAL_MATERIALIZE_WORKERS_VARIABLE] = value
    return plan_local_materialize_workers(
        environment,
        total_memory_bytes=memory_gib * _GIB,
        usable_cores=cores,
        batch_size=batch,
    )


def test_the_formula_fits_workers_into_the_memory_budget() -> None:
    """On 32 GiB the budget is 24 GiB, 18 GiB of it beside this process's 6:
    two workers of 8 GiB for batches of 5,000 households, three of 6 GiB for
    batches of 2,000; the cores bound the count on a machine with more memory.
    """

    default = _plan()
    assert (default.serial, default.workers, default.chosen_by) == (
        False,
        2,
        "formula",
    )
    assert default.worker_peak_bytes == 8 * _GIB
    assert default.memory_cap_bytes == 9 * _GIB
    assert default.max_units_per_worker == 2
    assert default.planned_peak_bytes == 22 * _GIB

    smaller_batches = _plan(batch=2_000)
    assert smaller_batches.workers == 3
    assert smaller_batches.worker_peak_bytes == 6 * _GIB
    assert smaller_batches.memory_cap_bytes == 6 * _GIB

    few_cores = _plan(memory_gib=256, cores=3)
    assert few_cores.workers == 2
    assert _plan("auto").workers == _plan("").workers == 2
    budget = _plan(memory_gib=64, MICROCOSM_MEMORY_BUDGET="22GiB")
    assert budget.workers == 2
    assert budget.memory_cap_bytes == 8 * _GIB

    assert default.record() == {
        "mode": "pooled",
        "chosen_by": "formula",
        "workers": 2,
        # The planner's key for the most households of one unit
        # (``PooledStagePlan.record``), which the cost model's reader reads.
        "maximum_batch_size": 5_000,
        "worker_peak_bytes": 8 * _GIB,
        "planned_peak_bytes": 22 * _GIB,
        "memory_cap_bytes": 9 * _GIB,
        "max_units_per_worker": 2,
    }
    line = default.describe()
    assert "up to 2 pool workers (formula; 10 usable core(s)" in line
    assert "capped at 9.00 GiB and replaced after 2 chunks" in line


def test_a_count_or_serial_overrides_the_formula() -> None:
    counted = _plan("5", memory_gib=16)
    assert (counted.serial, counted.workers) == (False, 5)
    assert counted.chosen_by == f"{LOCAL_MATERIALIZE_WORKERS_VARIABLE}=5"
    assert counted.memory_cap_bytes == 8 * _GIB

    serial = _plan("serial", memory_gib=8)
    assert (serial.serial, serial.workers, serial.memory_cap_bytes) == (
        True,
        None,
        None,
    )
    assert serial.record()["mode"] == "serial"
    assert serial.record()["planned_peak_bytes"] is None
    assert "run in this process alone" in serial.describe()
    with pytest.raises(ValueError, match="A serial materialize plan starts no pool"):
        serial.pool_settings(chunks=3)


@pytest.mark.parametrize("value", ["0", "-2", "two", "2.5", " 3", "serial "])
def test_a_value_that_is_not_a_setting_is_refused(value) -> None:
    with pytest.raises(
        LocalMaterializeWorkersError,
        match=(
            f"{LOCAL_MATERIALIZE_WORKERS_VARIABLE} must be auto, serial or a "
            "positive whole number"
        ),
    ):
        _plan(value)


def test_a_machine_without_room_for_one_worker_is_refused_unless_told() -> None:
    """16 GiB gives a 12 GiB budget: 6 GiB for this process leaves no room for
    a worker of 8 GiB, so the formula refuses and names the remedies."""

    with pytest.raises(
        LocalMaterializeWorkersError,
        match=(
            r"no room for pooled materialize chunks .* need 14\.00 GiB within the "
            r"memory budget of 12\.00 GiB .* or to serial"
        ),
    ):
        _plan(memory_gib=16)
    assert _plan(memory_gib=16, batch=2_000).workers == 1
    assert _plan("serial", memory_gib=16).serial
    with pytest.raises(LocalMaterializeWorkersError, match="memory budget"):
        _plan(memory_gib=16, MICROCOSM_MEMORY_BUDGET="20GiB")


def test_the_pool_starts_no_more_workers_than_chunks_and_hands_on_the_lock_check(
    monkeypatch,
) -> None:
    from microcosm.build.us_runtime import take_up_contract

    monkeypatch.setattr(
        take_up_contract,
        "us_engine_abi_lock_check_environment",
        lambda: {"MICROCOSM_TEST_LOCK_CHECK": "passed"},
    )
    plan = _plan(batch=2_000)
    settings = plan.pool_settings(chunks=7)
    assert settings.workers == 3
    assert settings.memory_cap_bytes == 6 * _GIB
    assert settings.max_units_per_worker == 2
    assert dict(settings.worker_environment) == {"MICROCOSM_TEST_LOCK_CHECK": "passed"}
    assert plan.pool_settings(chunks=2).workers == 2

    monkeypatch.setattr(
        take_up_contract, "us_engine_abi_lock_check_environment", lambda: {}
    )
    assert plan.pool_settings(chunks=1).worker_environment is None
    with pytest.raises(ValueError, match="at least one chunk"):
        plan.pool_settings(chunks=0)


def test_new_chunks_and_worker_starts_wait_for_a_worker_s_peak_of_free_memory(
    monkeypatch,
) -> None:
    """The pool's settings carry one worker's planned peak, 6 GiB for batches
    of up to 2,000 households and 8 GiB above, so new chunks and worker starts
    wait while free memory, less what busy workers may still grow by, is below
    it, as in the build's other pools (tracker task 2.6 · 3, Anthony's answer
    of 10 December). The printed plan says so; a serial plan starts no pool."""

    from microcosm.build.us_runtime import take_up_contract

    monkeypatch.setattr(
        take_up_contract, "us_engine_abi_lock_check_environment", lambda: {}
    )
    smaller_batches = _plan(batch=2_000)
    assert smaller_batches.pool_settings(chunks=7).planned_worker_peak_bytes == (
        6 * _GIB
    )
    default = _plan()
    assert default.pool_settings(chunks=7).planned_worker_peak_bytes == 8 * _GIB
    assert default.describe().endswith(
        " New chunks and worker starts wait while this machine's free memory, "
        "less what busy workers may still grow by to reach 8.00 GiB each, is "
        "below 8.00 GiB."
    )
    assert "free memory" not in _plan("serial").describe()


# ---------------------------------------------------------------------------
# Chunk files
# ---------------------------------------------------------------------------


def _chunks(fixtures) -> list[LocalMaterializeChunk]:
    frame = fixtures._nested_frame()
    household_ids = frame.table("household")["household_id"].to_numpy()
    person_household = frame.table("person")["person_household_id"].to_numpy()
    chunks = []
    for chunk_index, low in enumerate(range(0, len(household_ids), 2)):
        ids = household_ids[low : low + 2]
        chunks.append(
            LocalMaterializeChunk(
                chunk_index=chunk_index,
                low=low,
                household_ids=ids,
                frame=frame.select(np.isin(person_household, ids)),
            )
        )
    return chunks


def test_chunk_files_give_back_each_chunk_and_are_removed(tmp_path) -> None:
    fixtures = _load_sparse_cd_tests()._load_fixtures()
    chunks = _chunks(fixtures)
    directory = tmp_path / "chunks"
    directory.mkdir()
    # A chunk file an earlier run left behind.
    (directory / "chunk-00007.pickle").write_bytes(b"stale")

    files = MaterializeChunkFiles.write(directory, iter(chunks))

    assert len(files) == 3
    assert sorted(path.name for path in directory.iterdir()) == [
        "chunk-00000.pickle",
        "chunk-00001.pickle",
        "chunk-00002.pickle",
    ]
    for position, chunk in enumerate(chunks):
        read = files[position]
        assert (read.chunk_index, read.low) == (chunk.chunk_index, chunk.low)
        assert canonical_result_bytes(read.household_ids) == canonical_result_bytes(
            chunk.household_ids
        )
        for entity in US_SCHEMA.entities:
            pd.testing.assert_frame_equal(
                read.frame.table(entity), chunk.frame.table(entity), check_exact=True
            )
        assert np.asarray(read.frame.weights_for("household").values).tobytes() == (
            np.asarray(chunk.frame.weights_for("household").values).tobytes()
        )
    # The files and digests a worker is handed rebuild the same reader.
    assert MaterializeChunkFiles(files.files)[1].low == 2

    files.remove()
    assert not directory.exists()


def test_a_failed_chunk_file_write_removes_the_files_written(tmp_path) -> None:
    """A write that fails part of the way through leaves no chunk file."""

    chunks = _chunks(_load_sparse_cd_tests()._load_fixtures())
    directory = tmp_path / "chunks"

    def chunks_then_failure():
        yield from chunks[:2]
        raise RuntimeError("the preparation failed after two chunks")

    with pytest.raises(RuntimeError, match="after two chunks"):
        MaterializeChunkFiles.write(directory, chunks_then_failure())
    assert not directory.exists()


def test_a_chunk_file_whose_bytes_changed_is_refused(tmp_path) -> None:
    fixtures = _load_sparse_cd_tests()._load_fixtures()
    files = MaterializeChunkFiles.write(tmp_path / "chunks", _chunks(fixtures))
    assert len(files) == 3
    path = Path(files.files[1][0])
    payload = bytearray(path.read_bytes())
    payload[-2] ^= 0xFF
    path.write_bytes(bytes(payload))

    with pytest.raises(MaterializeChunkFileError, match="not the .* written for it"):
        files[1]
    assert files[0].chunk_index == 0
    path.unlink()
    with pytest.raises(MaterializeChunkFileError, match="cannot be read"):
        files[1]


# ---------------------------------------------------------------------------
# A pooled run against a serial run
# ---------------------------------------------------------------------------

#: (hh_chunk, batch, chunk sizes): four chunks of the fifteen households, so
#: three workers share them and one worker runs two.
_HH_CHUNK, _BATCH, _CHUNK_SIZES = 4, 3, (4, 4, 4, 3)


def _pooled_plan(workers: int):
    return plan_local_materialize_workers(
        {LOCAL_MATERIALIZE_WORKERS_VARIABLE: str(workers)},
        total_memory_bytes=64 * _GIB,
        usable_cores=8,
        batch_size=_BATCH,
    )


def _layout_specs(sparse_tests, fixtures) -> tuple:
    return (
        *sparse_tests._cd_surface_specs(fixtures),
        fixtures._variable(
            sparse_tests._UNCOMPILED_TARGET, base_variable="unmodelled_benefit"
        ),
    )


def _surface_result(materialized) -> dict:
    """What a run hands on, without its run metadata: the compiled target
    names, the CSR matrix and the district split counts, keys in order."""

    matrix = materialized.matrix
    return {
        "names": [spec.name for spec in materialized.compiled_specs],
        "matrix_type": type(matrix),
        "shape": tuple(int(size) for size in matrix.shape),
        "data": matrix.data,
        "indices": matrix.indices,
        "indptr": matrix.indptr,
        "district_split_check": materialized.district_split_check,
    }


class _PooledRuns:
    """The fake-engine setting shared by a serial run and pooled runs."""

    def __init__(self, monkeypatch, tmp_path) -> None:
        self.sparse_tests = _load_sparse_cd_tests()
        self.module = self.sparse_tests._load_tool_module()
        import build_us_fiscal_refresh_release as release

        self.fixtures = self.sparse_tests._load_fixtures()
        self.monkeypatch = monkeypatch
        self.tmp_path = tmp_path
        with_fractional_fake_values(monkeypatch)
        monkeypatch.setenv(FRACTIONAL_VALUES, "1")
        # The engine of this process: the serial run's, and none of a pooled
        # run's.
        self.ledger = self.sparse_tests._install_fake_materialization(
            self.module, self.fixtures, release, monkeypatch
        )
        self.specs = _layout_specs(self.sparse_tests, self.fixtures)
        self.household_ids = (
            self.sparse_tests._copied_frame(self.fixtures)
            .table("household")["household_id"]
            .to_numpy()
        )

    def serial(self):
        return self.module.materialize_chunked(
            self.sparse_tests._copied_frame(self.fixtures),
            self.specs,
            hh_chunk=_HH_CHUNK,
            batch=_BATCH,
            summary_path=self.tmp_path / "summary.json",
        )

    def pooled(self, workers: int, *, label: str):
        log_directory = self.tmp_path / f"engine-log-{label}"
        log_directory.mkdir()
        self.monkeypatch.setenv(ENGINE_LOG, str(log_directory))
        chunk_directory = self.tmp_path / f"chunks-{label}"
        materialized = self.module.materialize_chunked(
            self.sparse_tests._copied_frame(self.fixtures),
            self.specs,
            hh_chunk=_HH_CHUNK,
            batch=_BATCH,
            summary_path=self.tmp_path / "summary.json",
            workers=_pooled_plan(workers),
            chunk_directory=chunk_directory,
            worker_setup=install_fake_engine,
        )
        assert not chunk_directory.exists(), label
        return materialized, engine_log(log_directory)

    def chunk_households(self, chunk: int) -> tuple[int, ...]:
        low = sum(_CHUNK_SIZES[:chunk])
        return tuple(
            int(value) for value in self.household_ids[low : low + _CHUNK_SIZES[chunk]]
        )


def test_pooled_chunks_give_the_serial_target_matrix_at_any_worker_count(
    monkeypatch, tmp_path
) -> None:
    """One and three workers give the serial run's compiled target names, CSR
    matrix and district split counts, byte for byte.

    The fake engine's values are fractional, so float32 rounding is compared,
    and the surface is ``test_us_acs_local_sparse_cd.py``'s: district rows
    split from their state parents after the engine pass, a district row
    without a state, a target that does not compile, and chunk 0's direct check
    of one district row of each concept (microcosm#1760).
    """

    runs = _PooledRuns(monkeypatch, tmp_path)
    serial = runs.serial()
    serial_engines = len(runs.ledger.constructions)
    assert [stat["households"] for stat in serial.chunk_stats] == list(_CHUNK_SIZES)
    assert serial.district_split_check["all_equal"] is True
    assert (
        serial.district_split_check["district_rows_split"]
        == runs.sparse_tests._DISTRICT_ROWS
    )
    assert np.any(serial.matrix.data % 1 != 0)

    pooled = {}

    def run(workers: int) -> dict:
        materialized, _log = runs.pooled(workers, label=str(workers))
        pooled[workers] = materialized
        assert_same_surface(serial, materialized, label=f"{workers} pool worker(s)")
        return _surface_result(materialized)

    assert_identical_across_worker_counts(run, worker_counts=(1, 3))
    assert canonical_result_bytes(_surface_result(serial)) == canonical_result_bytes(
        _surface_result(pooled[1])
    )
    # No engine was built in this process for a pooled run.
    assert len(runs.ledger.constructions) == serial_engines

    for workers, materialized in pooled.items():
        stats = materialized.chunk_stats
        assert [stat["households"] for stat in stats] == list(_CHUNK_SIZES)
        assert [(stat["chunk"], stat["of"]) for stat in stats] == [
            (chunk, len(_CHUNK_SIZES)) for chunk in range(1, len(_CHUNK_SIZES) + 1)
        ]
        assert os.getpid() not in {stat["worker_pid"] for stat in stats}
        record = materialized.workers
        assert record["mode"] == "pooled"
        assert record["workers"] == workers
        assert record["chunks"] == len(_CHUNK_SIZES)
        assert record["pool"]["units_completed"] == len(_CHUNK_SIZES)
        assert list(record["pool"]["failed_attempts"]) == []
        assert 1 <= record["pool"]["max_live_workers"] <= workers
        # A worker is replaced after two chunks: no process runs more, and one
        # worker runs the four chunks in two processes.
        assert max(Counter(stat["worker_pid"] for stat in stats).values()) <= 2
        if workers == 1:
            assert record["pool"]["worker_starts"] == 2


def test_a_run_held_for_free_memory_gives_the_serial_target_matrix(
    monkeypatch, tmp_path, capsys
) -> None:
    """With less free memory than one worker's planned peak (6 GiB for these
    three-household batches), the pool holds new chunks and worker starts
    while a chunk runs, so the four chunks run one at a time: the first worker
    runs chunks 1 and 2, and its replacement chunks 3 and 4. The target matrix
    is still the serial run's, the pool's record holds the hold's figures, and
    a line naming the engine pass is printed when the hold starts and one when
    it ends."""

    from microcosm.build import worker_pool as worker_pool_module

    runs = _PooledRuns(monkeypatch, tmp_path)
    serial = runs.serial()
    monkeypatch.setattr(worker_pool_module, "_free_memory_bytes", lambda: 1 * _GIB)
    capsys.readouterr()
    held, _log = runs.pooled(3, label="held")
    printed = capsys.readouterr().out

    assert_same_surface(serial, held, label="held for free memory")
    assert canonical_result_bytes(_surface_result(held)) == canonical_result_bytes(
        _surface_result(serial)
    )
    pool = held.workers["pool"]
    assert pool["units_completed"] == len(_CHUNK_SIZES)
    # The first worker may still be exiting after its second chunk when its
    # replacement starts, so two processes can be alive at once, but neither
    # runs a chunk while the other does.
    assert pool["worker_starts"] == 2
    assert pool["max_live_workers"] <= 2
    worker_pids = [stat["worker_pid"] for stat in held.chunk_stats]
    assert worker_pids[0] == worker_pids[1] != worker_pids[2] == worker_pids[3]
    assert {
        name: pool[name]
        for name in ("holds", "units_sent_while_held", "lowest_free_memory_bytes")
    } == {
        "holds": 1,
        "units_sent_while_held": len(_CHUNK_SIZES),
        "lowest_free_memory_bytes": _GIB,
    }
    assert pool["held_seconds"] > 0
    held_lines = [
        line
        for line in printed.splitlines()
        if line.startswith("The materialize stage's engine pass ")
    ]
    assert len(held_lines) == 2, printed
    assert held_lines[0] == (
        "The materialize stage's engine pass holds new units and worker starts: "
        "1.00 GiB free memory, less 0.00 GiB that busy workers may still grow "
        "by, is below one worker's planned peak of 6.00 GiB."
    )
    assert held_lines[1].startswith(
        "The materialize stage's engine pass stopped holding for free memory after "
    )
    assert held_lines[1].endswith(" s: the run ended.")


def test_each_worker_runs_the_engine_on_its_own_chunks_households_only(
    monkeypatch, tmp_path
) -> None:
    """Each worker's engines, in order, are those of the chunks the run says
    it ran: the base pass and then the reform pass, over consecutive batches
    of the chunk's households, and over no other household."""

    runs = _PooledRuns(monkeypatch, tmp_path)
    materialized, engines = runs.pooled(3, label="three")

    chunks_by_worker: dict[int, list[int]] = {}
    for chunk, stat in enumerate(materialized.chunk_stats):
        chunks_by_worker.setdefault(stat.get("worker_pid"), []).append(chunk)
    assert set(engines) == set(chunks_by_worker)
    assert os.getpid() not in engines
    for pid, chunks in chunks_by_worker.items():
        expected = []
        for chunk in chunks:
            households = runs.chunk_households(chunk)
            expected += runs.sparse_tests._engine_runs(
                households, (len(households),), _BATCH
            )
        assert engines[pid] == expected, pid


def test_a_chunk_that_fails_in_a_worker_stops_the_run_and_its_files_are_removed(
    monkeypatch, tmp_path
) -> None:
    runs = _PooledRuns(monkeypatch, tmp_path)
    failing = runs.chunk_households(2)[1]
    monkeypatch.setenv(FAIL_ON_HOUSEHOLD, str(failing))

    with pytest.raises(
        WorkerPoolUnitError,
        match=(
            r"materialize chunk 3/4 failed in worker \d+: .*the fake engine "
            f"refuses household {failing}"
        ),
    ):
        runs.pooled(2, label="failing")
    assert not (tmp_path / "chunks-failing").exists()


def test_a_pooled_run_needs_a_directory_for_its_chunk_files(
    monkeypatch, tmp_path
) -> None:
    runs = _PooledRuns(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="chunk_directory"):
        runs.module.materialize_chunked(
            runs.sparse_tests._copied_frame(runs.fixtures),
            runs.specs,
            hh_chunk=_HH_CHUNK,
            batch=_BATCH,
            summary_path=tmp_path / "summary.json",
            workers=_pooled_plan(2),
        )


def test_no_chunk_file_is_written_before_the_chunks_are_entered(
    monkeypatch, tmp_path
) -> None:
    """The chunk files are written when the stage enters the prepared chunks,
    so the exit that removes them covers every moment a file exists."""

    runs = _PooledRuns(monkeypatch, tmp_path)
    chunk_directory = tmp_path / "chunks"
    chunks = runs.module.prepare_materialize_chunks(
        runs.sparse_tests._copied_frame(runs.fixtures),
        runs.specs,
        hh_chunk=_HH_CHUNK,
        batch=_BATCH,
        summary_path=tmp_path / "summary.json",
        workers=_pooled_plan(2),
        chunk_directory=chunk_directory,
        worker_setup=install_fake_engine,
    )
    assert not chunk_directory.exists()
    with chunks:
        assert sorted(path.name for path in chunk_directory.iterdir()) == [
            f"chunk-{number:05d}.pickle" for number in range(len(_CHUNK_SIZES))
        ]
    assert not chunk_directory.exists()


def test_the_chunks_report_their_plan_then_their_pool(monkeypatch, tmp_path) -> None:
    """Tracker task 3.1 · 2: the chunks hand ``report_pool`` their plan
    before any chunk file is written, and their plan and the pool's report
    (``pool_report_record``) once the pool has closed, under the pool's name
    ``materialize_chunks``."""

    from microcosm.build.stage_cost_readings import LOCAL_POOLS
    from microcosm.build.us_runtime.target_compilation_pool import (
        pool_report_record,
    )

    runs = _PooledRuns(monkeypatch, tmp_path)
    chunk_directory = tmp_path / "chunks"
    reports: list[tuple[str, dict, bool]] = []

    def report_pool(pool_name: str, record: dict) -> None:
        reports.append((pool_name, record, chunk_directory.exists()))

    plan = _pooled_plan(2)
    with runs.module.prepare_materialize_chunks(
        runs.sparse_tests._copied_frame(runs.fixtures),
        runs.specs,
        hh_chunk=_HH_CHUNK,
        batch=_BATCH,
        summary_path=tmp_path / "summary.json",
        workers=plan,
        chunk_directory=chunk_directory,
        worker_setup=install_fake_engine,
        report_pool=report_pool,
    ) as chunks:
        materialized = chunks.materialize()

    assert "materialize_chunks" in LOCAL_POOLS
    assert [name for name, _record, _files in reports] == ["materialize_chunks"] * 2
    (_name, planned, files_then), (_same, closed, _files_after) = reports
    assert planned == {"plan": plan.record()}
    assert not files_then
    assert closed["plan"] == plan.record()
    assert closed["plan"]["maximum_batch_size"] == _BATCH
    pool = closed["pool"]
    assert pool["units_completed"] == len(_CHUNK_SIZES)
    assert pool["peak_worker_memory_bytes"] > 0
    run_record = materialized.workers["pool"]
    assert {name: run_record[name] for name in pool if name != "failed_attempts"} == {
        name: value for name, value in pool.items() if name != "failed_attempts"
    }
    assert set(pool) == set(pool_report_record(_a_pool_report()))


def test_serial_chunks_report_only_their_plan(monkeypatch, tmp_path) -> None:
    runs = _PooledRuns(monkeypatch, tmp_path)
    reports: list[tuple[str, dict]] = []
    plan = plan_local_materialize_workers(
        {LOCAL_MATERIALIZE_WORKERS_VARIABLE: "serial"}, batch_size=_BATCH
    )
    with runs.module.prepare_materialize_chunks(
        runs.sparse_tests._copied_frame(runs.fixtures),
        runs.specs,
        hh_chunk=_HH_CHUNK,
        batch=_BATCH,
        summary_path=tmp_path / "summary.json",
        workers=plan,
        chunk_directory=tmp_path / "chunks",
        report_pool=lambda pool_name, record: reports.append((pool_name, record)),
    ) as chunks:
        chunks.materialize()
    assert reports == [("materialize_chunks", {"plan": plan.record()})]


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


def test_a_serial_run_removes_chunk_files_an_earlier_run_left(
    monkeypatch, tmp_path
) -> None:
    """A pooled run stopped before its exit can leave chunk files; the next
    run removes them, serial or pooled."""

    runs = _PooledRuns(monkeypatch, tmp_path)
    chunk_directory = tmp_path / "chunks"
    chunk_directory.mkdir()
    (chunk_directory / "chunk-00000.pickle").write_bytes(b"left by a stopped run")
    serial = runs.module.materialize_chunked(
        runs.sparse_tests._copied_frame(runs.fixtures),
        runs.specs,
        hh_chunk=_HH_CHUNK,
        batch=_BATCH,
        summary_path=tmp_path / "summary.json",
        workers=plan_local_materialize_workers(
            {LOCAL_MATERIALIZE_WORKERS_VARIABLE: "serial"}
        ),
        chunk_directory=chunk_directory,
    )
    assert [stat["households"] for stat in serial.chunk_stats] == list(_CHUNK_SIZES)
    assert not chunk_directory.exists()


# ---------------------------------------------------------------------------
# The frame kept for the later steps
# ---------------------------------------------------------------------------


def _county_validation_frame() -> Frame:
    """Three households with earnings and income inputs, and other columns."""

    ids = np.asarray([1, 2, 3])
    households = pd.DataFrame(
        {
            "household_id": ids,
            "household_spine": ["acs_2024_1yr", "acs_2024_1yr", "asec_puf"],
            "TYPEHUGQ": [1.0, 3.0, np.nan],
            "state_fips": [6, 6, 36],
            "county_fips": [6001, 6001, 36061],
            "congressional_district_geoid": [601, 601, 3601],
        }
    )
    person = pd.DataFrame(
        {
            "person_id": [1, 2, 3, 4],
            "person_household_id": [1, 1, 2, 3],
            **{
                f"person_{group}_id": [1, 1, 2, 3] for group in US_SCHEMA.group_entities
            },
            "age": [40.0, 38.0, 70.0, 25.0],
            "employment_income_before_lsr": [100.0, 50.0, 10.0, 1000.0],
            "self_employment_income_before_lsr": [0.0, 0.0, 0.0, 20.0],
            "sstb_self_employment_income_before_lsr": [30.0, np.nan, 0.0, 5.0],
            "farm_operations_income": [0.0, 0.0, 0.0, 7.0],
            "taxable_interest_income": [1.0, 0.0, 0.0, 2.0],
            "partnership_income": [99.0, 0.0, 0.0, 11.0],
            "partnership_self_employment_net_earnings": [40.0, 0.0, 0.0, 9.0],
            "takes_up_medicare_if_eligible": [True, False, True, False],
        }
    )
    tables = {"household": households, "person": person}
    for group in US_SCHEMA.group_entities:
        table = pd.DataFrame({f"{group}_id": ids})
        if group == "tax_unit":
            table["filing_status_input"] = ["JOINT", "SINGLE", "SINGLE"]
        tables.setdefault(group, table)
    return Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(np.asarray([3.0, 2.0, 5.0]), WeightKind.DESIGN)},
    )


def test_the_frame_kept_after_the_chunks_gives_the_later_steps_the_same_inputs() -> (
    None
):
    """The materialize stage keeps the household table, each person's
    memberships and the county validation's earnings and income inputs, and
    each group's ids; the population targets, the county validation measures
    and the lean checkpoint's tables read the same values from it."""

    sparse_tests = _load_sparse_cd_tests()
    module = sparse_tests._load_tool_module()
    county = module.county_surface
    frame = _county_validation_frame()

    kept = module.frame_for_later_steps(frame)

    pd.testing.assert_frame_equal(
        kept.table("household"), frame.table("household"), check_exact=True
    )
    validation_columns = [
        *county.EARNINGS_COLUMNS,
        *county.DONOR_PARTNERSHIP_EARNINGS_COLUMNS,
        *county.OTHER_INCOME_COLUMNS,
        *county.DONOR_ONLY_OTHER_INCOME_COLUMNS,
    ]
    assert list(kept.table("person").columns) == [
        column
        for column in frame.table("person").columns
        if column in module.PERSON_STRUCT or column in validation_columns
    ]
    assert "age" not in kept.table("person").columns
    for group in US_SCHEMA.group_entities:
        if group != "household":
            assert list(kept.table(group).columns) == [f"{group}_id"], group
    assert np.asarray(kept.weights_for("household").values).tobytes() == (
        np.asarray(frame.weights_for("household").values).tobytes()
    )

    np.testing.assert_array_equal(
        module.household_sizes(kept), module.household_sizes(frame)
    )
    kept_arrays, kept_report = county.household_validation_measures(kept)
    arrays, report = county.household_validation_measures(frame)
    assert canonical_result_bytes(kept_arrays) == canonical_result_bytes(arrays)
    assert kept_report == report
    for county_run in (False, True):
        kept_struct = module.extract_struct_tables(kept, county_run=county_run)
        struct = module.extract_struct_tables(frame, county_run=county_run)
        assert canonical_result_bytes(kept_struct) == canonical_result_bytes(struct)


def _memory_owner(array: np.ndarray) -> np.ndarray:
    """The array whose memory ``array`` views: what keeps that memory alive."""

    while isinstance(array.base, np.ndarray):
        array = array.base
    return array


def test_the_frame_kept_after_the_chunks_holds_no_array_of_a_dropped_column() -> None:
    """No array of the kept frame also holds a column it drops, so dropping
    the full frame frees those columns.

    The fixture's person floats are one block, ``age`` and then the seven
    kept income columns: selecting a contiguous run of a block's columns
    gives a view of the whole block, ``age`` included.
    """

    module = _load_sparse_cd_tests()._load_tool_module()
    frame = _county_validation_frame()

    kept = module.frame_for_later_steps(frame)

    compared = 0
    for entity in ("person", *US_SCHEMA.group_entities):
        table = frame.table(entity)
        kept_table = kept.table(entity)
        dropped = [
            table[column].to_numpy()
            for column in table.columns
            if column not in kept_table.columns
            and isinstance(table[column].dtype, np.dtype)
            and table[column].dtype != object
        ]
        for column in kept_table.columns:
            owner = _memory_owner(kept_table[column].to_numpy())
            for dropped_values in dropped:
                assert not np.shares_memory(owner, dropped_values), (entity, column)
                compared += 1
    assert compared > 0
