"""Materialize's household chunks in the shared worker pool (tracker task 2.5 · 1).

``prepare_materialize_chunks`` (``tools/build_us_acs_local_release.py``)
writes each household chunk, prepared as a serial run prepares it, to a file
of its own, and runs the chunks in workers of the shared pool
(:mod:`microcosm.build.worker_pool`); each worker reads only the files of its
chunks. Since tracker task 3.1 · 4a the chunk files are household batch files
(:class:`~microcosm.build.us_runtime.household_batch_files.HouseholdBatchFiles`)
in a directory of their own in the checkpoint directory, and the workers are
started by the release tools' shared worker loader
(``start_release_tool_worker`` and ``run_release_tool_unit``). These tests
cover:

- how many workers run and their limits
  (:func:`~microcosm.build.us_runtime.local_materialize_pool.plan_local_materialize_workers`);
- the chunk files: where they are written, that each holds its chunk, and
  that a worker refuses a file whose bytes changed or that holds another
  chunk;
- that the workers are started by the shared worker loader;
- the target matrix and the district split counts of a pooled run against a
  serial run, at one and three workers, byte for byte, with the fake engine of
  ``test_us_acs_local_sparse_cd.py`` installed in each worker;
- that each worker's engines run over the households of its own chunks only,
  and the materialize process's over none;
- a chunk that fails in a worker, and what the run leaves behind;
- the frame the materialize stage keeps for its later steps.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.household_batch_files import (
    HouseholdBatchFileError,
    HouseholdBatchFiles,
)
from microcosm.build.us_runtime.local_materialize_pool import (
    LOCAL_MATERIALIZE_WORKERS_VARIABLE,
    LocalMaterializeChunk,
    LocalMaterializeWorkersError,
    plan_local_materialize_workers,
)
from microcosm.build.us_runtime.target_compilation_pool import (
    run_release_tool_unit,
    start_release_tool_worker,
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
        "batch_size": 5_000,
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


#: The start of the name of each run's chunk directory in its parent.
_CHUNK_DIRECTORY_PREFIX = "materialize_chunks"


def _local_worker(module, files, specs, *, batch: int = 3):
    """A chunk-pool worker, built in this process as the shared loader builds
    it in a worker."""

    return module._LocalMaterializeWorker(files, specs, batch, True, None)


def test_a_worker_refuses_a_chunk_file_whose_bytes_changed(tmp_path) -> None:
    """A worker reads a chunk only from bytes whose SHA-256 is the one the
    materialize process recorded, and refuses a file it cannot read, in the
    household batch files' words."""

    sparse_tests = _load_sparse_cd_tests()
    module = sparse_tests._load_tool_module()
    fixtures = sparse_tests._load_fixtures()
    written = HouseholdBatchFiles(
        tmp_path, iter(_chunks(fixtures)), label="Fixture chunk", writer="fixture"
    )
    worker = _local_worker(module, written.files, _layout_specs(sparse_tests, fixtures))
    path = Path(written.files[1][0])
    payload = bytearray(path.read_bytes())
    payload[-2] ^= 0xFF
    path.write_bytes(bytes(payload))
    with pytest.raises(HouseholdBatchFileError, match="the batch is refused"):
        worker.run(1)
    path.unlink()
    with pytest.raises(HouseholdBatchFileError, match="cannot be read"):
        worker.run(1)


def test_a_worker_refuses_a_chunk_file_that_holds_another_chunk(tmp_path) -> None:
    """``run(chunk_index)`` checks that the file at that position holds that
    chunk, so a chunk cannot be materialized at another chunk's position."""

    sparse_tests = _load_sparse_cd_tests()
    module = sparse_tests._load_tool_module()
    fixtures = sparse_tests._load_fixtures()
    first, second, third = _chunks(fixtures)
    written = HouseholdBatchFiles(
        tmp_path,
        iter([first, third, second]),
        label="Fixture chunk",
        writer="fixture",
    )
    worker = _local_worker(module, written.files, _layout_specs(sparse_tests, fixtures))
    with pytest.raises(
        HouseholdBatchFileError, match=r"batch-00001\.pickle does not hold chunk 1"
    ):
        worker.run(1)
    (tmp_path / "other").mkdir()
    not_a_chunk = HouseholdBatchFiles(
        tmp_path / "other",
        iter(["not a chunk"]),
        label="Fixture chunk",
        writer="fixture",
    )
    with pytest.raises(HouseholdBatchFileError, match="does not hold chunk 0"):
        _local_worker(
            module, not_a_chunk.files, _layout_specs(sparse_tests, fixtures)
        ).run(0)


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
        # The run makes this parent for its chunk directory, and removes both
        # once it has run.
        batch_parent = self.tmp_path / f"chunks-{label}"
        materialized = self.module.materialize_chunked(
            self.sparse_tests._copied_frame(self.fixtures),
            self.specs,
            hh_chunk=_HH_CHUNK,
            batch=_BATCH,
            summary_path=self.tmp_path / "summary.json",
            workers=_pooled_plan(workers),
            batch_parent=batch_parent,
            worker_setup=install_fake_engine,
        )
        assert not batch_parent.exists(), label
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


def test_the_chunk_workers_are_started_by_the_shared_worker_loader(
    monkeypatch, tmp_path
) -> None:
    """The pool starts each worker with the release tools' shared loader,
    which loads this tool, refusing other bytes, and builds its
    ``_LocalMaterializeWorker``; each chunk is one ``run(chunk_index)``. The
    loader is given no ``worker_setup``: the worker class calls the run's own
    with the national release tool, not with this tool."""

    from microcosm.build import worker_pool as worker_pool_module

    runs = _PooledRuns(monkeypatch, tmp_path)
    pools: list[dict] = []
    own_pool = worker_pool_module.WorkerPool

    def recorded_pool(settings, **options):
        pools.append(options)
        return own_pool(settings, **options)

    monkeypatch.setattr(worker_pool_module, "WorkerPool", recorded_pool)
    runs.pooled(2, label="two")

    (options,) = pools
    assert options["initializer"] is start_release_tool_worker
    assert options["unit_function"] is run_release_tool_unit
    module_name, tool_path, sha256, loader_setup, worker_class = options["initargs"][:5]
    assert module_name == runs.module.__name__
    assert Path(tool_path) == Path(runs.module.__file__).resolve()
    assert sha256 == runs.module._LOCAL_TOOL_SHA256
    assert loader_setup is None
    assert worker_class == "_LocalMaterializeWorker"
    files, specs, batch, refuse, worker_setup = options["initargs"][5:]
    assert len(files) == len(_CHUNK_SIZES)
    assert (batch, refuse, worker_setup) == (_BATCH, True, install_fake_engine)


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
    with pytest.raises(ValueError, match="batch_parent"):
        runs.module.materialize_chunked(
            runs.sparse_tests._copied_frame(runs.fixtures),
            runs.specs,
            hh_chunk=_HH_CHUNK,
            batch=_BATCH,
            summary_path=tmp_path / "summary.json",
            workers=_pooled_plan(2),
        )


def test_the_chunk_files_are_written_in_a_directory_of_their_own_inside_the_context(
    monkeypatch, tmp_path
) -> None:
    """Entering the prepared chunks writes the chunk set, each chunk in a
    household batch file of its own, in a new directory inside the parent
    (the checkpoint directory in a build) whose name starts with
    ``materialize_chunks``; leaving them removes that directory and nothing
    else. So a chunk file exists only inside the context."""

    runs = _PooledRuns(monkeypatch, tmp_path)
    batch_parent = tmp_path / "checkpoint"
    batch_parent.mkdir()
    kept = batch_parent / "kept.json"
    kept.write_text("{}")
    chunks = runs.module.prepare_materialize_chunks(
        runs.sparse_tests._copied_frame(runs.fixtures),
        runs.specs,
        hh_chunk=_HH_CHUNK,
        batch=_BATCH,
        summary_path=tmp_path / "summary.json",
        workers=_pooled_plan(2),
        batch_parent=batch_parent,
        worker_setup=install_fake_engine,
    )
    assert sorted(batch_parent.iterdir()) == [kept]
    with chunks:
        (directory,) = [path for path in batch_parent.iterdir() if path != kept]
        assert directory.is_dir()
        assert directory.name.startswith(_CHUNK_DIRECTORY_PREFIX)
        files = sorted(directory.iterdir())
        assert [path.name for path in files] == [
            f"batch-{number:05d}.pickle" for number in range(len(_CHUNK_SIZES))
        ]
        written = HouseholdBatchFiles.written(
            [
                (str(path), hashlib.sha256(path.read_bytes()).hexdigest())
                for path in files
            ],
            label="Fixture chunk",
            writer="fixture",
        )
        for position in range(len(_CHUNK_SIZES)):
            chunk = written[position]
            assert isinstance(chunk, LocalMaterializeChunk)
            assert chunk.chunk_index == position
            assert chunk.low == sum(_CHUNK_SIZES[:position])
            assert tuple(int(value) for value in chunk.household_ids) == (
                runs.chunk_households(position)
            )
    assert sorted(batch_parent.iterdir()) == [kept]


def test_a_chunk_write_that_fails_partway_removes_the_chunk_directory(
    monkeypatch, tmp_path
) -> None:
    """A chunk file write that fails partway (a full disk, at the second
    chunk) stops the run when it enters the prepared chunks, and leaves no
    chunk directory, with the one file written before the failure; everything
    else in the parent stays."""

    runs = _PooledRuns(monkeypatch, tmp_path)
    batch_parent = tmp_path / "checkpoint"
    batch_parent.mkdir()
    kept = batch_parent / "kept.json"
    kept.write_text("{}")
    files_before_failure: list[list[str]] = []
    own_files = runs.module.HouseholdBatchFiles

    class _DiskFillsAtTheSecondChunk(own_files):
        def __init__(self, directory, batches, **options) -> None:
            def written_until_the_disk_fills():
                for position, batch in enumerate(batches):
                    if position == 1:
                        files_before_failure.append(
                            sorted(path.name for path in Path(directory).iterdir())
                        )
                        raise OSError(28, "No space left on device")
                    yield batch

            super().__init__(directory, written_until_the_disk_fills(), **options)

    monkeypatch.setattr(runs.module, "HouseholdBatchFiles", _DiskFillsAtTheSecondChunk)
    chunks = runs.module.prepare_materialize_chunks(
        runs.sparse_tests._copied_frame(runs.fixtures),
        runs.specs,
        hh_chunk=_HH_CHUNK,
        batch=_BATCH,
        summary_path=tmp_path / "summary.json",
        workers=_pooled_plan(2),
        batch_parent=batch_parent,
        worker_setup=install_fake_engine,
    )
    with pytest.raises(OSError, match="No space left on device"), chunks:
        pass
    assert files_before_failure == [["batch-00000.pickle"]]
    assert sorted(batch_parent.iterdir()) == [kept]


def test_a_serial_run_writes_no_chunk_file(monkeypatch, tmp_path) -> None:
    """A serial run keeps the prepared frame and makes no chunk directory.
    (Chunk directories a killed run left are removed by ``do_materialize``
    before its first run.)"""

    runs = _PooledRuns(monkeypatch, tmp_path)
    batch_parent = tmp_path / "chunks"
    serial = runs.module.materialize_chunked(
        runs.sparse_tests._copied_frame(runs.fixtures),
        runs.specs,
        hh_chunk=_HH_CHUNK,
        batch=_BATCH,
        summary_path=tmp_path / "summary.json",
        workers=plan_local_materialize_workers(
            {LOCAL_MATERIALIZE_WORKERS_VARIABLE: "serial"}
        ),
        batch_parent=batch_parent,
    )
    assert [stat["households"] for stat in serial.chunk_stats] == list(_CHUNK_SIZES)
    assert not batch_parent.exists()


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
