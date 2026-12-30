"""Materialize's household chunks in the shared worker pool (tracker task 2.5 · 1).

``prepare_materialize_chunks`` (``tools/build_us_acs_local_release.py``)
writes each household chunk to a file of its own, and runs the chunks in
workers of the shared pool (:mod:`microcosm.build.worker_pool`); each worker
reads only the files of its chunks. Since tracker task 3.1 · 4a the chunk
files are household batch files
(:class:`~microcosm.build.us_runtime.household_batch_files.HouseholdBatchFiles`)
in a directory of their own in the checkpoint directory, and the workers are
started by the release tools' shared worker loader
(``start_release_tool_worker`` and ``run_release_tool_unit``). Since tracker
task 3.1 · 8 every run writes the chunk files, from the staging H5, and a run
without a pool reads them in the materialize process; these tests write the
fixture frame as the staging H5 (``staging_households_of``). They cover:

- that the shared pooled-stage planner plans the chunks once their files are
  written (:data:`microcosm.build.pool_planner.LOCAL_AREA_STAGES`, tracker
  task 3.1 · 2), and that one chunk, or no room for one worker, runs them in
  the materialize process;
- the chunk files: where they are written, that each holds its chunk, and
  that a worker refuses a file whose bytes changed or that holds another
  chunk;
- that the workers are started by the shared worker loader;
- the target matrix and the district split counts of a pooled run against a
  serial run, at one and three workers, byte for byte, with the chunk engine
  of :mod:`test_support.microcosm_build.us_pool_stand_ins` installed in each
  worker, whose values come from a digest of each chunk it is handed;
- that each worker's chunk engine runs over the households of its own chunks
  only, and the materialize process's over none;
- a chunk that fails in a worker, and what the run leaves behind;
- the frame the materialize stage keeps for its later steps.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import os
import re
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build import stage_cost_model
from microcosm.build.stage_cost_model import read_stage_cost_model_document
from microcosm.build.us_runtime.household_batch_files import (
    HouseholdBatchFileError,
    HouseholdBatchFiles,
)
from microcosm.build.us_runtime.local_materialize_pool import (
    LocalMaterializeChunk,
)
from microcosm.build.us_runtime.target_compilation_pool import (
    run_release_tool_unit,
    start_release_tool_worker,
)
from microcosm.build.worker_pool import WorkerPoolUnitError
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from microcosm.frame.shared_columns import memory_owner
from test_support.microcosm_build.us_acs_local_release_tool import (
    no_formula_outputs_or_reviewed_nulls,
    staging_households_of,
)
from test_support.microcosm_build.us_local_materialize_chunks import (
    assert_same_surface,
)
from test_support.microcosm_build.us_pool_stand_ins import (
    CALL_LOG,
    FAIL_ON_HOUSEHOLD,
    FRACTIONAL_VALUES,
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
#: A cost model with no entry for the chunks: the planner plans them with
#: their interim figures, so these tests do not change when a refresh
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
    and before each chunk and worker start, since its settings carry a planned
    worker peak (tracker task 2.6 · 3); psutil, which reads it, is not
    installed where the engine-free tests run. A reading far above any
    worker's peak holds nothing back."""

    from microcosm.build import worker_pool as worker_pool_module

    monkeypatch.setattr(
        worker_pool_module, "_free_memory_bytes", lambda: _PLENTY_OF_FREE_MEMORY
    )


def _load_sparse_cd_tests():
    """The sparse-matrix tests, for their frame and surface."""

    spec = importlib.util.spec_from_file_location(
        "acs_local_sparse_cd_tests",
        Path(__file__).with_name("test_us_acs_local_sparse_cd.py"),
    )
    tests = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(tests)
    return tests


# ---------------------------------------------------------------------------
# The request to plan the chunks
# ---------------------------------------------------------------------------


def _planning(module, value: str | None = None, *, memory_gib: int = 64):
    """The materialize stage's request to plan each pool when it starts, on
    a machine of ``memory_gib`` and 8 cores."""
    return module._LocalPoolPlanning(
        {} if value is None else {SETTING: value},
        model=EMPTY_MODEL,
        total_memory_bytes=memory_gib * _GIB,
        usable_cores=8,
    )


@pytest.mark.parametrize("value", ["0", "-2", "two", "2.5", " 3", "serial "])
def test_a_value_that_is_not_a_setting_stops_the_request(value) -> None:
    """The materialize stage makes its request when it starts, before any
    work, so a value that is not a setting stops the stage there."""
    module = _load_sparse_cd_tests()._load_tool_module()
    with pytest.raises(
        SystemExit,
        match=(f"{SETTING} must be auto, serial or a positive whole number"),
    ):
        _planning(module, value)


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
    it in a worker, with no reviewed null to fill."""

    return module._LocalMaterializeWorker(
        files, specs, batch, True, None, {}, module._installed_engine_version()
    )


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


class _ChunkHandedToTheEngineError(Exception):
    """Raised by a stand-in for ``_materialize_chunk`` once it has recorded
    the chunk it was handed."""


def test_a_worker_hands_the_engine_pass_its_chunk_with_the_reviewed_nulls_filled(
    tmp_path, monkeypatch
) -> None:
    """A worker fills its chunk's reviewed nulls with the decided fills and
    hands the engine pass the filled chunk (tracker task 3.1 · 8), also where
    a table taken from a frame is a copy of the frame's, as on ``main`` since
    PolicyEngine/microcosm#2234: the filled tables go back into the chunk's
    frame, rather than into a table the frame does not hold."""

    sparse_tests = _load_sparse_cd_tests()
    module = sparse_tests._load_tool_module()
    fixtures = sparse_tests._load_fixtures()
    chunks = []
    for chunk in _chunks(fixtures):
        income = np.arange(chunk.frame.n("person"), dtype=float)
        income[::2] = np.nan
        chunks.append(
            dataclasses.replace(
                chunk,
                frame=chunk.frame.with_columns("person", employment_income=income),
            )
        )
    written = HouseholdBatchFiles(
        tmp_path, iter(chunks), label="Fixture chunk", writer="fixture"
    )
    worker = module._LocalMaterializeWorker(
        written.files,
        _layout_specs(sparse_tests, fixtures),
        3,
        True,
        None,
        {"person": {"employment_income": (0.0, float)}},
        module._installed_engine_version(),
    )
    frame_table = Frame.table
    monkeypatch.setattr(
        Frame, "table", lambda frame, entity: frame_table(frame, entity).copy()
    )
    handed: list[np.ndarray] = []

    def materialize_chunk(_release_tool, _plan, chunk, **_options):
        handed.append(
            frame_table(chunk.frame, "person")["employment_income"].to_numpy()
        )
        raise _ChunkHandedToTheEngineError

    monkeypatch.setattr(module, "_materialize_chunk", materialize_chunk)
    with pytest.raises(_ChunkHandedToTheEngineError):
        worker.run(1)
    expected = np.arange(chunks[1].frame.n("person"), dtype=float)
    expected[::2] = 0.0
    [income_handed] = handed
    np.testing.assert_array_equal(income_handed, expected)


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
    """The stand-in setting shared by a serial run and pooled runs."""

    def __init__(self, monkeypatch, tmp_path) -> None:
        self.sparse_tests = _load_sparse_cd_tests()
        self.module = self.sparse_tests._load_tool_module()
        import build_us_fiscal_refresh_release as release

        import microcosm.build.us_runtime.take_up_contract as take_up_contract

        # A pool hands its workers this process's policyengine-us lock-check
        # record. These runs use no engine, so they hand none, as a process
        # without policyengine-us does; where it is installed, the check
        # would load it.
        monkeypatch.setattr(
            take_up_contract, "us_engine_abi_lock_check_environment", lambda: {}
        )
        self.fixtures = self.sparse_tests._load_fixtures()
        self.monkeypatch = monkeypatch
        self.tmp_path = tmp_path
        # Sevenths, so the conversion of the chunk engine's values to
        # float32 rounds.
        monkeypatch.setenv(FRACTIONAL_VALUES, "1")
        # The chunk engine of this process: the serial run's, and none of a
        # pooled run's. The projection and the null fill have nothing to do
        # on the fixture frame.
        install_stand_ins(release, monkeypatch)
        no_formula_outputs_or_reviewed_nulls(self.module, monkeypatch)
        self.specs = _layout_specs(self.sparse_tests, self.fixtures)
        self.household_ids = (
            self.sparse_tests._copied_frame(self.fixtures)
            .table("household")["household_id"]
            .to_numpy()
        )
        self._runs = 0

    @contextmanager
    def prepared(self, **options):
        """``prepare_materialize_chunks`` on the fixture frame, written as the
        staging H5 the chunks read their columns from, which stays open in
        the block; ``options`` are its other keywords."""

        self._runs += 1
        with staging_households_of(
            self.module,
            self.sparse_tests._copied_frame(self.fixtures),
            self.tmp_path / f"staging-{self._runs}",
        ) as (staging, staging_h5):
            yield self.module.prepare_materialize_chunks(
                self.sparse_tests._copied_frame(self.fixtures),
                self.specs,
                staging=staging,
                staging_h5=staging_h5,
                **{
                    "hh_chunk": _HH_CHUNK,
                    "batch": _BATCH,
                    "summary_path": self.tmp_path / "summary.json",
                    **options,
                },
            )

    def materialize_chunked(self, **options):
        """``materialize_chunked`` on the fixture frame, as :meth:`prepared`
        prepares it."""

        self._runs += 1
        with staging_households_of(
            self.module,
            self.sparse_tests._copied_frame(self.fixtures),
            self.tmp_path / f"staging-{self._runs}",
        ) as (staging, staging_h5):
            return self.module.materialize_chunked(
                self.sparse_tests._copied_frame(self.fixtures),
                self.specs,
                staging=staging,
                staging_h5=staging_h5,
                **{
                    "hh_chunk": _HH_CHUNK,
                    "batch": _BATCH,
                    "summary_path": self.tmp_path / "summary.json",
                    **options,
                },
            )

    def serial(self):
        # Every run writes its chunk files; the run removes this parent with
        # its chunk directory.
        batch_parent = self.tmp_path / f"chunks-serial-{self._runs}"
        materialized = self.materialize_chunked(batch_parent=batch_parent)
        assert not batch_parent.exists()
        return materialized

    def serial_with_calls(self):
        """The serial run, with the chunk engine's calls in each process."""

        log_directory = self.tmp_path / "engine-log-serial"
        log_directory.mkdir()
        self.monkeypatch.setenv(CALL_LOG, str(log_directory))
        materialized = self.serial()
        self.monkeypatch.delenv(CALL_LOG)
        return materialized, call_log(log_directory)

    def pooled(self, workers: int, *, label: str):
        log_directory = self.tmp_path / f"engine-log-{label}"
        log_directory.mkdir()
        self.monkeypatch.setenv(CALL_LOG, str(log_directory))
        # The run makes this parent for its chunk directory, and removes both
        # once it has run.
        batch_parent = self.tmp_path / f"chunks-{label}"
        materialized = self.materialize_chunked(
            workers=_planning(self.module, str(workers)),
            batch_parent=batch_parent,
            worker_setup=install_stand_ins_in_worker,
        )
        self.monkeypatch.delenv(CALL_LOG)
        assert not batch_parent.exists(), label
        return materialized, call_log(log_directory)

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

    The chunk engine's values are fractional, so float32 rounding is
    compared, and the surface is ``test_us_acs_local_sparse_cd.py``'s:
    district rows split from their state parents after the engine pass, a
    district row without a state, and chunk 0's direct check of one district
    row of each concept (microcosm#1760).
    """

    runs = _PooledRuns(monkeypatch, tmp_path)
    serial, serial_calls = runs.serial_with_calls()
    assert set(serial_calls) == {os.getpid()}
    assert len(serial_calls[os.getpid()]) == len(_CHUNK_SIZES)
    assert [stat["households"] for stat in serial.chunk_stats] == list(_CHUNK_SIZES)
    assert serial.district_split_check["all_equal"] is True
    assert (
        serial.district_split_check["district_rows_split"]
        == runs.sparse_tests._DISTRICT_ROWS
    )
    assert np.any(serial.matrix.data % 1 != 0)

    pooled = {}

    def run(workers: int) -> dict:
        materialized, calls = runs.pooled(workers, label=str(workers))
        # No chunk ran in this process.
        assert os.getpid() not in calls
        pooled[workers] = materialized
        assert_same_surface(serial, materialized, label=f"{workers} pool worker(s)")
        return _surface_result(materialized)

    assert_identical_across_worker_counts(run, worker_counts=(1, 3))
    assert canonical_result_bytes(_surface_result(serial)) == canonical_result_bytes(
        _surface_result(pooled[1])
    )

    for workers, materialized in pooled.items():
        stats = materialized.chunk_stats
        assert [stat["households"] for stat in stats] == list(_CHUNK_SIZES)
        assert [(stat["chunk"], stat["of"]) for stat in stats] == [
            (chunk, len(_CHUNK_SIZES)) for chunk in range(1, len(_CHUNK_SIZES) + 1)
        ]
        assert os.getpid() not in {stat["worker_pid"] for stat in stats}
        record = materialized.workers
        assert record["stage"] == "materialize_chunks"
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
    files, specs, batch, refuse, worker_setup, fills, engine, dependent_share = options[
        "initargs"
    ][5:]
    assert len(files) == len(_CHUNK_SIZES)
    assert (batch, refuse, worker_setup) == (_BATCH, True, install_stand_ins_in_worker)
    # The reviewed-null fills, which each worker applies to its chunks: none
    # for the fixture frame.
    assert fills == {}
    assert engine == runs.module._installed_engine_version()
    # Dependents' own returns are off unless the stage is told to count them.
    assert dependent_share is None


@pytest.mark.parametrize("setting", ["serial", "2"])
def test_every_chunk_is_told_the_dependents_filing_share(
    setting, monkeypatch, tmp_path
) -> None:
    """The share a run was given reaches the function that computes a chunk, in
    a pool's worker as in this process. A worker that lost it would count
    dependents' returns under the other rule, and no error would say so."""

    from microcosm.build import worker_pool as worker_pool_module

    class ChunkReachedError(Exception):
        """A chunk is about to be computed; nothing after it is tested here."""

    runs = _PooledRuns(monkeypatch, tmp_path)
    shares = []

    def told(*_arguments, **options):
        shares.append(options["dependent_voluntary_filing_share"])
        raise ChunkReachedError

    def in_this_process(_settings, **options):
        files, specs, batch, refuse, _setup, *rest = options["initargs"][5:]
        runs.module._LocalMaterializeWorker(
            files, specs, batch, refuse, None, *rest
        ).run(0)

    monkeypatch.setattr(runs.module, "_materialize_chunk", told)
    monkeypatch.setattr(worker_pool_module, "WorkerPool", in_this_process)
    with pytest.raises(ChunkReachedError):
        runs.materialize_chunked(
            workers=_planning(runs.module, setting),
            batch_parent=tmp_path / "chunks",
            worker_setup=install_stand_ins_in_worker,
            dependent_voluntary_filing_share=0.25,
        )
    assert shares == [0.25]


@pytest.mark.parametrize("setting", ["serial", "2"])
def test_a_chunk_worker_made_on_another_engine_computes_nothing(
    setting, monkeypatch, tmp_path
) -> None:
    """A worker compares the policyengine-us version the stage started on with
    the one installed when the worker is made, in a pool's process or in this
    one, and refuses another before its first chunk, naming both."""

    runs = _PooledRuns(monkeypatch, tmp_path)
    log_directory = tmp_path / "engine-log"
    log_directory.mkdir()
    monkeypatch.setenv(CALL_LOG, str(log_directory))
    installed = runs.module._installed_engine_version()
    with (
        runs.prepared(
            workers=_planning(runs.module, setting),
            batch_parent=tmp_path / "chunks",
            worker_setup=install_stand_ins_in_worker,
            engine_version="0.0.1",
        ) as chunks,
        pytest.raises(
            RuntimeError, match=f"changed from 0.0.1 to {installed} while this"
        ),
        chunks,
    ):
        chunks.materialize()
    assert call_log(log_directory) == {}


def test_a_worker_in_this_process_refuses_another_engine_this_process_loaded(
    monkeypatch, tmp_path
) -> None:
    """A run without a pool computes with the engine this process loaded
    before the worker was made, which stays loaded when the first version is
    installed again."""

    sparse_tests = _load_sparse_cd_tests()
    module = sparse_tests._load_tool_module()
    monkeypatch.setitem(
        sys.modules, "policyengine_us", SimpleNamespace(__version__="0.0.2")
    )
    installed = module._installed_engine_version()
    with pytest.raises(RuntimeError, match=f"changed from {installed} to 0.0.2 while"):
        _local_worker(module, (), ())


def test_a_worker_refuses_a_chunk_computed_on_another_engine(
    monkeypatch, tmp_path
) -> None:
    """A pool's worker is made before its process loads the engine, so one
    that another version answered is refused after its chunk, though the
    version the stage started on is the one installed at both checks."""

    sparse_tests = _load_sparse_cd_tests()
    module = sparse_tests._load_tool_module()
    fixtures = sparse_tests._load_fixtures()
    written = HouseholdBatchFiles(
        tmp_path, iter(_chunks(fixtures)), label="Fixture chunk", writer="fixture"
    )
    worker = _local_worker(module, written.files, _layout_specs(sparse_tests, fixtures))

    def loads_another_engine(*_arguments, **_options) -> None:
        engine = SimpleNamespace(__version__="0.0.2")
        monkeypatch.setitem(sys.modules, "policyengine_us", engine)

    monkeypatch.setattr(module, "_materialize_chunk", loads_another_engine)
    installed = module._installed_engine_version()
    with pytest.raises(RuntimeError, match=f"changed from {installed} to 0.0.2 while"):
        worker.run(0)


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
    """Each worker's chunk engine calls, in order, are those of the chunks
    the run says it ran, each over its chunk's households, and over no other
    household."""

    runs = _PooledRuns(monkeypatch, tmp_path)
    materialized, engines = runs.pooled(3, label="three")

    chunks_by_worker: dict[int, list[int]] = {}
    for chunk, stat in enumerate(materialized.chunk_stats):
        chunks_by_worker.setdefault(stat.get("worker_pid"), []).append(chunk)
    assert set(engines) == set(chunks_by_worker)
    assert os.getpid() not in engines
    for pid, chunks in chunks_by_worker.items():
        assert [tuple(event["households"]) for event in engines[pid]] == [
            runs.chunk_households(chunk) for chunk in chunks
        ], pid


def test_a_chunk_that_fails_in_a_worker_stops_the_run_and_its_files_are_removed(
    monkeypatch, tmp_path
) -> None:
    runs = _PooledRuns(monkeypatch, tmp_path)
    failing = runs.chunk_households(2)[1]
    monkeypatch.setenv(FAIL_ON_HOUSEHOLD, str(failing))

    with pytest.raises(
        WorkerPoolUnitError,
        match=(
            r"materialize chunk 3/4 failed in worker \d+: .*the stand-in engine "
            f"refuses household {failing}"
        ),
    ):
        runs.pooled(2, label="failing")
    assert not (tmp_path / "chunks-failing").exists()


@pytest.mark.parametrize("setting", ["2", "serial", None])
def test_every_run_needs_a_directory_for_its_chunk_files(
    setting, monkeypatch, tmp_path
) -> None:
    """Every run writes its chunk files, a run without a pool too (tracker
    task 3.1 · 8), so every run needs their directory's parent."""

    runs = _PooledRuns(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="batch_parent"):
        runs.materialize_chunked(
            workers=None if setting is None else _planning(runs.module, setting)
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
    with runs.prepared(
        workers=_planning(runs.module, "2"),
        batch_parent=batch_parent,
        worker_setup=install_stand_ins_in_worker,
    ) as chunks:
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


def test_the_log_gives_the_bytes_the_chunk_files_take(
    monkeypatch, tmp_path, capsys
) -> None:
    """The chunk files are removed when the stage leaves the chunks, so a
    build's log is where the disk they took can be read afterwards."""

    runs = _PooledRuns(monkeypatch, tmp_path)
    batch_parent = tmp_path / "checkpoint"
    batch_parent.mkdir()
    with runs.prepared(batch_parent=batch_parent) as chunks, chunks:
        (directory,) = batch_parent.iterdir()
        bytes_on_disk = sum(path.stat().st_size for path in directory.iterdir())
    logged = re.findall(
        r"materialize: wrote .*, ([\d,]+) bytes, to (.+) \(peakRSS",
        capsys.readouterr().out,
    )
    assert bytes_on_disk
    assert logged == [(f"{bytes_on_disk:,}", str(directory))]


def test_the_chunks_are_planned_by_the_shared_planner_when_they_start(
    monkeypatch, tmp_path
) -> None:
    """Tracker task 3.1 · 2: the chunks' plan is the pooled-stage planner's
    ``materialize_chunks`` plan, with 1 GiB reserved for the results beside
    this process's footprint, one unit per chunk, the largest engine
    batch's households (at most ``--batch``), the stage's interim worker
    figure, and a worker replaced after two chunks. (When the footprint is
    read is not checked here.)"""
    runs = _PooledRuns(monkeypatch, tmp_path)
    materialized, _engines = runs.pooled(3, label="three")
    record = materialized.workers
    assert record["stage"] == "materialize_chunks"
    assert record["chosen_by"] == f"{SETTING}=3"
    assert record["units"] == len(_CHUNK_SIZES)
    assert record["maximum_batch_size"] == _BATCH
    assert record["worker_peak_bytes"] == 6 * _GIB
    assert record["max_units_per_worker"] == 2
    assert record["parent_at_start"]["reserved_bytes"] == {"its results": _GIB}
    assert record["pool_workers"] == 3


def test_chunks_with_no_room_for_one_worker_run_in_this_process(
    monkeypatch, tmp_path
) -> None:
    """A 4 GiB machine's 3 GiB budget has no room for a 6 GiB worker beside
    this process and the results: the chunks run in the materialize process,
    from their files, which the run removes, and the plan says why, where the
    chunk plan before the shared planner stopped the stage. The matrix is
    the serial run's."""
    runs = _PooledRuns(monkeypatch, tmp_path)
    serial = runs.serial()
    log_directory = tmp_path / "engine-log-small"
    log_directory.mkdir()
    monkeypatch.setenv(CALL_LOG, str(log_directory))
    batch_parent = tmp_path / "chunks-small"
    small = runs.materialize_chunked(
        workers=_planning(runs.module, memory_gib=4),
        batch_parent=batch_parent,
        worker_setup=install_stand_ins_in_worker,
    )
    assert small.workers["mode"] == "serial"
    assert small.workers["chosen_by"] == "planner"
    assert "no room for one pool worker of 6.00 GiB" in small.workers["reason"]
    assert not batch_parent.exists()
    calls = call_log(log_directory)
    assert set(calls) == {os.getpid()}
    assert len(calls[os.getpid()]) == len(_CHUNK_SIZES)
    assert canonical_result_bytes(_surface_result(small)) == canonical_result_bytes(
        _surface_result(serial)
    )


def test_the_chunks_plan_one_unit_per_chunk_and_their_largest_engine_batch() -> None:
    """The chunks' pool has one unit per chunk of ``--hh-chunk`` households,
    and its largest engine batch is ``--batch`` households, or the largest
    chunk when that is smaller or ``--batch`` is 0 (each chunk in one
    simulation)."""
    module = _load_sparse_cd_tests()._load_tool_module()
    planning = _planning(module, "3")

    def chunk_plan(households: int, batch: int):
        return module._plan_materialize_chunks(
            planning, households=households, hh_chunk=4, batch=batch
        )

    assert (chunk_plan(15, 3).units, chunk_plan(15, 3).maximum_batch_size) == (4, 3)
    assert chunk_plan(15, 0).maximum_batch_size == 4
    assert chunk_plan(15, 10).maximum_batch_size == 4
    assert (chunk_plan(3, 10).units, chunk_plan(3, 10).maximum_batch_size) == (1, 3)


def test_a_frame_with_no_households_plans_no_chunk_pool() -> None:
    """No households make no chunk, so there is no pool to plan (review
    round 1 of tracker task 3.1 · 2), rather than a plan of one chunk that
    never existed."""
    module = _load_sparse_cd_tests()._load_tool_module()
    no_plan = module._plan_materialize_chunks(
        _planning(module, "3"), households=0, hh_chunk=4, batch=3
    )
    assert no_plan is None


def test_the_request_reads_the_cost_model_once_for_every_pool(monkeypatch) -> None:
    """The materialize stage's request reads the stage cost model when the
    stage starts, and each pool it plans afterwards uses that reading."""
    module = _load_sparse_cd_tests()._load_tool_module()
    reads: list[str] = []

    def load_model():
        reads.append("read")
        return EMPTY_MODEL

    monkeypatch.setattr(module, "load_stage_cost_model", load_model)
    planning = module._LocalPoolPlanning(
        {SETTING: "2"}, total_memory_bytes=64 * _GIB, usable_cores=8
    )
    assert reads == ["read"]
    for stage_name in (
        "materialize_chunks",
        "december_ssi_amounts",
        "medicaid_eligibility",
    ):
        planning.plan(stage_name, units=3, maximum_batch_size=100)
    assert reads == ["read"]


def test_one_chunk_runs_in_this_process(monkeypatch, tmp_path) -> None:
    runs = _PooledRuns(monkeypatch, tmp_path)
    one = runs.materialize_chunked(
        hh_chunk=sum(_CHUNK_SIZES),
        workers=_planning(runs.module, "3"),
        batch_parent=tmp_path / "chunks-one",
        worker_setup=install_stand_ins_in_worker,
    )
    assert [stat["households"] for stat in one.chunk_stats] == [sum(_CHUNK_SIZES)]
    assert one.workers["mode"] == "serial"
    assert "it has one household chunk" in one.workers["reason"]
    assert not (tmp_path / "chunks-one").exists()


def test_the_chunks_report_their_plan_then_their_pool(monkeypatch, tmp_path) -> None:
    """Tracker task 3.1 · 2: the chunks hand ``report_pool`` their plan
    before any chunk runs, and their plan and the pool's report
    (``pool_report_record``) once the pool has closed, under their stage's
    name ``materialize_chunks``. Since tracker task 3.1 · 8 the plan is made,
    and handed on, once the chunk files are written, so that it reads this
    process's footprint after the staging reader is dropped."""
    from microcosm.build import worker_pool
    from microcosm.build.pool_planner import LOCAL_AREA_STAGES

    runs = _PooledRuns(monkeypatch, tmp_path)
    batch_parent = tmp_path / "chunks"
    reports: list[tuple[str, dict, bool]] = []

    def report_pool(pool_name: str, record: dict) -> None:
        reports.append((pool_name, record, batch_parent.exists()))

    with (
        runs.prepared(
            workers=_planning(runs.module, "2"),
            batch_parent=batch_parent,
            worker_setup=install_stand_ins_in_worker,
            report_pool=report_pool,
        ) as prepared,
        prepared as chunks,
    ):
        assert reports == []
        materialized = chunks.materialize()

    assert "materialize_chunks" in LOCAL_AREA_STAGES
    assert [name for name, _record, _files in reports] == ["materialize_chunks"] * 2
    (_name, planned, files_then), (_same, closed, _files_after) = reports
    assert set(planned) == {"plan"}
    assert planned["plan"]["stage"] == "materialize_chunks"
    assert planned["plan"]["mode"] == "pooled"
    assert files_then
    assert closed["plan"] == planned["plan"]
    assert closed["plan"]["maximum_batch_size"] == _BATCH
    assert {name: materialized.workers[name] for name in planned["plan"]} == planned[
        "plan"
    ]
    pool = closed["pool"]
    assert pool["units_completed"] == len(_CHUNK_SIZES)
    assert pool["peak_worker_memory_bytes"] > 0
    run_record = materialized.workers["pool"]
    assert {name: run_record[name] for name in pool if name != "failed_attempts"} == {
        name: value for name, value in pool.items() if name != "failed_attempts"
    }
    assert set(pool) == set(worker_pool.pool_report_record(_a_pool_report()))


def test_serial_chunks_report_only_their_plan(monkeypatch, tmp_path) -> None:
    runs = _PooledRuns(monkeypatch, tmp_path)
    reports: list[tuple[str, dict]] = []
    with (
        runs.prepared(
            workers=_planning(runs.module, "serial"),
            batch_parent=tmp_path / "chunks",
            report_pool=lambda pool_name, record: reports.append((pool_name, record)),
        ) as prepared,
        prepared as chunks,
    ):
        materialized = chunks.materialize()
    [(name, record)] = reports
    assert name == "materialize_chunks"
    assert set(record) == {"plan"}
    assert record["plan"]["mode"] == "serial"
    assert record["plan"]["chosen_by"] == f"{SETTING}=serial"
    assert materialized.workers == record["plan"]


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
    with runs.prepared(
        workers=_planning(runs.module, "2"),
        batch_parent=batch_parent,
        worker_setup=install_stand_ins_in_worker,
    ) as chunks:
        with pytest.raises(OSError, match="No space left on device"), chunks:
            pass
    assert files_before_failure == [["batch-00000.pickle"]]
    assert sorted(batch_parent.iterdir()) == [kept]


def test_a_serial_run_reads_its_chunks_from_their_files(monkeypatch, tmp_path) -> None:
    """A serial run writes its chunk files too, and its chunks run in this
    process, each read from its own file, which the run removes (tracker task
    3.1 · 8). (Chunk directories a killed run left are removed by
    ``do_materialize`` before its first run.)"""

    runs = _PooledRuns(monkeypatch, tmp_path)
    batch_parent = tmp_path / "chunks"
    read: list[int] = []
    own_worker = runs.module._LocalMaterializeWorker

    class _RecordedWorker(own_worker):
        def run(self, chunk_index, **options):
            assert len(list(batch_parent.glob("materialize_chunks*/*.pickle"))) == (
                len(_CHUNK_SIZES)
            )
            read.append(chunk_index)
            return super().run(chunk_index, **options)

    monkeypatch.setattr(runs.module, "_LocalMaterializeWorker", _RecordedWorker)
    serial = runs.materialize_chunked(
        workers=_planning(runs.module, "serial"), batch_parent=batch_parent
    )
    assert [stat["households"] for stat in serial.chunk_stats] == list(_CHUNK_SIZES)
    assert read == list(range(len(_CHUNK_SIZES)))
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
            owner = memory_owner(kept_table[column].to_numpy())
            for dropped_values in dropped:
                assert not np.shares_memory(owner, dropped_values), (entity, column)
                compared += 1
    assert compared > 0
