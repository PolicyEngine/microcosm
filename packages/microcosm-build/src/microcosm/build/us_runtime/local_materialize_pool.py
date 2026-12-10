"""Pooled materialize chunks of the US ACS local-area build (tracker task 2.5 · 1).

The local-area release tool (``tools/build_us_acs_local_release.py``) computes
its target matrix one household chunk at a time. With pooled chunks the tool
prepares the frame as a serial run does (the input projection, the
reviewed-null fill and the nesting checks), writes each chunk's prepared rows
to a file of its own (:class:`MaterializeChunkFiles`), and runs the chunks in
worker processes of the shared pool (:mod:`microcosm.build.worker_pool`):

- each worker reads only the files of the chunks it is given, runs
  policyengine-us on each, checks the chunk's district rows against their
  state parents, and returns the chunk's nonzero matrix entries and check
  counts (:class:`LocalMaterializeChunkResult`);
- the tool adds the results in chunk order, as a serial run adds its chunks,
  so the target matrix is the serial run's, byte for byte;
- new chunks and worker starts wait while the machine's free memory, less
  what busy workers may still grow by to reach one worker's planned peak, is
  below that peak (tracker task 2.6 · 3), as in the build's other pools.

The types and the worker entry points live here, in an importable package, so
a spawned worker can unpickle them and find them however the tool was loaded;
the worker loads the tool itself when it starts (:func:`local_release_tool`).

:func:`plan_local_materialize_workers` chooses how many workers run and the
limits each runs under, from the machine and the operator's
``MICROCOSM_LOCAL_MATERIALIZE_WORKERS``, with the figures pooled post-export
scoring planned with before the pooled-stage planner (Anthony, 5 December
2026). They are post-export scoring's interim figures in that planner
(:data:`microcosm.build.pool_planner.POST_EXPORT_SCORING`); the pooled-stage
planner does not plan this pool.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import pickle
import sys
import zlib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from microcosm.build import host_resources
from microcosm.build.pool_planner import POST_EXPORT_SCORING
from microcosm.build.stage_cost_model import batch_band
from microcosm.build.worker_pool import WorkerPoolSettings

if TYPE_CHECKING:
    import numpy as np

    from microcosm.frame import Frame

__all__ = [
    "CHUNK_FILE_PREFIX",
    "LOCAL_MATERIALIZE_WORKERS_VARIABLE",
    "LocalMaterializeChunk",
    "LocalMaterializeChunkResult",
    "LocalMaterializeWorkerPlan",
    "LocalMaterializeWorkersError",
    "MaterializeChunkFileError",
    "MaterializeChunkFiles",
    "local_release_tool",
    "materialize_local_chunk",
    "plan_local_materialize_workers",
    "remove_chunk_files",
    "start_local_materialize_worker",
]

_GIB = 2**30


# ---------------------------------------------------------------------------
# How many workers, and their limits
# ---------------------------------------------------------------------------

#: This process's planned peak while the workers run (6 GiB), and the chunks a
#: worker runs before a fresh worker takes its place (2): post-export
#: scoring's interim figures.
PARENT_PEAK_BYTES = POST_EXPORT_SCORING.interim_parent_peak_bytes
UNITS_PER_WORKER = POST_EXPORT_SCORING.max_units_per_worker


def worker_peak_bytes(maximum_batch_size: int | None) -> int:
    """One worker's planned peak for engine batches of up to
    ``maximum_batch_size`` households: post-export scoring's interim figure for
    the cost model's batch band of that size
    (:func:`microcosm.build.stage_cost_model.batch_band`), 6 GiB up to 2,000
    households, otherwise 8 GiB, also for a whole-file batch (``0``) and a size
    not known (``None``)."""
    return POST_EXPORT_SCORING.interim_worker_peak_bytes[batch_band(maximum_batch_size)]


#: The variable an operator sets: unset, blank or ``auto`` for the formula, a
#: positive whole number for that many pool workers, or ``serial`` to run the
#: chunks in the materialize process alone, with no chunk files.
LOCAL_MATERIALIZE_WORKERS_VARIABLE = "MICROCOSM_LOCAL_MATERIALIZE_WORKERS"


class LocalMaterializeWorkersError(ValueError):
    """``MICROCOSM_LOCAL_MATERIALIZE_WORKERS`` is not a setting, or the machine
    is too small for one worker and the operator did not say to run anyway."""


def _gib(count: int | float) -> str:
    return f"{count / _GIB:.2f} GiB"


@dataclass(frozen=True)
class LocalMaterializeWorkerPlan:
    """How materialize runs its household chunks on this machine.

    Attributes:
        serial: Run the chunks in the materialize process alone (the
            operator's ``serial``).
        workers: The most pool workers; ``None`` when serial. A run starts no
            more workers than it has chunks.
        chosen_by: ``"formula"``, or ``MICROCOSM_LOCAL_MATERIALIZE_WORKERS=<value>``.
        budget: The machine's memory and cores and the operator's
            ``--memory-budget`` and ``--max-cores``
            (:func:`microcosm.build.host_resources.resource_budget`).
        memory_cap_bytes: Each worker's memory-footprint cap; ``None`` when
            serial.
        max_units_per_worker: Chunks a worker runs before a fresh worker
            takes its place; ``None`` when serial.
        batch_size: The households of each engine simulation within a chunk
            (``--batch``), ``None`` when not known.
        worker_peak_bytes: One worker's planned peak for that batch size
            (:func:`worker_peak_bytes`).
    """

    serial: bool
    workers: int | None
    chosen_by: str
    budget: host_resources.ResourceBudget
    memory_cap_bytes: int | None
    max_units_per_worker: int | None
    batch_size: int | None
    worker_peak_bytes: int

    @property
    def planned_peak_bytes(self) -> int | None:
        """This process's planned peak while the workers run, plus every
        worker's."""
        if self.workers is None:
            return None
        return PARENT_PEAK_BYTES + self.workers * self.worker_peak_bytes

    def pool_settings(self, *, chunks: int) -> WorkerPoolSettings:
        """The shared pool's settings for a run of ``chunks`` chunks.

        At most one worker per chunk. Each worker is handed this process's
        policyengine-us lock-check record
        (:func:`~microcosm.build.us_runtime.take_up_contract.us_engine_abi_lock_check_environment`),
        so it does not check the lock file again when it imports the release
        tools; without one (no check ran here) each worker checks it itself.
        Workers inherit this process's environment, thread variables included,
        so each engine runs with the thread counts a serial run uses. New chunks
        and worker starts wait while this machine's free memory, less what busy
        workers may still grow by to reach one worker's planned peak each, is
        below that peak (``planned_worker_peak_bytes``).

        Raises:
            ValueError: When the plan is serial or ``chunks`` is below one.
        """
        if self.serial or self.workers is None:
            raise ValueError("A serial materialize plan starts no pool.")
        if isinstance(chunks, bool) or not isinstance(chunks, int) or chunks < 1:
            raise ValueError(f"A pooled run needs at least one chunk; got {chunks!r}.")
        from microcosm.build.us_runtime.take_up_contract import (
            us_engine_abi_lock_check_environment,
        )

        environment = dict(us_engine_abi_lock_check_environment())
        return WorkerPoolSettings(
            workers=min(self.workers, chunks),
            memory_cap_bytes=self.memory_cap_bytes,
            max_units_per_worker=self.max_units_per_worker,
            worker_environment=environment or None,
            # New chunks and worker starts wait while free memory, less what
            # busy workers may still grow by, is below one worker's planned
            # peak (tracker task 2.6 · 3, Anthony's answer of 10 December).
            planned_worker_peak_bytes=self.worker_peak_bytes,
        )

    def record(self) -> dict[str, object]:
        """The plan's figures, as run metadata."""
        return {
            "mode": "serial" if self.serial else "pooled",
            "chosen_by": self.chosen_by,
            "workers": self.workers,
            "batch_size": self.batch_size,
            "worker_peak_bytes": self.worker_peak_bytes,
            "planned_peak_bytes": self.planned_peak_bytes,
            "memory_cap_bytes": self.memory_cap_bytes,
            "max_units_per_worker": self.max_units_per_worker,
        }

    def describe(self) -> str:
        """The line materialize prints when the stage starts."""
        budget = self.budget
        cores = f"{budget.usable_cores} usable core(s)"
        if budget.max_cores is not None:
            cores += f", {host_resources.MAX_CORES_OPTION} {budget.max_cores}"
        machine = f"{cores}, {_gib(budget.total_memory_bytes)} of memory"
        if self.serial:
            return (
                "Materialize chunks run in this process alone "
                f"({self.chosen_by}; {machine})."
            )
        planned = self.planned_peak_bytes
        against = "above" if planned > budget.memory_budget_bytes else "within"
        batches = (
            "engine batches of a size not known"
            if self.batch_size is None
            else f"engine batches of up to {self.batch_size:,} households"
        )
        return (
            f"Materialize chunks: up to {self.workers} pool worker"
            f"{'' if self.workers == 1 else 's'} ({self.chosen_by}; {machine}). "
            f"Planned peak while the workers run {_gib(planned)} "
            f"({_gib(PARENT_PEAK_BYTES)} for this process, "
            f"{_gib(self.worker_peak_bytes)} per worker for {batches}), "
            f"{against} the budget of {_gib(budget.memory_budget_bytes)} "
            f"({budget.memory_budget.describe()}). Each worker is capped at "
            f"{_gib(self.memory_cap_bytes)} and replaced after "
            f"{self.max_units_per_worker} chunks. New chunks and worker starts "
            "wait while this machine's free memory, less what busy workers may "
            f"still grow by to reach {_gib(self.worker_peak_bytes)} each, is "
            f"below {_gib(self.worker_peak_bytes)}."
        )


def _requested_workers(value: str) -> int | str | None:
    """``None`` for the formula, ``"serial"``, or a count."""
    if value in ("", "auto"):
        return None
    if value == "serial":
        return "serial"
    if value.isascii() and value.isdigit():
        try:
            count = int(value)
        except ValueError:  # longer than int() will parse
            count = 0
        if count > 0:
            return count
    raise LocalMaterializeWorkersError(
        f"{LOCAL_MATERIALIZE_WORKERS_VARIABLE} must be auto, serial or a positive "
        f"whole number of materialize workers, got {value!r}."
    )


def plan_local_materialize_workers(
    environment: Mapping[str, str] = os.environ,
    *,
    total_memory_bytes: int | None = None,
    usable_cores: int | None = None,
    batch_size: int | None = None,
) -> LocalMaterializeWorkerPlan:
    """Choose materialize's workers and limits for this machine.

    Pooled post-export scoring's formula before the pooled-stage planner,
    with W one worker's planned peak for engine batches of ``batch_size``
    households (``--batch``): 6 GiB for batches of up to 2,000 households,
    8 GiB otherwise.

    - Workers: ``min(cores - 1, floor((budget - 6 GiB) / W))``, at least one,
      unless ``MICROCOSM_LOCAL_MATERIALIZE_WORKERS`` names a count or
      ``serial``. The budget is ``--memory-budget``
      (``MICROCOSM_MEMORY_BUDGET``), 75% of memory by default, and the cores
      are the usable cores, at most ``--max-cores`` (``MICROCOSM_MAX_CORES``).
    - A memory term below one means no room for this process and one worker
      within the budget, which is refused unless the variable names a count or
      ``serial``.
    - Each worker is capped at ``max(W, (budget - 6 GiB) / workers)`` of
      memory footprint and replaced after two chunks; it inherits this
      process's thread variables.
    - New chunks and worker starts wait while this machine's free memory,
      less what busy workers may still grow by to reach W each, is below W
      (the pool's ``planned_worker_peak_bytes``, tracker task 2.6 · 3).

    ``total_memory_bytes`` and ``usable_cores`` replace the machine's readings,
    for tests.

    Raises:
        LocalMaterializeWorkersError: For a value that is not a setting, a
            budget the machine cannot give, or a budget too small for one
            worker.
    """
    requested = _requested_workers(
        environment.get(LOCAL_MATERIALIZE_WORKERS_VARIABLE, "")
    )
    try:
        budget = host_resources.resource_budget(
            environment,
            total_memory_bytes=total_memory_bytes,
            usable_cores=usable_cores,
        )
    except host_resources.HostResourcesError as error:
        raise LocalMaterializeWorkersError(str(error)) from None
    room = budget.memory_budget_bytes - PARENT_PEAK_BYTES
    per_worker = worker_peak_bytes(batch_size)
    if requested == "serial":
        return LocalMaterializeWorkerPlan(
            serial=True,
            workers=None,
            chosen_by=f"{LOCAL_MATERIALIZE_WORKERS_VARIABLE}=serial",
            budget=budget,
            memory_cap_bytes=None,
            max_units_per_worker=None,
            batch_size=batch_size,
            worker_peak_bytes=per_worker,
        )
    if requested is None:
        memory_term = room // per_worker
        if memory_term < 1:
            raise LocalMaterializeWorkersError(
                "There is no room for pooled materialize chunks on this "
                f"machine: this process and one pool worker need "
                f"{_gib(PARENT_PEAK_BYTES + per_worker)} within the memory "
                f"budget of {_gib(budget.memory_budget_bytes)} "
                f"({budget.memory_budget.describe()}, of "
                f"{_gib(budget.total_memory_bytes)}). Set "
                f"{LOCAL_MATERIALIZE_WORKERS_VARIABLE} to a number of workers, "
                "or to serial to run the chunks in this process alone, to run "
                f"it anyway, or give a larger {host_resources.MEMORY_BUDGET_OPTION}."
            )
        workers = min(max(1, budget.cores - 1), memory_term)
        chosen_by = "formula"
    else:
        workers = requested
        chosen_by = f"{LOCAL_MATERIALIZE_WORKERS_VARIABLE}={requested}"
    return LocalMaterializeWorkerPlan(
        serial=False,
        workers=workers,
        chosen_by=chosen_by,
        budget=budget,
        memory_cap_bytes=max(per_worker, room // workers),
        max_units_per_worker=UNITS_PER_WORKER,
        batch_size=batch_size,
        worker_peak_bytes=per_worker,
    )


# ---------------------------------------------------------------------------
# A chunk, its file, and its result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LocalMaterializeChunk:
    """One household chunk, prepared for the engine.

    Attributes:
        chunk_index: The chunk's position, from 0.
        low: The position of its first household in the prepared frame.
        household_ids: The prepared frame's household ids of its positions,
            in order: the households the engine must return.
        frame: The chunk's households, with their persons and groups, after
            the input projection and the reviewed-null fill.
    """

    chunk_index: int
    low: int
    household_ids: np.ndarray
    frame: Frame


@dataclass(frozen=True)
class LocalMaterializeChunkResult:
    """What one chunk adds to the target matrix and to the checks.

    Attributes:
        chunk_index: The chunk's position, from 0.
        households: Households in the chunk.
        compiled_names: Names of the targets the engine compiled for the chunk,
            besides chunk 0's direct district-row checks.
        matrix_parts: The chunk's nonzero matrix entries as the target
            assembler holds them: its row, column and value arrays, in the
            order they were added (``SparseTargetAssembler.parts``).
        rows_without_parent_check: District rows with no state parent to be
            compared with; ``None`` for a surface with no district rows.
        parent_check_counts: The counts of the comparison of the chunk's
            district rows with their state parents, in the order the serial
            run records them.
        direct_check: Chunk 0's comparison of one directly computed district
            row per carrier with the stored row; ``None`` for other chunks.
        wall_seconds: Wall time of the chunk, reading its file included.
        worker_pid: The process that ran the chunk.
        footprint_bytes: That process's memory footprint when the chunk ended
            (:func:`microcosm.build.worker_pool.process_memory_bytes`), or
            ``None`` where it cannot be read.
    """

    chunk_index: int
    households: int
    compiled_names: frozenset[str]
    matrix_parts: tuple[tuple[Any, ...], tuple[Any, ...], tuple[Any, ...]]
    rows_without_parent_check: int | None
    parent_check_counts: dict[str, int]
    direct_check: dict[str, object] | None
    wall_seconds: float
    worker_pid: int
    footprint_bytes: int | None


class MaterializeChunkFileError(RuntimeError):
    """A chunk file cannot be read, or its bytes are not those written."""


#: The start of each chunk file's name; a chunk directory holds nothing else.
CHUNK_FILE_PREFIX = "chunk-"


class _HashingWriter:
    """A file that hashes what is written to it."""

    def __init__(self, handle) -> None:
        self._handle = handle
        self.sha256 = hashlib.sha256()

    def write(self, data) -> int:
        self.sha256.update(data)
        return self._handle.write(data)


class MaterializeChunkFiles:
    """Prepared household chunks, each pickled to its own file.

    The SHA-256 of each file's bytes is recorded as it is written. Indexing
    reads one chunk back, and refuses a file whose bytes do not hash to the
    recorded digest before unpickling it, so only bytes this run wrote are
    loaded. Unpickling gives back the same tables, dtypes, index, values,
    weights and strata, so the engine computes the values it would have
    computed on the chunk in memory.
    """

    def __init__(self, files: Sequence[tuple[str, str]]) -> None:
        self._files = tuple((Path(path), str(sha256)) for path, sha256 in files)

    @classmethod
    def write(
        cls, directory: Path, chunks: Iterable[LocalMaterializeChunk]
    ) -> MaterializeChunkFiles:
        """Write each chunk to ``directory`` and record its digest.

        A chunk file an earlier run left in ``directory`` is removed first.
        If a write fails, the files already written are removed.
        """
        directory = Path(directory)
        remove_chunk_files(directory)
        directory.mkdir(parents=True, exist_ok=True)
        files: list[tuple[str, str]] = []
        try:
            for number, chunk in enumerate(chunks):
                path = directory / f"{CHUNK_FILE_PREFIX}{number:05d}.pickle"
                with path.open("wb") as handle:
                    writer = _HashingWriter(handle)
                    files.append((str(path), ""))
                    pickle.dump(chunk, writer, protocol=pickle.HIGHEST_PROTOCOL)
                files[-1] = (str(path), writer.sha256.hexdigest())
                del chunk
        except BaseException:
            remove_chunk_files(directory)
            raise
        return cls(files)

    @property
    def files(self) -> tuple[tuple[str, str], ...]:
        """Each chunk's file and the SHA-256 written for it, in chunk order."""
        return tuple((str(path), sha256) for path, sha256 in self._files)

    def __len__(self) -> int:
        return len(self._files)

    def __iter__(self) -> Iterator[LocalMaterializeChunk]:
        for position in range(len(self._files)):
            yield self[position]

    def __getitem__(self, position: int) -> LocalMaterializeChunk:
        """Read chunk ``position`` back from its file."""
        path, sha256 = self._files[position]
        try:
            payload = path.read_bytes()
        except OSError as error:
            raise MaterializeChunkFileError(
                f"Materialize chunk file {path} cannot be read ({error}); the "
                "chunk is refused."
            ) from error
        observed = hashlib.sha256(payload).hexdigest()
        if observed != sha256:
            raise MaterializeChunkFileError(
                f"Materialize chunk file {path} has SHA-256 {observed}, not the "
                f"{sha256} written for it; the chunk is refused."
            )
        chunk = pickle.loads(payload)
        if (
            not isinstance(chunk, LocalMaterializeChunk)
            or chunk.chunk_index != position
        ):
            raise MaterializeChunkFileError(
                f"Materialize chunk file {path} does not hold chunk {position}."
            )
        return chunk

    def remove(self) -> None:
        """Remove every chunk file, and their directory once it is empty."""
        directories = {path.parent for path, _sha256 in self._files}
        for path, _sha256 in self._files:
            path.unlink(missing_ok=True)
        for directory in directories:
            _remove_if_empty(directory)


def remove_chunk_files(directory: Path) -> None:
    """Remove the chunk files in ``directory``, and it once it is empty.

    Only files named like chunk files are removed, so a directory holding
    anything else is kept.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return
    for path in directory.glob(f"{CHUNK_FILE_PREFIX}*.pickle"):
        path.unlink(missing_ok=True)
    _remove_if_empty(directory)


def _remove_if_empty(directory: Path) -> None:
    try:
        directory.rmdir()
    except OSError:
        pass


# ---------------------------------------------------------------------------
# The worker's entry points
# ---------------------------------------------------------------------------


def _source_sha256(module) -> str | None:
    """The SHA-256 of the bytes ``module`` ran, or of its file now."""
    recorded = getattr(module, "__loaded_sha256__", None)
    if recorded is not None:
        return str(recorded)
    try:
        return hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    except OSError:
        return None


def _refuse_other_bytes(module, path: Path, sha256: str | None) -> None:
    if sha256 is None:
        return
    observed = _source_sha256(module)
    if observed != sha256:
        raise RuntimeError(
            f"The local-area release tool at {path} has SHA-256 {observed}; the "
            f"materialize process runs {sha256}. A worker materializes chunks "
            "only with the code the materialize process runs, so a tool file "
            "changed while materialize ran is refused."
        )


def local_release_tool(module_name: str, path: str | Path, *, sha256: str | None):
    """The local-area release tool in this process: loaded already, or from
    ``path``.

    A worker spawned from a run of the tool has run the tool again as
    ``__mp_main__``, so the tool is usually loaded already; it is loaded from
    ``path`` only when it is not (the parent loaded it by path, as the tests
    do). With ``sha256``, the parent's digest of the tool's bytes, a tool
    whose bytes differ is refused. (The packages and the other tools it
    imports by name are not checked: the national release tool and the two
    surface tools, ``us_acs_local_cd_surface`` and
    ``us_acs_local_county_surface``, among them.)
    """
    path = Path(path).resolve()
    for candidate in (
        sys.modules.get(module_name),
        sys.modules.get("__mp_main__"),
        sys.modules.get("__main__"),
    ):
        file = getattr(candidate, "__file__", None)
        if file is not None and Path(file).resolve() == path:
            _refuse_other_bytes(candidate, path, sha256)
            return candidate
    name = module_name
    if name in {"__main__", "__mp_main__"} or name in sys.modules:
        name = f"_local_release_tool_{zlib.crc32(str(path).encode()):08x}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the local-area release tool from {path}")
    module = importlib.util.module_from_spec(spec)
    # Execute the bytes that are checked, not a second read of the file.
    source = path.read_bytes()
    module.__loaded_sha256__ = hashlib.sha256(source).hexdigest()
    _refuse_other_bytes(module, path, sha256)
    # Registered before it runs, as ``dataclasses`` resolves annotations
    # through ``sys.modules``.
    sys.modules[name] = module
    try:
        exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def start_local_materialize_worker(
    module_name: str, path: str, sha256: str | None, *arguments: Any
):
    """The pool's initializer: the tool's worker over its chunk files."""
    return local_release_tool(module_name, path, sha256=sha256)._LocalMaterializeWorker(
        *arguments
    )


def materialize_local_chunk(worker, chunk_index: int) -> LocalMaterializeChunkResult:
    """The pool's unit function: materialize chunk ``chunk_index``."""
    return worker.materialize(chunk_index)
