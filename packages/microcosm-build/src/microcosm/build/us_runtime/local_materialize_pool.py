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

The pooled-stage planner plans the chunks' pool when the chunks start
(``materialize_chunks`` in :data:`microcosm.build.pool_planner.LOCAL_AREA_STAGES`,
tracker task 3.1 · 2), from the machine, the operator's
``MICROCOSM_LOCAL_MATERIALIZE_WORKERS``, the memory this process holds once
the frame is prepared, and the chunks.
"""

from __future__ import annotations

import hashlib
import importlib.util
import pickle
import sys
import zlib
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

    from microcosm.frame import Frame

__all__ = [
    "CHUNK_FILE_PREFIX",
    "LocalMaterializeChunk",
    "LocalMaterializeChunkResult",
    "MaterializeChunkFileError",
    "MaterializeChunkFiles",
    "local_release_tool",
    "materialize_local_chunk",
    "remove_chunk_files",
    "start_local_materialize_worker",
]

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
        direct_check: Chunk 0's comparison of one directly computed district
            row of each concept with the row split from its state parent;
            ``None`` for other chunks.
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
