"""Household batches kept in files, each with the SHA-256 of its bytes.

The US release tools' pooled work reads a frame's household batches in other
processes: post-export scoring (tracker task 1.4 · 4), target compilation in
the shared worker pool (tracker task 2.3 · 1), the national input runs
(tracker task 2.3 · 2) and, since tracker tasks 3.1 · 4a and 3.1 · 5, the
local-area release's take-up runs and materialize chunks.
:class:`HouseholdBatchFiles` writes each batch once to its own file, records
the SHA-256 of the bytes written, and reads a batch back as a new object each
time it is indexed, refusing a file whose bytes changed or that cannot be
read (:class:`HouseholdBatchFileError`). So the process that wrote the files
holds only their paths and digests between batches, and a worker gets the
paths and digests (:attr:`HouseholdBatchFiles.files`), not the batches. A
batch is any object that pickles: a frame, or a materialize chunk that holds
one.

Each user names itself in the refusals with ``label`` and ``writer``, so
post-export scoring's read "Post-export batch file ... the scorer wrote".

The directory helpers make one uniquely named directory per run inside a
parent (:func:`new_household_batch_directory`), remove it with the parent the
run made once that is empty (:func:`remove_household_batch_directory`), and
remove the directories a run that was killed left behind
(:func:`remove_leftover_batch_directories`).
"""

from __future__ import annotations

import hashlib
import pickle
import shutil
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

__all__ = [
    "HouseholdBatchFileError",
    "HouseholdBatchFiles",
    "new_household_batch_directory",
    "remove_household_batch_directory",
    "remove_leftover_batch_directories",
]


class HouseholdBatchFileError(RuntimeError):
    """A household batch file changed or cannot be read; the batch is refused.

    Not a measurement that cannot be made: post-export scoring's held-out
    reports, which record those as unavailable, raise this.
    """


def new_household_batch_directory(
    batch_parent: Path | None, *, prefix: str
) -> tuple[Path, Path | None]:
    """A new directory for one run's batch files, and the parent it made.

    The directory is new and uniquely named inside ``batch_parent`` (the
    system's temporary directory without one), its name starting with
    ``prefix``, so a run only ever removes files it wrote, even when an
    earlier run used the same parent. The parent is made if it does not
    exist, and is then returned, so that the run can remove it again once it
    is empty.
    """
    made_parent = None
    if batch_parent is not None:
        batch_parent = Path(batch_parent)
        try:
            batch_parent.mkdir(parents=True)
        except FileExistsError:
            pass
        else:
            made_parent = batch_parent
    directory = Path(tempfile.mkdtemp(prefix=prefix, dir=batch_parent))
    return directory, made_parent


def remove_household_batch_directory(directory: Path, made_parent: Path | None) -> None:
    """Remove a run's batch directory, and the parent it made once empty."""
    shutil.rmtree(directory, ignore_errors=True)
    if made_parent is not None:
        try:
            made_parent.rmdir()
        except OSError:
            # Not empty: another run's directory, or files someone else put
            # there, which this run did not write.
            pass


def remove_leftover_batch_directories(
    batch_parent: Path, *, prefix: str
) -> tuple[Path, ...]:
    """Remove the batch directories in ``batch_parent`` whose names start with
    ``prefix``, and return them: those a run that was killed left behind.
    Nothing else in the parent is touched. (Two runs that share a parent at
    once are not supported: each removes the other's files.)"""
    batch_parent = Path(batch_parent)
    if not batch_parent.is_dir():
        return ()
    removed = tuple(
        sorted(
            path
            for path in batch_parent.glob(f"{prefix}*")
            if path.is_dir() and not path.is_symlink()
        )
    )
    for directory in removed:
        shutil.rmtree(directory)
    return removed


class _HashingWriter:
    """A file that hashes the bytes written to it as they pass."""

    def __init__(self, handle) -> None:
        self._handle = handle
        self.sha256 = hashlib.sha256()

    def write(self, data) -> int:
        self.sha256.update(data)
        return self._handle.write(data)


class HouseholdBatchFiles(Sequence):
    """Household batches, each kept in its own file.

    Each batch of ``batch_frames`` (a frame, or any object that pickles, such
    as a materialize chunk) is pickled straight into its own file in
    ``directory``, through a writer that hashes the bytes as they pass, and
    the SHA-256 of the bytes written is recorded; so the whole pickle is
    never held in memory beside the batch. The batches are taken one at a
    time, and each is freed before the next is asked for, so a caller that
    selects each batch as it is asked for never holds two. Indexing reads one
    batch back as a new object, which the caller frees once it is done with
    it. A file's bytes must hash to the recorded digest before they are
    unpickled, so only bytes the writer wrote are loaded and a file that
    changed is refused. Unpickling a frame gives back the same tables,
    dtypes, index, values, weights and strata.

    ``label`` names the work in refusals ("Post-export"), and ``writer`` the
    process that wrote the files ("scorer").

    With ``required_free_bytes``, a directory whose file system has less free
    space than that (``shutil.disk_usage``) is refused before the first batch
    is asked for, so no file is written (tracker task 3.1 · 7); ``None``, the
    default, checks nothing.
    """

    def __init__(
        self,
        directory: Path,
        batch_frames: Iterable[object],
        *,
        label: str,
        writer: str,
        required_free_bytes: int | None = None,
    ) -> None:
        self.directory = Path(directory)
        self.label = label
        self.writer = writer
        if required_free_bytes is not None:
            free_bytes = shutil.disk_usage(self.directory).free
            if free_bytes < required_free_bytes:
                raise HouseholdBatchFileError(
                    f"{label} batch files need {int(required_free_bytes):,} bytes "
                    f"free, and {self.directory} has {int(free_bytes):,}; no batch "
                    "file was written."
                )
        files: list[tuple[Path, str]] = []
        # A plain counter, not enumerate: enumerate keeps the tuple it last
        # returned, and so the last batch, until it is asked for the next.
        number = 0
        for batch_frame in batch_frames:
            path = self.directory / f"batch-{number:05d}.pickle"
            with path.open("wb") as handle:
                hashing_writer = _HashingWriter(handle)
                pickle.dump(
                    batch_frame, hashing_writer, protocol=pickle.HIGHEST_PROTOCOL
                )
            # Freed before the next batch is asked for.
            del batch_frame
            files.append((path, hashing_writer.sha256.hexdigest()))
            number += 1
        self._files = tuple(files)

    @property
    def files(self) -> tuple[tuple[str, str], ...]:
        """Each batch's file and the SHA-256 written for it, in batch order."""
        return tuple((str(path), sha256) for path, sha256 in self._files)

    @classmethod
    def written(
        cls, files: Sequence[tuple[str, str]], *, label: str, writer: str
    ) -> HouseholdBatchFiles:
        """Batches another process wrote, from its :attr:`files`.

        A pool worker reads its batches this way: each file is still refused
        unless its bytes hash to the digest the writer recorded.
        """
        batches = cls.__new__(cls)
        batches._files = tuple((Path(path), str(sha256)) for path, sha256 in files)
        batches.directory = batches._files[0][0].parent if batches._files else Path(".")
        batches.label = label
        batches.writer = writer
        return batches

    def __len__(self) -> int:
        return len(self._files)

    def __iter__(self) -> Iterator[object]:
        # By position, not the Sequence default, which ends at the first
        # IndexError: one raised while reading a batch would end the
        # iteration early, leaving later batches unread.
        for position in range(len(self._files)):
            yield self[position]

    def __getitem__(self, position: int) -> object:
        if isinstance(position, slice):
            raise TypeError(f"{self.label} batches are read one at a time.")
        path, sha256 = self._files[position]
        try:
            payload = path.read_bytes()
        except OSError as error:
            raise HouseholdBatchFileError(
                f"{self.label} batch file {path} cannot be read ({error}); the "
                "batch is refused."
            ) from error
        observed = hashlib.sha256(payload).hexdigest()
        if observed != sha256:
            raise HouseholdBatchFileError(
                f"{self.label} batch file {path} has SHA-256 {observed}, not the "
                f"{sha256} the {self.writer} wrote; the batch is refused."
            )
        return pickle.loads(payload)
