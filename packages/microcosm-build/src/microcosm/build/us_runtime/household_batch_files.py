"""Household batches kept in files, each with the SHA-256 of its bytes.

The US release tool's pooled work reads a frame's household batches in other
processes: post-export scoring (tracker task 1.4 · 4) and target compilation
in the shared worker pool (tracker task 2.3 · 1). :class:`HouseholdBatchFiles`
writes each batch frame once to its own file, records the SHA-256 of the
bytes written, and reads a batch back as a new frame each time it is indexed,
refusing a file whose bytes changed or that cannot be read
(:class:`HouseholdBatchFileError`). So the process that wrote the files holds
only their paths and digests between batches, and a worker gets the paths and
digests (:attr:`HouseholdBatchFiles.files`), not the frames.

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

from microcosm.frame import Frame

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


class HouseholdBatchFiles(Sequence):
    """A frame's household batches, each kept in its own file.

    Each frame of ``batch_frames`` is pickled to its own file in
    ``directory`` and the SHA-256 of the bytes written is recorded; the
    frames are taken one at a time, and each is freed before the next is
    asked for, so a caller that selects each batch as it is asked for never
    holds two. Indexing reads one batch back as a new frame, which the caller
    frees once it is done with it. A file's bytes must hash to the recorded
    digest before they are unpickled, so only bytes the writer wrote are
    loaded and a file that changed is refused. Unpickling gives back the same
    tables, dtypes, index, values, weights and strata.

    ``label`` names the work in refusals ("Post-export"), and ``writer`` the
    process that wrote the files ("scorer").
    """

    def __init__(
        self,
        directory: Path,
        batch_frames: Iterable[Frame],
        *,
        label: str,
        writer: str,
    ) -> None:
        self.directory = Path(directory)
        self.label = label
        self.writer = writer
        files: list[tuple[Path, str]] = []
        # A plain counter, not enumerate: enumerate keeps the tuple it last
        # returned, and so the last frame, until it is asked for the next.
        number = 0
        for batch_frame in batch_frames:
            payload = pickle.dumps(batch_frame, protocol=pickle.HIGHEST_PROTOCOL)
            # Freed before the next frame is asked for.
            del batch_frame
            path = self.directory / f"batch-{number:05d}.pickle"
            path.write_bytes(payload)
            files.append((path, hashlib.sha256(payload).hexdigest()))
            del payload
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

    def __iter__(self) -> Iterator[Frame]:
        # By position, not the Sequence default, which ends at the first
        # IndexError: one raised while reading a batch would end the
        # iteration early, leaving later batches unread.
        for position in range(len(self._files)):
            yield self[position]

    def __getitem__(self, position: int) -> Frame:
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
