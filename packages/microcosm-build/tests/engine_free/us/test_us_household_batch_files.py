"""Household batches kept in files, shared by the US build's pooled work.

``microcosm.build.us_runtime.household_batch_files`` writes each household
batch of a frame to its own file, records the SHA-256 of the bytes written,
and reads a batch back as a new object, refusing a file whose bytes changed.
Post-export scoring (tracker task 1.4 · 4), pooled target compilation
(tracker task 2.3 · 1), the national input runs (tracker task 2.3 · 2) and,
since tracker task 3.1 · 4a, the local-area release's take-up runs and
materialize chunks all use it; each names itself in the refusals. A batch is
pickled straight into its file, so its whole pickle is never held in memory,
and a file holds any object that pickles: a frame, or a materialize chunk.
"""

from __future__ import annotations

import gc
import hashlib
import pickle
import tracemalloc
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.household_batch_files import (
    HouseholdBatchFileError,
    HouseholdBatchFiles,
    new_household_batch_directory,
    remove_household_batch_directory,
    remove_leftover_batch_directories,
)
from microcosm.build.us_runtime.household_batches import (
    household_position_batches,
    select_households_by_position,
)
from microcosm.build.us_runtime.local_materialize_pool import LocalMaterializeChunk
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_batched_target_materialization import (
    _nested_frame,
)

_LABEL = "Fixture work"
_WRITER = "fixture writer"


def _batch_frames(batch_size: int = 2):
    frame = _nested_frame()
    for positions in household_position_batches(frame.n("household"), batch_size):
        yield select_households_by_position(frame, positions)


def _same_frame(left, right) -> bool:
    return pickle.dumps(left, protocol=pickle.HIGHEST_PROTOCOL) == pickle.dumps(
        right, protocol=pickle.HIGHEST_PROTOCOL
    )


def test_each_batch_is_written_once_and_read_back_as_written(tmp_path) -> None:
    expected = list(_batch_frames())
    batches = HouseholdBatchFiles(
        tmp_path, _batch_frames(), label=_LABEL, writer=_WRITER
    )
    assert len(batches) == len(expected) == 3
    files = batches.files
    assert [Path(path).name for path, _ in files] == [
        "batch-00000.pickle",
        "batch-00001.pickle",
        "batch-00002.pickle",
    ]
    for path, sha256 in files:
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha256
    for position, frame in enumerate(expected):
        assert _same_frame(batches[position], frame)
    assert all(
        _same_frame(read, frame) for read, frame in zip(batches, expected, strict=True)
    )


def _large_batch(households: int) -> Frame:
    """One batch of ``households`` households of two persons each, with
    numeric columns only, as a pooled run's batch frame holds them."""

    household_ids = np.arange(1, households + 1, dtype=np.int64)
    person_household = np.repeat(household_ids, 2)
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, 2 * households + 1, dtype=np.int64),
            "person_household_id": person_household,
            "employment_income": np.linspace(0.0, 90_000.0, 2 * households),
            "age": np.arange(2 * households, dtype=np.float64) % 90,
        }
    )
    tables = {"person": person}
    for entity in US_SCHEMA.entities:
        if entity in ("person", "household"):
            continue
        person[f"person_{entity}_id"] = person_household
        tables[entity] = pd.DataFrame({f"{entity}_id": household_ids})
    tables["household"] = pd.DataFrame(
        {"household_id": household_ids, "rent": np.linspace(0.0, 2_000.0, households)}
    )
    return Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(np.ones(households), WeightKind.DESIGN)},
    )


def test_a_batch_is_written_without_its_whole_pickle_in_memory(tmp_path) -> None:
    """Each batch is pickled straight into its file through a writer that
    hashes the bytes as they pass, so the memory the write allocates (traced
    with ``tracemalloc``, numpy's buffers included) stays below the size of
    the file it writes: no copy of the whole pickle is made."""

    batch = _large_batch(100_000)
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        batches = HouseholdBatchFiles(
            tmp_path, iter([batch]), label=_LABEL, writer=_WRITER
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    path, sha256 = batches.files[0]
    size = Path(path).stat().st_size
    assert size > 10 * 2**20
    assert peak - before < size, (peak - before, size)
    # The digest is the file's, and the file reads back as the batch.
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha256
    assert _same_frame(batches[0], batch)


def test_a_batch_file_holds_any_object_that_pickles(tmp_path) -> None:
    """The local-area release's materialize chunks are kept in batch files
    too: a file holds a ``LocalMaterializeChunk`` and reads it back whole,
    and another process reads it from the files and digests it is given."""

    frame = _nested_frame()
    household_ids = frame.table("household")["household_id"].to_numpy()
    person_household = frame.table("person")["person_household_id"].to_numpy()
    chunks = [
        LocalMaterializeChunk(
            chunk_index=chunk_index,
            low=low,
            household_ids=household_ids[low : low + 2],
            frame=frame.select(np.isin(person_household, household_ids[low : low + 2])),
        )
        for chunk_index, low in enumerate(range(0, len(household_ids), 2))
    ]
    written = HouseholdBatchFiles(tmp_path, iter(chunks), label=_LABEL, writer=_WRITER)
    batches = HouseholdBatchFiles.written(
        pickle.loads(pickle.dumps(written.files)), label=_LABEL, writer=_WRITER
    )
    assert len(batches) == len(chunks) == 3
    for position, chunk in enumerate(chunks):
        read = batches[position]
        assert isinstance(read, LocalMaterializeChunk)
        assert (read.chunk_index, read.low) == (chunk.chunk_index, chunk.low)
        assert read.household_ids.tobytes() == chunk.household_ids.tobytes()
        assert _same_frame(read.frame, chunk.frame)


def test_batches_are_written_one_frame_at_a_time(tmp_path) -> None:
    """The writer takes the frames from an iterator and frees each one before
    it asks for the next, so a caller that selects each batch as it is asked
    for never holds two batch frames."""

    alive_when_asked: list[int] = []
    handed_out: list[weakref.ref] = []

    def frames():
        for batch_frame in _batch_frames(batch_size=1):
            gc.collect()
            alive_when_asked.append(sum(ref() is not None for ref in handed_out))
            # A Frame takes no weak reference; the person table it stores
            # lives exactly as long as it.
            handed_out.append(weakref.ref(batch_frame._tables["person"]))
            yield batch_frame
            del batch_frame

    HouseholdBatchFiles(tmp_path, frames(), label=_LABEL, writer=_WRITER)
    assert alive_when_asked == [0, 0, 0, 0, 0]


def test_a_changed_batch_file_is_refused_in_the_user_s_words(tmp_path) -> None:
    batches = HouseholdBatchFiles(
        tmp_path, _batch_frames(), label=_LABEL, writer=_WRITER
    )
    path, sha256 = batches.files[1]
    Path(path).write_bytes(Path(path).read_bytes() + b"changed")
    observed = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    with pytest.raises(HouseholdBatchFileError) as refused:
        batches[1]
    assert str(refused.value) == (
        f"Fixture work batch file {path} has SHA-256 {observed}, not the "
        f"{sha256} the fixture writer wrote; the batch is refused."
    )
    # The other batches still read.
    assert batches[0].n("household") == 2


def test_a_batch_file_that_cannot_be_read_is_refused(tmp_path) -> None:
    batches = HouseholdBatchFiles(
        tmp_path, _batch_frames(), label=_LABEL, writer=_WRITER
    )
    path, _ = batches.files[2]
    Path(path).unlink()
    with pytest.raises(
        HouseholdBatchFileError,
        match=r"^Fixture work batch file .* cannot be read \(.*\); the batch is "
        r"refused\.$",
    ):
        batches[2]


def test_another_process_reads_the_files_it_was_given_and_refuses_changes(
    tmp_path,
) -> None:
    """A pool worker gets the files' paths and digests, not the frames."""

    written = HouseholdBatchFiles(
        tmp_path, _batch_frames(), label=_LABEL, writer=_WRITER
    )
    files = pickle.loads(pickle.dumps(written.files))
    batches = HouseholdBatchFiles.written(files, label=_LABEL, writer=_WRITER)
    assert len(batches) == 3
    for position in range(3):
        assert _same_frame(batches[position], written[position])
    path, _ = files[0]
    Path(path).write_bytes(b"not the batch")
    with pytest.raises(HouseholdBatchFileError, match="the fixture writer wrote"):
        batches[0]


def test_batches_are_read_one_at_a_time_by_position(tmp_path) -> None:
    batches = HouseholdBatchFiles(
        tmp_path, _batch_frames(), label=_LABEL, writer=_WRITER
    )
    with pytest.raises(TypeError, match="one at a time"):
        batches[0:2]
    with pytest.raises(IndexError):
        batches[3]


def test_post_export_scoring_keeps_its_refusals_wording(builder_tool) -> None:
    """Post-export scoring moved onto the shared files with its own words."""

    assert builder_tool._POST_EXPORT_BATCH_FILE_LABEL == "Post-export"
    assert builder_tool._POST_EXPORT_BATCH_FILE_WRITER == "scorer"
    assert builder_tool.HouseholdBatchFileError is HouseholdBatchFileError
    assert not hasattr(builder_tool, "PostExportBatchFileError")
    assert not hasattr(builder_tool, "_PostExportBatchFiles")


@pytest.fixture(scope="module")
def builder_tool():
    from test_support.microcosm_build.us_batched_target_materialization import (
        _load_builder_module,
    )

    return _load_builder_module()


def test_a_new_batch_directory_is_unique_and_removed_with_the_parent_it_made(
    tmp_path,
) -> None:
    parent = tmp_path / "out" / "fixture_batches"
    first, made_parent = new_household_batch_directory(parent, prefix="fixture-")
    second, second_made_parent = new_household_batch_directory(
        parent, prefix="fixture-"
    )
    assert made_parent == parent
    assert second_made_parent is None
    assert first != second
    assert first.parent == second.parent == parent
    assert first.name.startswith("fixture-") and second.name.startswith("fixture-")
    (first / "batch-00000.pickle").write_bytes(b"x")
    # The parent stays while another directory is in it.
    remove_household_batch_directory(first, made_parent)
    assert not first.exists()
    assert parent.is_dir()
    remove_household_batch_directory(second, second_made_parent)
    assert not second.exists()
    assert parent.is_dir()
    third, third_made_parent = new_household_batch_directory(
        tmp_path / "out" / "empty_parent", prefix="fixture-"
    )
    remove_household_batch_directory(third, third_made_parent)
    assert not (tmp_path / "out" / "empty_parent").exists()


def test_leftover_batch_directories_are_removed_and_nothing_else(tmp_path) -> None:
    """A run that was killed before it removed its batch files leaves their
    directory behind; the next run in the same place removes it, and only
    directories with the run's own prefix."""

    parent = tmp_path / "fixture_batches"
    assert remove_leftover_batch_directories(parent, prefix="fixture-") == ()
    leftover, _ = new_household_batch_directory(parent, prefix="fixture-")
    (leftover / "batch-00000.pickle").write_bytes(b"x")
    other = parent / "other-directory"
    other.mkdir()
    kept_file = parent / "fixture-note.txt"
    kept_file.write_text("not a directory")
    removed = remove_leftover_batch_directories(parent, prefix="fixture-")
    assert removed == (leftover,)
    assert not leftover.exists()
    assert other.is_dir()
    assert kept_file.exists()


def test_a_frame_with_no_batches_writes_no_files(tmp_path) -> None:
    batches = HouseholdBatchFiles(tmp_path, iter(()), label=_LABEL, writer=_WRITER)
    assert len(batches) == 0
    assert batches.files == ()
    assert list(tmp_path.iterdir()) == []
    assert np.asarray(list(batches)).size == 0


def test_a_store_refuses_before_its_first_file_without_the_free_disk_asked(
    tmp_path, monkeypatch
) -> None:
    """Asked for more free disk (``required_free_bytes``) than its directory
    has, the store refuses before it asks for the first batch and leaves no
    file; asked for ``None``, the default, it checks nothing and writes as
    before (tracker task 3.1 · 7)."""

    import microcosm.build.us_runtime.household_batch_files as batch_files_module

    free_bytes = 1_000_000
    asked_about: list[Path] = []

    def disk_usage(directory):
        asked_about.append(Path(directory))
        return SimpleNamespace(
            total=10 * free_bytes, used=9 * free_bytes, free=free_bytes
        )

    monkeypatch.setattr(batch_files_module.shutil, "disk_usage", disk_usage)
    batches_asked_for: list[int] = []

    def batch_frames():
        for number, batch_frame in enumerate(_batch_frames()):
            batches_asked_for.append(number)
            yield batch_frame

    refused = tmp_path / "refused"
    refused.mkdir()
    with pytest.raises(HouseholdBatchFileError) as refusal:
        HouseholdBatchFiles(
            refused,
            batch_frames(),
            label=_LABEL,
            writer=_WRITER,
            required_free_bytes=free_bytes + 1,
        )
    message = str(refusal.value)
    assert message.startswith(f"{_LABEL} batch files need 1,000,001 bytes free")
    assert "1,000,000" in message
    assert str(refused) in message
    assert asked_about == [refused]
    assert batches_asked_for == []
    assert list(refused.iterdir()) == []

    enough = tmp_path / "enough"
    enough.mkdir()
    written = HouseholdBatchFiles(
        enough,
        batch_frames(),
        label=_LABEL,
        writer=_WRITER,
        required_free_bytes=free_bytes,
    )
    assert len(written) == len(list(_batch_frames())) > 0

    asked_about.clear()
    unchecked = tmp_path / "unchecked"
    unchecked.mkdir()
    default = HouseholdBatchFiles(
        unchecked, _batch_frames(), label=_LABEL, writer=_WRITER
    )
    assert asked_about == []
    assert [
        _same_frame(read, expected)
        for read, expected in zip(default, _batch_frames(), strict=True)
    ] == [True] * len(default)
