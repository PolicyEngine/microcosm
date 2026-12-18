"""Household batches kept in files, shared by the US build's pooled work.

``microcosm.build.us_runtime.household_batch_files`` writes each household
batch of a frame to its own file, records the SHA-256 of the bytes written,
and reads a batch back as a new frame, refusing a file whose bytes changed.
Post-export scoring (tracker task 1.4 · 4) and pooled target compilation
(tracker task 2.3 · 1) both use it; each names itself in the refusals.
"""

from __future__ import annotations

import gc
import hashlib
import pickle
import weakref
from pathlib import Path

import numpy as np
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
