"""The US target cache file's target rows, written to an HDF5 group and read back.

The rows must come back as the :class:`~microcosm.calibrate.StoredTargetRows`
of households that were written: the same names, household IDs and bytes,
with float64 values and int32 household positions and row offsets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from microcosm.build.us_runtime.target_row_cache import (
    read_target_rows,
    write_target_rows,
)
from microcosm.calibrate import StoredTargetRows
from microcosm.calibrate.target_rows import (
    TargetRowAssembler,
    target_rows_from_household_columns,
)
from test_support.microcosm_calibrate.target_rows import (
    COLUMNS,
    HOUSEHOLD_IDS,
    assembled_rows,
    assert_rows_are_columns_without_zeros,
    rows_equal,
)


def _written_and_read(tmp_path, rows: StoredTargetRows) -> StoredTargetRows:
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "target_rows.h5"
    with h5py.File(path, "w") as h5:
        write_target_rows(h5.create_group("rows"), rows)
    with h5py.File(path, "r") as h5:
        return read_target_rows(h5["rows"])


def test_rows_written_to_hdf5_read_back_equal(tmp_path) -> None:
    """NaN and infinite values, signed values and an all-zero row survive an
    HDF5 file unchanged, with float64 values and int32 indices and offsets."""

    rows = assembled_rows().finish()

    loaded = _written_and_read(tmp_path, rows)

    assert isinstance(loaded, StoredTargetRows)
    assert loaded.weight_entity == "household"
    assert rows_equal(loaded, rows)
    assert loaded.record_ids.dtype == rows.record_ids.dtype
    assert loaded.matrix.data.dtype == np.float64
    assert loaded.matrix.indices.dtype == np.int32
    assert loaded.matrix.indptr.dtype == np.int32
    assert_rows_are_columns_without_zeros(loaded, COLUMNS)


def test_the_file_holds_the_rows_in_five_named_datasets(tmp_path) -> None:
    h5py = pytest.importorskip("h5py")
    rows = assembled_rows().finish()
    path = tmp_path / "target_rows.h5"
    with h5py.File(path, "w") as h5:
        write_target_rows(h5.create_group("rows"), rows)

    with h5py.File(path, "r") as h5:
        group = h5["rows"]
        assert set(group) == {"names", "household_ids", "data", "indices", "indptr"}
        assert tuple(group["names"].asstr()[()]) == rows.row_names
        np.testing.assert_array_equal(group["household_ids"][()], HOUSEHOLD_IDS)


def test_no_rows_written_to_hdf5_read_back_as_no_rows(tmp_path) -> None:
    rows = TargetRowAssembler(HOUSEHOLD_IDS).finish()

    loaded = _written_and_read(tmp_path, rows)

    assert isinstance(loaded, StoredTargetRows)
    assert loaded.row_names == ()
    assert loaded.matrix.shape == (0, len(HOUSEHOLD_IDS))
    np.testing.assert_array_equal(loaded.record_ids, HOUSEHOLD_IDS)


def test_rows_whose_household_ids_hdf5_cannot_store_are_refused(tmp_path) -> None:
    h5py = pytest.importorskip("h5py")
    rows = target_rows_from_household_columns(
        pd.DataFrame(
            {
                "household_id": np.asarray(["a", "b"], dtype=object),
                "agi_amount": [1.0, 0.0],
            }
        ),
        ("agi_amount",),
    )

    with h5py.File(tmp_path / "target_rows.h5", "w") as h5:
        with pytest.raises(TypeError, match="household IDs"):
            write_target_rows(h5.create_group("rows"), rows)


def _rows_with_int64_positions() -> StoredTargetRows:
    rows = assembled_rows().finish()
    return StoredTargetRows(
        matrix=sparse.csr_array(
            (
                rows.matrix.data,
                rows.matrix.indices.astype(np.int64),
                rows.matrix.indptr.astype(np.int64),
            ),
            shape=rows.matrix.shape,
        ),
        record_ids=rows.record_ids,
        row_names=rows.row_names,
    )


def _rows_of_people() -> StoredTargetRows:
    rows = assembled_rows().finish()
    return StoredTargetRows(
        matrix=rows.matrix,
        record_ids=rows.record_ids,
        row_names=rows.row_names,
        weight_entity="person",
    )


@pytest.mark.parametrize(
    ("rows", "error", "message"),
    [
        (_rows_with_int64_positions(), TypeError, "int32"),
        (_rows_of_people(), ValueError, "'person' records"),
    ],
    ids=["int64 household positions", "person records"],
)
def test_rows_the_file_cannot_hold_are_refused_before_anything_is_written(
    tmp_path, rows, error, message
) -> None:
    h5py = pytest.importorskip("h5py")
    assert rows.matrix.indices.dtype == np.int64 or rows.weight_entity == "person"

    with h5py.File(tmp_path / "target_rows.h5", "w") as h5:
        group = h5.create_group("rows")
        with pytest.raises(error, match=message):
            write_target_rows(group, rows)
        assert len(group) == 0


@pytest.mark.parametrize(
    ("dataset", "replacement", "error", "message"),
    [
        ("indices", lambda array: array.astype(np.int64), TypeError, "int32"),
        ("data", lambda array: array.astype(np.float32), TypeError, "float64"),
        ("indptr", lambda array: array[::-1].copy(), ValueError, "offsets"),
    ],
    ids=["int64 indices", "float32 values", "reversed offsets"],
)
def test_rows_read_from_hdf5_in_another_layout_are_refused(
    tmp_path, dataset, replacement, error, message
) -> None:
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "target_rows.h5"
    with h5py.File(path, "w") as h5:
        write_target_rows(h5.create_group("rows"), assembled_rows().finish())
    with h5py.File(path, "r+") as h5:
        original = np.asarray(h5["rows"][dataset][()])
        del h5["rows"][dataset]
        h5["rows"].create_dataset(dataset, data=replacement(original))

    with h5py.File(path, "r") as h5, pytest.raises(error, match=message):
        read_target_rows(h5["rows"])
