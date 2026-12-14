"""Household columns and the sparse rows built from them, for target row tests.

``microcosm-calibrate``'s tests of :mod:`microcosm.calibrate.target_rows` and
``microcosm-build``'s tests of the US target cache's row datasets build their
rows from the same columns and compare them the same way.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from microcosm.calibrate import StoredTargetRows
from microcosm.calibrate.target_rows import TargetRowAssembler

HOUSEHOLD_IDS = np.asarray([101, 102, 103, 104, 105, 106, 107], dtype=np.int64)

#: Full-length columns with zeros of both signs, a NaN and both infinities.
COLUMNS = {
    "agi_amount": np.asarray([1.5, 0.0, -2.25, 0.0, 3.0, -0.0, 7.0]),
    "returns_with_nan": np.asarray([0.0, np.nan, 1.0, 0.0, 0.0, 1.0, 0.0]),
    "infinite_values": np.asarray([np.inf, 0.0, 0.0, -np.inf, 2.0, 0.0, -0.0]),
    "all_zero": np.asarray([0.0, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
}


def assembled_rows(
    columns: Mapping[str, np.ndarray] = COLUMNS,
    batch_bounds: Sequence[tuple[int, int]] = ((0, 7),),
) -> TargetRowAssembler:
    """An assembler holding ``columns``, added one household batch at a time.

    Each pair in ``batch_bounds`` is a batch's first household position and
    the position after its last.
    """

    assembler = TargetRowAssembler(HOUSEHOLD_IDS)
    for start, stop in batch_bounds:
        assembler.add_batch(
            np.arange(start, stop),
            {name: values[start:stop] for name, values in columns.items()},
        )
    return assembler


def rows_of_people() -> StoredTargetRows:
    """:func:`assembled_rows`' rows as rows of person records.

    The household readers and the target cache file refuse them.
    """

    rows = assembled_rows().finish()
    return StoredTargetRows(
        matrix=rows.matrix,
        record_ids=rows.record_ids,
        row_names=rows.row_names,
        weight_entity="person",
    )


def float_bits(values) -> np.ndarray:
    """Float64 values as their bit patterns, so NaN compares equal to NaN."""

    return np.ascontiguousarray(values, dtype=np.float64).view(np.uint64)


def row_arrays(rows: StoredTargetRows, position: int) -> tuple[np.ndarray, np.ndarray]:
    """The household positions and values of the row at ``position``."""

    start = rows.matrix.indptr[position]
    stop = rows.matrix.indptr[position + 1]
    return rows.matrix.indices[start:stop], rows.matrix.data[start:stop]


def assert_rows_are_columns_without_zeros(
    rows: StoredTargetRows, columns: Mapping[str, np.ndarray]
) -> None:
    """Each row is its column read as float64, without its zeros of either sign."""

    assert rows.row_names == tuple(columns)
    for position, (name, column) in enumerate(columns.items()):
        float_column = np.asarray(column, dtype=np.float64)
        indices, values = row_arrays(rows, position)
        expected_indices = np.flatnonzero(float_column)
        np.testing.assert_array_equal(indices, expected_indices, err_msg=name)
        np.testing.assert_array_equal(
            float_bits(values), float_bits(float_column[expected_indices]), err_msg=name
        )


def rows_equal(left: StoredTargetRows, right: StoredTargetRows) -> bool:
    """Whether two sets of rows hold the same names, records, entity and bytes."""

    return (
        left.row_names == right.row_names
        and np.array_equal(left.record_ids, right.record_ids)
        and left.weight_entity == right.weight_entity
        and left.matrix.shape == right.matrix.shape
        and left.matrix.indptr.tobytes() == right.matrix.indptr.tobytes()
        and left.matrix.indices.tobytes() == right.matrix.indices.tobytes()
        and left.matrix.data.tobytes() == right.matrix.data.tobytes()
    )
