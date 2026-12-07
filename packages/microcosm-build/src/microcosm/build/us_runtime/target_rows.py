"""US target values stored as float64 sparse rows (decision 1.1 · 3).

Target compilation (``_materialize_target_frame_and_rows`` in
``tools/build_us_fiscal_refresh_release.py``) runs policyengine-us over
household batches and computes one household value per household for each of:
the helper columns ``income_tax`` and ``state_income_tax``, each target measure
the base simulation computes, and each JCT tax-expenditure reform. A target
measured by an input household column, or one the engine cannot compute, gets
no computed value.

This module stores those values as compressed sparse rows (CSR): one row per
computed column, named by that column, holding its nonzero values and the
household positions they sit at. Target compilation adds no per-target column
to the target frame; every reader takes the values from these rows.

* Each row is its column without its zeros. Values are read as the calibration
  kernel reads a column (``to_numpy(dtype=float64)``), and a position is kept
  exactly when ``np.flatnonzero`` keeps it in the kernel's own matrix: +0.0
  and -0.0 are left out, NaN and infinite values are kept. A reader of the
  rows therefore sees the same NaN and infinite values that
  ``build_constraint_matrix`` would see in the computed columns, where it
  skips or refuses the targets that hold them.
* Values are float64, as the kernel's matrix holds them; the solver converts
  its copy to float32 itself.
* Column indices and row offsets are int32, cast explicitly (scipy keeps int64
  arrays as int64). Indices ascend within each row, as in the kernel's matrix.
* Columns are households in the order of the target frame's ``household_id``
  column, which :attr:`TargetRows.household_ids` holds.

:class:`TargetRowAssembler` collects the rows while target compilation runs,
one household batch at a time and then one whole row per JCT reform.
:func:`target_rows_from_household_columns` builds the same rows from columns
that already exist.
:func:`constraint_matrix_for_targets` returns the rows of a list of targets in
that list's order, each looked up by its measure, as the kernel looks up a
measure column. :func:`household_values` lays one measure out over all
households, for readers that take a measure one household at a time.
:func:`write_target_rows` and :func:`read_target_rows` store the rows in an
HDF5 group and read them back unchanged, as the target cache file of the
release build holds them.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

__all__ = [
    "ROW_INDEX_DTYPE",
    "ROW_VALUE_DTYPE",
    "TargetRowAssembler",
    "TargetRows",
    "constraint_matrix_for_targets",
    "household_values",
    "read_target_rows",
    "target_rows_from_household_columns",
    "write_target_rows",
]

#: The type of every stored value.
ROW_VALUE_DTYPE = np.dtype(np.float64)
#: The type of the column indices and the row offsets.
ROW_INDEX_DTYPE = np.dtype(np.int32)
#: The largest household count and stored-value count int32 offsets can hold.
_ROW_INDEX_LIMIT = int(np.iinfo(ROW_INDEX_DTYPE).max)


def _nonzero_positions_and_values(
    values: object, *, name: str, length: int
) -> tuple[np.ndarray, np.ndarray]:
    """One column's nonzero household positions and its values there."""

    column = np.asarray(values, dtype=ROW_VALUE_DTYPE)
    if column.shape != (length,):
        raise ValueError(
            f"Target row {name!r} has shape {column.shape}; expected ({length},)."
        )
    positions = np.flatnonzero(column)
    return positions, column[positions]


@dataclass(frozen=True, eq=False)
class TargetRows:
    """Household values of target compilation's columns, one sparse row each.

    Attributes:
        names: Each row's column name, in the order the rows are stored.
        household_ids: The household ID of each matrix column.
        matrix: A ``scipy.sparse.csr_array`` of shape
            ``(len(names), len(household_ids))`` with float64 values, int32
            column indices and row offsets, and indices ascending within each
            row.

    Raises:
        TypeError: If the matrix is not a CSR array of those types.
        ValueError: If names repeat, the shape disagrees with the names or the
            household IDs, the row offsets decrease, an index lies outside the
            households, or a row's indices do not ascend.
    """

    names: tuple[str, ...]
    household_ids: np.ndarray
    matrix: sparse.csr_array
    _positions: Mapping[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        names = tuple(self.names)
        object.__setattr__(self, "names", names)
        household_ids = np.asarray(self.household_ids)
        object.__setattr__(self, "household_ids", household_ids)
        if household_ids.ndim != 1:
            raise ValueError("Target rows need one household ID per column.")
        matrix = self.matrix
        if not isinstance(matrix, sparse.csr_array):
            raise TypeError(
                f"Target rows must be a scipy.sparse.csr_array, not "
                f"{type(matrix).__name__}."
            )
        if matrix.dtype != ROW_VALUE_DTYPE:
            raise TypeError(f"Target row values must be float64, not {matrix.dtype}.")
        for label, array in (("indices", matrix.indices), ("indptr", matrix.indptr)):
            if array.dtype != ROW_INDEX_DTYPE:
                raise TypeError(f"Target row {label} must be int32, not {array.dtype}.")
        if matrix.shape != (len(names), len(household_ids)):
            raise ValueError(
                f"Target rows have shape {matrix.shape} for {len(names)} names "
                f"and {len(household_ids)} households."
            )
        positions: dict[str, int] = {}
        for position, name in enumerate(names):
            if name in positions:
                raise ValueError(f"Target row {name!r} is stored twice.")
            positions[name] = position
        offsets = matrix.indptr
        if offsets[0] != 0 or offsets[-1] != len(matrix.indices):
            raise ValueError(
                "Target row offsets must start at 0 and end at the number of "
                "stored values."
            )
        if (np.diff(offsets) < 0).any():
            raise ValueError("Target row offsets must never decrease.")
        if len(matrix.indices) and (
            matrix.indices.min() < 0 or matrix.indices.max() >= len(household_ids)
        ):
            raise ValueError(
                f"Target row indices must lie within the {len(household_ids):,} "
                "households."
            )
        if not _indices_ascend_within_rows(matrix.indptr, matrix.indices):
            raise ValueError("Target row indices must ascend within each row.")
        object.__setattr__(self, "_positions", positions)

    def __contains__(self, name: object) -> bool:
        return name in self._positions

    def row_position(self, name: str) -> int:
        """The position of the row named ``name``.

        Raises:
            KeyError: If no row has that name.
        """

        return self._positions[name]

    def row(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """The household positions and values stored for ``name``."""

        position = self.row_position(name)
        start = int(self.matrix.indptr[position])
        stop = int(self.matrix.indptr[position + 1])
        return self.matrix.indices[start:stop], self.matrix.data[start:stop]


def _indices_ascend_within_rows(indptr: np.ndarray, indices: np.ndarray) -> bool:
    if len(indices) < 2:
        return True
    steps = np.diff(indices.astype(np.int64))
    # A step that crosses into the next row may go down; every other must rise.
    row_starts = indptr[1:-1].astype(np.int64)
    row_starts = row_starts[(row_starts > 0) & (row_starts < len(indices))]
    crossing = np.zeros(len(steps), dtype=bool)
    crossing[row_starts - 1] = True
    return bool((steps[~crossing] > 0).all())


@dataclass
class _BatchBlock:
    """One household batch's stored values: per-row counts, then the values."""

    row_lengths: np.ndarray
    indices: np.ndarray
    values: np.ndarray


class TargetRowAssembler:
    """Collect target columns batch by batch, then whole rows, as sparse rows.

    Call :meth:`add_batch` once per household batch, in household order, with
    every column the batch computed, in the same order each time. Then call
    :meth:`add_row` once per row computed for every household at once (the
    JCT reform rows). :meth:`finish` returns the :class:`TargetRows`: the batch
    columns first, in their order, then the whole rows in the order added.

    Args:
        household_ids: The household ID of each household position.
    """

    def __init__(self, household_ids: Sequence[object] | np.ndarray) -> None:
        self._household_ids = np.array(household_ids, copy=True)
        if self._household_ids.ndim != 1:
            raise ValueError("Target rows need one household ID per household.")
        if len(self._household_ids) > _ROW_INDEX_LIMIT:
            raise ValueError(
                f"{len(self._household_ids):,} households exceed the int32 "
                "column indices of target rows."
            )
        self._batch_names: tuple[str, ...] | None = None
        self._covered_households = 0
        self._blocks: list[_BatchBlock] = []
        self._row_names: list[str] = []
        self._row_parts: list[tuple[np.ndarray, np.ndarray]] = []
        self._finished = False

    @property
    def n_households(self) -> int:
        return len(self._household_ids)

    def add_batch(
        self, household_positions: np.ndarray, columns: Mapping[str, object]
    ) -> None:
        """Add one batch's columns for the households at ``household_positions``.

        Raises:
            ValueError: If the positions do not continue the previous batch in
                order, a whole row was already added, the batch's column names
                or their order differ from the first batch's, or a column's
                length differs from the batch's.
        """

        self._refuse_when_finished()
        if self._row_names:
            raise ValueError("Target row batches must all come before the whole rows.")
        positions = np.asarray(household_positions)
        start = self._covered_households
        expected = np.arange(start, start + len(positions))
        if positions.ndim != 1 or not np.array_equal(positions, expected):
            raise ValueError(
                "Target row batches must cover the households in order, each "
                f"starting where the last ended (household position {start:,})."
            )
        if start + len(positions) > self.n_households:
            raise ValueError(
                "Target row batches cover more households than the "
                f"{self.n_households:,} the rows were made for."
            )
        names = tuple(columns)
        if self._batch_names is not None and names != self._batch_names:
            raise ValueError(
                "Target row batches must hold the same columns in the same order."
            )
        row_lengths = np.empty(len(names), dtype=np.int64)
        index_parts: list[np.ndarray] = []
        value_parts: list[np.ndarray] = []
        for row, name in enumerate(names):
            nonzero, values = _nonzero_positions_and_values(
                columns[name], name=name, length=len(positions)
            )
            row_lengths[row] = len(nonzero)
            index_parts.append((nonzero + start).astype(ROW_INDEX_DTYPE))
            value_parts.append(values)
        # Nothing is recorded until every column was read, so a refused
        # batch leaves the assembler as it was.
        self._blocks.append(
            _BatchBlock(
                row_lengths=row_lengths,
                indices=_concatenate(index_parts, ROW_INDEX_DTYPE),
                values=_concatenate(value_parts, ROW_VALUE_DTYPE),
            )
        )
        self._batch_names = names
        self._covered_households = start + len(positions)

    def add_row(self, name: str, values: object) -> None:
        """Add one row computed for every household at once."""

        self._refuse_when_finished()
        nonzero, row_values = _nonzero_positions_and_values(
            values, name=name, length=self.n_households
        )
        self._row_names.append(name)
        self._row_parts.append((nonzero.astype(ROW_INDEX_DTYPE), row_values))

    def finish(self) -> TargetRows:
        """The assembled rows; the assembler can take nothing more afterwards.

        Raises:
            ValueError: If the batches did not cover every household, a name
                repeats, or the rows hold more values than int32 offsets can
                address.
        """

        self._refuse_when_finished()
        if self._blocks and self._covered_households != self.n_households:
            raise ValueError(
                f"Target row batches covered {self._covered_households:,} of "
                f"{self.n_households:,} households."
            )
        self._finished = True
        batch_names = self._batch_names or ()
        names = (*batch_names, *self._row_names)
        batch_lengths = np.zeros(len(batch_names), dtype=np.int64)
        for block in self._blocks:
            batch_lengths += block.row_lengths
        row_lengths = np.concatenate(
            [
                batch_lengths,
                np.asarray(
                    [len(indices) for indices, _ in self._row_parts], dtype=np.int64
                ),
            ]
        )
        offsets = np.zeros(len(names) + 1, dtype=np.int64)
        np.cumsum(row_lengths, out=offsets[1:])
        stored = int(offsets[-1])
        if stored > _ROW_INDEX_LIMIT:
            raise ValueError(
                f"{stored:,} stored values exceed the int32 row offsets of target rows."
            )
        indices = np.empty(stored, dtype=ROW_INDEX_DTYPE)
        values = np.empty(stored, dtype=ROW_VALUE_DTYPE)
        # Each batch fills the next part of every batch row: the batches cover
        # the households in order, so every row's indices ascend.
        write_at = offsets[: len(batch_names)].copy()
        while self._blocks:
            block = self._blocks.pop(0)
            block_offsets = np.zeros(len(batch_names), dtype=np.int64)
            np.cumsum(block.row_lengths[:-1], out=block_offsets[1:])
            within_row = np.arange(len(block.indices), dtype=np.int64) - np.repeat(
                block_offsets, block.row_lengths
            )
            destination = np.repeat(write_at, block.row_lengths) + within_row
            indices[destination] = block.indices
            values[destination] = block.values
            write_at += block.row_lengths
        for position, (row_indices, row_values) in enumerate(
            self._row_parts, start=len(batch_names)
        ):
            indices[offsets[position] : offsets[position + 1]] = row_indices
            values[offsets[position] : offsets[position + 1]] = row_values
        self._row_parts = []
        matrix = sparse.csr_array(
            (values, indices, offsets.astype(ROW_INDEX_DTYPE)),
            shape=(len(names), self.n_households),
        )
        return TargetRows(names=names, household_ids=self._household_ids, matrix=matrix)

    def _refuse_when_finished(self) -> None:
        if self._finished:
            raise RuntimeError("These target rows were already finished.")


def _concatenate(parts: list[np.ndarray], dtype: np.dtype) -> np.ndarray:
    if not parts:
        return np.empty(0, dtype=dtype)
    return np.concatenate(parts).astype(dtype, copy=False)


def target_rows_from_household_columns(
    household: pd.DataFrame, names: Iterable[str]
) -> TargetRows:
    """Rows for existing household columns ``names``, in that order.

    ``household`` must carry a ``household_id`` column; it gives the matrix
    columns their order. Each column is read as the kernel reads a measure
    column, so the rows equal those :class:`TargetRowAssembler` builds while
    the columns are computed.
    """

    household_ids = household["household_id"].to_numpy()
    assembler = TargetRowAssembler(household_ids)
    assembler.add_batch(
        np.arange(len(household_ids)),
        {name: household[name].to_numpy(dtype=ROW_VALUE_DTYPE) for name in names},
    )
    return assembler.finish()


def constraint_matrix_for_targets(
    rows: TargetRows,
    targets: Iterable[object],
    *,
    household: pd.DataFrame | None = None,
) -> sparse.csr_array:
    """The rows of ``targets``, in their order, each looked up by its measure.

    ``targets`` are :class:`~microcosm.calibrate.TargetSpec` or
    :class:`~microcosm.calibrate.Target` objects. A target whose measure is a
    stored row gets that row. A target whose measure is a column the
    materializer did not write, such as an input household column, gets that
    column of ``household`` without its zeros, as the kernel would read it.
    Rows holding NaN or infinite values are returned as stored.

    The result has float64 values and int32 indices and offsets. For targets
    measured on households without a filter, it has one row per target: where
    ``build_constraint_matrix`` skips no target, the two matrices are equal;
    a target it skips for a NaN or infinite value keeps its row here, at its
    position in ``targets``.

    Raises:
        ValueError: If a target is not measured on households, has a filter or
            a callable measure, or ``household`` lists other households.
        KeyError: If a target's measure is neither a stored row nor a column
            of ``household``.
    """

    if household is not None and not np.array_equal(
        household["household_id"].to_numpy(), rows.household_ids
    ):
        raise ValueError(
            "The household table's households differ from the target rows'."
        )
    index_parts: list[np.ndarray] = []
    value_parts: list[np.ndarray] = []
    row_lengths: list[int] = []
    for target in targets:
        name = getattr(target, "name", target)
        if getattr(target, "entity", "household") != "household":
            raise ValueError(
                f"Target {name!r} is measured on {target.entity!r}; target rows "
                "hold household values only."
            )
        if getattr(target, "filter", None) is not None:
            raise ValueError(
                f"Target {name!r} has a filter; target rows hold measures only."
            )
        measure = target.measure
        if not isinstance(measure, str):
            raise ValueError(
                f"Target {name!r} has a callable measure; target rows are looked "
                "up by column name."
            )
        if measure in rows:
            indices, values = rows.row(measure)
        elif household is not None and measure in household.columns:
            indices, values = _nonzero_positions_and_values(
                household[measure].to_numpy(dtype=ROW_VALUE_DTYPE),
                name=measure,
                length=len(rows.household_ids),
            )
            indices = indices.astype(ROW_INDEX_DTYPE)
        else:
            raise KeyError(
                f"Target {name!r}: measure {measure!r} is neither a stored "
                "target row nor a household column."
            )
        index_parts.append(indices)
        value_parts.append(values)
        row_lengths.append(len(indices))
    offsets = np.zeros(len(row_lengths) + 1, dtype=np.int64)
    np.cumsum(np.asarray(row_lengths, dtype=np.int64), out=offsets[1:])
    if int(offsets[-1]) > _ROW_INDEX_LIMIT:
        raise ValueError(
            f"{int(offsets[-1]):,} values exceed the int32 row offsets of target rows."
        )
    return sparse.csr_array(
        (
            _concatenate(value_parts, ROW_VALUE_DTYPE),
            _concatenate(index_parts, ROW_INDEX_DTYPE),
            offsets.astype(ROW_INDEX_DTYPE),
        ),
        shape=(len(row_lengths), len(rows.household_ids)),
    )


def household_values(
    rows: TargetRows, measure: str, *, household: pd.DataFrame | None = None
) -> np.ndarray:
    """The value of ``measure`` for every household, as a float64 array.

    A measure stored as a row gets that row laid out over all households, with
    0.0 at every household the row leaves out. A measure no row stores gets
    the household column of that name, read as the kernel reads a measure
    column. The array follows :attr:`TargetRows.household_ids`.

    The laid-out row differs from the column it was built from only where the
    column held -0.0, which the row leaves out and this returns as +0.0; the
    two compare equal.

    Raises:
        ValueError: If ``household`` lists other households.
        KeyError: If ``measure`` is neither a stored row nor a column of
            ``household``.
    """

    if household is not None and not np.array_equal(
        household["household_id"].to_numpy(), rows.household_ids
    ):
        raise ValueError(
            "The household table's households differ from the target rows'."
        )
    if measure in rows:
        indices, values = rows.row(measure)
        laid_out = np.zeros(len(rows.household_ids), dtype=ROW_VALUE_DTYPE)
        laid_out[indices] = values
        return laid_out
    if household is not None and measure in household.columns:
        return household[measure].to_numpy(dtype=ROW_VALUE_DTYPE)
    raise KeyError(
        f"Measure {measure!r} is neither a stored target row nor a household column."
    )


def _gzip_unless_empty(array: np.ndarray) -> str | None:
    # h5py cannot chunk a dataset of length 0, and gzip needs chunks.
    return "gzip" if array.size else None


def write_target_rows(group, rows: TargetRows) -> None:
    """Store ``rows`` in the HDF5 group ``group``.

    The group gets five datasets, each written as ``rows`` holds it:
    ``names`` (UTF-8 strings), ``household_ids``, and the CSR arrays ``data``
    (float64 values), ``indices`` (int32 household positions) and ``indptr``
    (int32 row offsets). :func:`read_target_rows` reads them back.

    Args:
        group: An ``h5py.Group`` opened for writing, without those datasets.
        rows: The rows to store.

    Raises:
        TypeError: If the household IDs are not integers or floats, the types
            HDF5 stores without conversion.
    """

    import h5py

    household_ids = rows.household_ids
    if household_ids.dtype.kind not in "iuf":
        raise TypeError(
            f"Target rows' household IDs have dtype {household_ids.dtype}; "
            "an HDF5 file stores integer or float household IDs only."
        )
    group.create_dataset(
        "names",
        data=np.asarray(rows.names, dtype=object),
        dtype=h5py.string_dtype("utf-8"),
    )
    for name, array in (
        ("household_ids", household_ids),
        ("data", rows.matrix.data),
        ("indices", rows.matrix.indices),
        ("indptr", rows.matrix.indptr),
    ):
        group.create_dataset(name, data=array, compression=_gzip_unless_empty(array))


def read_target_rows(group) -> TargetRows:
    """The rows :func:`write_target_rows` stored in the HDF5 group ``group``.

    The stored types are checked before the matrix is built, because
    ``scipy.sparse.csr_array`` would silently convert int64 indices that fit
    in int32.

    Raises:
        TypeError: If the values are not float64, or the household positions
            or row offsets are not int32.
        ValueError: If the arrays' lengths disagree with each other or with
            the names, the offsets do not run from 0 to the number of stored
            values without decreasing, or :class:`TargetRows` refuses the
            rows.
    """

    names = tuple(str(name) for name in group["names"].asstr()[()])
    household_ids = np.asarray(group["household_ids"][()])
    data = np.asarray(group["data"][()])
    indices = np.asarray(group["indices"][()])
    indptr = np.asarray(group["indptr"][()])
    if data.dtype != ROW_VALUE_DTYPE:
        raise TypeError(
            f"Stored target rows hold {data.dtype} values; they must be float64."
        )
    for label, array in (
        ("household positions", indices),
        ("row offsets", indptr),
    ):
        if array.dtype != ROW_INDEX_DTYPE:
            raise TypeError(
                f"Stored target rows hold {array.dtype} {label}; they must be int32."
            )
    if household_ids.ndim != 1 or data.ndim != 1 or indices.ndim != 1:
        raise ValueError("Stored target rows must hold one-dimensional arrays.")
    if len(data) != len(indices):
        raise ValueError(
            f"Stored target rows hold {len(data):,} values but "
            f"{len(indices):,} household positions."
        )
    if indptr.shape != (len(names) + 1,):
        raise ValueError(
            f"Stored target rows hold {indptr.shape[0]:,} row offsets for "
            f"{len(names):,} rows; they need {len(names) + 1:,}."
        )
    if (
        indptr[0] != 0
        or indptr[-1] != len(indices)
        or (np.diff(indptr.astype(np.int64)) < 0).any()
    ):
        raise ValueError(
            "Stored target row offsets must run from 0 to the number of stored "
            "values without decreasing."
        )
    return TargetRows(
        names,
        household_ids,
        sparse.csr_array(
            (data, indices, indptr), shape=(len(names), len(household_ids))
        ),
    )
