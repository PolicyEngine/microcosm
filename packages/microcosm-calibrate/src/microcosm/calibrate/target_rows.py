"""Household measure columns stored as float64 sparse rows while they are computed.

A build's target compilation computes household values for the measures its
targets read, often one household batch at a time. This module stores those
values as :class:`~microcosm.calibrate.stored_rows.StoredTargetRows` of
households, the rows calibration reads in place of one household column per
measure, without first building the columns. The US national release builds
its rows here (decision 1.1 · 3): ``_materialize_target_frame_and_rows`` in
``tools/build_us_fiscal_refresh_release.py`` adds each household batch's
helper and target measure columns, then one whole row per JCT tax-expenditure
reform.

The rows are compressed sparse rows (CSR): one row per computed column, named
by that column, holding its nonzero values and the household positions they
sit at.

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
* Columns are households in the order of the household IDs the rows are built
  for, which :attr:`StoredTargetRows.record_ids` holds.

:class:`TargetRowAssembler` collects the rows while target compilation runs,
one household batch at a time and then one whole row at a time.
:func:`target_rows_from_household_columns` builds the same rows from columns
that already exist.
:func:`constraint_matrix_for_targets` returns the rows of a list of targets in
that list's order, each looked up by its measure, as the kernel looks up a
measure column. :func:`household_values` lays one measure out over all
households, for readers that take a measure one household at a time.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from microcosm.calibrate.stored_rows import StoredTargetRows

__all__ = [
    "ROW_INDEX_DTYPE",
    "ROW_VALUE_DTYPE",
    "TargetRowAssembler",
    "constraint_matrix_for_targets",
    "household_values",
    "target_rows_from_household_columns",
]

#: The type of every stored value.
ROW_VALUE_DTYPE = np.dtype(np.float64)
#: The type of the column indices and the row offsets.
ROW_INDEX_DTYPE = np.dtype(np.int32)
#: The largest household count and stored-value count int32 offsets can hold.
_ROW_INDEX_LIMIT = int(np.iinfo(ROW_INDEX_DTYPE).max)
#: The entity whose records the rows of this module are.
_HOUSEHOLD = "household"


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
    US release's JCT reform rows). :meth:`finish` returns the
    :class:`~microcosm.calibrate.stored_rows.StoredTargetRows` of households:
    the batch columns first, in their order, then the whole rows in the order
    added.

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

    def finish(self) -> StoredTargetRows:
        """The assembled rows; the assembler can take nothing more afterwards.

        Raises:
            ValueError: If the batches did not cover every household, the rows
                hold more values than int32 offsets can address, or
                :class:`~microcosm.calibrate.stored_rows.StoredTargetRows`
                refuses them, as it does when a name or a household ID
                repeats.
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
        return StoredTargetRows(
            matrix=matrix,
            record_ids=self._household_ids,
            row_names=names,
            weight_entity=_HOUSEHOLD,
        )

    def _refuse_when_finished(self) -> None:
        if self._finished:
            raise RuntimeError("These target rows were already finished.")


def _concatenate(parts: list[np.ndarray], dtype: np.dtype) -> np.ndarray:
    if not parts:
        return np.empty(0, dtype=dtype)
    return np.concatenate(parts).astype(dtype, copy=False)


def _refuse_rows_of_other_records(rows: StoredTargetRows) -> None:
    if rows.weight_entity != _HOUSEHOLD:
        raise ValueError(
            f"These target rows hold {rows.weight_entity!r} records; this "
            "function reads household rows only."
        )


def _refuse_other_households(
    rows: StoredTargetRows, household: pd.DataFrame | None
) -> None:
    if household is not None and not np.array_equal(
        household["household_id"].to_numpy(), rows.record_ids
    ):
        raise ValueError(
            "The household table's households differ from the target rows'."
        )


def target_rows_from_household_columns(
    household: pd.DataFrame, names: Iterable[str]
) -> StoredTargetRows:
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
    rows: StoredTargetRows,
    targets: Iterable[object],
    *,
    household: pd.DataFrame | None = None,
) -> sparse.csr_array:
    """The rows of ``targets``, in their order, each looked up by its measure.

    ``rows`` are rows of households. ``targets`` are
    :class:`~microcosm.calibrate.TargetSpec` or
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

    ``rows`` may hold int32 or int64 household positions; they become the
    result's int32 column indices.

    Raises:
        ValueError: If ``rows`` hold records of another entity than
            households or more households than int32 column indices can
            address, a target is not measured on households, has a filter or
            a callable measure, or ``household`` lists other households.
        KeyError: If a target's measure is neither a stored row nor a column
            of ``household``.
    """

    _refuse_rows_of_other_records(rows)
    _refuse_other_households(rows, household)
    if len(rows.record_ids) > _ROW_INDEX_LIMIT:
        raise ValueError(
            f"{len(rows.record_ids):,} households exceed the int32 column "
            "indices of target rows."
        )
    index_parts: list[np.ndarray] = []
    value_parts: list[np.ndarray] = []
    row_lengths: list[int] = []
    for target in targets:
        name = getattr(target, "name", target)
        if getattr(target, "entity", _HOUSEHOLD) != _HOUSEHOLD:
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
                length=len(rows.record_ids),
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
        shape=(len(row_lengths), len(rows.record_ids)),
    )


def household_values(
    rows: StoredTargetRows, measure: str, *, household: pd.DataFrame | None = None
) -> np.ndarray:
    """The value of ``measure`` for every household, as a float64 array.

    ``rows`` are rows of households. A measure stored as a row gets that row
    laid out over all households, with 0.0 at every household the row leaves
    out. A measure no row stores gets the household column of that name, read
    as the kernel reads a measure column. The array follows
    :attr:`StoredTargetRows.record_ids`.

    The laid-out row differs from the column it was built from only where the
    column held -0.0, which the row leaves out and this returns as +0.0; the
    two compare equal.

    Raises:
        ValueError: If ``rows`` hold records of another entity than
            households, or ``household`` lists other households.
        KeyError: If ``measure`` is neither a stored row nor a column of
            ``household``.
    """

    _refuse_rows_of_other_records(rows)
    _refuse_other_households(rows, household)
    if measure in rows:
        indices, values = rows.row(measure)
        laid_out = np.zeros(len(rows.record_ids), dtype=ROW_VALUE_DTYPE)
        laid_out[indices] = values
        return laid_out
    if household is not None and measure in household.columns:
        return household[measure].to_numpy(dtype=ROW_VALUE_DTYPE)
    raise KeyError(
        f"Measure {measure!r} is neither a stored target row nor a household column."
    )
