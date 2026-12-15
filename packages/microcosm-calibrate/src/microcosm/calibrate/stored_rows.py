"""Compile calibration targets from measure columns stored as sparse rows.

:func:`~microcosm.calibrate.matrix.build_constraint_matrix` computes every
target's constraint row from the frame it is given: the measure column times
the filter mask. A build that has already computed its measure columns can
hand them to the kernel as :class:`StoredTargetRows` instead: a float64 CSR
matrix with one row per measure column, the column's name for each row, and
the id of the weight-entity record each matrix column belongs to. A target
whose measure names a stored row reads that row. The US national release
stores the household columns its target compilation writes this way (float64
values, int32 indices and row offsets), so calibration never needs one
household column per target.

The rows are found by record id, not by position, so one set of rows serves the
whole pool and every subset a refit calibrates on: the L0 refit and the exact-k
refit pass a :meth:`~microcosm.frame.Frame.select` subset of the pool.

:func:`build_constraint_matrix_from_rows` follows the column compiler's rules,
in its order, for the records the frame holds: each row's zeros are left out
(``np.flatnonzero`` leaves out zeros and negative zeros and keeps NaN), and a
row that holds a NaN or infinite value at one of the frame's records is skipped
with the column compiler's reason. A row whose only non-finite value belongs to
a record outside the frame therefore compiles, as it does from the columns.
The compiled matrix keeps the stored index width: with int32 indices the
float64 estimates ``A @ w`` sum each row's products in the same order as the
column compiler's int64 matrix does, so they are the same bytes.

A target keeps its column-name ``measure``, so diagnostics record the same
``measure`` and ``filter`` as a column compile. A target whose measure names a
stored row but which has a filter, is measured on another entity, or carries a
monetary binding (whose receipt is checked against the frame column it binds)
is refused rather than compiled from a row that may not match it. Every other
target, such as one measured by a function or by a column no row stores, is
compiled from the frame exactly as ``build_constraint_matrix`` compiles it.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import sparse

from microcosm.calibrate.matrix import CalibrationProblem, SkippedTarget, _compiled_row
from microcosm.calibrate.monetary_binding import (
    _BINDING_MARKER_KEYS,
    _RECEIPT_KEYS,
    MonetaryBindingIntegrityError,
)
from microcosm.calibrate.target import Target, TargetSet
from microcosm.frame import Frame

__all__ = ["StoredTargetRows", "build_constraint_matrix_from_rows"]

_MONETARY_METADATA_KEYS = _RECEIPT_KEYS | _BINDING_MARKER_KEYS


@dataclass(frozen=True, eq=False)
class StoredTargetRows:
    """Measure columns stored as sparse rows before calibration.

    Attributes:
        matrix: A float64 :class:`scipy.sparse.csr_array` of shape
            ``(n_rows, n_records)``. Row ``i`` holds the column named
            ``row_names[i]``, one value per record of ``weight_entity``.
            Column indices lie in ``[0, n_records)`` and are sorted and unique
            within each row; int32 or int64 indices are kept as given.
        record_ids: The id of the ``weight_entity`` record each column belongs
            to, unique, in any order.
        row_names: The name of the measure column each row holds, unique. A
            target whose ``measure`` is that name reads the row.
        weight_entity: The entity whose records the columns are.

    ``name in rows`` says whether a row holds the column ``name``, and
    :meth:`row` returns that row's record positions and values.
    :mod:`microcosm.calibrate.target_rows` builds household rows while the
    columns are computed, with int32 indices and row offsets.

    Raises:
        TypeError: If ``matrix`` is not a :class:`scipy.sparse.csr_array`
            or a row name is not a string.
        ValueError: If the values are not float64, the row offsets do not run
            from 0 to the number of stored values without decreasing, column
            indices are unsorted or repeated within a row or lie outside the
            records, ``record_ids`` or ``row_names`` do not have one unique
            entry per column or row, or ``weight_entity`` is empty.

    Rows are compared by identity: two objects are equal only when they are
    the same object.
    """

    matrix: sparse.csr_array
    record_ids: np.ndarray
    row_names: tuple[str, ...]
    weight_entity: str = "household"

    def __post_init__(self) -> None:
        # A csr_matrix would become a problem's matrix as it is, and the
        # kernel's matrices are csr_arrays (CalibrationProblem.matrix).
        if not isinstance(self.matrix, sparse.csr_array):
            raise TypeError(
                "StoredTargetRows.matrix must be a scipy.sparse.csr_array (CSR), "
                f"got {type(self.matrix).__name__}."
            )
        if self.matrix.dtype != np.float64:
            raise ValueError(
                "StoredTargetRows.matrix must hold float64 values, got "
                f"{self.matrix.dtype}."
            )
        # scipy checks the row offsets only while it builds a matrix, and
        # accepts offsets that decrease; a row would then read values that
        # belong to another row, or none.
        offsets = self.matrix.indptr
        if offsets[0] != 0 or offsets[-1] != len(self.matrix.indices):
            raise ValueError(
                "StoredTargetRows.matrix row offsets must start at 0 and end at "
                f"the number of stored values ({len(self.matrix.indices)})."
            )
        if bool((np.diff(offsets) < 0).any()):
            raise ValueError("StoredTargetRows.matrix row offsets must never decrease.")
        if not self.matrix.has_canonical_format:
            raise ValueError(
                "StoredTargetRows.matrix column indices must be sorted and "
                "unique within each row."
            )
        n_rows, n_records = self.matrix.shape
        # scipy builds a CSR array with an index outside its columns without
        # complaint, and a negative index would select a record from the end.
        stored_indices = self.matrix.indices
        if len(stored_indices) and (
            int(stored_indices.min()) < 0 or int(stored_indices.max()) >= n_records
        ):
            raise ValueError(
                "StoredTargetRows.matrix column indices must lie in "
                f"[0, {n_records}), one column per record."
            )
        record_ids = np.asarray(self.record_ids)
        if record_ids.shape != (n_records,):
            raise ValueError(
                f"StoredTargetRows.record_ids must hold one id per column "
                f"({n_records}), got shape {record_ids.shape}."
            )
        if len(np.unique(record_ids)) != n_records:
            raise ValueError("StoredTargetRows.record_ids must be unique.")
        row_names = tuple(self.row_names)
        not_names = [name for name in row_names if not isinstance(name, str)]
        if not_names:
            raise TypeError(
                f"StoredTargetRows.row_names must be strings, got {not_names[:5]}."
            )
        if len(row_names) != n_rows:
            raise ValueError(
                f"StoredTargetRows.row_names must hold one name per row "
                f"({n_rows}), got {len(row_names)}."
            )
        if len(set(row_names)) != n_rows:
            raise ValueError("StoredTargetRows.row_names must be unique.")
        if not self.weight_entity:
            raise ValueError("StoredTargetRows.weight_entity must be non-empty.")
        object.__setattr__(self, "record_ids", record_ids)
        object.__setattr__(self, "row_names", row_names)

    @cached_property
    def _row_by_name(self) -> dict[str, int]:
        return {name: row for row, name in enumerate(self.row_names)}

    def __contains__(self, name: object) -> bool:
        """Whether a row holds the measure column ``name``."""

        return name in self._row_by_name

    def row(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """The record positions and values the row ``name`` stores.

        Positions index :attr:`record_ids` and ascend; both arrays are views
        of the matrix, with its index width and float64 values.

        Raises:
            KeyError: If no row holds the column ``name``.
        """

        position = self._row_by_name[name]
        start = int(self.matrix.indptr[position])
        stop = int(self.matrix.indptr[position + 1])
        return self.matrix.indices[start:stop], self.matrix.data[start:stop]

    def row_for(self, target: Target) -> int | None:
        """The stored row ``target``'s measure names, or ``None``.

        A target measured by a function, or by a column no row holds, has no
        stored row.
        """

        if not isinstance(target.measure, str):
            return None
        return self._row_by_name.get(target.measure)

    @cached_property
    def _id_order(self) -> np.ndarray:
        return np.argsort(self.record_ids, kind="stable")

    def column_positions(self, ids: np.ndarray) -> np.ndarray | None:
        """The stored column of each id, or ``None`` when ``ids`` are the columns.

        Args:
            ids: Record ids, one per record of a frame's ``weight_entity``.

        Returns:
            ``None`` when ``ids`` equal :attr:`record_ids` in order, so the
            stored columns serve as they are; otherwise the stored column
            position of each id.

        Raises:
            ValueError: If an id has no stored column.
        """

        ids = np.asarray(ids)
        if ids.shape == self.record_ids.shape and np.array_equal(ids, self.record_ids):
            return None
        order = self._id_order
        sorted_ids = self.record_ids[order]
        found = np.searchsorted(sorted_ids, ids)
        held = found < len(sorted_ids)
        held[held] = sorted_ids[found[held]] == ids[held]
        if not bool(held.all()):
            missing = ids[~held][:5].tolist()
            raise ValueError(
                f"The frame's {self.weight_entity!r} ids include {missing} "
                f"({int((~held).sum())} in all), which the stored rows hold "
                "no column for."
            )
        return order[found]


def _columns_for_frame(
    matrix: sparse.csr_array, positions: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The stored rows' entries at ``positions``, renumbered to the frame.

    Column ``j`` of the result is stored column ``positions[j]``; entries in
    columns the frame does not hold are dropped. Indices stay sorted within
    each row and keep the stored index width.
    """

    if positions is None:
        return matrix.data, matrix.indices, matrix.indptr
    index_dtype = matrix.indices.dtype
    frame_column = np.full(matrix.shape[1], -1, dtype=index_dtype)
    frame_column[positions] = np.arange(len(positions), dtype=index_dtype)
    mapped = frame_column[matrix.indices]
    held = mapped >= 0
    kept_before = np.concatenate(([0], np.cumsum(held, dtype=np.int64)))
    indptr = kept_before[matrix.indptr].astype(matrix.indptr.dtype)
    indices = mapped[held]
    data = matrix.data[held]
    if len(positions) > 1 and bool((np.diff(positions) < 0).any()):
        rows_of_entries = np.repeat(np.arange(matrix.shape[0]), np.diff(indptr))
        order = np.lexsort((indices, rows_of_entries))
        indices = indices[order]
        data = data[order]
    return data, indices, indptr


def _refuse_unstorable_target(target: Target, weight_entity: str) -> None:
    """Refuse a target whose measure names a stored row it cannot read."""

    if target.entity != weight_entity:
        raise ValueError(
            f"{target.row_name} is measured on {target.entity!r}; stored rows "
            f"hold {weight_entity!r} records, so they compile only targets "
            f"measured on {weight_entity!r}."
        )
    if target.filter is not None:
        raise ValueError(
            f"{target.row_name} has a filter; a stored row is its measure "
            "column alone, so the filter must be applied before the row is "
            "stored and the target declared without one."
        )
    if _MONETARY_METADATA_KEYS.intersection(target.metadata):
        raise MonetaryBindingIntegrityError(
            f"{target.row_name}: stored rows cannot carry a monetary binding, "
            "whose receipt is checked against the frame column it binds; "
            "compile it with build_constraint_matrix."
        )


def build_constraint_matrix_from_rows(
    frame: Frame,
    targets: TargetSet,
    rows: StoredTargetRows,
    weight_entity: str = "household",
) -> CalibrationProblem:
    """Compile ``targets`` from stored rows for the records ``frame`` holds.

    The result is the :class:`~microcosm.calibrate.matrix.CalibrationProblem`
    :func:`~microcosm.calibrate.matrix.build_constraint_matrix` returns when
    the frame's columns hold the stored rows' values: the same rows, entries,
    target vector, initial weights and skipped targets with their reasons. A
    target whose measure names a stored row reads it, and the frame supplies
    only its records (by id) and their initial weights; every other target is
    compiled from the frame as ``build_constraint_matrix`` compiles it.

    Args:
        frame: The frame to calibrate: the pool, or a subset of it.
        targets: The targets. Targets sharing a measure read the same row.
        rows: The stored rows.
        weight_entity: The entity whose weights are calibrated; it must be the
            rows' :attr:`StoredTargetRows.weight_entity`.

    Returns:
        The compiled problem. When the frame holds the stored columns in
        stored order, the targets read every stored row in stored order and
        no stored entry is zero, its matrix is ``rows.matrix`` itself.

    Raises:
        TypeError: If ``targets`` is not a :class:`TargetSet` or ``rows`` is
            not :class:`StoredTargetRows`.
        ValueError: If ``weight_entity`` is not the rows' entity, a frame
            record has no stored column, a target reading a stored row is
            measured on another entity or has a filter, or every target was
            skipped.
        MonetaryBindingIntegrityError: If a target reading a stored row
            carries a monetary binding, or the frame cannot compile a
            monetary-bound target safely.
    """

    if not isinstance(targets, TargetSet):
        raise TypeError(f"targets must be a TargetSet, got {type(targets).__name__}.")
    if not isinstance(rows, StoredTargetRows):
        raise TypeError(f"rows must be StoredTargetRows, got {type(rows).__name__}.")
    if rows.weight_entity != weight_entity:
        raise ValueError(
            f"These stored rows hold {rows.weight_entity!r} records; they cannot "
            f"compile targets for weight entity {weight_entity!r}."
        )
    stored_row_of = [rows.row_for(target) for target in targets]
    for target, row in zip(targets, stored_row_of, strict=True):
        if row is not None:
            _refuse_unstorable_target(target, weight_entity)
    frame.table(weight_entity)  # validates the entity name
    initial = frame.resolve_weights(weight_entity)
    id_column = frame.schema.entity_id_column(weight_entity)
    positions = rows.column_positions(frame.table(weight_entity)[id_column].to_numpy())
    n_weights = len(initial.values)
    data, indices, indptr = _columns_for_frame(rows.matrix, positions)

    data_parts: list[np.ndarray] = []
    index_parts: list[np.ndarray] = []
    row_offsets: list[int] = [0]
    values: list[float] = []
    names: list[str] = []
    compiled: list[Target] = []
    compiled_rows: list[int | None] = []
    skipped: list[SkippedTarget] = []
    zeros_dropped = False
    for target, row in zip(targets, stored_row_of, strict=True):
        if row is None:
            frame_row = _compiled_row(target, frame, weight_entity, n_weights)
            if isinstance(frame_row, SkippedTarget):
                skipped.append(frame_row)
                continue
            held = np.flatnonzero(frame_row)
            row_data = frame_row[held].astype(np.float64, copy=False)
            row_indices = held.astype(indices.dtype)
        else:
            start, stop = int(indptr[row]), int(indptr[row + 1])
            row_data = data[start:stop]
            row_indices = indices[start:stop]
            nonzero = row_data != 0.0
            if not bool(nonzero.all()):
                zeros_dropped = True
                row_data = row_data[nonzero]
                row_indices = row_indices[nonzero]
            finite = np.isfinite(row_data)
            if not bool(finite.all()):
                n_bad = int((~finite).sum())
                skipped.append(
                    SkippedTarget(
                        target=target,
                        reason=(
                            f"compiled row has {n_bad} non-finite value(s) (a "
                            "measure produced NaN/inf on the entity)."
                        ),
                    )
                )
                continue
        data_parts.append(row_data)
        index_parts.append(row_indices)
        row_offsets.append(row_offsets[-1] + len(row_data))
        values.append(target.value)
        names.append(target.row_name)
        compiled.append(target)
        compiled_rows.append(row)

    if not compiled:
        detail = (
            "; ".join(f"{s.target.row_name}: {s.reason}" for s in skipped)
            or "no targets supplied"
        )
        raise ValueError(
            "No targets compiled into the constraint system "
            f"({len(skipped)} skipped): {detail}."
        )

    every_row_in_order = compiled_rows == list(range(rows.matrix.shape[0]))
    if positions is None and every_row_in_order and not zeros_dropped:
        matrix = rows.matrix
    else:
        index_dtype = indptr.dtype
        if row_offsets[-1] > np.iinfo(index_dtype).max:
            index_dtype = np.dtype(np.int64)
        matrix = sparse.csr_array(
            (
                np.concatenate(data_parts),
                np.concatenate(index_parts).astype(index_dtype, copy=False),
                np.asarray(row_offsets, dtype=index_dtype),
            ),
            shape=(len(compiled), n_weights),
        )
    return CalibrationProblem(
        matrix=matrix,
        target_vector=np.asarray(values, dtype=np.float64),
        names=tuple(names),
        initial_weights=initial,
        weight_entity=weight_entity,
        targets=tuple(compiled),
        skipped=tuple(skipped),
    )
