"""Read one pandas fixed-format frame table without holding it whole.

``microcosm.frame.materialize.put_frame_table`` stores an entity table with
``HDFStore.put(format="fixed")``. pandas lays such a table out as one HDF5
group holding:

- ``axis0``: the column labels; ``axis1``: the row labels;
- per block, ``block{i}_items`` (the block's column labels) and
  ``block{i}_values``. pandas first merges the table's columns into one block
  per NumPy dtype (Boolean, each integer and float width, and object), and
  keeps each string column as a block of its own. A NumPy number or Boolean
  block is one HDF5 array of shape (rows, columns), stored row by row; a string
  column is one pickled object array; an object block is one pickled
  (rows, columns) object array.

pandas can only read such a table whole. :class:`FixedFrameTableReader` reads
selected columns whole, or row ranges or scattered rows of the number and
Boolean arrays, and decodes them exactly as ``read_frame_table`` does. A
pickled block can only be read whole.

:func:`with_unloaded_columns` marks a table built from some of a stored
table's columns, so that asking it for a stored column the read left out
raises instead of finding the column absent.

The reader came from PolicyEngine/microcosm#1822, which reads the staging
H5 in parts to write the calibrated one; the ACS local-area release's qa,
finalize and package stages read the calibrated H5 through it too.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from microcosm.frame.materialize import (
    frame_table_nullable_boolean_columns,
    restore_nullable_boolean_column,
)

__all__ = [
    "FixedFrameLayoutError",
    "FixedFrameTableReader",
    "TableWithUnloadedColumns",
    "checked_row_positions",
    "with_unloaded_columns",
]

_ARRAY = "array"
_STRINGS = "strings"
_OBJECTS = "objects"
#: Bytes of one row range of one block that the reader reads at a time when it
#: assembles a whole number or Boolean column, or scattered rows of one.
_WHOLE_COLUMN_READ_BYTES = 64 * 1024 * 1024


class FixedFrameLayoutError(ValueError, TypeError):
    """A stored table this reader cannot read in parts.

    Raised for a table pandas may still read whole: table format, more than one
    level of labels, row labels stored as pickled objects, no rows, a column
    stored as dates or times, or arrays whose row counts disagree. A caller can
    read such a table whole instead and get pandas' own result or refusal. It
    is a ``ValueError`` and a ``TypeError``, the types the reader raised for
    these cases before.
    """


@dataclass(frozen=True)
class _StoredBlock:
    number: int
    storage: str
    columns: tuple[str, ...]
    dtype: np.dtype | None


class FixedFrameTableReader:
    """Columns and row ranges of one stored pandas fixed-format frame table.

    Args:
        store: An open ``pandas.HDFStore``.
        key: The table's key, for example ``"person"``.
        range_bytes: The most bytes of one number or Boolean array the reader
            reads at once when it assembles whole columns.

    Raises:
        KeyError: If the store has no such key.
        FixedFrameLayoutError: If the key is not a fixed-format frame table
            with one level of column and row labels and at least one row, or a
            column is stored as dates or times, which the US frame tables never
            hold and this reader does not decode.
    """

    def __init__(
        self,
        store: pd.HDFStore,
        key: str,
        *,
        range_bytes: int = _WHOLE_COLUMN_READ_BYTES,
    ) -> None:
        import tables

        if type(range_bytes) is not int or range_bytes <= 0:
            raise ValueError("range_bytes must be a positive integer.")
        self._range_bytes = range_bytes
        storer = store.get_storer(key)
        if storer is None:
            raise KeyError(key)
        group = storer.group
        attributes = group._v_attrs
        if (
            getattr(storer, "is_table", False)
            or getattr(attributes, "pandas_type", None) != "frame"
            or int(getattr(attributes, "ndim", 0)) != 2
        ):
            raise FixedFrameLayoutError(
                f"{key!r} is not a pandas fixed-format frame table; it cannot "
                "be read in parts."
            )
        for axis in ("axis0", "axis1"):
            if getattr(attributes, f"{axis}_variety", None) != "regular":
                raise FixedFrameLayoutError(
                    f"{key!r} has a multi-level {axis}; only one level of "
                    "labels is read in parts."
                )
        storer.infer_axes()
        self._key = key
        self._storer = storer
        self._group = group
        column_labels = storer.read_index("axis0")
        self.columns: tuple[str, ...] = tuple(column_labels)
        #: The column labels' name (``DataFrame.columns.name``), usually None.
        self.columns_name = column_labels.name
        row_labels = group.axis1
        if not isinstance(row_labels, tables.Array) or isinstance(
            row_labels, tables.VLArray
        ):
            raise FixedFrameLayoutError(
                f"{key!r} stores its row labels as pickled objects, which "
                "cannot be read in row ranges."
            )
        if "shape" in row_labels._v_attrs:
            raise FixedFrameLayoutError(
                f"{key!r} has no rows; there is nothing to read in parts."
            )
        self.nrows: int = int(row_labels.shape[0])
        blocks: list[_StoredBlock] = []
        location: dict[str, tuple[int, int]] = {}
        for number in range(int(attributes.nblocks)):
            items = tuple(storer.read_index(f"block{number}_items"))
            node = getattr(group, f"block{number}_values")
            value_type = getattr(node._v_attrs, "value_type", None)
            if isinstance(node, tables.VLArray):
                storage = _STRINGS if value_type is not None else _OBJECTS
                if storage == _STRINGS and len(items) != 1:
                    raise FixedFrameLayoutError(
                        f"{key!r} string block {number} names {len(items)} "
                        "columns; pandas stores one string column per block."
                    )
                dtype = None
            else:
                if value_type is not None or "shape" in node._v_attrs:
                    raise FixedFrameLayoutError(
                        f"{key!r} stores column(s) {list(items)} as "
                        f"{value_type or 'an empty array'}, which this reader "
                        "does not decode."
                    )
                if (
                    not getattr(node._v_attrs, "transposed", False)
                    or len(node.shape) != 2
                ):
                    raise FixedFrameLayoutError(
                        f"{key!r} block {number} is not a (rows, columns) array."
                    )
                if int(node.shape[0]) != self.nrows:
                    raise FixedFrameLayoutError(
                        f"{key!r} block {number} has {int(node.shape[0])} rows "
                        f"and its row labels {self.nrows}; pandas refuses such "
                        "a table."
                    )
                if int(node.shape[1]) != len(items):
                    raise FixedFrameLayoutError(
                        f"{key!r} block {number} stores {int(node.shape[1])} "
                        f"columns and names {len(items)}; pandas refuses such a "
                        "table."
                    )
                storage = _ARRAY
                dtype = np.dtype(node.dtype)
            block = _StoredBlock(number, storage, items, dtype)
            blocks.append(block)
            for position, column in enumerate(items):
                location[column] = (number, position)
        if len(location) != len(self.columns) or set(location) != set(self.columns):
            raise FixedFrameLayoutError(
                f"{key!r} blocks do not hold each column exactly once."
            )
        self._blocks = tuple(blocks)
        self._location = location
        self.nullable_boolean_columns: frozenset[str] = frozenset(
            frame_table_nullable_boolean_columns(attributes, key, self.columns)
        )

    def _block_of(self, column: str) -> tuple[_StoredBlock, int]:
        if column not in self._location:
            raise KeyError(f"{self._key!r} has no column {column!r}.")
        number, position = self._location[column]
        return self._blocks[number], position

    def is_row_readable(self, column: str) -> bool:
        """Whether ``column`` can be read in row ranges as stored.

        True for a column in a number or Boolean array, unless the table's
        nullable-Boolean codec names it: ``read_frame_table`` restores such a
        column to Python Booleans (or refuses it), so it is read whole.
        """

        return (
            self._block_of(column)[0].storage == _ARRAY
            and column not in self.nullable_boolean_columns
        )

    def whole_column_groups(self) -> tuple[tuple[str, ...], ...]:
        """The columns read whole, grouped so each group is read at once.

        Each pickled block (a string column or an object block) is one group:
        reading several of its columns with :meth:`read_columns` unpickles it
        once. A number or Boolean array column the codec names is a group of
        its own.
        """

        groups = []
        for block in self._blocks:
            if block.storage != _ARRAY:
                groups.append(block.columns)
            else:
                groups.extend(
                    (column,)
                    for column in block.columns
                    if column in self.nullable_boolean_columns
                )
        return tuple(groups)

    def dtype(self, column: str) -> np.dtype | None:
        """The NumPy dtype of a row-readable column; ``None`` for a pickled one."""

        return self._block_of(column)[0].dtype

    def index(self, start: int | None = None, stop: int | None = None) -> pd.Index:
        """The row labels, as pandas reads them, of rows ``start`` to ``stop``."""

        return self._storer.read_index("axis1", start=start, stop=stop)

    def _check_range(self, start: int, stop: int) -> None:
        if not (0 <= start <= stop <= self.nrows):
            raise ValueError(
                f"Row range {start}:{stop} is outside {self._key!r}'s "
                f"{self.nrows} rows."
            )

    def read_rows(
        self, columns: Sequence[str], start: int, stop: int
    ) -> dict[str, np.ndarray]:
        """Rows ``start`` to ``stop`` of row-readable ``columns``.

        Each block a column sits in is read once for the range. The arrays are
        copies, so they do not keep the block's range alive.
        """

        self._check_range(start, stop)
        _refuse_repeats(self._key, columns)
        by_block: dict[int, list[tuple[str, int]]] = {}
        for column in columns:
            block, position = self._block_of(column)
            if not self.is_row_readable(column):
                raise ValueError(
                    f"{self._key!r} column {column!r} is stored as one pickled "
                    "object, or named by the nullable-Boolean codec; read it "
                    "whole with read_columns."
                )
            by_block.setdefault(block.number, []).append((column, position))
        values: dict[str, np.ndarray] = {}
        for number, wanted in by_block.items():
            node = getattr(self._group, f"block{number}_values")
            rows = node[start:stop]
            for column, position in wanted:
                values[column] = np.ascontiguousarray(rows[:, position])
            del rows
        return {column: values[column] for column in columns}

    def _checked_positions(self, positions) -> np.ndarray:
        return checked_row_positions(
            positions, self.nrows, what=f"{self._key!r} row positions"
        )

    def index_at(self, positions) -> pd.Index:
        """The row labels, as pandas reads them, of the rows at ``positions``.

        ``positions`` is a strictly increasing integer array of row numbers.
        """

        wanted = self._checked_positions(positions)
        first, last = int(wanted[0]), int(wanted[-1]) + 1
        return self.index(first, last)[wanted - first]

    def read_rows_at(self, columns: Sequence[str], positions) -> dict[str, np.ndarray]:
        """The rows at ``positions`` of row-readable ``columns``.

        ``positions`` is a strictly increasing integer array of row numbers.
        Each block is read in row ranges of at most ``range_bytes``, each
        starting at a wanted row and ending at the last wanted row at the
        latest, so rows between two distant wanted rows are skipped. Rows
        between nearby wanted rows are read and dropped: a selection whose rows
        are spread over the whole table reads most of it. The arrays are new
        and contiguous.
        """

        wanted = self._checked_positions(positions)
        _refuse_repeats(self._key, columns)
        by_block: dict[int, list[tuple[str, int]]] = {}
        for column in columns:
            block, position = self._block_of(column)
            if not self.is_row_readable(column):
                raise ValueError(
                    f"{self._key!r} column {column!r} is stored as one pickled "
                    "object, or named by the nullable-Boolean codec; read it "
                    "whole with read_columns."
                )
            by_block.setdefault(block.number, []).append((column, position))
        values: dict[str, np.ndarray] = {}
        for number, block_columns in by_block.items():
            block = self._blocks[number]
            node = getattr(self._group, f"block{number}_values")
            row_bytes = max(1, int(node.shape[1]) * block.dtype.itemsize)
            window = max(1, self._range_bytes // row_bytes)
            for column, _ in block_columns:
                values[column] = np.empty(len(wanted), dtype=block.dtype)
            last_wanted = int(wanted[-1])
            first_index = 0
            while first_index < len(wanted):
                window_start = int(wanted[first_index])
                window_stop = min(window_start + window, last_wanted + 1)
                stop_index = int(np.searchsorted(wanted, window_stop, side="left"))
                rows = node[window_start:window_stop]
                inside = wanted[first_index:stop_index] - window_start
                for column, position in block_columns:
                    values[column][first_index:stop_index] = rows[inside, position]
                del rows
                first_index = stop_index
        return {column: values[column] for column in columns}

    def read_columns(self, columns: Sequence[str]) -> dict[str, pd.Series]:
        """Whole ``columns``, each decoded exactly as ``read_frame_table`` does.

        A pickled block is unpickled once however many of its columns are
        asked for; the number and Boolean columns of one array are assembled
        together, in one pass over row ranges of at most ``range_bytes``, so
        only those columns and one range are held.
        """

        from pandas._config import using_string_dtype
        from pandas._libs.lib import is_string_array

        _refuse_repeats(self._key, columns)
        for column in columns:
            self._block_of(column)
        index = self.index()
        decoded: dict[str, pd.Series] = {}
        wanted_blocks: dict[int, list[str]] = {}
        for column in columns:
            block, _ = self._block_of(column)
            wanted_blocks.setdefault(block.number, []).append(column)
        for number, wanted in wanted_blocks.items():
            block = self._blocks[number]
            if block.storage == _ARRAY:
                for column, values in self._whole_array_columns(block, wanted).items():
                    decoded[column] = pd.Series(
                        values, index=index, name=column, copy=False
                    )
                continue
            node = getattr(self._group, f"block{number}_values")
            stored = node[0]
            if len(stored) != self.nrows:
                raise FixedFrameLayoutError(
                    f"{self._key!r} block {number} has {len(stored)} rows and "
                    f"its row labels {self.nrows}; pandas refuses such a table."
                )
            if block.storage == _STRINGS:
                # pandas.io.pytables.GenericFixed.read_array for a string block.
                values = pd.array(stored, dtype=node._v_attrs.value_type)
                (column,) = wanted
                decoded[column] = pd.Series(values, index=index, name=column)
                continue
            # An object block, decoded as BlockManagerFixed.read does: the
            # DataFrame constructor infers each object column's type on its own
            # (all strings become the string dtype), and a block holding only
            # strings is converted whole.
            block_values = stored.T if node._v_attrs.transposed else stored
            if np.ndim(block_values) != 2 or block_values.shape[0] != len(
                block.columns
            ):
                raise FixedFrameLayoutError(
                    f"{self._key!r} object block {number} stores "
                    f"{np.shape(block_values)[:1]} columns and names "
                    f"{len(block.columns)}; pandas refuses such a table."
                )
            block_frame = pd.DataFrame(
                block_values.T,
                columns=pd.Index(list(block.columns)),
                index=index,
                copy=False,
            )
            if using_string_dtype() and is_string_array(block_values, skipna=True):
                block_frame = block_frame.astype(pd.StringDtype(na_value=np.nan))
            for column in wanted:
                decoded[column] = block_frame[column].copy()
            del stored, block_values, block_frame
        for column in columns:
            if column in self.nullable_boolean_columns:
                decoded[column] = restore_nullable_boolean_column(
                    decoded[column], key=self._key, column=column
                )
        return {column: decoded[column] for column in columns}

    def _whole_array_columns(
        self, block: _StoredBlock, columns: Sequence[str]
    ) -> dict[str, np.ndarray]:
        node = getattr(self._group, f"block{block.number}_values")
        row_bytes = max(1, int(node.shape[1]) * block.dtype.itemsize)
        step = max(1, self._range_bytes // row_bytes)
        positions = {column: block.columns.index(column) for column in columns}
        values = {column: np.empty(self.nrows, dtype=block.dtype) for column in columns}
        for start in range(0, self.nrows, step):
            stop = min(start + step, self.nrows)
            rows = node[start:stop]
            for column, position in positions.items():
                values[column][start:stop] = rows[:, position]
            del rows
        return values


def _refuse_repeats(key: str, columns: Sequence[str]) -> None:
    repeated = sorted({column for column in columns if list(columns).count(column) > 1})
    if repeated:
        raise ValueError(f"{key!r} columns asked for more than once: {repeated}.")


def checked_row_positions(positions, count: int, *, what: str) -> np.ndarray:
    """``positions`` as int64, if they are a nonempty, strictly increasing set
    of integers in ``range(count)``; otherwise ``ValueError`` naming ``what``."""

    requested = np.asarray(positions)
    refusal = ValueError(
        f"{what} must be a nonempty, strictly increasing set of the {count} rows."
    )
    if (
        requested.ndim != 1
        or not len(requested)
        or not np.issubdtype(requested.dtype, np.integer)
    ):
        raise refusal
    # Signed before any difference: np.diff wraps around for unsigned integers,
    # and a value past the int64 range turns negative here.
    wanted = requested.astype(np.int64)
    if (
        not np.array_equal(wanted, requested)
        or int(wanted[0]) < 0
        or int(wanted[-1]) >= count
        or bool((np.diff(wanted) <= 0).any())
    ):
        raise refusal
    return wanted


class TableWithUnloadedColumns(pd.DataFrame):
    """A table built from some of a stored table's columns.

    ``name in table``, ``table[name]`` (or a list of names) and
    ``table.get(name)`` raise ``KeyError`` for a stored column the read left
    out, so code that starts reading another column that way fails instead of
    treating the column as absent. A column the file never stored is absent
    as usual. A check through ``table.columns``, ``set(table.columns)`` or
    ``reindex`` is not caught. Row selections and copies keep the refusal.
    """

    _metadata = ["_unloaded_columns"]

    @property
    def _constructor(self):
        return TableWithUnloadedColumns

    def _refuse_unloaded(self, key) -> None:
        unloaded = getattr(self, "_unloaded_columns", frozenset())
        if not unloaded:
            return
        if isinstance(key, (list, tuple, pd.Index)):
            names = list(key)
        elif pd.api.types.is_hashable(key):
            names = [key]
        else:
            names = []
        # A column written under an unloaded name since is the table's own.
        asked = [
            name
            for name in names
            if pd.api.types.is_hashable(name)
            and name in unloaded
            and not super().__contains__(name)
        ]
        if asked:
            raise KeyError(
                f"Stored column(s) {asked} were not loaded; add them to the "
                "columns this step loads."
            )

    def __contains__(self, key) -> bool:
        self._refuse_unloaded(key)
        return super().__contains__(key)

    def __getitem__(self, key):
        self._refuse_unloaded(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self._refuse_unloaded(key)
        return super().get(key, default)


def with_unloaded_columns(
    table: pd.DataFrame, unloaded: Iterable[str]
) -> TableWithUnloadedColumns:
    """``table`` as a :class:`TableWithUnloadedColumns` refusing ``unloaded``.

    The values and index are ``table``'s own; no column is copied.
    """

    guarded = TableWithUnloadedColumns(table, copy=False)
    guarded._unloaded_columns = frozenset(unloaded)
    return guarded
