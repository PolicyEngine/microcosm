"""Pandas objects and arrays over memory that cannot be written through them.

:class:`~microcosm.frame.bundle.Frame` returns its tables, link tables, strata
and weight vectors this way, and the graph executor builds each kernel's inputs
this way (graph amendment 31). A function here returns a new pandas object over
read-only views of the memory of the one it is given, without copying the
columns. Two rules hold for every column type and layout:

- A pandas write (``.loc``, column assignment, ``inplace=True``) changes only
  the object it is made on. pandas copies a column before writing into it while
  another object refers to its memory, and :func:`copied_before_written` gives
  pandas such a reference that never ends. So a table derived from a view, such
  as a column subset or a renamed copy, can be written into after the frame and
  the view were freed. It also holds for the memory that was viewed: a later
  pandas write by any table sharing it copies the column first, so a view never
  changes. Without copy-on-write (the pandas 2.x default), a pandas write that
  would go into the viewed memory raises ``ValueError`` instead.
- An item write into an array a column hands out (``column.array``,
  ``column.values``, ``column.to_numpy()``, ``np.asarray(column.array)``), a
  write into that array's ``.base``, and ``setflags(write=True)`` on it raise
  ``ValueError`` or change a copy.

What still gets through:

- ``np.<ufunc>.at``, which NumPy 2.4.6 lets write into a read-only array. The
  shared-column check (:mod:`microcosm.frame.shared_columns`) finds such a write
  in memory that frames share, and the executor's before/after comparison of a
  kernel's context finds one into a kernel's inputs.
- Private attributes, such as ``Frame._tables`` or ``ReadOnlyMemory._owner``.
- A change to an object that a column of ``object`` dtype refers to, for example
  appending to a list. A deep copy made by pandas refers to the same objects.
- The ``name`` of a column's categories, which every copy of one view shares.
- The index arrays of a sparse column (``column.array.sp_index``), which a
  copy of a sparse array shares with the array it copies.

One pandas read is refused: ``cumsum``, ``cumprod``, ``cummax`` and ``cummin``
on a nullable column (``Int64``, ``Float64``, ``boolean``) raise ``ValueError``,
because pandas writes a fill value under the mask of the column it is given.
``.copy()`` the column first.

A view that was pickled and loaded again also refuses pandas writes into its
NumPy columns with ``ValueError``: NumPy restores a read-only array as
read-only, and the reference that makes pandas copy first is not pickled.
``.copy()`` the loaded table first. A pickled frame is not affected, because
the frame views its loaded tables again.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api.extensions import ExtensionArray

from microcosm.frame.shared_columns import ReadOnlyMemory
from microcosm.frame.table_copies import _copied_index, create_dataframe_from_blocks

__all__ = [
    "copied_before_written",
    "read_only_array",
    "read_only_series",
    "read_only_strata",
    "read_only_table",
    "taken_copy",
]

_MASKED_ARRAY_TYPES = (
    pd.arrays.BooleanArray,
    pd.arrays.FloatingArray,
    pd.arrays.IntegerArray,
)

#: The object :func:`copied_before_written` registers with pandas. pandas counts
#: the live objects that refer to a block's memory, and this one is never freed.
_PERMANENT_REFERENCE = pd.Index([], dtype=object)


class _StridedMemoryError(Exception):
    """Raised for memory that is not one contiguous run.

    The deep copy kernels got before #1679 held each dtype's columns in one
    contiguous block, and BLAS products such as ``np.dot`` can round
    differently when an operand's layout or alignment changes. A kernel's table
    with a strided column is therefore deep-copied as before, and viewed.
    """


def read_only_array(values: np.ndarray, *, contiguous: bool = True) -> np.ndarray:
    """An array over the memory of ``values`` that cannot be written or unlocked.

    Args:
        values: The array to view.
        contiguous: Refuse an array whose values are not one contiguous run.
            With ``False``, the view has the strides of ``values``.

    Raises:
        _StridedMemoryError: For a strided ``values`` when ``contiguous``.
    """

    if contiguous and not values.flags.c_contiguous:
        raise _StridedMemoryError
    if _views_read_only_memory(values):
        return values
    viewed = np.asarray(ReadOnlyMemory(values))
    # The array interface gives numpy's own dtype object, so set the one of
    # ``values``, as numpy's as_strided does. After unpickling, a frame's
    # tables and weights share a new dtype object; pickling them again then
    # writes it once, and the frame gives the bytes it was read from.
    viewed.dtype = values.dtype
    return viewed


def _views_read_only_memory(values: np.ndarray) -> bool:
    """Whether ``values`` already reaches its memory only through a ReadOnlyMemory.

    pandas' shallow copy of a table views each block's array again, so a
    table taken from a frame and stored in the next one holds read-only views
    of the arrays this module built. Each of those arrays is a view of the
    previous one, and the last is built over a :class:`ReadOnlyMemory`. NumPy
    refuses to make such a view writable, and an item write into it or into
    any array on the way raises, so it is returned as it is. Wrapping it again
    would add one more ``ReadOnlyMemory`` at every graph step, a chain that
    :func:`~microcosm.frame.shared_columns.memory_owner` walks on every
    comparison.
    """

    array = values
    while True:
        if array.flags.writeable:
            return False
        base = array.base
        if isinstance(base, ReadOnlyMemory):
            return True
        if not isinstance(base, np.ndarray):
            return False
        array = base


def copied_before_written[PandasData: (pd.DataFrame, pd.Series)](
    data: PandasData,
) -> PandasData:
    """Make pandas copy the memory of ``data`` before any later write into it.

    Under copy-on-write, pandas writes in place into memory that no other live
    object refers to. Over read-only memory that would raise, and over memory
    that a read-only view reads it would change the view. This registers one
    more reference, to an object that lives as long as the process, with the
    memory of each block. Every pandas object that shares the memory, now or
    later, then copies it first. The copy has no such reference, so later
    writes into it are made in place.

    Args:
        data: The table or series whose memory to protect.

    Returns:
        ``data`` itself.
    """

    for block in data._mgr.blocks:
        references = block.refs
        if not any(
            reference() is _PERMANENT_REFERENCE
            for reference in references.referenced_blocks
        ):
            references.add_index_reference(_PERMANENT_REFERENCE)
    return data


def read_only_table(
    table: pd.DataFrame,
    columns: list[str] | None = None,
    *,
    contiguous: bool = True,
) -> pd.DataFrame:
    """``table[columns]`` over read-only views of the memory of ``table``.

    Args:
        table: The table to view. Its memory is registered with
            :func:`copied_before_written`; it is not changed otherwise.
        columns: The columns to view, or ``None`` for all of them.
        contiguous: What kernel inputs need. With ``True``, each column is its
            own block over one contiguous run of memory, and a table with a
            strided column is viewed through a deep copy, whose blocks keep
            that copy's layout and alignment, so a write has the same outcome
            whatever the layout of ``table``. With ``False`` nothing is copied
            for its layout, and a whole table keeps its blocks: copying it, or
            converting it to one array, then costs what it costs for ``table``.

    Returns:
        A new table with the values, dtypes, index, ``attrs`` and flags of
        ``table[columns]``. A column of a type with no read-only view, such as
        ``datetime64``, is copied, and the copy made read-only. A pandas
        subclass keeps its type and metadata. For kernel inputs it is copied
        whole, as it was before they were read-only views.
    """

    if type(table) is not pd.DataFrame and contiguous:
        return _frozen_copy(table if columns is None else table.loc[:, columns])
    if columns is None and not contiguous and create_dataframe_from_blocks is not None:
        viewed = _views_of_blocks(table)
    else:
        if columns is None:
            columns = list(table.columns)
        try:
            viewed = _views_of_columns(table, columns, contiguous=contiguous)
        except _StridedMemoryError:
            table_copy = table.loc[:, columns].copy(deep=True)
            table_copy.index = table_copy.index.copy(deep=True)
            viewed = _views_of_columns(table_copy, columns, contiguous=contiguous)
    if type(table) is not pd.DataFrame:
        viewed = table._constructor(viewed, copy=False)
    copied_before_written(table)
    return copied_before_written(viewed.__finalize__(table))


def read_only_strata(strata: pd.Series, *, contiguous: bool = True) -> pd.Series:
    """The strata over read-only views of their memory.

    Args:
        strata: The per-person stratum labels to view.
        contiguous: As for :func:`read_only_table`.
    """

    if type(strata) is not pd.Series:
        copied = strata.copy()
        _freeze_series(copied)
        return copied
    try:
        viewed = _view_of_series(strata, contiguous=contiguous)
    except _StridedMemoryError:
        strata_copy = strata.copy(deep=True)
        strata_copy.index = strata_copy.index.copy(deep=True)
        viewed = _view_of_series(strata_copy, contiguous=contiguous)
    copied_before_written(strata)
    return copied_before_written(viewed.__finalize__(strata))


def taken_copy[PandasData: (pd.DataFrame, pd.Series)](view: PandasData) -> PandasData:
    """A new pandas object over ``view``, with an index and labels of its own.

    Args:
        view: What :func:`read_only_table` or :func:`read_only_strata` returned.

    Returns:
        A shallow copy. pandas copies a column of it before writing into the
        column. ``np.asarray`` of an index can return a writable array that
        every view of the index shares, so each copy gets an index, and column
        labels, that share no writable memory with those of ``view``.
    """

    taken = view.copy(deep=False)
    taken.index = _copied_index(view.index)
    if isinstance(taken, pd.DataFrame):
        taken.columns = _copied_index(view.columns)
    return taken


def _view_of_series(series: pd.Series, *, contiguous: bool) -> pd.Series:
    index = _read_only_index(series.index, contiguous=contiguous)
    return read_only_series(series, index, contiguous=contiguous)


def read_only_series(
    series: pd.Series, index: pd.Index, *, contiguous: bool = True
) -> pd.Series:
    """The values of ``series`` over a read-only view, with ``index`` as its index."""

    values = _read_only_values(_stored_values(series), contiguous=contiguous)
    if values is None:
        values = _frozen_values(series.array)
    return pd.Series(
        values, index=index, name=series.name, dtype=values.dtype, copy=False
    )


def _views_of_blocks(table: pd.DataFrame) -> pd.DataFrame:
    """The table over one read-only view of each block pandas stores it in."""

    blocks = []
    # ``table._mgr`` is only read: pandas has no public way to list the blocks
    # that create_dataframe_from_blocks builds a table from.
    for block in table._mgr.blocks:
        values = _read_only_values(block.values, contiguous=False)
        if values is None:
            values = _frozen_values(block.values)
        blocks.append((values, block.mgr_locs.as_array))
    return create_dataframe_from_blocks(
        blocks,
        index=_read_only_index(table.index, contiguous=False),
        columns=_copied_index(table.columns),
    )


def _views_of_columns(
    table: pd.DataFrame, columns: list[str], *, contiguous: bool
) -> pd.DataFrame:
    """``table[columns]`` with each column over its own read-only view."""

    index = _read_only_index(table.index, contiguous=contiguous)
    viewed = pd.DataFrame(
        {
            column: read_only_series(table[column], index, contiguous=contiguous)
            for column in columns
        },
        index=index,
        copy=False,
    )
    viewed.columns = table.columns[table.columns.get_indexer(columns)]
    return viewed


def _stored_values(series: pd.Series) -> np.ndarray | ExtensionArray:
    """The array a column is stored in, as its block holds it."""

    values = series.array
    if isinstance(series.dtype, np.dtype) and isinstance(
        values, pd.arrays.NumpyExtensionArray
    ):
        return np.asarray(values)
    return values


def _read_only_values(
    values: np.ndarray | ExtensionArray, *, contiguous: bool
) -> np.ndarray | ExtensionArray | None:
    """A new array object over read-only views of the memory of ``values``.

    Returns ``None`` for storage with no known view, which the caller copies.
    """

    if isinstance(values, np.ndarray):
        return read_only_array(values, contiguous=contiguous)
    if isinstance(values, _MASKED_ARRAY_TYPES):
        return _read_only_masked(values, contiguous=contiguous)
    if isinstance(values, pd.Categorical):
        dtype = pd.CategoricalDtype(
            _read_only_categories(values.categories), ordered=values.ordered
        )
        return pd.Categorical.from_codes(
            read_only_array(values.codes, contiguous=contiguous),
            dtype=dtype,
            validate=False,
        )
    if isinstance(values, pd.arrays.StringArray):
        # The public constructor validates by writing into the array it is
        # given, which a read-only view refuses; these values are valid.
        return values._from_backing_data(
            read_only_array(np.asarray(values), contiguous=contiguous)
        )
    if isinstance(values, pd.arrays.ArrowExtensionArray):
        # pyarrow buffers are immutable, and copy() wraps the same buffers in
        # a new array object, so an item write rebinds only that object.
        return values.copy()
    return None


def _read_only_masked(values: ExtensionArray, *, contiguous: bool) -> ExtensionArray:
    """A nullable array over read-only views of its values and its mask.

    pandas has no public access to these buffers that does not convert a
    column with missing values, so they are read here, and only viewed.
    """

    return type(values)(
        read_only_array(values._data, contiguous=contiguous),
        read_only_array(values._mask, contiguous=contiguous),
    )


def _read_only_index(index: pd.Index, *, contiguous: bool) -> pd.Index:
    """A new index object over read-only views of the memory of ``index``."""

    if isinstance(index, pd.RangeIndex):
        # A view of a RangeIndex shares the cache that holds its values once
        # materialized, and np.asarray(index) returns that cached array
        # writable, so a write into it would change the viewed index.
        return pd.RangeIndex(index.start, index.stop, index.step, name=index.name)
    if (
        not isinstance(index, pd.MultiIndex)
        and isinstance(index.dtype, np.dtype)
        and index.dtype.kind in "biufO"
    ):
        return pd.Index(
            read_only_array(np.asarray(index), contiguous=contiguous),
            dtype=index.dtype,
            name=index.name,
            copy=False,
        )
    return index.copy(deep=True)


def _read_only_categories(categories: pd.Index) -> pd.Index:
    """A copy of a column's categories, of which there are few, that refuses writes.

    The stored categories would be reachable, and writable, through
    ``.cat.categories``. A copy that could be written into would be shared by
    every later copy of the view.
    """

    copied = _copied_index(categories)
    if isinstance(copied, pd.RangeIndex):
        # np.asarray returns the array the index keeps once it is materialized.
        np.asarray(copied).setflags(write=False)
        return copied
    if isinstance(copied.dtype, np.dtype) and copied.dtype.kind in "biufO":
        return _read_only_index(copied, contiguous=True)
    values = _read_only_values(copied.array, contiguous=True)
    if values is None:
        values = _frozen_values(copied.array)
    # pandas raises ValueError for an item write into an array marked like this.
    # A pyarrow-backed array needs it: an item write there replaces the pyarrow
    # array that the object holds.
    values._readonly = True
    return pd.Index(values, dtype=copied.dtype, name=copied.name, copy=False)


def _frozen_values(values: ExtensionArray) -> ExtensionArray:
    """A copy of an extension array over memory that cannot be written."""

    copied = values.copy()
    stored = getattr(copied, "_ndarray", None)
    if isinstance(stored, np.ndarray):  # datetime, timedelta and period arrays
        return copied._from_backing_data(read_only_array(stored, contiguous=False))
    for attribute in _BACKING_ATTRIBUTES:
        _set_read_only(getattr(copied, attribute, None))
    return copied


#: Where extension arrays that have no view keep their values: masked arrays
#: in ``_data`` and ``_mask``, sparse arrays in ``sp_values``, and interval
#: arrays their bounds in ``_left`` and ``_right``.
_BACKING_ATTRIBUTES = ("_data", "_mask", "sp_values", "_left", "_right")


def _set_read_only(array: object) -> None:
    """Mark ``array``, or the NumPy array a datetime array keeps, read-only."""

    backing = getattr(array, "_ndarray", array)
    if isinstance(backing, np.ndarray):
        backing.setflags(write=False)


def _freeze_series(series: pd.Series) -> None:
    """Make every discoverable backing buffer read-only in place."""

    extension = series.array
    _set_read_only(extension)
    for attribute in _BACKING_ATTRIBUTES:
        _set_read_only(getattr(extension, attribute, None))
    try:
        _set_read_only(series.to_numpy(copy=False))
    except (TypeError, ValueError):
        pass


def _frozen_copy(table: pd.DataFrame) -> pd.DataFrame:
    """A deep copy with its buffers marked read-only, as kernels got before."""

    frozen = table.copy(deep=True)
    for column in frozen.columns:
        _freeze_series(frozen[column])
    _set_read_only(frozen.index.to_numpy(copy=False))
    return frozen
