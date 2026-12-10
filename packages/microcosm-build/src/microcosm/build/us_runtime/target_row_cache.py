"""The US release target cache's target rows, in an HDF5 group.

The release build's target cache file (``_write_target_frame_checkpoint`` and
``_read_target_frame_checkpoint`` in ``tools/build_us_fiscal_refresh_release.py``,
schema 3) stores target compilation's
:class:`~microcosm.calibrate.StoredTargetRows` of households in its ``rows``
group. :func:`write_target_rows` writes them as five datasets and
:func:`read_target_rows` reads them back unchanged:

* ``names``: each row's column name, as UTF-8 strings;
* ``household_ids``: the household ID of each matrix column;
* ``data``: the float64 values;
* ``indices``: the int32 household position of each value;
* ``indptr``: the int32 row offsets.

The rows themselves are built by :mod:`microcosm.calibrate.target_rows`.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from microcosm.calibrate import StoredTargetRows
from microcosm.calibrate.target_rows import ROW_INDEX_DTYPE, ROW_VALUE_DTYPE

__all__ = ["read_target_rows", "write_target_rows"]


def _gzip_unless_empty(array: np.ndarray) -> str | None:
    # h5py cannot chunk a dataset of length 0, and gzip needs chunks.
    return "gzip" if array.size else None


def write_target_rows(group, rows: StoredTargetRows) -> None:
    """Store ``rows`` in the HDF5 group ``group``.

    The group gets five datasets, each written as ``rows`` holds it:
    ``names`` (UTF-8 strings), ``household_ids``, and the CSR arrays ``data``
    (float64 values), ``indices`` (int32 household positions) and ``indptr``
    (int32 row offsets). :func:`read_target_rows` reads them back. Nothing is
    written when ``rows`` are refused.

    Args:
        group: An ``h5py.Group`` opened for writing, without those datasets.
        rows: The rows to store: household rows with int32 household
            positions and row offsets, as
            :class:`~microcosm.calibrate.target_rows.TargetRowAssembler`
            builds them.

    Raises:
        ValueError: If the rows hold records of another entity than
            households.
        TypeError: If the household positions or row offsets are not int32,
            which :func:`read_target_rows` requires, or the household IDs are
            not integers or floats, the types HDF5 stores without conversion.
    """

    import h5py

    if rows.weight_entity != "household":
        raise ValueError(
            f"These target rows hold {rows.weight_entity!r} records; the target "
            "cache file stores household rows only."
        )
    for label, array in (
        ("household positions", rows.matrix.indices),
        ("row offsets", rows.matrix.indptr),
    ):
        if array.dtype != ROW_INDEX_DTYPE:
            raise TypeError(
                f"These target rows hold {array.dtype} {label}; the target cache "
                "file stores int32 ones."
            )
    household_ids = rows.record_ids
    if household_ids.dtype.kind not in "iuf":
        raise TypeError(
            f"Target rows' household IDs have dtype {household_ids.dtype}; "
            "an HDF5 file stores integer or float household IDs only."
        )
    group.create_dataset(
        "names",
        data=np.asarray(rows.row_names, dtype=object),
        dtype=h5py.string_dtype("utf-8"),
    )
    for name, array in (
        ("household_ids", household_ids),
        ("data", rows.matrix.data),
        ("indices", rows.matrix.indices),
        ("indptr", rows.matrix.indptr),
    ):
        group.create_dataset(name, data=array, compression=_gzip_unless_empty(array))


def read_target_rows(group) -> StoredTargetRows:
    """The rows :func:`write_target_rows` stored in the HDF5 group ``group``.

    The stored types are checked before the matrix is built, so a file in
    another layout is refused with a ``TypeError`` that names the array:
    :class:`~microcosm.calibrate.StoredTargetRows` accepts int64 household
    positions and row offsets, which the file never holds.

    Raises:
        TypeError: If the values are not float64, or the household positions
            or row offsets are not int32.
        ValueError: If the arrays' lengths disagree with each other or with
            the names, the offsets do not run from 0 to the number of stored
            values without decreasing, or
            :class:`~microcosm.calibrate.StoredTargetRows` refuses the rows.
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
    return StoredTargetRows(
        matrix=sparse.csr_array(
            (data, indices, indptr), shape=(len(names), len(household_ids))
        ),
        record_ids=household_ids,
        row_names=names,
    )
