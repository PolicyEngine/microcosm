"""Digests of a frame's contents and of an HDF5 file's datasets, and memory checks.

Steps that stop copying every table must leave their results unchanged byte
for byte. :func:`frame_contents_sha256` digests everything a frame holds:
each table's class, columns and their order, data types, values, row labels,
column-index name and ``attrs`` (and, for a table that refuses columns it did
not load, which ones), the weights, strata, mass log and metadata. It does
not see how pandas splits a table into internal blocks, which a shallow copy
keeps and a deep copy merges. :func:`table_contents_sha256` digests one table
the same way. :func:`h5_datasets_sha256` digests every group,
dataset and attribute of an HDF5 file: the stored blocks themselves, without
the write times that make two writes of the same data differ in their bytes.

:func:`unchanged_columns_in_other_memory` names the columns a result holds
unchanged but in memory of its own, which a step that builds through
``Frame.replace_tables`` does not have. :func:`frame_constructor_calls`
records each call of the ``Frame`` constructor, which copies every table.
:func:`number_columns_not_in_one_piece` names the number columns whose values
lie spread out in memory, between those of other columns.

:func:`with_platform_independent_floats` rounds a fixture's floats so that a
digest measured on macOS also holds on Linux.
"""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from microcosm.frame import Frame, MassChangeRecord, Weights
from test_support.microcosm_frame.table_layouts import column_arrays


def numpy_columns(table: pd.DataFrame) -> list[str]:
    """Columns whose data ``to_numpy()`` returns without copying."""

    return [
        column for column in table.columns if isinstance(table[column].dtype, np.dtype)
    ]


def unchanged_columns_in_other_memory(
    result: pd.DataFrame, source: pd.DataFrame
) -> list[str]:
    """``source``'s NumPy columns that ``result`` holds unchanged in other memory."""

    return [
        column
        for column in numpy_columns(source)
        if column in result
        and result[column].equals(source[column])
        and not np.shares_memory(result[column].to_numpy(), source[column].to_numpy())
    ]


def frame_constructor_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record each call of ``Frame(...)``, the constructor that copies every table.

    Returns the list the calls are appended to: one entry per call, naming
    the function that called the constructor. ``Frame.adopt`` and the frame
    operations built on it do not call the constructor.
    """

    calls: list[str] = []
    constructor = Frame.__init__

    def recording_constructor(frame: Frame, *args, **kwargs) -> None:
        calls.append(sys._getframe(1).f_code.co_name)
        constructor(frame, *args, **kwargs)

    monkeypatch.setattr(Frame, "__init__", recording_constructor)
    return calls


def frame_contents_sha256(frame: Frame) -> str:
    """SHA-256 of everything ``frame`` holds, apart from its pandas block layout."""

    digest = hashlib.sha256()
    for name in (*frame.entities, *frame.links):
        table = frame.table(name) if name in frame.entities else frame.link(name)
        _update(digest, "table", name)
        _update_table(digest, table)
    for entity in frame.weighted_entities:
        weights = frame.weights_for(entity)
        _update(digest, "weights", entity, weights.kind.name)
        _update_values(digest, np.asarray(weights.values))
    _update(digest, "strata")
    _update_series(digest, frame.strata)
    _update(digest, "mass_log", repr(tuple(frame.mass_log)))
    _update(digest, "metadata", repr(_plain(frame.metadata)))
    return digest.hexdigest()


def table_contents_sha256(table: pd.DataFrame) -> str:
    """SHA-256 of what ``table`` holds, as :func:`frame_contents_sha256`
    digests each table of a frame."""

    digest = hashlib.sha256()
    _update_table(digest, table)
    return digest.hexdigest()


def h5_datasets_sha256(path: str | Path) -> str:
    """SHA-256 of every group, dataset and attribute of the HDF5 file at ``path``.

    HDF5 records write times in its object headers, so two writes of the
    same data differ in their file bytes; this digest reads each object's
    name, attributes, data type, shape and stored values instead.
    """

    import h5py

    digest = hashlib.sha256()
    with h5py.File(path, "r") as handle:
        names: list[str] = []
        handle.visit(names.append)
        for name in ["/", *sorted(names)]:
            item = handle[name]
            kind = "dataset" if isinstance(item, h5py.Dataset) else "group"
            _update(digest, kind, name)
            for attribute in sorted(item.attrs):
                _update(digest, "attribute", attribute)
                _update_any(digest, item.attrs[attribute])
            if isinstance(item, h5py.Dataset):
                _update(digest, str(item.dtype), repr(item.shape))
                _update_any(digest, item[()])
    return digest.hexdigest()


def _update(digest: Any, *parts: str) -> None:
    for part in parts:
        encoded = part.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)


def _update_table(digest: Any, table: pd.DataFrame) -> None:
    unloaded = sorted(getattr(table, "_unloaded_columns", ()))
    _update(
        digest,
        type(table).__name__,
        repr(unloaded),
        repr(list(table.columns)),
        repr(table.columns.name),
        repr(_plain(table.attrs)),
    )
    _update(digest, "index", repr(table.index.name), str(table.index.dtype))
    _update_values(digest, table.index.to_numpy())
    for position in range(table.shape[1]):
        _update_series(digest, table.iloc[:, position])


def _update_series(digest: Any, series: pd.Series) -> None:
    _update(digest, repr(series.name), str(series.dtype))
    _update(digest, "index", str(series.index.dtype))
    _update_values(digest, series.index.to_numpy())
    if isinstance(series.dtype, np.dtype) and series.dtype != np.dtype(object):
        _update_values(digest, series.to_numpy())
    else:
        _update(digest, repr([_cell(value) for value in series.tolist()]))


def _update_values(digest: Any, values: np.ndarray) -> None:
    if values.dtype == np.dtype(object):
        _update(digest, "object", repr([_cell(value) for value in values.tolist()]))
        return
    _update(digest, str(values.dtype), repr(values.shape))
    digest.update(np.ascontiguousarray(values).tobytes())


def _update_any(digest: Any, value: Any) -> None:
    if isinstance(value, np.ndarray):
        _update_values(digest, value)
    elif isinstance(value, np.generic):
        _update_values(digest, np.asarray(value))
    else:
        _update(digest, type(value).__name__, repr(value))


def _cell(value: Any) -> tuple[str, str]:
    """A cell as its type name and ``repr``, so ``1``, ``1.0`` and ``True`` differ."""

    if isinstance(value, np.ndarray):
        return type(value).__name__, repr((str(value.dtype), value.tolist()))
    return type(value).__name__, repr(value)


def _plain(value: Any) -> Any:
    """Frame metadata and ``attrs`` as plain lists and dicts, keeping key order."""

    if isinstance(value, Mapping):
        return [(key, _plain(item)) for key, item in value.items()]
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    if isinstance(value, set | frozenset):
        return sorted(repr(_plain(item)) for item in value)
    return value


def frame_columns_in_other_memory(result: Frame, source: Frame) -> dict[str, list[str]]:
    """Per entity, ``source``'s NumPy columns ``result`` holds unchanged elsewhere.

    Entities whose unchanged columns all share ``source``'s memory are left
    out, so a result built without copying the input's tables gives ``{}``.
    """

    found = {
        entity: unchanged_columns_in_other_memory(
            result.table(entity), source.table(entity)
        )
        for entity in source.entities
        if entity in result.entities
    }
    return {entity: columns for entity, columns in found.items() if columns}


def number_columns_not_in_one_piece(
    tables: Mapping[str, pd.DataFrame],
) -> dict[str, list[str]]:
    """Per table, the number columns whose values aren't contiguous in memory.

    A table read from PyTables' table format holds its rows one after another,
    so each number column's values lie a whole row apart. NumPy can round a sum
    of products over such a column differently from one over a contiguous
    column, so a loader that returns one can change a later step's last digit.
    Boolean and nullable number columns count, with a nullable column's mask.
    Tables whose number columns are all contiguous are left out.
    """

    found = {
        name: [
            str(column_name)
            for column_name, column in table.items()
            if pd.api.types.is_numeric_dtype(column.dtype)
            and not all(array.flags.c_contiguous for array in column_arrays(column))
        ]
        for name, table in tables.items()
    }
    return {name: columns for name, columns in found.items() if columns}


def with_receipts(frame: Frame) -> Frame:
    """``frame`` with one more mass-log entry and one more metadata key."""

    household_total = float(frame.weights_for("household").total)
    return Frame(
        {entity: frame.table(entity) for entity in frame.entities},
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=(
            *frame.mass_log,
            MassChangeRecord(
                entity="household",
                old_total=household_total,
                new_total=household_total,
                declared_factor=1.0,
                reason="fixture step before the stage",
            ),
        ),
        metadata={**frame.metadata, "fixture_receipt": {"step": "before the stage"}},
    )


#: Floats in a fixture whose digest is pinned are rounded to multiples of this.
_PLATFORM_INDEPENDENT_STEP = 2.0**-16


def platform_independent_floats(values: np.ndarray) -> np.ndarray:
    """``values`` rounded to multiples of 2**-16, keeping their data type and NaNs.

    NumPy's ``Generator.normal`` and ``Generator.uniform`` return
    ``loc + scale * draw``. NumPy's macOS arm64 build computes that as one
    fused multiply-add, with one rounding, and its Linux x86-64 build rounds
    after the multiply and after the add, so a fixture drawn with them can
    differ in its last bit between the two. Scaling by a power of two is
    exact, so rounding to a multiple of 2**-16 gives the same values on both,
    unless a value lies within its last bit of halfway between two multiples.
    """

    scale = 1.0 / _PLATFORM_INDEPENDENT_STEP
    return np.round(values * scale) / scale


def with_platform_independent_floats(frame: Frame) -> Frame:
    """``frame`` with every NumPy float column and weight rounded by
    :func:`platform_independent_floats`, for fixtures whose digest is pinned."""

    if frame.links:
        raise ValueError("with_platform_independent_floats takes frames without links.")
    tables = {}
    for entity in frame.entities:
        table = frame.table(entity).copy()
        for column in table.columns:
            dtype = table[column].dtype
            if isinstance(dtype, np.dtype) and dtype.kind == "f":
                table[column] = platform_independent_floats(table[column].to_numpy())
        tables[entity] = table
    weights = {}
    for entity in frame.weighted_entities:
        entity_weights = frame.weights_for(entity)
        weights[entity] = Weights(
            platform_independent_floats(np.asarray(entity_weights.values)),
            entity_weights.kind,
        )
    return Frame(
        tables,
        frame.schema,
        weights,
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )
