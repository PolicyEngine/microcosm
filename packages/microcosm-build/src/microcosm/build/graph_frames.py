"""The owned cells and created frames a country's graph kernels hand the executor.

A kernel returns each cell its node owns at the dtype the node declares for it,
indexed by entity ID, and a root kernel returns the tables it loaded as the
graph's first frame, with the cells its node owns at their declared dtypes. The
UK and US graph kernels share these helpers. ``source_hash`` does not follow
imports, so each kernel that computes through this module hashes it, and the
root kernels hash :mod:`microcosm.frame.table_copies`, which copies their
tables, too.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd

from microcosm.frame import Frame, copy_for_pandas_writes
from microcosm.frame.table_copies import copy_series, copy_table
from microcosm.graph.decl import Owned
from microcosm.graph.population import dtype_for_token

__all__ = ["cast_owned", "created_frame", "entity_id_index", "owned_column"]


def cast_owned(series: pd.Series, dtype: str) -> pd.Series:
    """``series`` at the dtype its node declares for it (the token ``dtype``)."""

    target = dtype_for_token(dtype)
    if series.dtype != target:
        series = series.astype(target)
    return series


def entity_id_index(frame: Frame, entity: str) -> pd.Index:
    """A copy of ``entity``'s IDs as an index, named after their column."""

    id_column = frame.schema.entity_id_column(entity)
    return pd.Index(frame.table(entity)[id_column].to_numpy(copy=True), name=id_column)


def owned_column(frame: Frame, entity: str, column: str, dtype: str) -> pd.Series:
    """One column of ``frame`` as a kernel returns it: a copy at the dtype its
    node declares (the token ``dtype``), indexed by entity ID."""

    values = cast_owned(frame.table(entity)[column].copy(deep=True), dtype)
    values.index = entity_id_index(frame, entity)
    values.name = column
    return values


def created_frame(
    frame: Frame,
    outputs: Iterable[Owned],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Frame:
    """The graph's first frame, from the tables its root kernel loaded.

    Each column is copied once, so the peak memory above ``frame`` is about the
    size of its tables, plus the cast columns of the table being copied. A
    table's outputs are cast before that copy, while it still shares ``frame``'s
    memory, so a replaced column's old values are never copied and each copied
    table holds one block per NumPy dtype.

    Args:
        frame: The loaded tables, weights, strata and mass log. It is only
            read. A write to one frame's tables or strata never reaches the
            other; the read-only weights are shared.
        outputs: The columns the root node declares, each cast to its declared
            dtype.
        metadata: The new frame's metadata, in place of ``frame``'s; ``None``
            keeps ``frame``'s.

    Returns:
        A new validated frame. It holds no link tables: no country's graph has any.

    Raises:
        ValueError: If a table lacks a declared output; the message names
            every one that is missing.
    """

    outputs = tuple(outputs)
    missing = [
        f"{owned.entity}.{owned.column}"
        for owned in outputs
        if owned.column not in frame.table(owned.entity)
    ]
    if missing:
        raise ValueError(
            f"The graph's first frame lacks declared output(s): {', '.join(missing)}."
        )
    tables = {}
    for entity in frame.entities:
        table = copy_for_pandas_writes(frame.table(entity))
        for owned in outputs:
            if owned.entity != entity:
                continue
            column = table[owned.column]
            cast = cast_owned(column, owned.dtype)
            if cast is not column:
                # Assigned as a Series, which pandas keeps; it copies an array.
                table[owned.column] = cast
        tables[entity] = copy_table(table)
    return Frame.adopt(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        copy_series(frame.strata),
        mass_log=frame.mass_log,
        metadata=frame.metadata if metadata is None else metadata,
    )
