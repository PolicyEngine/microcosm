"""Traced memory of a run, and tables widened with columns nothing reads.

A step that copies whole rows of a table also copies the columns it never
reads, so its traced peak rises with the table's width; a step that selects
only the columns it reads holds about the same memory either way. A test runs
the step on a frame and on the same frame from :func:`with_unused_number_columns`,
traces each run with :func:`traced_peak_bytes`, and compares the rise with the
bytes the unused columns hold.

A test that measures a step at a build's size gives each table the build's
numbers of number, true-or-false and text columns with
:func:`with_columns_of_kinds`, and compares the step's peak with
:func:`column_bytes` of its input tables.
"""

from __future__ import annotations

import gc
import tracemalloc
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from microcosm.frame import Frame
from test_support.microcosm_frame.table_layouts import column_arrays


def traced_peak_bytes[Result](
    run: Callable[..., Result], *arguments: Any
) -> tuple[int, Result]:
    """The largest traced allocation while ``run(*arguments)`` ran, and its result.

    Garbage is collected first, so objects an earlier run left behind are not
    freed inside this one. ``tracemalloc`` traces Python and NumPy
    allocations from the call's start, so the peak counts only what the run
    itself allocated and held at once.
    """

    gc.collect()
    tracemalloc.start()
    try:
        result = run(*arguments)
        return tracemalloc.get_traced_memory()[1], result
    finally:
        tracemalloc.stop()


def with_unused_number_columns(
    frame: Frame, count: int, entities: Iterable[str]
) -> tuple[Frame, int]:
    """``frame`` with ``count`` float columns added to each table in
    ``entities``, and the bytes the added columns hold.

    The columns hold distinct values and names no step reads
    (``<entity>_unused_number_<position>``); each table keeps its own columns,
    in their order, ahead of them.
    """

    tables: dict[str, pd.DataFrame] = {}
    added_bytes = 0
    for entity in entities:
        table = frame.table(entity)
        values = np.arange(len(table) * count, dtype=np.float64).reshape(
            len(table), count
        )
        unused = pd.DataFrame(
            values,
            index=table.index,
            columns=[f"{entity}_unused_number_{position}" for position in range(count)],
        )
        tables[entity] = pd.concat([table, unused], axis=1)
        added_bytes += values.nbytes
    return frame.replace_tables(**tables), added_bytes


def column_kind(dtype: Any) -> str:
    """``"flag"`` for a true-or-false column, ``"number"`` for another number
    column and ``"text"`` for any other."""

    if pd.api.types.is_bool_dtype(dtype):
        return "flag"
    return "number" if pd.api.types.is_numeric_dtype(dtype) else "text"


def with_columns_of_kinds(
    table: pd.DataFrame,
    counts: Mapping[str, int],
    *,
    values: np.random.Generator,
    prefix: str,
) -> pd.DataFrame:
    """``table`` with columns added until it holds ``counts[kind]`` of each kind.

    The added columns, named ``<prefix>_<kind>_<n>``, follow the table's own:
    floats from ``values`` for a number, a coin toss from ``values`` for a
    flag, and the string ``"value"`` in pandas' string type for text. A table
    that already holds more columns of a kind than ``counts`` gives keeps them.
    """

    rows = len(table)
    makers = {
        "number": lambda: values.random(rows),
        "flag": lambda: values.random(rows) < 0.5,
        "text": lambda: pd.array(["value"] * rows, dtype="str"),
    }
    held = Counter(map(column_kind, table.dtypes))
    added = {
        f"{prefix}_{kind}_{number}": makers[kind]()
        for kind, count in counts.items()
        for number in range(count - held[kind])
    }
    return pd.concat(
        [table, pd.DataFrame(added, index=table.index, copy=False)], axis="columns"
    )


def column_kinds(table: pd.DataFrame) -> dict[str, int]:
    """How many columns of each kind :func:`column_kind` names ``table`` holds."""

    return dict(Counter(map(column_kind, table.dtypes)))


def column_bytes(tables: Iterable[pd.DataFrame]) -> int:
    """The bytes the columns of ``tables`` hold: every array of each column,
    a nullable column's mask and a text column's buffers included."""

    return sum(
        array.nbytes
        for table in tables
        for _, column in table.items()
        for array in column_arrays(column)
    )
