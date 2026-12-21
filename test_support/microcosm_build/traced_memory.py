"""Traced memory of a run, and tables widened with columns nothing reads.

A step that copies whole rows of a table also copies the columns it never
reads, so its traced peak rises with the table's width; a step that selects
only the columns it reads holds about the same memory either way. A test runs
the step on a frame and on the same frame from :func:`with_unused_number_columns`,
traces each run with :func:`traced_peak_bytes`, and compares the rise with the
bytes the unused columns hold.
"""

from __future__ import annotations

import gc
import tracemalloc
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import pandas as pd

from microcosm.frame import Frame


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
