"""Frames whose table is split into many internal blocks, as a checkpoint read gives.

A table read from a checkpoint holds one pandas block per column, and a shallow
copy keeps those blocks. pandas warns "DataFrame is highly fragmented" when a
column is inserted into a table holding more than 100 blocks. These helpers
build such a table and pick that warning out of recorded warnings.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable

import numpy as np
import pandas as pd

from microcosm.frame import Frame

#: Padding columns added one at a time, each its own block.
FRAGMENTED_PADDING_COLUMN_COUNT = 120
_PANDAS_BLOCK_WARNING_THRESHOLD = 100


def with_fragmented_table(frame: Frame, entity: str) -> Frame:
    """``frame`` with ``entity``'s table split into more than 100 blocks.

    Adds ``FRAGMENTED_PADDING_COLUMN_COUNT`` float columns named
    ``fragment_padding_<n>``, each inserted on its own.
    """

    return frame.replace_tables(**{entity: fragmented_table(frame.table(entity))})


def fragmented_table(table: pd.DataFrame) -> pd.DataFrame:
    """``table`` split into more than 100 blocks, as :func:`with_fragmented_table`
    splits a frame's table."""

    table = table.copy(deep=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        for padding_index in range(FRAGMENTED_PADDING_COLUMN_COUNT):
            table[f"fragment_padding_{padding_index}"] = np.zeros(len(table))
    block_count = table._mgr.nblocks
    if block_count <= _PANDAS_BLOCK_WARNING_THRESHOLD:
        raise AssertionError(
            f"the padded table holds {block_count} blocks, not more "
            f"than {_PANDAS_BLOCK_WARNING_THRESHOLD}"
        )
    return table


def fragmentation_warning_messages(
    recorded: Iterable[warnings.WarningMessage],
) -> list[str]:
    """The "highly fragmented" ``PerformanceWarning`` messages in ``recorded``."""

    return [
        str(record.message)
        for record in recorded
        if issubclass(record.category, pd.errors.PerformanceWarning)
        and "highly fragmented" in str(record.message)
    ]
