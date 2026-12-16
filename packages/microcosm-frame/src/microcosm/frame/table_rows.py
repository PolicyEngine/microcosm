"""Some rows of only the columns a step reads.

``table.loc[rows]`` copies every column of the selected rows. A step that
reads a few columns of a wide table, such as a check over one group of
people in a person table of several hundred columns, then holds a copy of the
whole table's rows only to read those few. :func:`selected_rows` copies
the named columns the table has and leaves the rest where they are.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd


def selected_rows(
    table: pd.DataFrame, rows: Any, columns: Iterable[str]
) -> pd.DataFrame:
    """The ``rows`` of ``table`` in each of ``columns`` that ``table`` has.

    ``rows`` is anything ``table.loc`` takes for rows: a Boolean mask, row
    labels or a label slice. The result is ``table.loc[rows, names]``, where
    ``names`` lists ``columns`` in their order, each once, without the names
    ``table`` lacks; with no name left it holds the selected rows and no
    columns. Each name is tested with ``name in table``, so a table whose
    ``in`` raises for a column it stores but didn't load makes the selection
    raise too, instead of leaving that column out.
    """

    names = [name for name in dict.fromkeys(columns) if name in table]
    return table.loc[rows, names]
