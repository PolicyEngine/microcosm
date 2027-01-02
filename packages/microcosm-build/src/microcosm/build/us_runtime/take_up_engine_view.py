"""The view an ACS local take-up step's engine callable runs on.

The SSI and Medicaid step, the ACA step and the SNAP step hand their engine
callables a boolean mask over the frame's person rows and the columns to set
(the SNAP step sets none), each a :class:`pandas.Series` indexed by its
entity's ID, not a frame: the steps build no copy of the rows themselves.
Whoever holds the frame builds the
view the engine runs on with :func:`take_up_engine_view`: the households of
the masked persons, as :meth:`Frame.select <microcosm.frame.Frame.select>`
gives them, with each handed column set by ID.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from microcosm.frame import Frame


def placed_by_id(values: pd.Series, ids: np.ndarray, *, label: str) -> np.ndarray:
    """``values``, indexed by ID, in the order of ``ids``.

    Raises:
        ValueError: If ``values`` is not a Series, repeats an ID, or does
            not hold exactly the IDs in ``ids``.
    """

    if not isinstance(values, pd.Series):
        raise ValueError(
            f"{label}: a pandas Series indexed by ID is needed, not "
            f"{type(values).__name__}."
        )
    ids = np.asarray(ids)
    if not values.index.is_unique or len(values) != len(ids):
        raise ValueError(
            f"{label}: {len(values)} value(s) for {len(ids)} ID(s), or a repeated ID."
        )
    positions = values.index.get_indexer(ids)
    if (positions < 0).any():
        raise ValueError(
            f"{label}: {int((positions < 0).sum())} of the {len(ids)} ID(s) it "
            "is placed on are missing."
        )
    return values.to_numpy()[positions]


def take_up_engine_view(
    frame: Frame,
    person_mask: np.ndarray,
    columns: Mapping[str, pd.Series],
    *,
    entity: str,
) -> Frame:
    """The households of ``frame``'s masked persons, with ``columns`` set.

    Args:
        frame: The frame the step was given.
        person_mask: Boolean, one element per person row: the persons whose
            households the engine evaluates. The step masks whole households.
        columns: The ``entity`` columns to set on the view, each indexed by
            ``{entity}_id`` and holding exactly the view's rows of that
            entity. A column is set as the NumPy array of its values
            (``Series.to_numpy``), which pandas stores as it stores any
            array: a numeric or ``bool`` dtype is kept, a pandas nullable
            dtype becomes the NumPy dtype pandas converts it to, and strings
            in an ``object`` array become pandas' string dtype.
        entity: The table ``columns`` belong to.

    Returns:
        A frame of its own: :meth:`Frame.select` gives it new tables, and the
        columns set here and an engine run's preparation of the view make new
        frames from it, so ``frame`` stays as it is.
    """

    view = frame.select(person_mask)
    if columns:
        ids = view.table(entity)[f"{entity}_id"].to_numpy()
        view = view.with_columns(
            entity,
            **{
                column: placed_by_id(
                    values,
                    ids,
                    label=f"The {entity} column {column!r} handed to the view",
                )
                for column, values in columns.items()
            },
        )
    return view
