"""A firm table as a root ``Frame``, and weighted firm totals as ``Target``s.

The frame is a root frame, ``EntitySchema.root("firm")``: one entity, no
groups (microcosm#2090). Rows keep the table's order, and firms carry their
own weights. A root schema stores its one entity in the ``person_entity``
field, so a stored firm schema reads ``person_entity: "firm"``.

A frame holds no link from firms to persons: a link needs two entities, so a
jobs link needs a schema with both.

"Frame" here is always Microcosm's ``Frame``. In :mod:`.registration`, a firm's
"frame" is the business register it is drawn from.

Nothing here knows a country. The columns, the targets and what a code means
are the caller's.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from microcosm.calibrate.matrix import CalibrationProblem, build_constraint_matrix
from microcosm.calibrate.target import Target, TargetSet
from microcosm.frame import EntitySchema, Frame
from microcosm.frame.weights import WeightKind, Weights

__all__ = [
    "FIRM_ENTITY",
    "compile_firm_targets",
    "firm_frame",
    "in_cell",
    "replace_firm_table",
]

FIRM_ENTITY = "firm"
_SCHEMA = EntitySchema.root(FIRM_ENTITY)


def firm_frame(
    columns: Mapping[str, np.ndarray] | pd.DataFrame,
    weights: np.ndarray,
    *,
    firm_id: np.ndarray | None = None,
    kind: WeightKind = WeightKind.DESIGN,
) -> Frame:
    """``columns`` as a root firm ``Frame`` carrying ``weights``.

    ``firm_id`` defaults to ``columns["firm_id"]``; ids must be unique.
    """

    table = pd.DataFrame(dict(columns))
    if firm_id is not None:
        table["firm_id"] = np.asarray(firm_id)
    return Frame(
        {FIRM_ENTITY: table},
        _SCHEMA,
        {FIRM_ENTITY: Weights(weights, kind=kind)},
    )


def replace_firm_table(
    frame: Frame, table: pd.DataFrame, *, weight_column: str
) -> Frame:
    """``frame`` with its firm table replaced by ``table``, weights unchanged.

    For a build step that adds or changes columns of the same firms. A table
    that also carries its weights in ``weight_column`` must still carry the
    frame's, bit for bit.

    Raises:
        ValueError: If ``table`` has other rows, another ``firm_id`` order, or
            other weights than ``frame``.
    """

    held = frame.table(FIRM_ENTITY)
    if len(table) != len(held):
        raise ValueError(
            f"A firm step changed the row count from {len(held)} to {len(table)}."
        )
    if not np.array_equal(table["firm_id"].to_numpy(), held["firm_id"].to_numpy()):
        raise ValueError("A firm step changed the firm ids or their order.")
    weights = np.asarray(table[weight_column].to_numpy(), dtype=np.float64)
    if weights.tobytes() != frame.weights_for(FIRM_ENTITY).values.tobytes():
        raise ValueError(f"A firm step changed {weight_column}.")
    return frame.replace_tables(**{FIRM_ENTITY: table})


def in_cell(column: str, code: int) -> Callable[[Frame], np.ndarray]:
    """A ``Target`` filter: firms whose ``column`` equals ``code``."""

    def rows(frame: Frame) -> np.ndarray:
        return frame.table(FIRM_ENTITY)[column].to_numpy() == code

    return rows


def compile_firm_targets(frame: Frame, targets: Sequence[Target]) -> CalibrationProblem:
    """Compile ``targets`` over firms; unlike the shared compiler, skip none.

    Raises:
        ValueError: If the shared compiler would skip a target.
    """

    problem = build_constraint_matrix(
        frame, TargetSet(tuple(targets)), weight_entity=FIRM_ENTITY
    )
    if problem.skipped:
        raise ValueError(
            "firm targets could not be compiled: "
            + "; ".join(f"{s.target.name}: {s.reason}" for s in problem.skipped)
        )
    return problem
