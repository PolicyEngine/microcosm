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

__all__ = ["FIRM_ENTITY", "compile_firm_targets", "firm_frame", "in_cell"]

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
