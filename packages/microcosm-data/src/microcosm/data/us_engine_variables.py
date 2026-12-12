"""US engine rules the release tool and the household batches share.

The US release tool (``tools/build_us_fiscal_refresh_release.py``),
:mod:`microcosm.build.us_runtime.household_batches` and the household
measures tool (``tools/us_household_measures.py``, which reads
:func:`engine_known_periods`) read these from here, since the data package
cannot import the release tool (microcosm#1585):

- :data:`POPULATION_AGGREGATE_VARIABLES`, the formulas that aggregate over a
  simulation's whole population, which a household-batch engine refuses to
  have computed;
- :func:`engine_known_periods`, which reads which of them an engine, or any
  engine it reaches, computed; and
- :func:`signed_component`, the part of a signed SOI value an SOI target row
  scores.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import ArrayLike, NDArray

__all__ = [
    "POPULATION_AGGREGATE_VARIABLES",
    "engine_known_periods",
    "signed_component",
]

#: Formulas that aggregate over the simulation's whole population. The release
#: tool reads this tuple as its ``US_POPULATION_AGGREGATE_VARIABLES``. A
#: household-batch engine refuses to have computed any of them.
POPULATION_AGGREGATE_VARIABLES = (
    "household_income_decile",
    "medicaid_slcsp_relative_cost_index",
    "medicaid_slcsp_state_average_cost_index",
    "medicaid_slcsp_state_denominator",
    "spm_unit_income_decile",
)


def engine_known_periods(
    simulation: Any, variables: Sequence[str]
) -> set[tuple[str, str]]:
    """The ``(variable, period)`` values an engine, or any engine it reaches, holds.

    The walk covers live branches, the ``_target_materialization_branches``
    the release tool's target materialization records, and a ``reform=``
    engine's ``baseline``, each engine once. An undefined variable raises
    from ``get_holder``.
    """

    known: set[tuple[str, str]] = set()
    stack = [simulation]
    seen: set[int] = set()
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        for variable in variables:
            known.update(
                (variable, str(period))
                for period in current.get_holder(variable).get_known_periods()
            )
        branches = getattr(current, "branches", None)
        if isinstance(branches, dict):
            stack.extend(branches.values())
        stack.extend(getattr(current, "_target_materialization_branches", ()))
        baseline = getattr(current, "baseline", None)
        if baseline is not None:
            stack.append(baseline)
    return known


#: The SOI ``source_variable`` names the release tool scores by identity, by
#: negative-part magnitude, or as ``max(value, 0)``; every other one by its
#: positive part. The release tool's ``_signed_component`` is
#: :func:`signed_component`.
_SIGNED_IDENTITY = frozenset({"adjusted_gross_income", "rent_and_royalty_net_income"})
_LOSS_SOURCES = frozenset(
    {
        "business_net_losses",
        "capital_gains_losses",
        "estate_losses",
        "partnership_and_s_corp_losses",
        "rent_and_royalty_net_losses",
    }
)


def signed_component(values: ArrayLike, source_variable: str) -> NDArray[np.float64]:
    """The part of a signed SOI value its row scores, as the release tool does."""

    import numpy as np

    values = np.asarray(values, dtype=np.float64)
    if source_variable in _SIGNED_IDENTITY:
        return values
    if source_variable == "capital_gains_losses":
        return np.maximum(values, 0.0)
    if source_variable.endswith("_losses") or source_variable in _LOSS_SOURCES:
        return np.minimum(values, 0.0) * -1.0
    return np.maximum(values, 0.0)
