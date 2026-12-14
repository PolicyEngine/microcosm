"""US engine and SOI rules that the US build tools and runtime share.

The US release tool (``tools/build_us_fiscal_refresh_release.py``), the
ACS local-area tools, the household measures tool
(``tools/us_household_measures.py``) and :mod:`microcosm.build.us_runtime`
(its household batches and fiscal targets) read these from here, so each
rule has one definition (microcosm#1585):

- :data:`POPULATION_AGGREGATE_VARIABLES`, the formulas that aggregate over a
  simulation's whole population, which a household-batch engine refuses to
  have computed;
- :func:`engine_known_periods`, which reads which of them an engine, or any
  engine it reaches, computed;
- :func:`signed_component`, the part of a signed SOI value an SOI target row
  scores, and :data:`SOI_NET_INCOME_LESS_LOSS_VARIABLES`, the lines it keeps
  net losses on; and
- :data:`SOI_FILER_VARIABLE`, the engine variable that says which tax units
  SOI rows count, and :func:`require_soi_filer_inputs`, which refuses an
  engine or a table that cannot say so.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import ArrayLike, NDArray

__all__ = [
    "POPULATION_AGGREGATE_VARIABLES",
    "SOI_FILER_VARIABLE",
    "SOI_NET_INCOME_LESS_LOSS_VARIABLES",
    "engine_known_periods",
    "require_soi_filer_inputs",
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


#: Historic Table 2 and the district file net losses against income and
#: count every nonzero tax-unit total on these lines (microcosm#1228).
SOI_NET_INCOME_LESS_LOSS_VARIABLES = frozenset(
    {
        "business_net_income_less_loss",
        "partnership_and_s_corp_net_income_less_loss",
        "rent_and_royalty_net_income_less_loss",
    }
)
_SIGNED_IDENTITY = SOI_NET_INCOME_LESS_LOSS_VARIABLES | {"adjusted_gross_income"}
#: Table 1.4 loss legs take the magnitude of the negative part. Its rental
#: income leg takes the positive part, like the other income legs.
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


#: Whether a tax unit files a return, including units that file only for a
#: positive ACA premium tax credit. SOI rows count these units only
#: (microcosm#1644).
SOI_FILER_VARIABLE = "files_return_for_aca_ptc"


def require_soi_filer_inputs(system: Any, tax_units: Any) -> None:
    """Refuse an engine or table that cannot reproduce the SOI population."""

    if SOI_FILER_VARIABLE not in system.variables:
        raise RuntimeError(
            f"IRS SOI targets require the engine variable {SOI_FILER_VARIABLE} "
            "(microcosm#1644)."
        )
    if "would_file_taxes_voluntarily" not in tax_units.columns:
        raise RuntimeError(
            "IRS SOI targets require would_file_taxes_voluntarily in the "
            "tax_unit table (microcosm#1644)."
        )
