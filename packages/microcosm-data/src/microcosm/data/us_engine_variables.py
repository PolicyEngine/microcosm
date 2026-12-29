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

from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import ArrayLike, NDArray

__all__ = [
    "ACA_PRICE_RESPONSE_INPUTS",
    "POPULATION_AGGREGATE_VARIABLES",
    "SOI_FILER_INPUTS",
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
    simulation: Any,
    variables: Sequence[str],
    *,
    known_at_load: Collection[tuple[str, str]] = (),
) -> set[tuple[str, str]]:
    """The ``(variable, period)`` values an engine, or any engine it reaches, holds.

    The walk covers live branches, the ``_target_materialization_branches``
    that ``household_batches.record_engine_branches`` records, and a
    ``reform=`` engine's ``baseline``, each engine once. An undefined variable
    raises from ``get_holder``.

    From PolicyEngine/policyengine-us#12747, a formula empties a temporary
    branch once it has read it, so a recorded branch can hold nothing by the
    time of the walk. What such a branch computed comes from
    ``_target_materialization_counts``, policyengine-core's count of the
    formulas each engine ran, which outlives the branch. An emptied engine
    that count does not cover raises: nothing would say what it computed. Core
    counts the engine it was asked to count, that engine's ``branches`` and
    the branches made from them, so not a ``baseline`` that is none of these.

    ``known_at_load`` names values the engine held before it calculated. They
    are left out of what the engines hold, never out of the formulas counted:
    a branch can compute again a value that was loaded. A ``baseline`` outside
    the count that does so is not seen. policyengine-us keeps a reform engine's
    baseline among that engine's ``branches``, so it is counted. A branch of
    the engine reads the same baseline without holding it, so a check that
    starts on the branch does not count it. Every caller in this repository
    starts on the engine it built.
    """

    known: set[tuple[str, str]] = set()
    counts = getattr(simulation, "_target_materialization_counts", None)
    stack = [simulation]
    seen: set[int] = set()
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        # Never the engine asked about: emptied, it must not pass as clean.
        if current is not simulation and getattr(current, "populations", None) == {}:
            # Core leaves its count on every engine it counts.
            if counts is None or (
                getattr(current, "_calculation_counts", None) is not counts
            ):
                raise RuntimeError(
                    "An engine's branch was emptied before it was checked, and "
                    "no count of the formulas it ran was kept."
                )
        else:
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
    known.difference_update(known_at_load)
    if counts is not None:
        watched = frozenset(variables)
        known.update(
            (record["variable"], record["period"])
            for record in counts.to_dict()["formulas"]
            if record["variable"] in watched and record["formula_runs"] > 0
        )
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

#: The tax-unit inputs that variable always reads from the file. The engine
#: has a default for each, so an absent flag can change who files without an
#: error. Units already required to file are unaffected.
SOI_FILER_INPUTS = ("would_file_taxes_voluntarily", "takes_up_aca_if_eligible")

#: The inputs of the ACA take-up price response, which that variable also
#: reads through ``effective_takes_up_aca``. Without a draw the engine uses the
#: stored flag, ``takes_up_aca_if_eligible``, so a file with none of them can
#: still be read. A file must hold all four or none. This is stricter than the
#: engine needs: it keeps a partly written file from being read as complete.
ACA_PRICE_RESPONSE_INPUTS = (
    "aca_take_up_draw",
    "aca_take_up_reference_probability",
    "aca_take_up_reference_net_premium_share",
    "aca_take_up_reference_coshare",
)


def require_soi_filer_inputs(system: Any, tax_units: Any) -> None:
    """Refuse an engine or table that cannot reproduce the SOI population."""

    if SOI_FILER_VARIABLE not in system.variables:
        raise RuntimeError(
            f"IRS SOI targets require the engine variable {SOI_FILER_VARIABLE} "
            "(microcosm#1644)."
        )
    for column in SOI_FILER_INPUTS:
        if column not in tax_units.columns:
            raise RuntimeError(
                f"IRS SOI targets require {column} in the tax_unit table "
                "(microcosm#1644). For older files, score_us_fiscal_targets.py, "
                "score_us_release_head_to_head.py and audit_us_ctc_line19_proxies.py "
                "accept --soi-population all-tax-units."
            )
    absent = [
        column
        for column in ACA_PRICE_RESPONSE_INPUTS
        if column not in tax_units.columns
    ]
    if absent and len(absent) < len(ACA_PRICE_RESPONSE_INPUTS):
        raise RuntimeError(
            "IRS SOI targets require all of the ACA price-response inputs in "
            f"the tax_unit table, or none; it lacks {', '.join(absent)} "
            "(microcosm#1644)."
        )
