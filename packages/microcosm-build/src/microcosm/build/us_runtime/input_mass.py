"""US alias for the shared weighted per-column input-mass helper.

The implementation was promoted to :mod:`microcosm.build.input_mass` when the
UK terminal battery adopted the same #278 input-mass parity gate (#609); the
computation is schema-driven and never carried US-specific logic. This module
remains so existing US call sites keep their import path, and it holds the one
US comparison rule the shared gate can't know: how to read Schedule E line 32
against a reference built before the entity split.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult, input_mass_parity_gate
from microcosm.build.input_mass import input_mass_totals
from microcosm.frame import Frame

__all__ = [
    "US_LINE_32_COLUMNS",
    "US_PENSION_SPLIT_PAIRS",
    "US_TAXABLE_PENSION_COLUMNS",
    "US_TAX_EXEMPT_PENSION_COLUMNS",
    "UsLine32Carriers",
    "us_input_mass_parity_gate",
    "us_input_mass_totals",
    "us_line_32_carriers",
    "us_line_32_counts_both",
    "us_line_32_on_reference_terms",
    "us_pension_counts_both",
]

us_input_mass_totals = input_mass_totals

#: The two columns microcosm#1261 split Schedule E line 32 into.
US_LINE_32_COLUMNS: tuple[str, str] = ("partnership_income", "s_corp_income")

#: The two pairs microcosm#1068 split pensions into (private + public).
US_TAXABLE_PENSION_COLUMNS: tuple[str, str] = (
    "taxable_private_pension_income",
    "taxable_public_pension_income",
)
US_TAX_EXEMPT_PENSION_COLUMNS: tuple[str, str] = (
    "tax_exempt_private_pension_income",
    "tax_exempt_public_pension_income",
)
US_PENSION_SPLIT_PAIRS: tuple[tuple[str, str], ...] = (
    US_TAXABLE_PENSION_COLUMNS,
    US_TAX_EXEMPT_PENSION_COLUMNS,
)


@dataclass(frozen=True)
class UsLine32Carriers:
    """Which split columns have records that hold an amount.

    A weighted total can't tell records that cancel from no records at all, so
    the pre-split comparison rules (Schedule E line 32 from microcosm#1261 and
    the public/private pension split from microcosm#1068) read these instead.
    :func:`us_line_32_carriers` reads them from the frames whose totals the
    gate compares.

    Attributes:
        candidate_partnership_income: A candidate record with nonzero weight
            holds a nonzero ``partnership_income``.
        reference_s_corp_income: A reference record, at any weight, holds a
            nonzero ``s_corp_income``.
        candidate_taxable_private_pension_income: A candidate record with
            nonzero weight holds a nonzero ``taxable_private_pension_income``.
        reference_taxable_public_pension_income: A reference record, at any
            weight, holds a nonzero ``taxable_public_pension_income``.
        candidate_tax_exempt_private_pension_income: A candidate record with
            nonzero weight holds a nonzero
            ``tax_exempt_private_pension_income``.
        reference_tax_exempt_public_pension_income: A reference record, at any
            weight, holds a nonzero ``tax_exempt_public_pension_income``.
    """

    candidate_partnership_income: bool
    reference_s_corp_income: bool
    candidate_taxable_private_pension_income: bool = False
    reference_taxable_public_pension_income: bool = False
    candidate_tax_exempt_private_pension_income: bool = False
    reference_tax_exempt_public_pension_income: bool = False
    pension_carriers_measured: bool = field(default=False, compare=False)


def _carries(frame: Frame, column: str, *, weighted: bool) -> bool:
    """Whether a record of ``frame`` holds a nonzero ``column``.

    Values convert as :func:`microcosm.build.input_mass.input_mass_totals`
    converts them, so a column whose total differs from zero always has a
    carrier. With ``weighted``, only a record under a nonzero weight counts.
    """
    for entity in frame.entities:
        table = frame.table(entity)
        if column not in table.columns:
            continue
        values = table[column]
        if pd.api.types.is_bool_dtype(values):
            numeric = values.fillna(False).to_numpy(dtype=np.float64)
        elif pd.api.types.is_numeric_dtype(values):
            numeric = pd.to_numeric(values, errors="coerce")
            numeric = numeric.fillna(0.0).to_numpy(dtype=np.float64)
        else:
            return False
        carriers = numeric != 0.0
        if weighted:
            weights = np.asarray(frame.resolve_weights(entity).values, dtype=np.float64)
            carriers &= weights != 0.0
        return bool(carriers.any())
    return False


def us_line_32_carriers(candidate: Frame, reference: Frame) -> UsLine32Carriers:
    """Read which split columns have carriers in a candidate and its reference.

    Candidate primary columns (``partnership_income``,
    ``taxable_private_pension_income``, ``tax_exempt_private_pension_income``)
    count only records with nonzero weight, because the gate guards the mass
    the weighted build keeps. Reference split columns (``s_corp_income``,
    ``taxable_public_pension_income``, ``tax_exempt_public_pension_income``)
    count every record, because one that holds an amount shows the reference
    carries the split, whatever its weight.
    """
    return UsLine32Carriers(
        candidate_partnership_income=_carries(
            candidate, "partnership_income", weighted=True
        ),
        reference_s_corp_income=_carries(reference, "s_corp_income", weighted=False),
        candidate_taxable_private_pension_income=_carries(
            candidate, "taxable_private_pension_income", weighted=True
        ),
        reference_taxable_public_pension_income=_carries(
            reference, "taxable_public_pension_income", weighted=False
        ),
        candidate_tax_exempt_private_pension_income=_carries(
            candidate, "tax_exempt_private_pension_income", weighted=True
        ),
        reference_tax_exempt_public_pension_income=_carries(
            reference, "tax_exempt_public_pension_income", weighted=False
        ),
        pension_carriers_measured=True,
    )


def _nonzero(total: float) -> bool:
    return bool(np.isfinite(total)) and total != 0.0


def us_line_32_counts_both(
    candidate_totals: Mapping[str, float],
    reference_totals: Mapping[str, float],
    carriers: UsLine32Carriers,
) -> bool:
    """Whether the candidate's ``partnership_income`` counts both line 32 columns.

    It does when the candidate measures ``partnership_income`` and a record with
    nonzero weight carries it, and no reference record carries ``s_corp_income``.

    Raises:
        ValueError: If a nonzero total has no carrier. A record carries every
            nonzero total, so the carriers then came from frames other than the
            ones the totals came from.
    """
    partnership = candidate_totals.get("partnership_income", 0.0)
    if _nonzero(partnership) and not carriers.candidate_partnership_income:
        raise ValueError(
            f"partnership_income: the candidate totals {partnership:.6g} but no "
            "candidate record with nonzero weight carries it; read the carriers "
            "from the frames the totals came from."
        )
    s_corp = reference_totals.get("s_corp_income", 0.0)
    if _nonzero(s_corp) and not carriers.reference_s_corp_income:
        raise ValueError(
            f"s_corp_income: the reference totals {s_corp:.6g} but no reference "
            "record carries it; read the carriers from the frames the totals "
            "came from."
        )
    return (
        "partnership_income" in candidate_totals
        and carriers.candidate_partnership_income
        and not carriers.reference_s_corp_income
    )


def us_pension_counts_both(
    candidate_totals: Mapping[str, float],
    reference_totals: Mapping[str, float],
    carriers: UsLine32Carriers,
    *,
    pair: tuple[str, str],
) -> bool:
    """Whether a candidate's private pension leaf counts both private and public.

    Mirrors :func:`us_line_32_counts_both` for ``PolicyEngine/microcosm#1068``.
    A reference built before #1068 holds all pensions in the private leaf and
    no record in the public leaf. Against such a reference, a post-#1068
    candidate's private leaf alone drops by ~53–58% (outside the ±50% band)
    while its combined private + public total stays conserved. Once any
    reference record carries the public leaf, the rule stops and the gate
    compares each leaf individually.
    """
    private_col, public_col = pair
    if pair == US_TAXABLE_PENSION_COLUMNS:
        candidate_has_private = carriers.candidate_taxable_private_pension_income
        reference_has_public = carriers.reference_taxable_public_pension_income
    elif pair == US_TAX_EXEMPT_PENSION_COLUMNS:
        candidate_has_private = carriers.candidate_tax_exempt_private_pension_income
        reference_has_public = carriers.reference_tax_exempt_public_pension_income
    else:
        raise ValueError(f"Unknown US pension split pair: {pair!r}.")

    if carriers.pension_carriers_measured:
        private_total = candidate_totals.get(private_col, 0.0)
        if _nonzero(private_total) and not candidate_has_private:
            raise ValueError(
                f"{private_col}: the candidate totals {private_total:.6g} but no "
                "candidate record with nonzero weight carries it; read the "
                "carriers from the frames the totals came from."
            )
        public_total = reference_totals.get(public_col, 0.0)
        if _nonzero(public_total) and not reference_has_public:
            raise ValueError(
                f"{public_col}: the reference totals {public_total:.6g} but no "
                "reference record carries it; read the carriers from the frames "
                "the totals came from."
            )
    return (
        private_col in candidate_totals
        and candidate_has_private
        and not reference_has_public
    )


def us_line_32_on_reference_terms(
    candidate_totals: Mapping[str, float],
    reference_totals: Mapping[str, float],
    carriers: UsLine32Carriers,
) -> dict[str, float]:
    """Return candidate totals aligned to pre-split reference terms.

    Handles both Schedule E line 32 (microcosm#1261: ``partnership_income`` +
    ``s_corp_income``) and the public/private pension split (microcosm#1068:
    ``taxable_private_pension_income`` + ``taxable_public_pension_income`` and
    ``tax_exempt_private_pension_income`` + ``tax_exempt_public_pension_income``).

    Against a reference with no record that carries the new split column (or no
    such column), the candidate's pre-split column counts both columns. Any
    reference record carrying the new column turns off the aggregation so each
    leaf is compared individually. A candidate that loses its pre-split column
    stays as it is so the input-mass gate refuses it.
    """
    totals = dict(candidate_totals)
    if us_line_32_counts_both(candidate_totals, reference_totals, carriers):
        totals["partnership_income"] += totals.get("s_corp_income", 0.0)
    for pair in US_PENSION_SPLIT_PAIRS:
        private_col, public_col = pair
        if us_pension_counts_both(
            candidate_totals, reference_totals, carriers, pair=pair
        ):
            totals[private_col] += totals.get(public_col, 0.0)
    return totals


def us_input_mass_parity_gate(
    candidate_totals: Mapping[str, float],
    reference_totals: Mapping[str, float],
    *,
    carriers: UsLine32Carriers,
    **gate_terms: Any,
) -> GateResult:
    """Run the input-mass gate with pre-split columns on the reference's terms.

    When a rule counts both columns (Schedule E line 32 or public/private
    pensions), the gate's details say so, because the mass and drift under the
    pre-split column then measure both.
    """
    gate = input_mass_parity_gate(
        us_line_32_on_reference_terms(candidate_totals, reference_totals, carriers),
        reference_totals,
        **gate_terms,
    )
    extra_details: dict[str, Any] = {}
    if us_line_32_counts_both(candidate_totals, reference_totals, carriers):
        extra_details["partnership_income_counts"] = list(US_LINE_32_COLUMNS)
    for pair in US_PENSION_SPLIT_PAIRS:
        private_col, _ = pair
        if us_pension_counts_both(
            candidate_totals, reference_totals, carriers, pair=pair
        ):
            extra_details[f"{private_col}_counts"] = list(pair)
    if not extra_details:
        return gate
    return replace(
        gate,
        details={
            **gate.details,
            **extra_details,
        },
    )
