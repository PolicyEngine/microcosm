"""Compare survey and tax-file support levels for survey-trained predictions.

The US base holds each survey person as a survey record and as copies that
carry tax-file amounts. Some columns are on neither the tax file nor the copy
step, so the build predicts them on the copies with a model trained on the
survey half. This check compares each of those columns' dollars per head on the
two halves. Refs #2134.

The high side counts everybody. The low side, for a model that learned from too
few people and draws almost nothing, counts heads and spouses only, because a
copied dependent can keep the survey's own amount (microcosm#2105). An amount on
a unit table belongs to nobody in particular, so there it counts every unit.
The base build judges the low side of each dollar amount it draws from the
survey, and the national build that of each one it draws again.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.us_runtime.support_provenance import (
    PUF_TAX_DETAIL_SUPPORT_CHANNEL,
    has_support_role_metadata,
    support_role_series,
)
from microcosm.build.us_runtime.unit_placement import (
    TAX_UNIT_ROLE_COLUMN,
    tax_unit_filer_mask,
)
from microcosm.frame import Frame


def _levels(
    amounts: np.ndarray,
    weights: np.ndarray,
    tax_file: np.ndarray,
    min_tax_file_rows: int,
) -> dict[str, Any]:
    """Count holders before weighting and include nonholders in each denominator."""

    survey = ~tax_file
    holders = amounts != 0
    tax_holders = tax_file & holders
    count = int(tax_holders.sum())
    # Levels use absolute amounts. The net totals, evidence only, show a loss
    # that gains in the same column would hide.
    weighted = np.abs(amounts) * weights
    net = amounts * weights
    survey_total = float(weighted[survey].sum())
    tax_total = float(weighted[tax_file].sum())
    survey_level = survey_total / float(weights[survey].sum())
    tax_level = tax_total / float(weights[tax_file].sum())

    # Keep the sign when looking for a repeated prediction. Each holder
    # contributes its row weight to the frequency of its exact amount.
    holder_weights = weights[tax_holders]
    holder_mass = float(holder_weights.sum())
    modal_share = None
    if holder_mass:
        _, groups = np.unique(amounts[tax_holders], return_inverse=True)
        modal_share = (
            float(np.bincount(groups, weights=holder_weights).max()) / holder_mass
        )

    return {
        "judged": count >= min_tax_file_rows,
        "survey_per_head": survey_level,
        "tax_file_per_head": tax_level,
        "survey_total": survey_total,
        "tax_file_total": tax_total,
        "survey_net_total": float(net[survey].sum()),
        "tax_file_net_total": float(net[tax_file].sum()),
        "ratio": tax_level / survey_level if survey_level else None,
        "survey_nonzero_rows": int((survey & holders).sum()),
        "tax_file_nonzero_rows": count,
        "tax_file_modal_share": modal_share,
    }


def _low_side(
    amounts: np.ndarray,
    weights: np.ndarray,
    tax_file: np.ndarray,
    limits: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the ratio, the copies behind it, and whether the survey half has
    enough to judge it by."""

    level = _levels(amounts, weights, tax_file, 0)
    survey = weights[~tax_file]
    holder_share = survey[amounts[~tax_file] != 0].sum() / survey.sum()
    return {
        "judged": level["survey_nonzero_rows"] >= limits["min_survey_rows"]
        and bool(
            level["survey_total"] >= limits["min_survey_total"]
            or holder_share >= limits["min_survey_share"]
        ),
        "ratio": level["ratio"],
        "tax_file_nonzero_rows": level["tax_file_nonzero_rows"],
    }


def us_support_half_levels_summary(
    frame: Frame,
    *,
    columns: Sequence[str],
    optional_columns: Sequence[str],
    min_tax_file_rows: int,
    low_side: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Measure each column on its own entity, resolving roles and weights once."""

    results: dict[str, dict[str, Any]] = {}
    # A survey-only frame need not carry the prediction surface. Check for
    # required columns after establishing that the frame has both halves.
    comparable = False
    for entity in frame.schema.entities:
        table = frame.table(entity)
        names = [column for column in columns if column in table]
        if not names and comparable:
            continue
        if not has_support_role_metadata(table, entity=entity):
            for column in names:
                results[column] = {
                    "judged": False,
                    "reason": f"no support roles on the {entity} table",
                }
            continue
        roles = support_role_series(table, entity=entity)
        tax_file = roles.eq(PUF_TAX_DETAIL_SUPPORT_CHANNEL).to_numpy()
        if not tax_file.any() or tax_file.all():
            for column in names:
                results[column] = {
                    "judged": False,
                    "reason": f"only one support half on the {entity} table",
                }
            continue
        comparable = True
        if not names:
            continue
        try:
            weights = np.asarray(frame.resolve_weights(entity).values, dtype=np.float64)
            if not np.isfinite(weights).all():
                raise ValueError("missing or non-finite weight")
            if weights[tax_file].sum() <= 0 or weights[~tax_file].sum() <= 0:
                raise ValueError("a support half has no positive weight")
        except (TypeError, ValueError) as exc:
            for column in names:
                results[column] = {"judged": False, "error": f"invalid weights ({exc})"}
            continue
        counted: Any = slice(None)
        if entity == "person":
            counted = tax_unit_filer_mask(table[TAX_UNIT_ROLE_COLUMN])
        for column in names:
            amounts = pd.to_numeric(table[column], errors="coerce").to_numpy(
                dtype=np.float64, na_value=np.nan
            )
            if not np.isfinite(amounts).all():
                results[column] = {
                    "judged": False,
                    "error": "missing or non-finite amount",
                }
                continue
            results[column] = _levels(amounts, weights, tax_file, min_tax_file_rows)
            results[column]["entity"] = entity
            if column in low_side["columns"]:
                results[column]["low_side"] = _low_side(
                    amounts[counted], weights[counted], tax_file[counted], low_side
                )
    if comparable:
        # Cloning writes the roles on every table. Once one table has both
        # halves, a table without them has lost them, whichever came first.
        for column, detail in results.items():
            if "reason" in detail:
                results[column] = {
                    "judged": False,
                    "error": f"{detail['reason']}, while another table has both halves",
                }
    for column in columns:
        if column in results:
            continue
        if not comparable:
            results[column] = {
                "judged": False,
                "reason": "no comparable support halves",
            }
        elif column in optional_columns:
            results[column] = {"judged": False, "reason": "optional column missing"}
        else:
            results[column] = {"judged": False, "error": "required column missing"}
    return results


def us_support_half_levels_gate(
    frame: Frame,
    *,
    columns: Sequence[str],
    optional_columns: Sequence[str],
    max_ratio: float,
    min_tax_file_rows: int,
    low_side: Mapping[str, Any],
) -> GateResult:
    """Block excessive tax-file levels and, for ``low_side``'s columns, those
    near zero."""

    summary = us_support_half_levels_summary(
        frame,
        columns=columns,
        optional_columns=optional_columns,
        min_tax_file_rows=min_tax_file_rows,
        low_side=low_side,
    )
    failures = []
    for column, detail in summary.items():
        if "error" in detail:
            failures.append(f"{column}: {detail['error']}.")
        elif detail["judged"]:
            ratio = detail["ratio"]
            if ratio is None or ratio > max_ratio:
                comparison = (
                    "undefined (zero survey level)" if ratio is None else f"{ratio:.8g}"
                )
                failures.append(
                    f"{column}: tax-file per head {detail['tax_file_per_head']:.8g}, "
                    f"survey per head {detail['survey_per_head']:.8g}, "
                    f"ratio {comparison} (limit {max_ratio:g}). "
                    "A prediction may have copied one amount to many records."
                )
    # A column that wasn't measured has no low side: name it as not judged.
    unmeasured = {"judged": False, "ratio": None, "tax_file_nonzero_rows": None}
    low = {
        column: summary[column].pop("low_side", unmeasured)
        for column in low_side["columns"]
    }
    limit = low_side["min_ratio"]
    failures += [
        f"{column}: the tax-file half holds {detail['ratio']:.8g} times "
        f"the survey half's amount per head (lower limit {limit:g}). "
        "The prediction may have learned from too few people."
        for column, detail in low.items()
        if detail["judged"] and detail["ratio"] < limit
    ]
    return GateResult(
        name="support_half_levels",
        passed=not failures,
        failures=tuple(failures),
        details={
            "columns": summary,
            "max_ratio": max_ratio,
            "min_tax_file_rows": min_tax_file_rows,
            "low_side": {
                "min_ratio": limit,
                "ratios": {name: detail["ratio"] for name, detail in low.items()},
                # Heads and spouses, or units; "columns" counts everybody.
                "copies_with_an_amount": {
                    name: detail["tax_file_nonzero_rows"]
                    for name, detail in low.items()
                },
                "not_judged": [
                    name for name, detail in low.items() if not detail["judged"]
                ],
            },
        },
    )
