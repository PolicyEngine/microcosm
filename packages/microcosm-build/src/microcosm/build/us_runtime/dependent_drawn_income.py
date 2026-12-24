"""Check who holds income after the US build has placed tax-return totals.

The support role identifies copies, including the capital-gains tail. The
physical source identifies ACS children on either half (microcosm#2105).

Two later steps write columns this check reads, and neither is a fault. The
retirement contributions step predicts its columns again for everyone on the
copies of CPS records, so a dependent's amount there is reported beside the
survey's and doesn't fail: few dependents contribute, and the step learns from a
sample. It skips ACS records, whose copied dependents must still hold zero. The
QBI reconciliation gives everyone on the survey half the engine's qualification
flags, children included, so an ACS child's flags are read on the copies only. A
flag alone carries no income.

A copied dependent keeps their own answer in every compared column, so the ratio
is near 1 in a sound file. It starts a little higher for taxable interest,
because the base thins that column on the survey half only. A column with too few
copied holders to judge is listed when its ratio is over the limit.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.us_runtime import acs_income_universe, puf_support
from microcosm.build.us_runtime.retirement_contributions import (
    US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.support_provenance import (
    PUF_TAX_DETAIL_SUPPORT_CHANNEL,
    has_support_role_metadata,
    support_gate_source_channel_series,
    support_role_series,
)
from microcosm.build.us_runtime.unit_placement import (
    TAX_UNIT_ROLE_COLUMN,
    TAX_UNIT_ROLES,
    tax_unit_role_rank,
)
from microcosm.frame import Frame


def _totals(
    amounts: np.ndarray, weights: np.ndarray, rows: np.ndarray, *, flag: bool = False
) -> dict[str, Any]:
    """Count records before weighting. A True flag counts people, never dollars."""

    values = amounts[rows]
    mass = weights[rows]
    held = values != 0
    dollars = values * mass
    return {
        "records": int(held.sum()),
        "weighted_holders": float(mass[held].sum()),
        "weighted_dollars": 0.0 if flag else float(dollars.sum()),
        "weighted_absolute_dollars": 0.0 if flag else float(np.abs(dollars).sum()),
    }


def _dependent_levels(
    amounts: np.ndarray,
    weights: np.ndarray,
    survey: np.ndarray,
    copies: np.ndarray,
    min_tax_file_rows: int,
) -> dict[str, Any]:
    def level(rows: np.ndarray) -> dict[str, Any]:
        totals = _totals(amounts, weights, rows)
        # Nonholders contribute to the denominator on their own half.
        mass = float(weights[rows].sum())
        return {
            **totals,
            "dependents": int(rows.sum()),
            "weighted_dependents": mass,
            "per_dependent": totals["weighted_absolute_dollars"] / mass
            if mass
            else None,
        }

    original = level(survey)
    copied = level(copies)
    denominator = original["per_dependent"]
    numerator = copied["per_dependent"]
    comparable = denominator is not None and numerator is not None
    return {
        "survey": original,
        "tax_file": copied,
        "ratio": numerator / denominator if comparable and denominator else None,
        "judged": comparable and copied["records"] >= min_tax_file_rows,
    }


def us_dependent_drawn_income_summary(
    frame: Frame, *, min_tax_file_rows: int
) -> dict[str, Any]:
    """Measure the three rules and report what they leave open."""

    person = frame.table("person")
    if not has_support_role_metadata(person, entity="person"):
        return {"judged": False, "reason": "no support roles on the person table"}
    roles = support_role_series(person, entity="person")
    tax_file = roles.eq(PUF_TAX_DETAIL_SUPPORT_CHANNEL).to_numpy(dtype=bool)
    if not tax_file.any() or tax_file.all():
        return {"judged": False, "reason": "only one support half on the person table"}

    unit_column = frame.schema.membership_column("tax_unit")
    for column in (TAX_UNIT_ROLE_COLUMN, "age", unit_column):
        if column not in person:
            raise ValueError(f"{column} is missing from the person table")
    ranks = tax_unit_role_rank(person[TAX_UNIT_ROLE_COLUMN])
    dependent = ranks == TAX_UNIT_ROLES.index("DEPENDENT")
    survey = dependent & ~tax_file
    copies = dependent & tax_file
    acs = (
        support_gate_source_channel_series(person, entity="person")
        .astype(str)
        .eq(acs_income_universe._ACS_SUPPORT_CHANNEL)
        .to_numpy(dtype=bool)
    )
    age = pd.to_numeric(person["age"], errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    try:
        weights = np.asarray(frame.resolve_weights("person").values, dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"person_weight is unavailable ({exc})") from exc
    for column, values in (("age", age), ("person_weight", weights)):
        invalid = int((~np.isfinite(values)).sum())
        if invalid:
            raise ValueError(f"{column} is missing or non-finite on {invalid} records")

    minimum_age = acs_income_universe.ACS_INCOME_UNIVERSE_MIN_AGE
    children = acs_income_universe.acs_people_under_income_age(
        person, boundary="dependent drawn income"
    ).to_numpy(dtype=bool)
    # A copied non-ACS unit can have a child as its filer. Count a unit once
    # even if several members hold amounts or its gains and losses cancel.
    units = person[unit_column]
    heads = ranks == TAX_UNIT_ROLES.index("HEAD")
    young_heads = tax_file & heads & (age < minimum_age) & ~children
    members = np.flatnonzero(tax_file & units.isin(units[young_heads]).to_numpy())
    has_income = np.zeros(len(members), dtype=bool)
    unit_income = {}

    filer_only = puf_support._PUF_TAX_DETAIL_FILER_ONLY_PERSON_OUTPUTS
    predicted_again = filer_only & set(US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS)
    survey_held = puf_support.PUF_TAX_DETAIL_SURVEY_HELD_PERSON_OUTPUTS
    census = set(acs_income_universe.ACS_INCOME_UNIVERSE_INPUTS)
    flags = set(acs_income_universe.ACS_INCOME_UNIVERSE_FLAG_INPUTS)
    amounts_to_report = survey_held.union(
        acs_income_universe.ACS_INCOME_UNIVERSE_AMOUNT_INPUTS
    )
    # The base writes some ACS income columns after this check. Without an ACS
    # child there is nobody to judge in them.
    required = filer_only | survey_held | (census if children.any() else set())
    filer_totals, levels, child_totals = {}, {}, {}
    contributions, survey_filer_only = {}, {}
    errors = []
    for column in sorted(filer_only | survey_held | census):
        if column not in person:
            if column in required:
                errors.append(f"{column} is missing from the person table")
            continue
        raw = person[column]
        amounts = pd.to_numeric(raw, errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        blanks = raw.isna().to_numpy()
        invalid = ~blanks & ~np.isfinite(amounts)
        if invalid.any():
            errors.append(
                f"{column} has invalid amounts on {int(invalid.sum())} records"
            )
            continue
        amounts = np.where(blanks, 0.0, amounts)
        flag = column in flags
        if column in filer_only:
            rows = copies & acs if column in predicted_again else copies
            filer_totals[column] = _totals(amounts, weights, rows, flag=flag)
            own = _totals(amounts, weights, survey, flag=flag)
            if own["records"] and column not in predicted_again:
                survey_filer_only[column] = own
        if column in predicted_again:
            contributions[column] = _dependent_levels(
                amounts, weights, survey & ~acs, copies & ~acs, min_tax_file_rows
            )
        if column in survey_held:
            levels[column] = _dependent_levels(
                amounts, weights, survey, copies, min_tax_file_rows
            )
        if column in census:
            rows = children & tax_file if flag else children
            child_totals[column] = {
                **_totals(amounts, weights, rows, flag=flag),
                "blanks": int(blanks[rows].sum()),
            }
        if column in amounts_to_report and members.size:
            held = amounts[members] != 0
            if held.any():
                has_income |= held
                holders = members[held]
                unit_income[column] = {
                    "units": int(units.iloc[holders].nunique()),
                    **_totals(amounts, weights, holders),
                }

    return {
        "judged": True,
        "errors": errors,
        "filer_only": filer_totals,
        "survey_held": levels,
        "acs_under_age": child_totals,
        "minimum_age": minimum_age,
        "predicted_contributions": contributions,
        "filer_only_on_survey_dependents": survey_filer_only,
        # Some amounts are components of others. Report dollars by column.
        "copied_child_headed_units": {
            "units": int(units.iloc[members[has_income]].nunique()),
            "columns": unit_income,
        },
    }


def _failure(column: str, detail: dict[str, Any], reason: str) -> str:
    count = detail["records"]
    return (
        f"{column} on {count} {'record' if count == 1 else 'records'}, "
        f"{detail['weighted_dollars']:.8g} weighted dollars "
        f"({detail['weighted_absolute_dollars']:.8g} absolute), "
        f"{detail['weighted_holders']:.8g} weighted holders. {reason} "
        "See microcosm#2105."
    )


def us_dependent_drawn_income_gate(
    frame: Frame, *, max_ratio: float, min_tax_file_rows: int
) -> GateResult:
    """Collect all violations so the national build can report them together."""

    try:
        summary = us_dependent_drawn_income_summary(
            frame, min_tax_file_rows=min_tax_file_rows
        )
    except ValueError as exc:
        summary = {"judged": False, "errors": [str(exc)]}
    failures = [
        f"{error}. Weighted dollars unavailable. See microcosm#2105."
        for error in summary.get("errors", ())
    ]
    for group, reason in (
        ("filer_only", "Tax-file dependents must hold zero or False."),
        (
            "acs_under_age",
            f"ACS children under {summary.get('minimum_age')} must hold zero or False.",
        ),
    ):
        for column, detail in summary.get(group, {}).items():
            if detail["records"]:
                failures.append(_failure(column, detail, reason))
    too_few_to_judge = []
    for column, detail in summary.get("survey_held", {}).items():
        ratio = detail["ratio"]
        over = ratio is None or ratio > max_ratio
        if over and not detail["judged"] and detail["tax_file"]["records"]:
            too_few_to_judge.append(column)
        if detail["judged"] and over:
            comparison = "zero survey level" if ratio is None else f"ratio {ratio:.8g}"
            failures.append(
                _failure(
                    column,
                    detail["tax_file"],
                    f"Absolute dollars per dependent on tax-file copies "
                    f"{detail['tax_file']['per_dependent']:.8g}, on survey records "
                    f"{detail['survey']['per_dependent']:.8g}, {comparison} "
                    f"(limit {max_ratio:g}).",
                )
            )
    return GateResult(
        name="dependent_drawn_income",
        passed=not failures,
        failures=tuple(failures),
        details={
            **summary,
            "over_limit_with_too_few_holders": too_few_to_judge,
            "max_ratio": max_ratio,
            "min_tax_file_rows": min_tax_file_rows,
        },
    )
