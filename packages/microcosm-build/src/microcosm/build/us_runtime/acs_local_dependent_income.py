"""Use each ACS dependent's own income answers after the last local tax draw.

INTP and RETP give totals. The draws supply only the split among tax items.
OIP also includes benefits and child support, so it gives only an upper bound.
The staging builder supplies the ACS mask to the gate after pooling.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.us_runtime.acs_local_income import (
    ACS_LOCAL_ALIGNED_RETIREMENT_DONOR_COMPONENTS,
    ACS_LOCAL_OTHER_INCOME_SOURCE,
    ACS_LOCAL_RETIREMENT_SOURCE,
)
from microcosm.build.us_runtime.acs_local_tax_scale_predictors import (
    ACS_LOCAL_TAX_SCALE_INVESTMENT_SOURCE,
)
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_transfer import (
    ACS_INCOME_UNIVERSE_MIN_AGE,
    acs_tax_unit_head_or_spouse,
)
from microcosm.frame import (
    US_SCHEMA,
    Frame,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)

# Below the income age, clear drawn amounts and business flags for every
# ACS child. Social Security and SSI can be paid to children.
ACS_INCOME_UNIVERSE_AMOUNT_INPUTS: tuple[str, ...] = (
    # Wages and self-employment, the owner's business and farm included.
    "employment_income_before_lsr",
    "self_employment_income_before_lsr",
    "self_employment_income_last_year",
    "sstb_self_employment_income_before_lsr",
    "farm_income",
    "farm_operations_income",
    "partnership_income",
    "partnership_self_employment_net_earnings",
    # Interest, dividends, net rent, royalties, estates and trusts.
    "taxable_interest_income",
    "tax_exempt_interest_income",
    "qualified_dividend_income",
    "non_qualified_dividend_income",
    "rental_income",
    "farm_rent_income",
    "estate_income",
    # Retirement, survivor and disability pensions, account withdrawals too.
    "taxable_private_pension_income",
    "tax_exempt_private_pension_income",
    "taxable_public_pension_income",
    "tax_exempt_public_pension_income",
    "taxable_federal_pension_income",
    "taxable_ira_distributions",
    "tax_exempt_ira_distributions",
    "taxable_401k_distributions",
    "taxable_403b_distributions",
    "taxable_sep_distributions",
    "keogh_distributions",
    "disability_benefits",
    # All other income. Educational assistance is a CPS income item (ED_VAL).
    "unemployment_compensation",
    "workers_compensation",
    "strike_benefits",
    "veterans_benefits",
    "alimony_income",
    "child_support_received",
    "educational_assistance",
    "miscellaneous_income",
    # Income a tax return counts and the ACS leaves out.
    "short_term_capital_gains",
    "long_term_capital_gains_before_response",
    "long_term_capital_gains_on_collectibles",
    "non_sch_d_capital_gains",
    "schedule_d_capital_gain_distributions",
    "investment_income_elected_form_4952",
    "salt_refund_income",
    "s_corp_income",
    "passive_partnership_s_corp_income",
    "qualified_bdc_income",
    "qualified_reit_and_ptp_income",
    # A business's wages and property, which cap the deduction on its income.
    "w2_wages_from_qualified_business",
    "sstb_w2_wages_from_qualified_business",
    "unadjusted_basis_qualified_property",
    "sstb_unadjusted_basis_qualified_property",
)
ACS_INCOME_UNIVERSE_FLAG_INPUTS: tuple[str, ...] = (
    "estate_income_would_be_qualified",
    "farm_operations_income_would_be_qualified",
    "farm_rent_income_would_be_qualified",
    "partnership_s_corp_income_would_be_qualified",
    "rental_income_would_be_qualified",
    "self_employment_income_would_be_qualified",
    "sstb_self_employment_income_would_be_qualified",
    "business_is_sstb",
)
ACS_INCOME_UNIVERSE_INPUTS: tuple[str, ...] = (
    *ACS_INCOME_UNIVERSE_AMOUNT_INPUTS,
    *ACS_INCOME_UNIVERSE_FLAG_INPUTS,
)

ACS_LOCAL_DEPENDENT_INCOME_KEY = "acs_local_dependent_income"
#: The rule a receipt was written under. The first version turned a child's blank
#: answers into zeros, which moved the child to another group in the weeks draw.
ACS_LOCAL_DEPENDENT_INCOME_METHOD = "own_answers_children_keep_blanks_v2"
_GATE_NAME = f"{ACS_LOCAL_DEPENDENT_INCOME_KEY}_signal"
_PUBLIC = "taxable_public_pension_income"
_FEDERAL = "taxable_federal_pension_income"
_RENT = "rental_income"
_FALLBACKS = {
    "investment": "taxable_interest_income",
    "retirement": "taxable_private_pension_income",
}
_ANSWER_GROUPS = {
    "investment": (
        _FALLBACKS["investment"],
        "tax_exempt_interest_income",
        "qualified_dividend_income",
        "non_qualified_dividend_income",
        _RENT,
        "farm_rent_income",
        "estate_income",
    ),
    "retirement": ACS_LOCAL_ALIGNED_RETIREMENT_DONOR_COMPONENTS,
    "other": ("alimony_income", "miscellaneous_income"),
}
_COVERED_BY_SEMP = (
    "partnership_income",
    "farm_income",
    "farm_operations_income",
    "partnership_self_employment_net_earnings",
    "sstb_self_employment_income_before_lsr",
)
_NOT_ASKED = (
    "short_term_capital_gains",
    "long_term_capital_gains_before_response",
    "long_term_capital_gains_on_collectibles",
    "non_sch_d_capital_gains",
    "schedule_d_capital_gain_distributions",
    "investment_income_elected_form_4952",
    "salt_refund_income",
    "s_corp_income",
    "passive_partnership_s_corp_income",
    "qualified_bdc_income",
    "qualified_reit_and_ptp_income",
    "w2_wages_from_qualified_business",
    "sstb_w2_wages_from_qualified_business",
    "unadjusted_basis_qualified_property",
    "sstb_unadjusted_basis_qualified_property",
)
_PRESERVED = (
    "employment_income_before_lsr",
    "self_employment_income_before_lsr",
    "self_employment_income_last_year",
    "unemployment_compensation",
    "workers_compensation",
    "strike_benefits",
    "veterans_benefits",
    "child_support_received",
    "educational_assistance",
)
_ZERO_GROUPS = {
    "covered_by_semp": _COVERED_BY_SEMP,
    "not_asked": _NOT_ASKED,
    "flags": ACS_INCOME_UNIVERSE_FLAG_INPUTS,
}
# Federal is a subset of public. Never include it in the retirement sum.
ACS_LOCAL_DEPENDENT_INCOME_COLUMNS = (
    *(column for group in _ANSWER_GROUPS.values() for column in group),
    _FEDERAL,
    *(column for group in _ZERO_GROUPS.values() for column in group),
)


def _numbers(person: pd.DataFrame, column: str, rows: np.ndarray) -> np.ndarray:
    values = pd.to_numeric(person[column].iloc[rows], errors="coerce")
    return values.to_numpy(dtype=np.float64, na_value=np.nan)


def _unreadable_incomes(person: pd.DataFrame, rows: np.ndarray) -> list[str]:
    """Name each income column holding a value that is there but isn't a number.

    ``_numbers`` reads such a value as blank, and a blank passes for a child.
    """
    problems = []
    for column in ACS_INCOME_UNIVERSE_INPUTS:
        if column not in person or pd.api.types.is_numeric_dtype(person[column]):
            continue
        values = person[column].iloc[rows]
        unread = values.notna().to_numpy() & np.isnan(_numbers(person, column, rows))
        if unread.any():
            problems.append(
                f"{int(unread.sum())} ACS {column} value(s) aren't numbers."
            )
    return problems


def _required(person: pd.DataFrame, column: str, rows: np.ndarray) -> np.ndarray:
    if not len(rows):
        return np.empty(0, dtype=np.float64)
    if column not in person:
        raise ValueError(f"{len(rows)} ACS people missing {column}.")
    numbers = _numbers(person, column, rows)
    missing = ~np.isfinite(numbers)
    if missing.any():
        raise ValueError(
            f"{int(missing.sum())} ACS people with blank or invalid {column}."
        )
    return numbers


def _population(
    person: pd.DataFrame, rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return positional indexes so only the chosen spine's cells are read."""
    role = "tax_unit_role_input"
    if role not in person:
        raise ValueError(f"{len(rows)} ACS people missing {role}.")
    roles = person[role].iloc[rows]
    filer, malformed = acs_tax_unit_head_or_spouse(
        roles, person["person_tax_unit_id"].iloc[rows]
    )
    malformed |= roles.isna().to_numpy()
    if malformed.any():
        raise ValueError(
            f"{int(malformed.sum())} ACS people with missing or malformed {role}."
        )
    age = _required(person, "age", rows)
    young = age < ACS_INCOME_UNIVERSE_MIN_AGE
    dep = ~young & ~filer
    return rows[young], rows[dep], rows[~young & filer], age[dep]


def _answers(person: pd.DataFrame, dep: np.ndarray) -> dict[str, np.ndarray]:
    investment = _required(person, ACS_LOCAL_TAX_SCALE_INVESTMENT_SOURCE, dep)
    retirement = _required(person, ACS_LOCAL_RETIREMENT_SOURCE, dep)
    negative = retirement < 0
    if negative.any():
        raise ValueError(
            f"{int(negative.sum())} ACS dependents with negative retirement answers."
        )
    other = _required(person, ACS_LOCAL_OTHER_INCOME_SOURCE, dep)
    adjustment = _required(person, "ADJINC", dep)
    if (adjustment <= 0).any():
        raise ValueError(
            f"{int((adjustment <= 0).sum())} ACS dependents with nonpositive ADJINC."
        )
    return {
        "investment": investment,
        "retirement": retirement,
        "other": other * adjustment / 1_000_000,
    }


def _present(person: pd.DataFrame, skipped: list[str]) -> dict[str, list[str]]:
    """Require a place to put each answer even on a reduced transfer plan."""
    groups = {}
    for name, group in {
        **_ANSWER_GROUPS,
        **_ZERO_GROUPS,
        "preserved": _PRESERVED,
    }.items():
        columns = [c for c in group if c in person and c not in skipped]
        if not columns and name in _ANSWER_GROUPS:
            raise ValueError(f"ACS dependent income has no {name} columns.")
        groups[name] = columns
    return groups


def _digest(person: pd.DataFrame, rows: np.ndarray) -> str:
    """Hash the untouched people one column at a time, in universe order."""
    digest = hashlib.sha256()
    for column in ACS_INCOME_UNIVERSE_INPUTS:
        if column in person:
            digest.update(column.encode() + b"\0")
            digest.update(_numbers(person, column, rows).astype("<f8", copy=False))
    return digest.hexdigest()


def _totals(
    weights: np.ndarray, mask: np.ndarray, amounts: np.ndarray | None = None
) -> dict[str, int | float]:
    totals = {"people": int(mask.sum()), "weighted_people": float(weights[mask].sum())}
    if amounts is not None:
        dollars = amounts[mask]
        totals.update(
            dollars=float(dollars.sum()),
            weighted_dollars=float((dollars * weights[mask]).sum()),
        )
    return totals


def _distribution(
    values: np.ndarray, weights: np.ndarray, flags: bool
) -> dict[str, Any]:
    """Count a holder of both gains and losses on both sides, before netting."""
    if flags:
        return _totals(weights, (values != 0).any(axis=1))
    gains = np.maximum(values, 0).sum(axis=1)
    losses = np.minimum(values, 0).sum(axis=1)
    return {
        "positive": _totals(weights, gains > 0, gains),
        "negative": _totals(weights, losses < 0, losses),
    }


def _movement(
    before: np.ndarray,
    after: np.ndarray,
    weights: np.ndarray,
    *,
    flags: bool = False,
    answer: np.ndarray | None = None,
    fallback: np.ndarray | None = None,
) -> dict[str, Any]:
    result = {
        "before": _distribution(before, weights, flags),
        "after": _distribution(after, weights, flags),
    }
    if answer is not None:
        # Compare positive parts so a drawn loss cannot hide excess interest.
        # The difference also apportions the correction across the columns.
        gap = np.maximum(before, 0).sum(axis=1) - np.maximum(after, 0).sum(axis=1)
        result.update(
            above_answer=_totals(weights, gap > 0, gap),
            raised_to_answer=_totals(weights, gap < 0, -gap),
            negative_answers=_totals(weights, answer < 0, answer),
        )
        if fallback is not None:
            result["fallback"] = _totals(weights, fallback, answer)
    return result


def _reconcile(
    name: str, columns: list[str], draws: np.ndarray, answer: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the split, its scale (also for federal), and fallback rows."""
    positive = np.maximum(draws, 0)
    total = positive.sum(axis=1)
    target = np.maximum(answer, 0)
    if name == "other":
        target = np.minimum(target, total)
    # Leave an already scaled split bit-for-bit intact on a second pass.
    scale = (total > 0).astype(np.float64)
    rescale = (total > 0) & ~np.isclose(total, target, rtol=1e-14, atol=0)
    scale[rescale] = target[rescale] / total[rescale]
    positive *= scale[:, None]
    fallback = (total == 0) & (target > 0)
    if fallback.any():
        # A reduced plan may omit the conventional fallback column.
        preferred = _FALLBACKS[name]
        position = columns.index(preferred) if preferred in columns else 0
        positive[fallback, position] = target[fallback]
    if name == "investment" and (answer < 0).any():
        rent = _RENT if _RENT in columns else "farm_rent_income"
        if rent not in columns:
            raise ValueError(
                f"Missing rent column for {int((answer < 0).sum())} negative ACS investment answer(s)."
            )
        positive[answer < 0, columns.index(rent)] = answer[answer < 0]
    return positive, scale, fallback


def _write(
    person: pd.DataFrame, column: str, rows: np.ndarray, values: np.ndarray | float
) -> None:
    if not len(rows):
        return
    dtype = person[column].dtype
    if column in ACS_INCOME_UNIVERSE_FLAG_INPUTS:
        values = (
            0
            if pd.api.types.is_numeric_dtype(dtype)
            and not pd.api.types.is_bool_dtype(dtype)
            else False
        )
    elif isinstance(values, np.ndarray) and (
        (pd.api.types.is_integer_dtype(dtype) and (values != np.trunc(values)).any())
        or (pd.api.types.is_float_dtype(dtype) and dtype.itemsize < 8)
    ):
        # Keep enough precision for fractional dollars in a scaled split.
        person[column] = person[column].astype(np.float64)
    person.iloc[rows, person.columns.get_loc(column)] = values


def _group_by_age(
    name: str,
    before: np.ndarray,
    after: np.ndarray,
    weights: np.ndarray,
    age: np.ndarray,
    answer: np.ndarray | None,
    fallback: np.ndarray,
) -> dict[str, Any]:
    result = {}
    for band, rows in (
        ("15_to_17", age < 18),
        ("18_to_24", (age >= 18) & (age < 25)),
        ("25_plus", age >= 25),
    ):
        result[band] = _movement(
            before[rows],
            after[rows],
            weights[rows],
            flags=name == "flags",
            answer=answer[rows] if answer is not None else None,
            fallback=fallback[rows],
        )
    return result


@fragmentation_warnings_silenced()
def with_acs_local_dependent_income(frame: Frame) -> tuple[Frame, dict[str, Any]]:
    """Apply the rule on ACS rows and report totals with and without design weights."""
    if frame.schema != US_SCHEMA:
        raise ValueError("ACS dependent income requires the US schema.")
    source = frame.table("person")
    everyone = np.arange(len(source))
    if unreadable := _unreadable_incomes(source, everyone):
        raise ValueError(" ".join(unreadable))
    young, dep, filers, age = _population(source, everyone)
    answers = _answers(source, dep)
    skipped = [c for c in ACS_INCOME_UNIVERSE_INPUTS if c not in source]
    groups = _present(source, skipped)
    weights = np.asarray(frame.resolve_weights("person").values, dtype=np.float64)
    before_hash = _digest(source, filers)
    person = copy_for_pandas_writes(source)
    # Clear only cells that hold an amount. A native blank below the income age
    # stays blank: the weeks pass groups its fits by which predictors are
    # filled in. Count each person with a draw just once.
    cleared = np.zeros(len(young), dtype=bool)
    under_age = {}
    for column in ACS_INCOME_UNIVERSE_INPUTS:
        if column in skipped:
            continue
        values = _numbers(source, column, young)
        held = np.isfinite(values) & (values != 0)
        if held.any():
            cleared |= held
            under_age[column] = _distribution(
                np.nan_to_num(values[:, None]),
                weights[young],
                column in ACS_INCOME_UNIVERSE_FLAG_INPUTS,
            )
            _write(person, column, young[held], 0.0)

    by_column = {}
    by_group = {}
    w = weights[dep]
    for name, columns in groups.items():
        if not columns:
            continue
        before = np.column_stack([_numbers(source, c, dep) for c in columns])
        # On a shorter route a blank cell can mean no draw. Include it in
        # the writes even if the intended value is zero.
        missing = np.isnan(before).any(axis=0)
        np.nan_to_num(before, copy=False)
        answer = answers.get(name)
        fallback = np.zeros(len(dep), dtype=bool)
        if answer is not None:
            after, scale, fallback = _reconcile(name, columns, before, answer)
            if name == "retirement" and _FEDERAL in source:
                federal = np.nan_to_num(_numbers(source, _FEDERAL, dep))
                public = after[:, columns.index(_PUBLIC)] if _PUBLIC in columns else 0.0
                part = np.minimum(np.maximum(federal, 0) * scale, public)
                _write(person, _FEDERAL, dep, part)
                by_column[_FEDERAL] = _movement(
                    federal[:, None], part[:, None], w, answer=part
                )
        elif name == "preserved":
            after = before
        else:
            after = np.zeros_like(before)
        by_group[name] = _group_by_age(name, before, after, w, age, answer, fallback)
        for i, column in enumerate(columns):
            if name != "preserved" and (
                missing[i] or not np.array_equal(before[:, i], after[:, i])
            ):
                _write(person, column, dep, after[:, i])
            by_column[column] = _movement(
                before[:, i : i + 1],
                after[:, i : i + 1],
                w,
                flags=name == "flags",
                answer=after[:, i] if answer is not None else None,
                fallback=fallback & (after[:, i] > 0),
            )
    receipt = {
        "method": ACS_LOCAL_DEPENDENT_INCOME_METHOD,
        "spine": ACS_2024_1YR_SPINE,
        "source_columns": [
            "age",
            "tax_unit_role_input",
            ACS_LOCAL_TAX_SCALE_INVESTMENT_SOURCE,
            ACS_LOCAL_RETIREMENT_SOURCE,
            ACS_LOCAL_OTHER_INCOME_SOURCE,
            "ADJINC",
        ],
        "rule": (
            "Split INTP and RETP in proportion to positive draws. Cap alimony "
            "and miscellaneous income at OIP * ADJINC / 1,000,000. Count "
            "federal pension only within public pension."
        ),
        "acs_persons": len(source),
        "dependents_15_plus": len(dep),
        "skipped_columns": skipped,
        "under_15_cleared": _totals(weights[young], cleared),
        "under_15_before_clearing": under_age,
        "columns": by_column,
        "groups_by_age": by_group,
        "untouched_people": len(filers),
        "untouched_before_sha256": before_hash,
        "untouched_after_sha256": _digest(person, filers),
    }
    return frame.replace_tables(person=person), receipt


def _receipt_failures(receipt: object) -> list[str]:
    """What stops a receipt from showing that the current rule ran."""
    if not isinstance(receipt, Mapping):
        return ["Missing dependent income receipt."]
    failures = []
    if receipt.get("method") != ACS_LOCAL_DEPENDENT_INCOME_METHOD:
        failures.append(
            f"The receipt's method isn't {ACS_LOCAL_DEPENDENT_INCOME_METHOD}."
        )
    count = receipt.get("dependents_15_plus")
    if type(count) is not int or count < 0:
        failures.append("The receipt has no count of dependents aged 15 and over.")
    digest = receipt.get("untouched_before_sha256")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or digest != receipt.get("untouched_after_sha256")
    ):
        failures.append("Untouched people's income SHA-256s are missing or differ.")
    return failures


def acs_local_dependent_income_record_failures(summary: Mapping[str, Any]) -> list[str]:
    """What stops a staging summary from showing that the step ran and passed."""
    failures = _receipt_failures(summary.get(ACS_LOCAL_DEPENDENT_INCOME_KEY))
    gate = summary.get(f"{ACS_LOCAL_DEPENDENT_INCOME_KEY}_gate")
    if (
        not isinstance(gate, Mapping)
        or gate.get("name") != _GATE_NAME
        or gate.get("passed") is not True
        or gate.get("failures") != []
    ):
        failures.append("The summary has no passing dependent income gate.")
    return failures


def acs_local_dependent_income_signal_gate(
    frame: Frame, *, acs_rows: np.ndarray, receipt: Mapping[str, Any] | None
) -> GateResult:
    """Check the finished staging's ACS rows independently of receipt totals.

    The answers and zeros are read from ``frame``. For everyone else it can only
    compare the two SHA-256s the step recorded, so it doesn't see a change a
    later step makes to a filer's income.
    """
    person = frame.table("person")
    selected = np.asarray(acs_rows, dtype=bool)
    if selected.shape != (len(person),):
        raise ValueError("acs_rows must be a mask aligned to the person table.")
    failures = _receipt_failures(receipt)
    details: dict[str, Any] = {}
    if not isinstance(receipt, Mapping):
        return GateResult(name=_GATE_NAME, passed=False, failures=tuple(failures))
    rows = np.flatnonzero(selected)
    failures.extend(_unreadable_incomes(person, rows))
    try:
        young, dep, filers, _ = _population(person, rows)
        answers = _answers(person, dep)
        # A donor-only column can appear as all blanks on ACS rows at pooling.
        skipped = receipt.get("skipped_columns", [])
        groups = _present(person, skipped)
    except ValueError as exc:
        failures.append(str(exc))
        return GateResult(name=_GATE_NAME, passed=False, failures=tuple(failures))

    details["dependents_15_plus"] = len(dep)
    for name, answer in answers.items():
        total = np.zeros(len(dep))
        bad = np.zeros(len(dep), dtype=bool)
        holders = np.zeros(len(filers), dtype=bool)
        for column in groups[name]:
            values = _numbers(person, column, dep)
            total += values
            bad |= ~np.isfinite(values)
            if name == "investment":
                rent = _RENT if _RENT in groups[name] else "farm_rent_income"
                bad |= (answer < 0) & (values != 0) & (column != rent)
                bad |= (answer >= 0) & (values < 0)
            else:
                bad |= values < 0
            draw = _numbers(person, column, filers)
            holders |= np.isfinite(draw) & (draw != 0)
        if name == "other":
            bad |= total - np.maximum(answer, 0) > 0.005
        else:
            bad |= np.abs(total - answer) > 0.005
        details[name] = {
            "mismatches": int(bad.sum()),
            "filers_with_income": int(holders.sum()),
        }
        if bad.any():
            failures.append(
                f"{int(bad.sum())} ACS dependents violate the {name} answer."
            )
        if not holders.any():
            failures.append(f"No ACS filer retains {name} income.")

    if _FEDERAL in person and _FEDERAL not in skipped:
        federal = _numbers(person, _FEDERAL, dep)
        public = (
            _numbers(person, _PUBLIC, dep) if _PUBLIC in groups["retirement"] else 0.0
        )
        bad = ~np.isfinite(federal) | (federal < 0) | (federal > public)
        if bad.any():
            failures.append(
                f"{int(bad.sum())} ACS federal pensions outside public pension."
            )

    for column in ACS_INCOME_UNIVERSE_INPUTS:
        if column in skipped:
            if column in person and person[column].iloc[rows].notna().any():
                failures.append(f"Skipped {column} has ACS values.")
            continue
        if column not in person:
            failures.append(f"Missing ACS income column {column}.")
            continue
        if (np.nan_to_num(_numbers(person, column, young)) != 0).any():
            failures.append(f"ACS under-15 {column} is not zero.")
    for name in _ZERO_GROUPS:
        for column in groups[name]:
            if (_numbers(person, column, dep) != 0).any():
                failures.append(f"ACS dependent {column} is not zero.")
    return GateResult(
        name=_GATE_NAME, passed=not failures, failures=tuple(failures), details=details
    )
