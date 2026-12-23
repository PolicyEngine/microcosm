"""Return-level expenses only a tax unit's filers can carry, and their gate.

A PUF record is one tax return. The expenses, deductions and adjustments on it
were paid by the filer or, on a joint return, by the filer and spouse. A
dependent's own payments would appear on the dependent's own return, not in
this record. The archived policyengine-us-data PUF person builder followed the
same rule: ``add_dependent`` in ``policyengine_us_data/datasets/puf/puf.py``
wrote zero for every person-level PUF amount on the dependents it created.

The PUF tax-detail QRF predicts these amounts as tax-unit totals and
distributes them over the recipient tax unit's people.
:data:`US_FILER_ONLY_PERSON_INPUTS` names the person inputs that must land on
the unit's head or spouse. The allocator in ``puf_support`` restricts these
inputs to filers, and :func:`check_filer_only_dependent_carriers` refuses a
frame in which a ``DEPENDENT`` carries one. A carrier is allowed only when a
source observes the dependent's own payment and that source is entered in
:data:`US_FILER_ONLY_DEPENDENT_SOURCE_SUPPORT`.

Before this register, an empty allocation basis sent the whole tax-unit total
to the unit's first person row. CPS person order can put a child, or a CPS
reference person whom another member claims, before the head.
``populace-us-2024-spm-20260909`` placed home mortgage interest on a dependent
in 141 tax units and real estate taxes in 150.

This module is engine-free and imports no build tool, so the PUF allocator,
the release-gate preflight and the release tool can all share it.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.spm_composition import CheckResult
from microcosm.frame import Frame

__all__ = [
    "FILER_ONLY_DEPENDENT_CARRIERS_CHECK",
    "TAX_UNIT_ROLE_COLUMN",
    "TAX_UNIT_ROLES",
    "US_FILER_ONLY_DEPENDENT_SOURCE_SUPPORT",
    "US_FILER_ONLY_PERSON_INPUTS",
    "check_filer_only_dependent_carriers",
    "decoded_tax_unit_roles",
    "filer_only_dependent_carrier_rows",
]

TAX_UNIT_ROLE_COLUMN = "tax_unit_role_input"
TAX_UNIT_ROLES = ("HEAD", "SPOUSE", "DEPENDENT")
FILER_ONLY_DEPENDENT_CARRIERS_CHECK = "filer_only_dependent_carriers"

#: Person inputs that record what the filer, or a joint filer's spouse, paid
#: or received on the return. Each value is the reason a dependent cannot
#: carry the input. Income leaves are not listed: a dependent can have
#: income of their own. Retirement contributions are not listed either:
#: ``retirement_contributions`` measures them per person from ASEC
#: ``RETCB_VAL`` and the person's own earnings.
US_FILER_ONLY_PERSON_INPUTS: Mapping[str, str] = MappingProxyType(
    {
        "home_mortgage_interest": (
            "Schedule A home mortgage interest. IRS Pub. 936 allows it only to "
            "the taxpayer who is legally obligated on the debt and pays it."
        ),
        "real_estate_taxes": (
            "Schedule A state and local real estate taxes: those imposed on "
            "and paid by the filer."
        ),
        "charitable_cash_donations": "Schedule A gifts to charity by the filer.",
        "charitable_non_cash_donations": (
            "Schedule A noncash gifts to charity by the filer."
        ),
        "investment_interest_expense": (
            "Form 4952 investment interest the filer paid."
        ),
        "investment_income_elected_form_4952": (
            "The filer's Form 4952 election to treat qualified dividends and "
            "net capital gain as investment income."
        ),
        "student_loan_interest": (
            "IRC 221(c) denies the deduction to anyone another taxpayer may "
            "claim as a dependent."
        ),
        "alimony_expense": "Alimony the filer paid (Schedule 1 adjustment).",
        "salt_refund_income": (
            "A refund of state or local income tax the filer deducted on an "
            "earlier return."
        ),
        "educator_expense": (
            "The Schedule 1 adjustment for an eligible educator who is the "
            "filer or, on a joint return, the spouse."
        ),
        "casualty_loss": "Schedule A (Form 4684) casualty loss of the filer.",
        "unreimbursed_business_employee_expenses": (
            "The filer's own unreimbursed employee business expenses."
        ),
    }
)

#: Reviewed sources that observe a dependent's own payment of a filer-only
#: input, keyed by input. A DEPENDENT may carry an input only when it is
#: entered here with its source. No source in the US pipeline does so today.
#: PUF amounts belong to the return's filers, and no other source in the
#: pipeline produces these inputs for a dependent.
US_FILER_ONLY_DEPENDENT_SOURCE_SUPPORT: Mapping[str, str] = MappingProxyType({})


def decoded_tax_unit_roles(values: Any, *, context: str) -> np.ndarray:
    """Return upper-case ``HEAD``/``SPOUSE``/``DEPENDENT`` roles as objects.

    The role is stored as bytes in some H5 round trips and as text in frames.
    A missing or unrecognized role cannot be placed or graded, so it fails
    closed.
    """

    decoded = pd.Series(values, dtype="object").map(
        lambda value: (
            value.decode()
            if isinstance(value, (bytes, bytearray, np.bytes_))
            else value
        )
    )
    missing = decoded.isna()
    if missing.any():
        raise ValueError(
            f"{context} found {int(missing.sum())} person(s) without a "
            f"{TAX_UNIT_ROLE_COLUMN}."
        )
    roles = decoded.astype(str).str.upper()
    unknown = ~roles.isin(TAX_UNIT_ROLES)
    if unknown.any():
        raise ValueError(
            f"{context} found unrecognized {TAX_UNIT_ROLE_COLUMN} value(s) "
            f"{sorted(roles[unknown].unique().tolist())}; expected one of "
            f"{list(TAX_UNIT_ROLES)}."
        )
    return roles.to_numpy(dtype=object)


def filer_only_dependent_carrier_rows(
    person: pd.DataFrame,
    *,
    weights: np.ndarray | None = None,
    columns: Mapping[str, str] = US_FILER_ONLY_PERSON_INPUTS,
    source_support: Mapping[str, str] = US_FILER_ONLY_DEPENDENT_SOURCE_SUPPORT,
) -> tuple[dict[str, Any], ...]:
    """Count each filer-only input's nonzero values on ``DEPENDENT`` rows.

    Only inputs present in ``person`` are graded. A missing value is absence,
    not a carrier. ``weights`` are person weights aligned with ``person`` rows.
    When they are given, each row also reports weighted carriers and weighted
    dollars.
    """

    present = [column for column in columns if column in person.columns]
    if not present:
        return ()
    if TAX_UNIT_ROLE_COLUMN not in person.columns:
        raise ValueError(
            "The filer-only dependent-carrier check needs person."
            f"{TAX_UNIT_ROLE_COLUMN} to grade {present}."
        )
    roles = decoded_tax_unit_roles(
        person[TAX_UNIT_ROLE_COLUMN].to_numpy(),
        context="The filer-only dependent-carrier check",
    )
    dependent = roles == "DEPENDENT"
    filer = ~dependent
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (len(person),):
            raise ValueError(
                "Filer-only dependent-carrier weights must align with person "
                f"rows; got {weights.shape} for {len(person)} rows."
            )
    tax_unit_id = (
        person["person_tax_unit_id"].to_numpy()
        if "person_tax_unit_id" in person.columns
        else None
    )
    person_id = (
        person["person_id"].to_numpy() if "person_id" in person.columns else None
    )
    rows: list[dict[str, Any]] = []
    for column in present:
        values = pd.to_numeric(person[column], errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        nonzero = np.isfinite(values) & (values != 0.0)
        carriers = dependent & nonzero
        row: dict[str, Any] = {
            "input": column,
            "dependent_carriers": int(carriers.sum()),
            "filer_carriers": int((filer & nonzero).sum()),
            "source_supported": column in source_support,
        }
        if tax_unit_id is not None:
            carrier_units = pd.unique(tax_unit_id[carriers])
            filer_units = pd.unique(tax_unit_id[filer & nonzero])
            row["tax_units_with_dependent_carrier"] = int(len(carrier_units))
            row["tax_units_carried_only_by_dependents"] = int(
                (~pd.Index(carrier_units).isin(filer_units)).sum()
            )
        if weights is not None:
            row["dependent_carriers_weighted"] = float(weights[carriers].sum())
            row["dependent_amount_weighted"] = float(
                (values[carriers] * weights[carriers]).sum()
            )
            row["total_amount_weighted"] = float(
                (values[nonzero] * weights[nonzero]).sum()
            )
        if person_id is not None:
            row["example_person_ids"] = person_id[carriers][:5].tolist()
        rows.append(row)
    return tuple(rows)


def _person_weights(frame: Frame) -> np.ndarray | None:
    try:
        return np.asarray(frame.resolve_weights("person").values, dtype=np.float64)
    except ValueError:
        return None


def check_filer_only_dependent_carriers(
    frame: Frame,
    *,
    scope: str = "frame",
    source_support: Mapping[str, str] = US_FILER_ONLY_DEPENDENT_SOURCE_SUPPORT,
) -> CheckResult:
    """Refuse a frame whose ``DEPENDENT`` rows carry a filer-only input.

    PASS when no dependent carries any filer-only input that ``frame`` stores,
    or when every input a dependent does carry has a reviewed entry in
    ``source_support``. FAIL names every other input with its dependent count
    and example ``person_id`` values. A frame without a person table stores
    no filer-only input and passes. A frame with filer-only inputs and no
    readable ``tax_unit_role_input`` raises ``ValueError``. The caller decides
    whether that blocks the release (the release tool's batch) or is reported
    as SKIPPED (the static preflight).
    """

    person = frame.table("person") if "person" in frame.entities else pd.DataFrame()
    unknown_support = sorted(set(source_support) - set(US_FILER_ONLY_PERSON_INPUTS))
    if unknown_support:
        raise ValueError(
            "Filer-only source-support entries must name filer-only inputs; "
            f"got {unknown_support}."
        )
    rows = filer_only_dependent_carrier_rows(
        person,
        weights=_person_weights(frame) if len(person) else None,
        source_support=source_support,
    )
    details: dict[str, Any] = {
        "graded_scope": scope,
        "graded_inputs": [row["input"] for row in rows],
        "absent_inputs": sorted(
            column
            for column in US_FILER_ONLY_PERSON_INPUTS
            if column not in person.columns
        ),
        "source_supported_inputs": sorted(source_support),
    }
    offending = [
        row
        for row in rows
        if row["dependent_carriers"] > 0 and not row["source_supported"]
    ]
    if not offending:
        return CheckResult(
            name=FILER_ONLY_DEPENDENT_CARRIERS_CHECK,
            status="PASS",
            summary=(
                f"no DEPENDENT in the {scope} carries any of the "
                f"{len(rows)} filer-only inputs it stores without a reviewed "
                "source"
            ),
            rows=rows,
            details=details,
        )
    failures = tuple(
        f"{row['dependent_carriers']} DEPENDENT person(s) carry "
        f"{row['input']} in the {scope} "
        + (
            f"({row['tax_units_carried_only_by_dependents']} tax unit(s) where "
            "no filer carries it)"
            if "tax_units_carried_only_by_dependents" in row
            else ""
        )
        + (
            f"; examples person_id {row['example_person_ids']}"
            if row.get("example_person_ids")
            else ""
        )
        + f". {US_FILER_ONLY_PERSON_INPUTS[row['input']]}"
        for row in offending
    )
    return CheckResult(
        name=FILER_ONLY_DEPENDENT_CARRIERS_CHECK,
        status="FAIL",
        summary=(
            f"{sum(row['dependent_carriers'] for row in offending):,} "
            f"DEPENDENT carrier(s) of {len(offending)} filer-only input(s) in "
            f"the {scope}"
        ),
        failures=(
            *failures,
            "Place these amounts on the tax unit's head or spouse, or enter "
            "a source that observes the dependent's own payment in "
            "US_FILER_ONLY_DEPENDENT_SOURCE_SUPPORT.",
        ),
        rows=rows,
        details=details,
    )
