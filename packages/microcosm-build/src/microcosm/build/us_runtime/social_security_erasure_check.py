"""Check a US frame for the microcosm#1178 Social Security erasure.

Before microcosm#1186 (merged 980282520), the PUF-support finalizer could
replace CPS-reported Social Security with the PUF prediction,
so a zero prediction erased a reporter's benefit. #1186 restores the reported
components after PUF placement
(``puf_support._preserve_cps_reported_social_security``). A finished H5
carries whichever behavior built it, and the ACS-local staging takes its donor
as a finished file. The ACS-local release tool runs this check at materialize
on its donor, when the donor's H5 marks its PUF-support rows, and keeps the
inherited erasure in its register unless the check passes
(``microcosm.build.us_runtime.donor_limitations``). A person can also run it on
a donor with ``tools/check_us_donor_social_security.py``.

A person reports Social Security on the CPS when ``SS_VAL > 0``, the rule #1186
restores on. A missing ``SS_VAL`` is no report. The check refuses non-numeric
reports. Every person carries their household's weight. The check counts
erased and short reporters.

- **Erased reporters**, #1178's own count, in every support role (``asec`` for
  native records, ``puf_tax_detail`` for PUF-support copies, resolved by
  :func:`support_role_series`): a reporter with no positive value in any of the
  four engine components. A missing component counts as zero.
- **Short reporters** count only on primary PUF copies, the rows #1186
  restores (:func:`puf_tax_detail_clone_mask`). The primary copy is support
  clone 1. On a legacy table with only a channel column, every PUF-support
  row counts as primary. A reporter on a primary copy is short if a component
  is missing or negative or if the components fail to cover ``SS_VAL``.
  Coverage allows a relative shortfall up to 1e-6. An erased primary reporter
  is also short.

Every comparison uses binary64 arithmetic. A shortfall or factor spread within
rounding of the 1e-6 limit can fall on either side of it, as can a comparison
involving subnormal amounts.

The fiscal release rescales each component column to its SSA total after #1186
runs (``_with_social_security_component_value_repair``). A factor further below
one than the tolerance would make an intact reporter who holds only that
component appear short. One factor multiplies a whole column, and the CPS-carried
producer puts a reporter's ``SS_VAL`` in exactly one component. A native reporter
provides factor evidence only when all four components are well formed
(present and nonnegative) and exactly one is positive. The check divides out
the lower median of that component's ratios to ``SS_VAL`` before comparing.
On an unscaled frame such evidence gives a factor of one. Without evidence
the component has no factor. It also has no factor if the spread exceeds 1e-6
times the smallest ratio or any ratio is non-finite, zero or subnormal.
A primary copy with well-formed components is
**undetermined** if coverage depends on a missing factor or its unscaled
total is non-finite.

An erased or short reporter gives ``fail``. With no such faults the result is
``inconclusive`` if no primary PUF copy reports Social Security or if any is
undetermined. Otherwise the result is ``pass``. A frame without valid support-role
metadata raises instead.

A pass shows that no CPS reporter is erased in any role. Once the factors
inferred from native reporters are divided out, each primary PUF copy's
components cover its reported amount within tolerance. A pass does not show
that #1186 ran, that tail copies keep their amounts, or that the components
match the CPS split.

The payload holds counts, weighted totals, factors and, when ``age`` is present,
the 65+ shares with CPS-reported and modeled receipt. It contains no record
IDs or row values. A cell with few records can still reveal a record's value,
so the JSON follows the same access rules as its source H5. Error messages
contain no record values. Weighted totals use :func:`math.fsum` so the payload
does not depend on row order.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Protocol

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.support_provenance import (
    BASE_ASEC_SUPPORT_CHANNEL,
    PUF_TAX_DETAIL_SUPPORT_CHANNEL,
    puf_tax_detail_clone_mask,
    support_role_series,
)

__all__ = [
    "ErasureCheckError",
    "US_SOCIAL_SECURITY_COMPONENTS",
    "US_SOCIAL_SECURITY_ERASURE_CHECK_ID",
    "US_SOCIAL_SECURITY_ERASURE_REQUIRED_COLUMNS",
    "us_social_security_erasure_check",
    "us_social_security_erasure_check_frame",
]

US_SOCIAL_SECURITY_ERASURE_CHECK_ID = "us_social_security_cps_reporter_erasure"
_CHECK_VERSION = 1

#: The four engine leaves #1186 restores; the same tuple as
#: ``puf_support.PUF_TAX_DETAIL_SOCIAL_SECURITY_COMPONENT_OUTPUTS``, which a
#: test pins, kept here so the check stays importable without the PUF chain.
US_SOCIAL_SECURITY_COMPONENTS = (
    "social_security_retirement",
    "social_security_disability",
    "social_security_dependents",
    "social_security_survivors",
)
_REPORTED = "SS_VAL"
_PERSON_HOUSEHOLD = "person_household_id"
_AGE = "age"
_AGED_MINIMUM = 65
#: Relative gap that still counts as covering ``SS_VAL``, and as native
#: reporters agreeing on a component's factor, for files that store dollars in
#: single precision.
_RELATIVE_TOLERANCE = 1e-6
#: The person columns the check reads besides the support-role metadata
#: (every column :func:`support_role_series` reads) and the optional ``age``.
US_SOCIAL_SECURITY_ERASURE_REQUIRED_COLUMNS = (
    _PERSON_HOUSEHOLD,
    _REPORTED,
    *US_SOCIAL_SECURITY_COMPONENTS,
)
_ROLES = (BASE_ASEC_SUPPORT_CHANNEL, PUF_TAX_DETAIL_SUPPORT_CHANNEL)


class ErasureCheckError(ValueError):
    """A refusal that can be displayed without disclosing record values."""


class _Frame(Protocol):
    def table(self, entity: str) -> pd.DataFrame: ...

    def weights_for(self, entity: str) -> Any: ...


def us_social_security_erasure_check(
    person: pd.DataFrame,
    household_weights: pd.Series,
) -> dict[str, Any]:
    """Count CPS Social Security reporters the microcosm#1178 erasure hit.

    Each person takes their household's weight from ``household_weights``,
    indexed by household ID on one index level. Raises ``ErasureCheckError``
    for missing columns, invalid support-role metadata, missing or duplicate
    household IDs, missing or invalid weights, or non-finite weighted products
    or totals. An integer ID matches a float ID only if they are equal. Amounts,
    weights and ages must use integer or floating-point storage, or object
    columns of real numbers. Non-missing values must be finite.
    """

    missing = [
        column
        for column in US_SOCIAL_SECURITY_ERASURE_REQUIRED_COLUMNS
        if column not in person
    ]
    if missing:
        raise ErasureCheckError(
            "The Social Security erasure check needs person columns "
            f"{list(US_SOCIAL_SECURITY_ERASURE_REQUIRED_COLUMNS)}; missing {missing}."
        )
    roles, primary = _support_roles(person)
    weights = _person_weights(person[_PERSON_HOUSEHOLD], household_weights)
    household_ids = person[_PERSON_HOUSEHOLD].to_numpy()

    reported = _finite_or_missing(person[_REPORTED], _REPORTED)
    reporters = np.nan_to_num(reported, nan=0.0) > 0.0
    components = np.column_stack(
        [
            _finite_or_missing(person[column], column)
            for column in US_SOCIAL_SECURITY_COMPONENTS
        ]
    )
    positive = components > 0.0
    modeled = positive.any(axis=1)
    erased = reporters & ~modeled
    # A missing component is no evidence of coverage, so it is not well formed.
    well_formed = (components >= 0.0).all(axis=1)
    native_single = (
        (roles == BASE_ASEC_SUPPORT_CHANNEL)
        & reporters
        & well_formed
        & (positive.sum(axis=1) == 1)
    )
    factors, native_evidence = _component_factors(
        components, reported, positive & native_single[:, None]
    )
    has_factor = np.isfinite(factors)
    with np.errstate(over="ignore"):
        unscaled_total = np.divide(
            components,
            factors,
            out=np.zeros_like(components),
            where=positive & has_factor,
        ).sum(axis=1)
    finite = np.isfinite(unscaled_total)
    covered = (
        well_formed
        & finite
        & (unscaled_total >= reported * (1.0 - _RELATIVE_TOLERANCE))
    )
    undetermined = (
        primary
        & reporters
        & well_formed
        & ~covered
        & (~finite | (positive & ~has_factor).any(axis=1))
    )
    short = primary & reporters & ~covered & ~undetermined
    with np.errstate(over="ignore"):
        reported_dollars = np.where(reporters, reported, 0.0) * weights
    if not np.isfinite(reported_dollars).all():
        raise ErasureCheckError("Weighted reported dollars must be finite.")

    by_role: dict[str, dict[str, Any]] = {}
    for role in _ROLES:
        in_role = roles == role
        by_role[role] = {
            "people": _tally(in_role, household_ids, weights, reported_dollars),
            "reporters": _tally(
                in_role & reporters, household_ids, weights, reported_dollars
            ),
            "erased_reporters": _tally(
                in_role & erased, household_ids, weights, reported_dollars
            ),
        }

    erased_records = sum(
        by_role[role]["erased_reporters"]["records"] for role in _ROLES
    )
    primary_copies = {
        "reporters": _tally(
            primary & reporters, household_ids, weights, reported_dollars
        ),
        "short_reporters": _tally(short, household_ids, weights, reported_dollars),
        "undetermined_reporters": _tally(
            undetermined, household_ids, weights, reported_dollars
        ),
    }
    if erased_records or primary_copies["short_reporters"]["records"]:
        status = "fail"
    elif (
        primary_copies["reporters"]["records"] == 0
        or primary_copies["undetermined_reporters"]["records"]
    ):
        status = "inconclusive"
    else:
        status = "pass"

    return {
        "check": US_SOCIAL_SECURITY_ERASURE_CHECK_ID,
        "version": _CHECK_VERSION,
        "issue": "microcosm#1178",
        "fix": "microcosm#1186 (980282520)",
        "rule": (
            "A CPS Social Security reporter (SS_VAL > 0) counts as erased when "
            "none of the four Social Security components holds a positive "
            "value. A missing SS_VAL is no report, and a missing component "
            "counts as zero. Support clone 1 is primary. On a legacy table "
            "with only a channel column, every PUF-support row is primary. "
            "A reporter on a primary PUF copy counts as short "
            "when a component is missing or negative or when the components, "
            "each divided by its factor, fail to cover SS_VAL. Coverage allows "
            "a relative shortfall up to 1e-6. Only native reporters with "
            "four well-formed (present, nonnegative) components and exactly "
            "one positive component provide factor evidence. The factor is "
            "the lower median of that component's ratios to SS_VAL. A component "
            "has no factor if there is no evidence, the spread exceeds 1e-6 "
            "times the smallest ratio, or there is a non-finite, zero or "
            "subnormal ratio. Every comparison "
            "uses binary64 arithmetic. A shortfall or factor spread within "
            "rounding of the 1e-6 limit can fall on either side of it, as can "
            "a comparison involving subnormal amounts. A primary with valid "
            "components is undetermined if coverage depends on a missing "
            "factor or the unscaled total is non-finite."
        ),
        "relative_tolerance": _RELATIVE_TOLERANCE,
        "component_factors": {
            column: {
                "native_reporters": int(count),
                "factor": float(factor) if np.isfinite(factor) else None,
            }
            for column, count, factor in zip(
                US_SOCIAL_SECURITY_COMPONENTS, native_evidence, factors, strict=True
            )
        },
        "components": list(US_SOCIAL_SECURITY_COMPONENTS),
        "weights_basis": "each person carries their household's weight",
        "people": int(len(person)),
        "households": int(np.unique(household_ids).size),
        "weighted_people": _weighted_total(weights),
        "by_support_role": by_role,
        "primary_puf_copies": primary_copies,
        "aged_65_plus": _aged_receipt(person, roles, reporters, modeled, weights),
        "status": status,
        "passed": status == "pass",
    }


def us_social_security_erasure_check_frame(frame: _Frame) -> dict[str, Any]:
    """Run :func:`us_social_security_erasure_check` at a frame's household weights."""

    household = frame.table("household")
    values = frame.weights_for("household").values
    if len(values) != len(household):
        raise ErasureCheckError(
            f"The frame holds {len(household)} households but "
            f"{len(values)} household weights."
        )
    weights = pd.Series(values, index=household["household_id"].to_numpy())
    return us_social_security_erasure_check(frame.table("person"), weights)


def _support_roles(person: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return each person's support role and whether #1186 restores their row."""

    try:
        return (
            support_role_series(person, entity="person").to_numpy(dtype=object),
            puf_tax_detail_clone_mask(person, entity="person"),
        )
    except ValueError:
        # The resolver's messages quote the offending channel and index values.
        raise ErasureCheckError(
            "The person support-role metadata is incomplete or inconsistent. "
            "Every row needs a nonblank support channel. Any clone index must "
            "be a nonnegative integer that fits in int64. Legacy channels must "
            f"be {BASE_ASEC_SUPPORT_CHANNEL!r} or {PUF_TAX_DETAIL_SUPPORT_CHANNEL!r} "
            "and agree with the index if present (zero or positive, respectively). "
            "On tables with a spine source ID, the channel names a source and "
            "each row also needs a clone index and a non-null source ID."
        ) from None


def _numeric_values(values: pd.Series, column: str) -> np.ndarray:
    """Validate storage before conversion can erase a value's type."""

    dtype = values.dtype
    if pd.api.types.is_object_dtype(dtype):
        for value in values.dropna():
            # bool inherits int, and np.timedelta64 inherits np.integer.
            if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                raise ErasureCheckError(
                    f"{column} holds an unsupported {type(value).__name__} value."
                )
    elif not (
        pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_float_dtype(dtype)
    ):
        raise ErasureCheckError(f"{column} has unsupported dtype {dtype}.")
    return values.to_numpy(dtype=np.float64, na_value=np.nan)


def _person_weights(
    household_ids: pd.Series, household_weights: pd.Series
) -> np.ndarray:
    if household_weights.index.nlevels != 1:
        raise ErasureCheckError("Household weights need one household id level.")
    # Pandas can match two missing keys. Check the original mask as well as
    # the values because a nullable float array can hold an unmasked NaN.
    for side, ids in (
        ("household", household_weights.index),
        ("person", household_ids),
    ):
        missing = np.asarray(pd.isna(ids)) | pd.isna(np.asarray(ids))
        if count := np.count_nonzero(missing):
            raise ErasureCheckError(f"Missing household id on {count} {side} row(s).")
    if household_weights.index.has_duplicates:
        raise ErasureCheckError("Household weights repeat a household id.")
    values = _numeric_values(household_weights, "household_weight")
    if not np.isfinite(values).all() or (values < 0.0).any():
        raise ErasureCheckError(
            "household_weight must be numeric, finite and nonnegative."
        )
    # Pandas casts mixed integer and float IDs to float64, which merges distinct
    # IDs above 2**53. A dict compares an int with a float exactly.
    rows = {key: row for row, key in enumerate(household_weights.index)}
    positions = np.array([rows.get(key, -1) for key in household_ids], dtype=np.intp)
    if (positions < 0).any():
        raise ErasureCheckError(
            f"{int((positions < 0).sum())} person(s) belong to a household "
            "with no weight."
        )
    return values[positions]


def _finite_or_missing(values: pd.Series, column: str) -> np.ndarray:
    numbers = _numeric_values(values, column)
    if np.isinf(numbers).any():
        raise ErasureCheckError(f"{column} holds an infinite value.")
    return numbers


def _component_factors(
    components: np.ndarray, reported: np.ndarray, evidence: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return each component's factor over ``SS_VAL`` and its evidence count.

    ``evidence`` marks, for each component, the native reporters who hold it
    alone. All their ratios must be positive, normal, finite and agree.
    """

    factors = np.full(components.shape[1], np.nan)
    with np.errstate(over="ignore", under="ignore"):
        for index, rows in enumerate(evidence.T):
            ratios = components[rows, index] / reported[rows]
            if not ratios.size or not np.isfinite(ratios).all():
                continue
            minimum = ratios.min()
            if (
                minimum < np.finfo(float).tiny
                or ratios.max() - minimum > _RELATIVE_TOLERANCE * minimum
            ):
                continue
            # The midpoint of even two identical large ratios can overflow.
            lower_median = (ratios.size - 1) // 2
            ratios.partition(lower_median)
            factors[index] = ratios[lower_median]
    return factors, evidence.sum(axis=0)


def _weighted_total(values: np.ndarray) -> float:
    try:
        total = math.fsum(values)
    except OverflowError:
        raise ErasureCheckError("Weighted totals must be finite.") from None
    if not math.isfinite(total):
        raise ErasureCheckError("Weighted totals must be finite.")
    return total


def _tally(
    mask: np.ndarray,
    household_ids: np.ndarray,
    weights: np.ndarray,
    reported_dollars: np.ndarray,
) -> dict[str, Any]:
    return {
        "records": int(mask.sum()),
        "households": int(np.unique(household_ids[mask]).size),
        "weighted_people": _weighted_total(weights[mask]),
        "weighted_reported_dollars": _weighted_total(reported_dollars[mask]),
    }


def _aged_receipt(
    person: pd.DataFrame,
    roles: np.ndarray,
    reporters: np.ndarray,
    modeled: np.ndarray,
    weights: np.ndarray,
) -> Mapping[str, Any] | None:
    if _AGE not in person:
        return None
    age = _finite_or_missing(person[_AGE], _AGE)
    aged = age >= _AGED_MINIMUM
    receipt: dict[str, Any] = {}
    for role in _ROLES:
        in_band = aged & (roles == role)
        weighted = _weighted_total(weights[in_band])
        receipt[role] = {
            "weighted_people": weighted,
            "cps_reported_receipt_share": _share(
                weights, in_band & reporters, weighted
            ),
            "modeled_receipt_share": _share(weights, in_band & modeled, weighted),
        }
    return receipt


def _share(weights: np.ndarray, mask: np.ndarray, total: float) -> float | None:
    if total <= 0.0:
        return None
    return _weighted_total(weights[mask]) / total
