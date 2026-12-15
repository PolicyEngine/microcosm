"""Check a US frame for the microcosm#1178 Social Security erasure.

Before microcosm#1186 (merged 980282520), the PUF-support finalizer replaced
each PUF-support copy's CPS-reported Social Security with the PUF prediction,
so a zero prediction erased a reporter's benefit. #1186 restores the reported
components after PUF placement
(``puf_support._preserve_cps_reported_social_security``). A finished H5
carries whichever behavior built it, and the ACS-local staging takes its donor
as a finished file. A person runs this check on a donor and, once it passes,
adds the donor to the ACS-local release tool's register by hand; no build calls
it.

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

The fiscal release rescales each component column to its SSA total after #1186
runs (``_with_social_security_component_value_repair``), so a finished file's
components don't compare with ``SS_VAL`` as they stand: a factor below one would
read every intact reporter as short. One factor multiplies a whole column, and
the CPS-carried producer puts a reporter's ``SS_VAL`` in exactly one component.
So the native reporters with one positive component show each factor, as that
component over ``SS_VAL``. The check divides out the lower median of these
ratios before it compares. An unscaled frame reads a factor of one. A component
has no factor when no native reporter shows it, when the ratios disagree beyond
the tolerance, or when any ratio is non-finite or below the smallest positive
normal float. A primary copy with well-formed components is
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
    indexed by household ID. Raises ``ErasureCheckError`` for missing columns,
    invalid support-role metadata, duplicate household IDs, missing or invalid
    weights, non-numeric ``SS_VAL`` entries, infinities in ``SS_VAL`` or a
    component, or non-finite weighted products or totals. Amounts and weights
    cannot have date, duration, boolean or complex dtypes.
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
    for column in (_REPORTED, *US_SOCIAL_SECURITY_COMPONENTS):
        _check_amount_dtype(person[column], column)
    _check_amount_dtype(household_weights, "household_weight")
    roles, primary = _support_roles(person)
    household_ids = person[_PERSON_HOUSEHOLD].to_numpy()
    weights = _person_weights(household_ids, household_weights)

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
            "a relative shortfall up to 1e-6. A component's factor is the "
            "lower median of its dollars per SS_VAL dollar on the native "
            "reporters that hold only that component. A primary with valid "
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


def _check_amount_dtype(values: pd.Series, column: str) -> None:
    # Dtype kinds cover NumPy, time-zone and Arrow storage: "M" dates, "m"
    # durations, "b" booleans and "c" complex numbers.
    if pd.api.types.is_bool_dtype(values.dtype) or getattr(
        values.dtype, "kind", ""
    ) in ("M", "m", "b", "c"):
        raise ErasureCheckError(
            f"{column} cannot hold dates, durations, booleans or complex numbers."
        )


def _person_weights(
    household_ids: np.ndarray, household_weights: pd.Series
) -> np.ndarray:
    if household_weights.index.has_duplicates:
        raise ErasureCheckError("Household weights repeat a household id.")
    values = pd.to_numeric(household_weights, errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    if not np.isfinite(values).all() or (values < 0.0).any():
        raise ErasureCheckError(
            "household_weight must be numeric, finite and nonnegative."
        )
    positions = household_weights.index.get_indexer(household_ids)
    if (positions < 0).any():
        raise ErasureCheckError(
            f"{int((positions < 0).sum())} person(s) belong to a household "
            "with no weight."
        )
    return values[positions]


def _finite_or_missing(values: pd.Series, column: str) -> np.ndarray:
    numbers = pd.to_numeric(values, errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    if column == _REPORTED and (np.isnan(numbers) & values.notna().to_numpy()).any():
        raise ErasureCheckError(f"{column} holds a non-numeric value.")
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
    age = pd.to_numeric(person[_AGE], errors="coerce").to_numpy(dtype=np.float64)
    aged = np.nan_to_num(age, nan=-1.0) >= _AGED_MINIMUM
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
