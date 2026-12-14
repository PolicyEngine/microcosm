"""Check a US frame for the microcosm#1178 Social Security erasure.

Before microcosm#1186 (merged 980282520), the PUF-support finalizer replaced
each PUF-support copy's CPS-reported Social Security with the PUF prediction,
so a zero prediction erased a reporter's benefit. #1186 restores the reported
components after PUF placement
(``puf_support._preserve_cps_reported_social_security``). A finished H5
carries whichever behavior built it, and the ACS-local staging takes its donor
as a finished file, so the ACS-local release runs this check before it
registers a donor as free of the erasure.

The rule is #1178's count. A person reports Social Security on the CPS when
``SS_VAL > 0``, the rule #1186 restores on; a missing or non-numeric
``SS_VAL`` is no report. The erasure leaves a reporter with no positive value
in any of the four engine components, and a missing component counts as zero.
Every person carries their household's weight. The check counts reporters and
erased reporters by support role (``asec`` for native CPS records,
``puf_tax_detail`` for PUF-support copies, resolved by
:func:`support_role_series`) and, when ``age`` is present, the 65+ shares with
CPS-reported and with modeled receipt.

A frame passes only when it holds at least one PUF-support reporter and no
role holds an erased reporter. A frame without PUF-support reporters cannot
show the fix, so its status reads ``inconclusive``. The payload holds counts
and weighted totals only, never record values. Weighted totals use
:func:`math.fsum`, so the payload does not depend on row order.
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
    has_support_role_metadata,
    support_role_series,
)

__all__ = [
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
#: The person columns the check reads besides the support-role metadata
#: (``person_support_channel`` and ``person_support_clone_index``) and the
#: optional ``age``.
US_SOCIAL_SECURITY_ERASURE_REQUIRED_COLUMNS = (
    _PERSON_HOUSEHOLD,
    _REPORTED,
    *US_SOCIAL_SECURITY_COMPONENTS,
)
_ROLES = (BASE_ASEC_SUPPORT_CHANNEL, PUF_TAX_DETAIL_SUPPORT_CHANNEL)


class _Frame(Protocol):
    def table(self, entity: str) -> pd.DataFrame: ...

    def weights_for(self, entity: str) -> Any: ...


def us_social_security_erasure_check(
    person: pd.DataFrame,
    household_weights: pd.Series,
) -> dict[str, Any]:
    """Count CPS Social Security reporters the microcosm#1178 erasure hit.

    ``household_weights`` maps each household id (the index) to its weight;
    every person takes their household's. Raises ``ValueError`` when a
    required column or the support-role metadata is missing, when a weight is
    negative or not finite, when a household id repeats, when a person's
    household has no weight, or when ``SS_VAL`` or a component holds an
    infinity.
    """

    missing = [
        column
        for column in US_SOCIAL_SECURITY_ERASURE_REQUIRED_COLUMNS
        if column not in person
    ]
    if missing:
        raise ValueError(
            "The Social Security erasure check needs person columns "
            f"{list(US_SOCIAL_SECURITY_ERASURE_REQUIRED_COLUMNS)}; missing {missing}."
        )
    if not has_support_role_metadata(person, entity="person"):
        raise ValueError(
            "The Social Security erasure check needs the person support-role "
            "metadata (the support channel or clone index) to tell native CPS "
            "records from PUF-support copies."
        )
    roles = support_role_series(person, entity="person").to_numpy(dtype=object)
    household_ids = person[_PERSON_HOUSEHOLD].to_numpy()
    weights = _person_weights(household_ids, household_weights)

    reported = _finite_or_missing(person[_REPORTED], _REPORTED)
    reporters = np.nan_to_num(reported, nan=0.0) > 0.0
    components = np.column_stack(
        [
            np.nan_to_num(_finite_or_missing(person[column], column), nan=0.0)
            for column in US_SOCIAL_SECURITY_COMPONENTS
        ]
    )
    modeled = (components > 0.0).any(axis=1)
    erased = reporters & ~modeled
    reported_dollars = np.where(reporters, reported, 0.0) * weights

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
    puf_reporters = by_role[PUF_TAX_DETAIL_SUPPORT_CHANNEL]["reporters"]["records"]
    if erased_records:
        status = "fail"
    elif puf_reporters == 0:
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
            "value; a missing SS_VAL is no report, and a missing component "
            "counts as zero."
        ),
        "components": list(US_SOCIAL_SECURITY_COMPONENTS),
        "weights_basis": "each person carries their household's weight",
        "people": int(len(person)),
        "households": int(np.unique(household_ids).size),
        "weighted_people": math.fsum(weights),
        "by_support_role": by_role,
        "aged_65_plus": _aged_receipt(person, roles, reporters, modeled, weights),
        "status": status,
        "passed": status == "pass",
    }


def us_social_security_erasure_check_frame(frame: _Frame) -> dict[str, Any]:
    """Run :func:`us_social_security_erasure_check` at a frame's household weights."""

    household = frame.table("household")
    values = np.asarray(frame.weights_for("household").values, dtype=np.float64)
    if len(values) != len(household):
        raise ValueError(
            f"The frame holds {len(household)} households but "
            f"{len(values)} household weights."
        )
    weights = pd.Series(values, index=household["household_id"].to_numpy())
    return us_social_security_erasure_check(frame.table("person"), weights)


def _person_weights(
    household_ids: np.ndarray, household_weights: pd.Series
) -> np.ndarray:
    if household_weights.index.has_duplicates:
        raise ValueError("Household weights repeat a household id.")
    values = pd.to_numeric(household_weights, errors="coerce").to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(values).all() or (values < 0.0).any():
        raise ValueError("Household weights must be finite and nonnegative.")
    positions = household_weights.index.get_indexer(household_ids)
    if (positions < 0).any():
        raise ValueError(
            f"{int((positions < 0).sum())} person(s) belong to a household "
            "with no weight."
        )
    return values[positions]


def _finite_or_missing(values: pd.Series, column: str) -> np.ndarray:
    numbers = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    if np.isinf(numbers).any():
        raise ValueError(f"{column} holds an infinite value.")
    return numbers


def _tally(
    mask: np.ndarray,
    household_ids: np.ndarray,
    weights: np.ndarray,
    reported_dollars: np.ndarray,
) -> dict[str, Any]:
    return {
        "records": int(mask.sum()),
        "households": int(np.unique(household_ids[mask]).size),
        "weighted_people": math.fsum(weights[mask]),
        "weighted_reported_dollars": math.fsum(reported_dollars[mask]),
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
        weighted = math.fsum(weights[in_band])
        receipt[role] = {
            "weighted_people": weighted,
            "cps_reported_receipt_share": _share(weights, in_band & reporters, weighted),
            "modeled_receipt_share": _share(weights, in_band & modeled, weighted),
        }
    return receipt


def _share(weights: np.ndarray, mask: np.ndarray, total: float) -> float | None:
    if total <= 0.0:
        return None
    return math.fsum(weights[mask]) / total
