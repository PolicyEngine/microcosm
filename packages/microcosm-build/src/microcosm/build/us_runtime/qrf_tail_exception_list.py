"""The US QRF tail-concentration exception list (microcosm#1585 item 11).

The national release's QRF tail-concentration check
(``us_national_qrf_tail_concentration``) fails a sparse QRF-imputed column
whose top 100 records carry more than 75% of its weighted mass at base
weights. A concentrated column passes only while this committed list holds an
approval receipt for it: the reason, who approved it, the decision it rests
on, the approval date and the expiry date. The list replaces the file each run
used to pass with ``--qrf-tail-concentration-exclusions``, which carried a
reason per column and nothing else.

The list is ``us/qrf_tail_concentration_reviewed_exclusions.json``, in the
layout every country's exception lists share
(:mod:`microcosm.build.reviewed_exclusions`, tracker task 7b · 10: schema 2,
``schema_version``, ``description``, and ``exclusions`` keyed by column). Its
entries name no release series, so ``release_lines`` is refused.

An entry is in force from ``approved_on`` through ``expires_on``. The check
reads only entries in force. An expired entry, or one whose ``approved_on``
is still ahead, is a failure line of its own (:data:`US_QRF_TAIL_RECEIPT_PREFIX`)
until the decision is renewed or the entry removed, whether or not its column
is still concentrated. An entry in force must still match the measured
columns exactly, as before (the release tool's register-mismatch line).

The release reads the list after its solve. Its dry run reads the list before
the solve, on the same day or an earlier one, and expects the release to read
it within :data:`US_QRF_TAIL_RECEIPT_RISK_HORIZON_DAYS` days. So the dry run
is certain of an expired entry and of one not in force within those days; it
leaves an entry that comes into force within them to the column's grade, and
calls an entry that expires within them at risk
(:func:`qrf_tail_receipt_outlook`).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date, timedelta
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType

from microcosm.build.declared_registers import DeclaredRegisterError, read_strict_json
from microcosm.build.reviewed_exclusions import (
    ReviewedExclusion,
    reviewed_exclusion_list,
)
from microcosm.build.uk_runtime.weighted_integrity import exclusion_evaluation_date

#: The committed list's file name, in the ``microcosm.build.us`` package.
US_QRF_TAIL_EXCEPTION_LIST_RESOURCE = "qrf_tail_concentration_reviewed_exclusions.json"

#: How builds and reports name the committed list.
US_QRF_TAIL_EXCEPTION_LIST_LABEL = f"us/{US_QRF_TAIL_EXCEPTION_LIST_RESOURCE}"

#: Failure-line prefix for entries out of force. Like a register mismatch, it
#: is corrected in the list, never owned by an evidence-tier certification.
US_QRF_TAIL_RECEIPT_PREFIX = "QRF tail-concentration exception receipt out of force:"

#: The days after a dry run within which its release is expected to read the
#: list. A dry run reports an entry in force that expires within them as at
#: risk.
US_QRF_TAIL_RECEIPT_RISK_HORIZON_DAYS = 7


class QRFTailReviewedExclusion(ReviewedExclusion):
    """One entry of the list: a receipt that names no release series."""

    message_prefix = "US QRF tail-concentration exception"


@dataclass(frozen=True)
class QRFTailExceptionList:
    """The exception list as read: where from, its bytes' SHA-256, its receipts."""

    label: str
    sha256: str
    receipts: Mapping[str, QRFTailReviewedExclusion]

    def receipt_records(self) -> dict[str, dict[str, object]]:
        """Each receipt as the JSON object it was read from."""

        return {
            column: receipt.policy_payload()
            for column, receipt in self.receipts.items()
        }


@dataclass(frozen=True)
class QRFTailExceptionsInForce:
    """Which entries the check reads on one evaluation date."""

    evaluated_on: date
    reasons: Mapping[str, str]
    expired: tuple[str, ...]
    not_yet_in_force: tuple[str, ...]

    def out_of_force(self) -> dict[str, list[str]]:
        return {
            "expired": list(self.expired),
            "not_yet_in_force": list(self.not_yet_in_force),
        }


def load_qrf_tail_exception_list(
    source: str | Path | None = None,
) -> QRFTailExceptionList:
    """Read the committed list, or the list at ``source`` (tests, reviews).

    Raises:
        ValueError: The file is not a schema-2 exception list, an entry's
            receipt is incomplete or malformed, or an entry names
            ``release_lines``.
    """

    if source is None:
        resource = files("microcosm.build.us").joinpath(
            US_QRF_TAIL_EXCEPTION_LIST_RESOURCE
        )
        path = Path(str(resource))
        label = US_QRF_TAIL_EXCEPTION_LIST_LABEL
    else:
        path = Path(source)
        label = str(source)
    raw = path.read_bytes()
    try:
        receipts = reviewed_exclusion_list(
            read_strict_json(raw.decode("utf-8"), label=label),
            label=label,
            receipt=QRFTailReviewedExclusion,
        )
    except (DeclaredRegisterError, TypeError) as error:
        raise ValueError(str(error)) from error
    return QRFTailExceptionList(
        label=label,
        sha256=hashlib.sha256(raw).hexdigest(),
        receipts=MappingProxyType(dict(receipts)),
    )


def qrf_tail_exceptions_in_force(
    exception_list: QRFTailExceptionList, *, now: date | None = None
) -> QRFTailExceptionsInForce:
    """Split the list into the reasons in force and the entries out of force.

    ``now`` defaults to today's date in UTC.
    """

    evaluated_on = exclusion_evaluation_date(now)
    reasons: dict[str, str] = {}
    expired: list[str] = []
    not_yet_in_force: list[str] = []
    for column, receipt in exception_list.receipts.items():
        if receipt.expired(evaluated_on):
            expired.append(column)
        elif receipt.premature(evaluated_on):
            not_yet_in_force.append(column)
        else:
            reasons[column] = receipt.reason
    return QRFTailExceptionsInForce(
        evaluated_on=evaluated_on,
        reasons=MappingProxyType(dict(sorted(reasons.items()))),
        expired=tuple(sorted(expired)),
        not_yet_in_force=tuple(sorted(not_yet_in_force)),
    )


def qrf_tail_receipt_failures(
    exception_list: QRFTailExceptionList, in_force: QRFTailExceptionsInForce
) -> list[str]:
    """One failure line per kind of entry out of force, or none."""

    def described(columns: tuple[str, ...], date_field: str) -> str:
        return "; ".join(
            f"{column} ({date_field} {getattr(receipt, date_field)}, approved_by "
            f"{receipt.approved_by}, {receipt.adjudication})"
            for column in columns
            for receipt in (exception_list.receipts[column],)
        )

    lines: list[str] = []
    if in_force.expired:
        lines.append(
            f"{US_QRF_TAIL_RECEIPT_PREFIX} expired entries in "
            f"{exception_list.label} on {in_force.evaluated_on.isoformat()}: "
            f"{described(in_force.expired, 'expires_on')}. Renew the decision "
            "or remove the entries."
        )
    if in_force.not_yet_in_force:
        lines.append(
            f"{US_QRF_TAIL_RECEIPT_PREFIX} entries not yet in force in "
            f"{exception_list.label} on {in_force.evaluated_on.isoformat()}: "
            f"{described(in_force.not_yet_in_force, 'approved_on')}. Correct "
            "approved_on or wait for it."
        )
    return lines


def _decision(receipt: ReviewedExclusion) -> str:
    return f"approved_by {receipt.approved_by}, {receipt.adjudication}"


@dataclass(frozen=True)
class QRFTailReceiptOutlook:
    """What a dry run can say about the release's receipt failures.

    ``certain`` holds the release's failure lines for the expired entries
    and for the entries not in force within the horizon, if any.
    ``not_yet_in_force`` holds one line per entry that comes into force within
    the horizon, by column: before its ``approved_on`` the release fails on
    the receipt, and from then on the entry is in force and its column is
    graded as a list entry, so the dry run's check decides whether the release
    fails either way. ``expiring`` holds one at-risk line per entry in force
    that expires within the horizon.
    """

    certain: tuple[str, ...]
    not_yet_in_force: Mapping[str, str]
    expiring: tuple[str, ...]


def qrf_tail_receipt_outlook(
    exception_list: QRFTailExceptionList,
    in_force: QRFTailExceptionsInForce,
    *,
    horizon_days: int = US_QRF_TAIL_RECEIPT_RISK_HORIZON_DAYS,
) -> QRFTailReceiptOutlook:
    """The receipt failures a dry run is certain of, and those it is not.

    ``in_force`` is the list as the dry run reads it. The release reads the
    list after its solve, on that day or a later one, within
    ``horizon_days``. An expired entry stays expired, and an entry approved
    after the last of those days is still out of force when the release reads
    the list, so the release's lines for them are certain. An entry approved
    within those days may come into force before the release reads the list,
    and an entry in force that expires within them may expire first.
    """

    latest = in_force.evaluated_on + timedelta(days=horizon_days)
    out_of_reach = tuple(
        column
        for column in in_force.not_yet_in_force
        if date.fromisoformat(exception_list.receipts[column].approved_on) > latest
    )
    certain = qrf_tail_receipt_failures(
        exception_list, replace(in_force, not_yet_in_force=out_of_reach)
    )
    evaluated_on = in_force.evaluated_on.isoformat()
    not_yet_in_force = {
        column: (
            f"{column}: exception receipt in force from {receipt.approved_on} "
            f"({_decision(receipt)}); read on {evaluated_on}, it is not yet in "
            f"force, and the release fails on it if it reads "
            f"{exception_list.label} before then."
        )
        for column in in_force.not_yet_in_force
        if column not in out_of_reach
        for receipt in (exception_list.receipts[column],)
    }
    expiring = tuple(
        f"{column}: exception receipt expires on {receipt.expires_on} "
        f"({_decision(receipt)}), within {horizon_days} days of {evaluated_on}; "
        f"the release fails if it reads {exception_list.label} after that day."
        for column in in_force.reasons
        for receipt in (exception_list.receipts[column],)
        if date.fromisoformat(receipt.expires_on) < latest
    )
    return QRFTailReceiptOutlook(
        certain=tuple(certain),
        not_yet_in_force=MappingProxyType(not_yet_in_force),
        expiring=expiring,
    )
