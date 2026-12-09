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
layout the UK exception lists use (schema 2: ``schema_version``,
``description``, and ``exclusions`` keyed by column). Until the shared receipt
module lands (tracker task 7b · 10), the receipts are read with the UK
loader and dataclass, which hold no UK-specific rule for an entry without
``release_lines``; this list refuses ``release_lines``.

An entry is in force from ``approved_on`` through ``expires_on``. The check
reads only entries in force. An expired entry, or one whose ``approved_on``
is still ahead, is a failure line of its own (:data:`US_QRF_TAIL_RECEIPT_PREFIX`)
until the decision is renewed or the entry removed, whether or not its column
is still concentrated. An entry in force must still match the measured
columns exactly, as before (the release tool's register-mismatch line).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import date
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType

from microcosm.build.uk_runtime.weighted_integrity import (
    UKReviewedExclusion,
    exclusion_evaluation_date,
    load_uk_reviewed_exclusion_register,
)

#: The committed list's file name, in the ``microcosm.build.us`` package.
US_QRF_TAIL_EXCEPTION_LIST_RESOURCE = "qrf_tail_concentration_reviewed_exclusions.json"

#: How builds and reports name the committed list.
US_QRF_TAIL_EXCEPTION_LIST_LABEL = f"us/{US_QRF_TAIL_EXCEPTION_LIST_RESOURCE}"

#: Failure-line prefix for entries out of force. Like a register mismatch, it
#: is corrected in the list, never owned by an evidence-tier certification.
US_QRF_TAIL_RECEIPT_PREFIX = "QRF tail-concentration exception receipt out of force:"


@dataclass(frozen=True)
class QRFTailExceptionList:
    """The exception list as read: where from, its bytes' SHA-256, its receipts."""

    label: str
    sha256: str
    receipts: Mapping[str, UKReviewedExclusion]

    def receipt_records(self) -> dict[str, dict[str, object]]:
        """Each receipt as the JSON object it was read from."""

        return {
            column: {
                field_name: value
                for field_name, value in asdict(receipt).items()
                if value is not None
            }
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
        receipts = load_uk_reviewed_exclusion_register(
            path, resource=US_QRF_TAIL_EXCEPTION_LIST_RESOURCE
        )
    except TypeError as error:
        raise ValueError(str(error)) from error
    scoped = sorted(
        column for column, receipt in receipts.items() if receipt.release_lines
    )
    if scoped:
        raise ValueError(
            f"{label}: US QRF tail-concentration exceptions take no "
            f"release_lines; remove them from {scoped}."
        )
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

    lines = []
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
