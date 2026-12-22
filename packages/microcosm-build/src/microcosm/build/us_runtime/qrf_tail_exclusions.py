"""The committed list of reviewed QRF tail-concentration exceptions (2.1 · 4).

The US national tool checks that no sparse QRF-imputed column carries most of
its weighted mass in a few records (``us_national_qrf_tail_concentration``
in ``us/checks.json``). A column may stay concentrated only with a receipt in
``us/qrf_tail_reviewed_exclusions.json``, keyed by the SHA-256 of the base
dataset the receipt was measured on: the build's ``base_dataset_sha256``. A
receipt of another base is never read, so a build on a new base needs its
columns measured and signed again.

The list replaced the per-run file ``--qrf-tail-concentration-exclusions``
passed. It uses the schema-3 register of :mod:`microcosm.build.reviewed_exclusions`
and the US receipt (:class:`~microcosm.build.us_runtime.input_mass_reference.USReviewedExclusion`).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType

from microcosm.build.reviewed_exclusions import (
    exclusion_evaluation_date,
    expired_exclusion_failure,
    in_force_exclusion_reasons,
    load_reference_scoped_exclusion_register,
    premature_exclusion_failure,
)
from microcosm.build.us_runtime.input_mass_reference import USReviewedExclusion

__all__ = [
    "US_QRF_TAIL_EXCLUSION_FAMILY",
    "US_QRF_TAIL_EXCLUSION_REGISTER_PATH",
    "US_QRF_TAIL_EXCLUSION_REGISTER_RESOURCE",
    "US_QRF_TAIL_RELEASE_LINE",
    "USQRFTailReviewedExclusions",
    "load_us_qrf_tail_exclusion_register",
    "us_qrf_tail_reviewed_exclusions",
]

#: The list's file name in ``microcosm.build.us``.
US_QRF_TAIL_EXCLUSION_REGISTER_RESOURCE = "qrf_tail_reviewed_exclusions.json"

#: The list's path in the repository, as a build records it.
US_QRF_TAIL_EXCLUSION_REGISTER_PATH = (
    "packages/microcosm-build/src/microcosm/build/us/"
    + US_QRF_TAIL_EXCLUSION_REGISTER_RESOURCE
)

#: The release a receipt applies on. A receipt may name it in
#: ``release_lines``; one that names none applies on it too.
US_QRF_TAIL_RELEASE_LINE = "national"

#: The name failure lines give the receipts.
US_QRF_TAIL_EXCLUSION_FAMILY = "QRF tail-concentration"

_US_REGISTER_PACKAGE = "microcosm.build.us"


def load_us_qrf_tail_exclusion_register(
    source: str | Path | None = None,
) -> dict[str, Mapping[str, USReviewedExclusion]]:
    """The list: receipts keyed by the base dataset they were measured on.

    ``source`` reads another file in the same format instead of the
    committed one.
    """

    return load_reference_scoped_exclusion_register(
        source,
        resource=US_QRF_TAIL_EXCLUSION_REGISTER_RESOURCE,
        package=_US_REGISTER_PACKAGE,
        receipt=USReviewedExclusion,
    )


@dataclass(frozen=True)
class USQRFTailReviewedExclusions:
    """The receipts of one base dataset, on one day.

    Attributes:
        base_dataset_sha256: The base the build reads, which keys the list.
        receipts: Every receipt of that base that applies on the national
            release, in force or not.
        reasons: The in-force receipts' reasons, by column: what the
            concentration check excludes.
        expired: Columns whose receipt is past its ``expires_on``.
        premature: Columns whose receipt is before its ``approved_on``.
        evaluated_on: The day the receipts were read for.
        file: The file read: the committed list's repository path, or the
            ``source`` given.
        sha256: The SHA-256 of the file's bytes.
    """

    base_dataset_sha256: str
    receipts: Mapping[str, USReviewedExclusion]
    reasons: Mapping[str, str]
    expired: tuple[str, ...]
    premature: tuple[str, ...]
    evaluated_on: date
    file: str
    sha256: str

    def failures(self) -> list[str]:
        """A line for the expired receipts and one for the premature ones.

        An out-of-force receipt excludes nothing, so its column's own
        concentration failure fires beside these lines.
        """

        lines: list[str] = []
        if self.expired:
            lines.append(
                expired_exclusion_failure(
                    self.receipts,
                    list(self.expired),
                    family=US_QRF_TAIL_EXCLUSION_FAMILY,
                )
            )
        if self.premature:
            lines.append(
                premature_exclusion_failure(
                    self.receipts,
                    list(self.premature),
                    family=US_QRF_TAIL_EXCLUSION_FAMILY,
                )
            )
        return lines

    def record(self) -> dict[str, object]:
        """What a build records about the list: the file, its SHA-256, the
        base key, and the receipts it read."""

        return {
            "file": self.file,
            "sha256": self.sha256,
            "base_dataset_sha256": self.base_dataset_sha256,
            "evaluated_on": self.evaluated_on.isoformat(),
            "receipts": {
                column: receipt.policy_payload()
                for column, receipt in sorted(self.receipts.items())
            },
            "expired": list(self.expired),
            "premature": list(self.premature),
        }


def _list_bytes(source: str | Path | None) -> bytes:
    if source is None:
        return (
            files(_US_REGISTER_PACKAGE)
            .joinpath(US_QRF_TAIL_EXCLUSION_REGISTER_RESOURCE)
            .read_bytes()
        )
    return Path(source).read_bytes()


def us_qrf_tail_reviewed_exclusions(
    base_dataset_sha256: str,
    *,
    now: date | None,
    source: str | Path | None = None,
) -> USQRFTailReviewedExclusions:
    """The receipts the QRF tail-concentration check reads for one base.

    Args:
        base_dataset_sha256: The SHA-256 of the build's base dataset.
        now: The day to read the receipts for; ``None`` is today (UTC).
        source: Another file in the list's format, instead of the committed
            list.
    """

    if not isinstance(base_dataset_sha256, str) or not base_dataset_sha256.strip():
        raise ValueError(
            "the QRF tail-concentration list is keyed by the base dataset's "
            f"SHA-256; got {base_dataset_sha256!r}."
        )
    evaluated_on = exclusion_evaluation_date(now)
    raw = _list_bytes(source)
    register = load_us_qrf_tail_exclusion_register(source)
    receipts = {
        column: receipt
        for column, receipt in register.get(base_dataset_sha256, {}).items()
        if receipt.applies_on(US_QRF_TAIL_RELEASE_LINE)
    }
    reasons, expired, premature = in_force_exclusion_reasons(
        receipts, now=evaluated_on
    )
    return USQRFTailReviewedExclusions(
        base_dataset_sha256=base_dataset_sha256,
        receipts=MappingProxyType(dict(sorted(receipts.items()))),
        reasons=MappingProxyType(dict(sorted(reasons.items()))),
        expired=tuple(expired),
        premature=tuple(premature),
        evaluated_on=evaluated_on,
        file=(US_QRF_TAIL_EXCLUSION_REGISTER_PATH if source is None else str(source)),
        sha256=hashlib.sha256(raw).hexdigest(),
    )
