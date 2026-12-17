"""Reviewed exclusions: the approval receipt a gate's register entry carries.

A gate that admits exclusions reads them from a committed register, and every
entry is a complete approval receipt (microcosm#610): the reasoning, who
approved it, the adjudication it descends from, when it was approved and when
it expires. The receipt and its registers were the UK's
(:mod:`microcosm.build.uk_runtime.weighted_integrity`); they are shared so
every country's gates read one rule (microcosm#2088, María's ruling of 15
December 2026). A country declares how its receipts name themselves and
which release lines an entry may name by subclassing
:class:`ReviewedExclusion`; its registers live in its own package.

The in-force window is enforced when a gate evaluates, never at load, so the
policy of record stays loadable on its expiry date. An entry suppresses from
``approved_on`` through ``expires_on``; outside that window the gate fails
with an explicit correct-or-renew message, so neither a mistyped future
approval nor a lapsed one suppresses anything silently.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar

from microcosm.build.declared_registers import (
    DeclaredRegisterError,
    ReviewWindow,
    canonical_date,
    read_strict_json,
)

__all__ = [
    "REVIEWED_EXCLUSION_FIELDS",
    "REVIEWED_EXCLUSION_OPTIONAL_FIELDS",
    "ReviewedExclusion",
    "coerce_reviewed_exclusions",
    "exclusion_evaluation_date",
    "expired_exclusion_failure",
    "in_force_exclusion_reasons",
    "load_reference_scoped_exclusion_register",
    "load_reviewed_exclusion_register",
    "parse_reference_scoped_exclusion_register",
    "parse_reviewed_exclusion_register",
    "premature_exclusion_failure",
    "read_register_payload",
]

#: The fields every receipt carries.
REVIEWED_EXCLUSION_FIELDS = frozenset(
    {"reason", "approved_by", "adjudication", "approved_on", "expires_on"}
)
#: An entry may name the release lines whose evidence earned it.
REVIEWED_EXCLUSION_OPTIONAL_FIELDS = frozenset({"release_lines"})


@dataclass(frozen=True)
class ReviewedExclusion:
    """One admitted exclusion and its complete approval receipt (#610).

    The schema is exclusion-generic: every register entry, whichever gate it
    belongs to, records the reasoning, who approved it, the adjudication it
    descends from, when it was approved, and when it expires. The whole
    record is sealed into the policy digest, so editing an approver or
    extending an expiry moves the pinned literal.

    A country subclass sets :attr:`receipt_label`, the name its refusals
    give a receipt, and :attr:`release_line_choices`, the lines an entry may
    name. With no choices, no entry names a line.
    """

    reason: str
    approved_by: str
    adjudication: str
    approved_on: str
    expires_on: str
    release_lines: tuple[str, ...] | None = None

    receipt_label: ClassVar[str] = "Reviewed exclusion"
    release_line_choices: ClassVar[frozenset[str]] = frozenset()

    def __post_init__(self) -> None:
        if self.release_lines is not None:
            lines = self.release_lines
            choices = self.release_line_choices
            if (
                isinstance(lines, str)
                or not isinstance(lines, tuple | list)
                or not lines
                or any(line not in choices for line in lines)
                or len(set(lines)) != len(lines)
            ):
                raise ValueError(
                    f"{self.receipt_label} release_lines must be a non-empty "
                    f"list of distinct lines from {sorted(choices)}; "
                    f"got {lines!r}."
                )
            object.__setattr__(self, "release_lines", tuple(sorted(lines)))
        for name in ("reason", "approved_by", "adjudication"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{self.receipt_label} {name} must be a non-empty string."
                )
            if value != value.strip():
                raise ValueError(
                    f"{self.receipt_label} {name} must not carry surrounding "
                    f"whitespace (the raw value is sealed into the policy "
                    f"digest); got {value!r}."
                )
        parsed: dict[str, date] = {}
        for name in ("approved_on", "expires_on"):
            value = getattr(self, name)
            # Only the canonical spelling counts (canonical_date): the receipt
            # pins it because the raw string is sealed into the policy digest
            # — two spellings of one date must not produce two digests.
            parsed[name] = canonical_date(value)
            if parsed[name] is None:
                raise ValueError(
                    f"{self.receipt_label} {name} must be an ISO date "
                    f"(YYYY-MM-DD), got {value!r}."
                )
        if parsed["expires_on"] <= parsed["approved_on"]:
            raise ValueError(
                f"{self.receipt_label} expires_on must be after approved_on; "
                f"got approved_on={self.approved_on!r}, "
                f"expires_on={self.expires_on!r}."
            )

    def window(self) -> ReviewWindow:
        """The entry's review window (both days in force)."""

        return ReviewWindow(
            date.fromisoformat(self.approved_on), date.fromisoformat(self.expires_on)
        )

    def expired(self, now: date) -> bool:
        """Honored through ``expires_on``; expired strictly after it."""

        return self.window().expired(now)

    def premature(self, now: date) -> bool:
        """In force from ``approved_on``; premature strictly before it."""

        return self.window().premature(now)

    def applies_on(self, line: str | None) -> bool:
        """Whether the entry is in scope on a release line.

        An entry without ``release_lines`` applies on every line. A scoped
        entry applies only where the context declares one of its lines, and
        stands aside elsewhere, including where no line is declared: it then
        neither suppresses a failure nor reads as stale, because that context's
        evidence never earned it (a register is shared by the national seam and
        the K-clone local pool, whose record counts differ by a factor of K).
        Failing closed keeps a scoped entry from applying in a context that
        forgot to declare its line.
        """

        if self.release_lines is None:
            return True
        return line is not None and line in self.release_lines

    def policy_payload(self) -> dict[str, object]:
        """The complete record, sealed into the policy digest."""

        payload: dict[str, object] = {
            "reason": self.reason,
            "approved_by": self.approved_by,
            "adjudication": self.adjudication,
            "approved_on": self.approved_on,
            "expires_on": self.expires_on,
        }
        # Unscoped records keep their pre-scope payload, and with it every
        # policy digest already pinned.
        if self.release_lines is not None:
            payload["release_lines"] = list(self.release_lines)
        return payload


def coerce_reviewed_exclusions[Receipt: ReviewedExclusion](
    values: object,
    *,
    label: str,
    receipt: type[Receipt] = ReviewedExclusion,
) -> dict[str, Receipt]:
    """Validate a schema-2 exclusion mapping into typed records.

    Accepts ``None`` (no exclusions), already-typed records of ``receipt``,
    or the raw register entry mappings. Raw entries are fully validated here;
    already-typed records pass through on ``isinstance`` because the frozen
    dataclass validated their fields at construction — so a register cannot
    bypass the discipline by construction order.
    """

    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise TypeError(f"{label} reviewed exclusions must be a mapping.")
    invalid_names = sorted(
        repr(name)
        for name in values
        if not isinstance(name, str) or not name.strip() or name != name.strip()
    )
    if invalid_names:
        raise ValueError(
            f"{label} reviewed exclusions need non-empty, trimmed column names: "
            f"{invalid_names}."
        )
    records: dict[str, Receipt] = {}
    for name, entry in values.items():
        if isinstance(entry, receipt):
            records[name] = entry
            continue
        if not isinstance(entry, Mapping):
            raise TypeError(
                f"{label} reviewed exclusion {name!r} must be an object with "
                f"fields {sorted(REVIEWED_EXCLUSION_FIELDS)} (schema 2); "
                f"got {type(entry).__name__}."
            )
        if not REVIEWED_EXCLUSION_FIELDS <= set(entry) or (
            set(entry) - REVIEWED_EXCLUSION_FIELDS - REVIEWED_EXCLUSION_OPTIONAL_FIELDS
        ):
            raise ValueError(
                f"{label} reviewed exclusion {name!r} fields must be exactly "
                f"{sorted(REVIEWED_EXCLUSION_FIELDS)}, optionally with "
                f"{sorted(REVIEWED_EXCLUSION_OPTIONAL_FIELDS)}; got "
                f"{sorted(entry)}."
            )
        try:
            records[name] = receipt(
                **{
                    field_name: entry[field_name]
                    for field_name in sorted(
                        set(entry)
                        & (
                            REVIEWED_EXCLUSION_FIELDS
                            | REVIEWED_EXCLUSION_OPTIONAL_FIELDS
                        )
                    )
                }
            )
        except ValueError as exc:
            raise ValueError(f"{label}: exclusion {name!r}: {exc}") from exc
    return dict(sorted(records.items()))


def exclusion_evaluation_date(now: date | None) -> date:
    """Resolve the injected exclusion clock, refusing datetimes.

    ``datetime`` is a ``date`` subclass, so without this guard a caller
    passing one would compare timestamps against dates (a ``TypeError`` deep
    inside a gate when exclusions exist, or a silently timestamp-shaped
    ``exclusions_evaluated_on`` detail when none do).
    """

    if now is None:
        return datetime.now(UTC).date()
    if isinstance(now, datetime) or not isinstance(now, date):
        raise TypeError(
            f"exclusion evaluation date must be a datetime.date, got "
            f"{type(now).__name__}."
        )
    return now


def in_force_exclusion_reasons(
    records: Mapping[str, ReviewedExclusion],
    *,
    now: date,
) -> tuple[dict[str, str], list[str], list[str]]:
    """Project records to the shared gates' flat reasons, in-force only.

    Returns the in-force ``{column: reason}`` projection plus the sorted
    expired and premature names. Out-of-force entries are withheld so the
    underlying failure fires; the gate appends the receipt context beside
    it.
    """

    projected: dict[str, str] = {}
    expired: list[str] = []
    premature: list[str] = []
    for name, record in records.items():
        if record.expired(now):
            expired.append(name)
        elif record.premature(now):
            premature.append(name)
        else:
            projected[name] = record.reason
    return projected, sorted(expired), sorted(premature)


def expired_exclusion_failure(
    records: Mapping[str, ReviewedExclusion],
    expired: list[str],
    *,
    family: str,
) -> str:
    """The failure line for receipts past their ``expires_on``."""

    described = "; ".join(
        f"{name} expired {records[name].expires_on} "
        f"(approved_by {records[name].approved_by}, "
        f"{records[name].adjudication})"
        for name in expired
    )
    return (
        f"Reviewed {family} exclusions expired — renew the adjudication or "
        f"remove the entries: {described}."
    )


def premature_exclusion_failure(
    records: Mapping[str, ReviewedExclusion],
    premature: list[str],
    *,
    family: str,
) -> str:
    """The failure line for receipts before their ``approved_on``."""

    described = "; ".join(
        f"{name} takes force {records[name].approved_on} "
        f"(approved_by {records[name].approved_by}, "
        f"{records[name].adjudication})"
        for name in premature
    )
    return (
        f"Reviewed {family} exclusions are not yet in force — correct the "
        f"receipt's approved_on or wait for it: {described}."
    )


def read_register_payload(
    source: str | Path | None, *, resource: str, package: str
) -> tuple[Mapping[str, object], str]:
    """Read one register: ``source``, or the committed ``resource`` of ``package``.

    Duplicate keys, non-finite numbers and malformed text are refused
    (microcosm#1759: the shared strict reader). A gate that fails closed
    records the class of the error (gate_battery, ``evaluation_error.type``),
    so the refusal stays a plain ValueError with the reader's text.
    """

    if source is None:
        raw = files(package).joinpath(resource).read_text("utf-8")
        label = resource
    else:
        raw = Path(source).read_text(encoding="utf-8")
        label = str(source)
    try:
        payload = read_strict_json(raw, label=label)
    except DeclaredRegisterError as error:
        raise ValueError(str(error)) from error
    if not isinstance(payload, Mapping):
        raise ValueError(f"{label}: exclusion register must be a JSON object.")
    return payload, label


def _register_description(payload: Mapping[str, object], label: str) -> None:
    description = payload.get("description")
    if not isinstance(description, str) or not description.strip():
        raise ValueError(
            f"{label}: exclusion register description must be a non-empty string."
        )


def parse_reviewed_exclusion_register[Receipt: ReviewedExclusion](
    payload: Mapping[str, object],
    *,
    label: str,
    receipt: type[Receipt] = ReviewedExclusion,
) -> dict[str, Receipt]:
    """Validate one reviewed-exclusion register (schema 2, #610).

    The register schema is ``{"schema_version": 2, "description": ...,
    "exclusions": {column: {reason, approved_by, adjudication, approved_on,
    expires_on}}}``: every entry is a complete approval receipt, re-validated
    by the gates so a register cannot bypass the discipline by construction
    order. Expiry is enforced at gate evaluation, never here.
    """

    expected_fields = {"schema_version", "description", "exclusions"}
    if set(payload) != expected_fields:
        raise ValueError(
            f"{label}: exclusion register fields must be exactly "
            f"{sorted(expected_fields)}, got {sorted(payload)}."
        )
    if (
        type(payload.get("schema_version")) is not int
        or payload.get("schema_version") != 2
    ):
        raise ValueError(
            f"{label}: exclusion register schema_version must be 2 (the #610 "
            "approval-receipt schema), got "
            f"{payload.get('schema_version')!r}."
        )
    _register_description(payload, label)
    exclusions = payload.get("exclusions")
    if not isinstance(exclusions, Mapping):
        raise ValueError(
            f"{label}: exclusion register must carry an 'exclusions' object."
        )
    return coerce_reviewed_exclusions(exclusions, label=label, receipt=receipt)


def parse_reference_scoped_exclusion_register[Receipt: ReviewedExclusion](
    payload: Mapping[str, object],
    *,
    label: str,
    receipt: type[Receipt] = ReviewedExclusion,
) -> dict[str, Mapping[str, Receipt]]:
    """Validate a schema-3 register: receipts keyed by the reference build.

    ``{"schema_version": 3, "description": ..., "references":
    {"<release>@<build>": {column: receipt}}}``. A gate reads only the
    receipts of the build it compares with, so a receipt earned against one
    reference build never applies to another (microcosm#1095).
    """

    expected_fields = {"schema_version", "description", "references"}
    if set(payload) != expected_fields:
        raise ValueError(
            f"{label}: exclusion register fields must be exactly "
            f"{sorted(expected_fields)}, got {sorted(payload)}."
        )
    if (
        type(payload.get("schema_version")) is not int
        or payload.get("schema_version") != 3
    ):
        raise ValueError(
            f"{label}: exclusion register schema_version must be 3 "
            "(the per-reference approval-receipt schema), got "
            f"{payload.get('schema_version')!r}."
        )
    _register_description(payload, label)
    references = payload.get("references")
    if not isinstance(references, Mapping):
        raise ValueError(
            f"{label}: exclusion register must carry a 'references' object."
        )
    result: dict[str, Mapping[str, Receipt]] = {}
    for reference, exclusions in references.items():
        if (
            not isinstance(reference, str)
            or not reference.strip()
            or reference != reference.strip()
        ):
            raise ValueError(
                f"{label}: reference names must be non-empty trimmed strings; "
                f"got {reference!r}."
            )
        result[reference] = MappingProxyType(
            coerce_reviewed_exclusions(
                exclusions, label=f"{label} reference {reference!r}", receipt=receipt
            )
        )
    return dict(sorted(result.items()))


def load_reviewed_exclusion_register[Receipt: ReviewedExclusion](
    source: str | Path | None,
    *,
    resource: str,
    package: str,
    receipt: type[Receipt] = ReviewedExclusion,
) -> dict[str, Receipt]:
    """Read and validate a schema-2 register (:func:`parse_reviewed_exclusion_register`).

    ``source`` overrides the committed default (``resource``, a JSON file
    under ``package``).
    """

    payload, label = read_register_payload(source, resource=resource, package=package)
    return parse_reviewed_exclusion_register(payload, label=label, receipt=receipt)


def load_reference_scoped_exclusion_register[Receipt: ReviewedExclusion](
    source: str | Path | None,
    *,
    resource: str,
    package: str,
    receipt: type[Receipt] = ReviewedExclusion,
) -> dict[str, Mapping[str, Receipt]]:
    """Read and validate a schema-3 register (:func:`parse_reference_scoped_exclusion_register`).

    ``source`` overrides the committed default (``resource``, a JSON file
    under ``package``).
    """

    payload, label = read_register_payload(source, resource=resource, package=package)
    return parse_reference_scoped_exclusion_register(
        payload, label=label, receipt=receipt
    )
