"""Committed exception lists for checks, in one layout for every country.

A check's exception list names the columns, targets or areas the check may
pass over, each with a complete approval receipt: the reason, who approved
it, the decision it comes from, the day it was approved and the day it
expires (tracker task 7b · 10). Every list is one JSON object:

.. code-block:: json

    {
      "schema_version": 2,
      "description": "What the list is for and which check reads it.",
      "exclusions": {
        "<key>": {
          "reason": "...",
          "approved_by": "...",
          "adjudication": "...",
          "approved_on": "YYYY-MM-DD",
          "expires_on": "YYYY-MM-DD",
          "release_lines": ["..."]
        }
      }
    }

``release_lines`` is optional: an entry that names release series applies
only on them. Each country gives the series its entries may name by
subclassing :class:`ReviewedExclusion`. A key is whatever the check looks
up (a column, a target, an area); a list whose entries are scoped to
something else, such as the UK input-mass list's reference builds, writes
that scope into the key and its loader splits it off.

The check that reads a list enforces each entry's window when it runs,
never when the list loads, so a list stays loadable on an entry's expiry
day: an entry passes over a failure from ``approved_on`` through
``expires_on``, and outside that window the check fails with a message
asking for the entry to be corrected or renewed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import ClassVar

from microcosm.build.declared_registers import ReviewWindow, canonical_date

__all__ = [
    "REVIEWED_EXCLUSION_LIST_FIELDS",
    "REVIEWED_EXCLUSION_LIST_SCHEMA_VERSION",
    "REVIEWED_EXCLUSION_OPTIONAL_FIELDS",
    "REVIEWED_EXCLUSION_RECEIPT_FIELDS",
    "ReviewedExclusion",
    "coerce_reviewed_exclusions",
    "reviewed_exclusion_list",
]

#: The schema of every committed exception list (#610's approval receipts).
REVIEWED_EXCLUSION_LIST_SCHEMA_VERSION = 2
#: The fields of an exception list, exactly.
REVIEWED_EXCLUSION_LIST_FIELDS = frozenset(
    {"schema_version", "description", "exclusions"}
)
#: The fields every entry carries.
REVIEWED_EXCLUSION_RECEIPT_FIELDS = frozenset(
    {"reason", "approved_by", "adjudication", "approved_on", "expires_on"}
)
#: The fields an entry may carry: the release series whose evidence earned it.
REVIEWED_EXCLUSION_OPTIONAL_FIELDS = frozenset({"release_lines"})


@dataclass(frozen=True)
class ReviewedExclusion:
    """One admitted exception and its complete approval receipt (#610).

    The whole record is sealed into the policy digest of the check that
    reads it, so editing an approver or extending an expiry moves that
    digest. A country subclasses it to name the release series an entry may
    name (:attr:`allowed_release_lines`) and the words its messages start
    with (:attr:`message_prefix`).
    """

    #: The release series an entry's ``release_lines`` may name; none here.
    allowed_release_lines: ClassVar[frozenset[str]] = frozenset()
    #: How a message names an entry.
    message_prefix: ClassVar[str] = "reviewed exclusion"

    reason: str
    approved_by: str
    adjudication: str
    approved_on: str
    expires_on: str
    release_lines: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        prefix = self.message_prefix
        if self.release_lines is not None:
            lines = self.release_lines
            allowed = self.allowed_release_lines
            if (
                isinstance(lines, str)
                or not isinstance(lines, tuple | list)
                or not lines
                or any(line not in allowed for line in lines)
                or len(set(lines)) != len(lines)
            ):
                raise ValueError(
                    f"{prefix} release_lines must be a non-empty list of "
                    f"distinct lines from {sorted(allowed)}; got {lines!r}."
                )
            object.__setattr__(self, "release_lines", tuple(sorted(lines)))
        for name in ("reason", "approved_by", "adjudication"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{prefix} {name} must be a non-empty string.")
            if value != value.strip():
                raise ValueError(
                    f"{prefix} {name} must not carry surrounding whitespace "
                    "(the raw value is sealed into the policy digest); got "
                    f"{value!r}."
                )
        parsed: dict[str, date] = {}
        for name in ("approved_on", "expires_on"):
            value = getattr(self, name)
            # Only the canonical spelling counts (canonical_date): the raw
            # string is sealed into the policy digest, and two spellings of
            # one date must not give two digests.
            parsed[name] = canonical_date(value)
            if parsed[name] is None:
                raise ValueError(
                    f"{prefix} {name} must be an ISO date (YYYY-MM-DD), got {value!r}."
                )
        if parsed["expires_on"] <= parsed["approved_on"]:
            raise ValueError(
                f"{prefix} expires_on must be after approved_on; got "
                f"approved_on={self.approved_on!r}, "
                f"expires_on={self.expires_on!r}."
            )

    def window(self) -> ReviewWindow:
        """The entry's review window (both days in force)."""

        return ReviewWindow(
            date.fromisoformat(self.approved_on), date.fromisoformat(self.expires_on)
        )

    def expired(self, now: date) -> bool:
        """In force through ``expires_on``; expired strictly after it."""

        return self.window().expired(now)

    def premature(self, now: date) -> bool:
        """In force from ``approved_on``; premature strictly before it."""

        return self.window().premature(now)

    def applies_on(self, line: str | None) -> bool:
        """Whether the entry is in scope on a release series.

        An entry without ``release_lines`` applies on every series. A scoped
        entry applies only where the check declares one of its series, and
        stands aside elsewhere, including where none is declared: it then
        neither passes over a failure nor reads as no longer needed, because
        that evidence never earned it. Failing closed keeps a scoped entry
        from applying where a check forgot to declare its series.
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
        # An entry without release series keeps the payload it had before
        # entries could name them, and with it every digest already pinned.
        if self.release_lines is not None:
            payload["release_lines"] = list(self.release_lines)
        return payload


def coerce_reviewed_exclusions[Receipt: ReviewedExclusion](
    values: object, *, label: str, receipt: type[Receipt]
) -> dict[str, Receipt]:
    """Validate an ``exclusions`` mapping into typed receipts, sorted by key.

    Accepts ``None`` (no entries), receipts of type ``receipt``, or the raw
    entry mappings, which are fully validated here. A receipt already of
    type ``receipt`` passes through, because the frozen dataclass validated
    its fields when it was made.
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
    fields = REVIEWED_EXCLUSION_RECEIPT_FIELDS
    optional = REVIEWED_EXCLUSION_OPTIONAL_FIELDS
    records: dict[str, Receipt] = {}
    for name, entry in values.items():
        if isinstance(entry, receipt):
            records[name] = entry
            continue
        if not isinstance(entry, Mapping):
            raise TypeError(
                f"{label} reviewed exclusion {name!r} must be an object with "
                f"fields {sorted(fields)} (schema 2); got {type(entry).__name__}."
            )
        if not fields <= set(entry) or (set(entry) - fields - optional):
            raise ValueError(
                f"{label} reviewed exclusion {name!r} fields must be exactly "
                f"{sorted(fields)}, optionally with {sorted(optional)}; got "
                f"{sorted(entry)}."
            )
        try:
            records[name] = receipt(
                **{
                    field_name: entry[field_name]
                    for field_name in sorted(set(entry) & (fields | optional))
                }
            )
        except ValueError as exc:
            raise ValueError(f"{label}: exclusion {name!r}: {exc}") from exc
    return dict(sorted(records.items()))


def reviewed_exclusion_list[Receipt: ReviewedExclusion](
    payload: object, *, label: str, receipt: type[Receipt]
) -> dict[str, Receipt]:
    """Each entry of one exception list, read from its parsed JSON.

    ``label`` names the list in messages. The list must have exactly the
    fields :data:`REVIEWED_EXCLUSION_LIST_FIELDS`, schema
    :data:`REVIEWED_EXCLUSION_LIST_SCHEMA_VERSION`, a non-empty description
    and an ``exclusions`` object; each entry is a complete receipt
    (:func:`coerce_reviewed_exclusions`).
    """

    if not isinstance(payload, Mapping):
        raise ValueError(f"{label}: exclusion register must be a JSON object.")
    expected_fields = REVIEWED_EXCLUSION_LIST_FIELDS
    if set(payload) != expected_fields:
        raise ValueError(
            f"{label}: exclusion register fields must be exactly "
            f"{sorted(expected_fields)}, got {sorted(payload)}."
        )
    schema = payload.get("schema_version")
    if type(schema) is not int or schema != REVIEWED_EXCLUSION_LIST_SCHEMA_VERSION:
        raise ValueError(
            f"{label}: exclusion register schema_version must be "
            f"{REVIEWED_EXCLUSION_LIST_SCHEMA_VERSION} (the #610 "
            f"approval-receipt schema), got {schema!r}."
        )
    description = payload.get("description")
    if not isinstance(description, str) or not description.strip():
        raise ValueError(
            f"{label}: exclusion register description must be a non-empty string."
        )
    exclusions = payload.get("exclusions")
    if not isinstance(exclusions, Mapping):
        raise ValueError(
            f"{label}: exclusion register must carry an 'exclusions' object."
        )
    return coerce_reviewed_exclusions(exclusions, label=label, receipt=receipt)
