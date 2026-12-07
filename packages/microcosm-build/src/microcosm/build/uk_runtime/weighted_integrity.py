"""UK weighted-integrity gates: input-mass parity, and the QRF tail surface.

Increment 4 of the UK parity plan (#609, under the #578 acceptance rule)
ported the two US integrity gates that were each purchased with a named
incident:

- **Input-mass parity** (#278): a rebuilt or selected artifact can zero an
  untargeted input column while every calibrated target still fits. The gate
  compares weighted per-column totals against the current build of the cut's
  own line (microcosm#1095; until then a frozen enhanced-FRS reference);
  total loss fails at any tolerance, and so does a drop past the reviewed
  share.
- **QRF tail concentration** (#462): a weighted QRF can broadcast a
  donor-tail point mass so a handful of records carry most of a column's
  shipped weighted mass while the paired count target is hit exactly. The
  tell is weighted-mass concentration, which neither support clipping nor
  count targets can see.

The QRF tail-concentration *gate* was removed in microcosm#1276. On the UK
surface its top-100 share could only bite on a column with fewer than 100
independent draws whose CGT-clone copies took it past the carrier floor, so
its verdict measured how little mass those copies carry; and at the armed
0.99947 threshold the #462 incident itself (89%) would have passed.
:func:`uk_qrf_tail_concentration_columns` stays: it is the measurement
surface of ``tools/measure_uk_weighted_integrity_baselines.py`` and of the
source-fidelity check #1276 asks for in the gate's place.

The input-mass gate reuses the shared implementation in
:mod:`microcosm.build.gates` verbatim — the UK wrapper only adds the evidence
plumbing for the national table layout, the reference identity record, and
the universal reviewed-exclusion discipline (mandatory reason, dormant
entries reported, stale entries fail).

Thresholds carry **no committed defaults**: the US numbers are calibrated to
US incidents and the #609 measurement pass has not yet adjudicated UK
boundaries. Arming the gate requires explicit policy values; once the
measurement numbers are adjudicated, the schema-4 manifest parameters should
carry the same derivation-comment discipline as the weight-ratio threshold.

What the first measurement pass against the pinned enhanced-FRS incumbent
(sha ``584ae33d…``, 2026-08-04) established, so that no later reader
reintroduces the US constants by default:

* **The US 0.75 top-share threshold is wrong for this surface.** At the US
  ``top_k=100`` / ``min_nonzero_records=500`` settings the incumbent itself
  exceeds 0.75 on 16 of the 28 checked columns. UK reported-benefit columns
  sit on small, high-intensity subpopulations, so concentrated weighted mass
  is their normal state rather than a defect.
* **No single global top-share threshold is both incumbent-compatible and
  incident-catching.** The lowest no-headroom threshold that passes the
  incumbent on a broad surface is ~0.996, which would not have caught the
  #462 incident that motivated the gate (89% of mass in 100 of 2,295
  carriers). Tightening it instead requires raising ``min_nonzero_records``
  far enough to drop half the surface.
* **The incumbent cannot supply the QRF baseline at all.** Eleven stage-1
  outputs (every ``hmrc_spi_*`` column plus ``other_investment_income``) and
  five stage-2 disability columns are absent from it, and the seven stage-1
  columns it does carry hold *survey-reported FRS values, not donor draws*.
  Concentration measured there is a different distribution from the one the
  gate exists to police, so the QRF threshold must come from a staged
  candidate where the columns are actually QRF draws.
* **A magnitude floor is not a coherent materiality filter here.** The
  reference surface mixes units: currency totals into the trillions,
  weighted person counts in the millions, and flag counts in the tens of
  thousands. Inheriting the US ``1e9`` floor would stop checking 50 of 131
  columns, including ``gift_aid`` and ``charitable_investment_gifts`` — the
  two the release input coverage manifest specifically requires
  distributional effective mass for.
  A floor of ``0.0`` still skips the three exact-zero reference columns,
  because the shared gate compares ``<=``. So ``0.0`` is the adjudicated
  floor; it is not committed as a constant yet only because a policy arms
  both thresholds together and the tolerance is still unmeasurable.
* **The certified compact is not a valid candidate against this reference,
  confirming the #609 reading of option 2.** Measured against the pinned
  incumbent it carries 8.1% less household mass (28,840,551 versus
  31,389,678), a different surface (150 columns against the reference's 131,
  22 of them candidate-only), and per-column drift with a 22.3% median and a
  578% maximum — it is a differently calibrated build, not a mass-preserving
  derivative. It also zeroes ``gift_aid`` and
  ``charitable_investment_gifts`` and lacks all eleven ``hmrc_spi_*``
  columns, because it is the *input* to the HMRC/SPI stage that fills them:
  those are stage-1 QRF outputs. Comparing the two therefore reproduces the
  #327 failure mode on the restoration surface, exactly as #609 predicted.
  Both thresholds must come from a staged candidate, whose licensed UKDS
  inputs (SPI donor SN 9422, the HMRC surface, and a raw FRS directory) are
  the remaining blocker.

The comparison production actually runs — the shipped release against the
next shipping of the same kind, the US ``_export_input_mass_gate`` pairing
whose reference #327 adjudicated to a certified release — has a measured
baseline. The only consecutive certified UK pair
(``populace-uk-2023-72aeefc-20260611``, sha ``f489b7ef…``, against
``…dd68c73-4aa4b14-20260619T023711Z``, sha ``f17306cc…``; both verified
before reading) shows:

* **The incident class this gate exists for passed cleanly.** Zero columns
  dropped, zero columns zeroed across the shipping; four columns were added
  (reported, never failing). A #278-style silent loss between certified
  releases would have failed at *any* tolerance, with no threshold judgment
  involved.
* **A drift tolerance cannot be tight yet.** The 143 shared nonzero columns
  moved with median |drift| 10.52% and maximum +2,973.71%
  (``adult_ema``), dominated by intentional reported-benefit
  repopulation. Any tolerance between 5% and 50% would have failed 22–89
  columns of a reviewed, correct shipping. The no-headroom boundary for the
  release arm is therefore the pair's exact maximum, ``29.737060`` — wide
  enough to pass every certified intentional movement, and a hard fence
  against anything larger, while the real teeth (zero/absence) are
  tolerance-independent. As consecutive same-code shippings stabilise
  toward calibration-scale drift, the boundary ratchets *down* in reviewed
  steps, never up, re-measured from each newly certified pair with the
  measurement tooling.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.declared_registers import (
    DeclaredRegisterError,
    ReviewWindow,
    canonical_date,
    read_strict_json,
)
from microcosm.build.gates import (
    GateResult,
    input_mass_parity_gate,
)
from microcosm.build.input_mass import (
    input_mass_structural_columns,
    input_mass_totals,
    without_structural_columns,
)
from microcosm.build.uk_runtime.national_frame import (
    UK_EXPORTED_WEIGHT_COLUMNS,
    UK_LINEAGE_IDENTIFIER_COLUMNS,
    UK_NATIONAL_SCHEMA,
    UK_RELEASE_LINES,
)
from microcosm.frame import Frame

__all__ = [
    "UK_DEGENERATE_EXCLUSION_REGISTER_RESOURCE",
    "UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE",
    "UK_CURRENT_BUILD_REFERENCE",
    "UK_INPUT_MASS_PARITY_GATE_NAME",
    "UK_INPUT_MASS_SKIPPED_COLUMNS",
    "UK_LOCAL_TARGET_FIT_EXCLUSION_REGISTER_RESOURCE",
    "UK_TARGET_FIT_EXCLUSION_REGISTER_RESOURCE",
    "UKInputMassParityPolicy",
    "UKInputMassReference",
    "UKCurrentBuildReference",
    "UKInputMassReferenceDescriptor",
    "UKReviewedExclusion",
    "UK_INPUT_MASS_REFERENCE_REGISTRY",
    "UK_SINCE_BASELINE_LEFT_REASONS",
    "coerce_input_mass_reference_registry",
    "coerce_reviewed_exclusions",
    "exclusion_evaluation_date",
    "load_uk_input_mass_reference",
    "load_uk_local_area_support_exclusion_register",
    "load_uk_reference_scoped_exclusion_register",
    "load_uk_reviewed_exclusion_register",
    "uk_default_input_mass_reviewed_exclusions",
    "uk_input_mass_carriers",
    "uk_input_mass_parity_gate",
    "uk_input_mass_totals",
    "uk_qrf_tail_concentration_columns",
]

UK_INPUT_MASS_PARITY_GATE_NAME = "input_mass_parity"
UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE = "input_mass_reviewed_exclusions.json"
UK_DEGENERATE_EXCLUSION_REGISTER_RESOURCE = "degenerate_reviewed_exclusions.json"
UK_TARGET_FIT_EXCLUSION_REGISTER_RESOURCE = "target_fit_reviewed_exclusions.json"
# The local-area battery's own target-fit register (microcosm#1301): keyed by
# the local gate's family/area_code/metric cell names, read by that gate only.
UK_LOCAL_TARGET_FIT_EXCLUSION_REGISTER_RESOURCE = (
    "local_target_fit_reviewed_exclusions.json"
)

#: The input-mass reference file a cut writes from its reference build
#: (microcosm#1095): schema 2 names the build and carries each column's
#: carriers. Schema 1 held the enhanced FRS's totals, which retired with it.
UK_INPUT_MASS_REFERENCE_SCHEMA_VERSION = 2
UK_INPUT_MASS_REFERENCE_KIND = "uk_input_mass_reference"
#: Why a column leaves the record of change since the baseline, where it
#: stays listed with its last ratio (round 2 of the review of
#: microcosm#1574): absent from the candidate or the reference, a zero
#: reference total (no ratio continues), or one or two source households on
#: a side (its figures are withheld).
UK_SINCE_BASELINE_LEFT_REASONS = ("absent", "zero_reference_total", "thin")

#: The columns UK input mass never totals, by name: the national schema's
#: structural columns with the UK's lineage identifiers
#: (``UK_LINEAGE_IDENTIFIER_COLUMNS``), and the exported weight columns.
#: :func:`uk_input_mass_totals` and :func:`uk_input_mass_carriers` skip them
#: on a national frame. :func:`uk_input_mass_parity_gate` drops them from
#: both sides, so a reference resolved before a column joined the set, which
#: still totals it, compares on the candidate's columns (microcosm#931).
UK_INPUT_MASS_SKIPPED_COLUMNS: frozenset[str] = input_mass_structural_columns(
    UK_NATIONAL_SCHEMA, identifiers=UK_LINEAGE_IDENTIFIER_COLUMNS
) | frozenset(UK_EXPORTED_WEIGHT_COLUMNS)


_SHA256_HEX = frozenset("0123456789abcdef")


@dataclass(frozen=True)
class UKInputMassReferenceDescriptor:
    """Named pinned reference for the UK input-mass parity comparison."""

    name: str
    filename: str
    revision: str
    sha256: str
    vintage: str
    totals_sha256: str
    scope_note: str

    def __post_init__(self) -> None:
        for field_name in (
            "name",
            "filename",
            "revision",
            "sha256",
            "vintage",
            "totals_sha256",
            "scope_note",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"UK input-mass reference descriptor {field_name} must be "
                    "a non-empty string."
                )
            if value != value.strip():
                raise ValueError(
                    f"UK input-mass reference descriptor {field_name} must not "
                    f"carry surrounding whitespace; got {value!r}."
                )
        for field_name in ("sha256", "totals_sha256"):
            value = getattr(self, field_name)
            if len(value) != 64 or any(
                character not in _SHA256_HEX for character in value
            ):
                raise ValueError(
                    f"UK input-mass reference descriptor {field_name} must be "
                    "a lowercase sha256."
                )

    @property
    def identity(self) -> dict[str, str]:
        """The schema-1 sidecar identity mapping shape."""

        return {
            "filename": self.filename,
            "revision": self.revision,
            "sha256": self.sha256,
            "vintage": self.vintage,
        }

    def spec_payload(self) -> dict[str, object]:
        """The gates.json registry entry shape."""

        return {
            "identity": self.identity,
            "totals_sha256": self.totals_sha256,
            "scope_note": self.scope_note,
        }


@dataclass(frozen=True)
class UKCurrentBuildReference:
    """The input-mass reference kind: the current build of the cut's own line.

    The spec names the kind, not a file (microcosm#1095): a cut compares its
    candidate with the build its line's ``releases.json`` named when the cut
    fetched its inputs, and every report records which build that was. The
    concrete descriptor is made from the reference file the cut wrote
    (:meth:`descriptor_for`), so the identity and totals digest the gate
    checks are the reference's own.
    """

    name: str
    scope_note: str

    def __post_init__(self) -> None:
        for field_name in ("name", "scope_note"):
            value = getattr(self, field_name)
            if (
                not isinstance(value, str)
                or not value.strip()
                or value != value.strip()
            ):
                raise ValueError(
                    f"UK input-mass reference {field_name} must be a non-empty "
                    "trimmed string."
                )

    def spec_payload(self) -> dict[str, object]:
        """The gates.json registry entry shape."""

        return {"kind": "current_build", "scope_note": self.scope_note}

    def descriptor_for(
        self, reference: UKInputMassReference
    ) -> UKInputMassReferenceDescriptor:
        if reference.label is None:
            raise ValueError(
                "The input-mass reference names no build; a cut's reference file "
                "records the build it was measured from."
            )
        return UKInputMassReferenceDescriptor(
            name=self.name,
            filename=reference.filename,
            revision=reference.revision,
            sha256=reference.sha256,
            vintage=reference.vintage,
            totals_sha256=_input_mass_reference_evidence_sha256(reference),
            scope_note=self.scope_note,
        )


UK_CURRENT_BUILD_REFERENCE = UKCurrentBuildReference(
    name="current_build",
    scope_note=(
        "The current build of the cut's own release line, as releases.json "
        "named it when the cut fetched its inputs (microcosm#1095): totals "
        "at each build's own solved weights, on the export surface."
    ),
)

UK_INPUT_MASS_REFERENCE_REGISTRY = MappingProxyType(
    {UK_CURRENT_BUILD_REFERENCE.name: UK_CURRENT_BUILD_REFERENCE}
)

_REVIEWED_EXCLUSION_FIELDS = frozenset(
    {"reason", "approved_by", "adjudication", "approved_on", "expires_on"}
)
#: An entry may name the release lines whose evidence earned it.
_REVIEWED_EXCLUSION_OPTIONAL_FIELDS = frozenset({"release_lines"})


@dataclass(frozen=True)
class UKReviewedExclusion:
    """One admitted exclusion and its complete approval receipt (#610).

    The schema is exclusion-generic: every register entry — whichever gate
    it belongs to — records the reasoning, who approved it, the adjudication
    it descends from, when it was approved, and when it expires. The whole
    record is sealed into the policy digest, so editing an approver or
    extending an expiry moves the pinned literal. The in-force window is
    enforced at gate evaluation (never at load — the policy of record stays
    loadable on its expiry date): an entry suppresses from ``approved_on``
    through ``expires_on`` and outside that window the gate fails with an
    explicit correct-or-renew message, so neither a typo'd future approval
    nor a lapsed one can suppress anything silently.
    """

    reason: str
    approved_by: str
    adjudication: str
    approved_on: str
    expires_on: str
    release_lines: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.release_lines is not None:
            lines = self.release_lines
            if (
                isinstance(lines, str)
                or not isinstance(lines, tuple | list)
                or not lines
                or any(line not in UK_RELEASE_LINES for line in lines)
                or len(set(lines)) != len(lines)
            ):
                raise ValueError(
                    "UK reviewed exclusion release_lines must be a non-empty "
                    f"list of distinct lines from {sorted(UK_RELEASE_LINES)}; "
                    f"got {lines!r}."
                )
            object.__setattr__(self, "release_lines", tuple(sorted(lines)))
        for name in ("reason", "approved_by", "adjudication"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"UK reviewed exclusion {name} must be a non-empty string."
                )
            if value != value.strip():
                raise ValueError(
                    f"UK reviewed exclusion {name} must not carry surrounding "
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
                    f"UK reviewed exclusion {name} must be an ISO date "
                    f"(YYYY-MM-DD), got {value!r}."
                )
        if parsed["expires_on"] <= parsed["approved_on"]:
            raise ValueError(
                "UK reviewed exclusion expires_on must be after approved_on; "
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


def coerce_reviewed_exclusions(
    values: object, *, label: str
) -> dict[str, UKReviewedExclusion]:
    """Validate a schema-2 exclusion mapping into typed records.

    Accepts ``None`` (no exclusions), already-typed records, or the raw
    register entry mappings. Raw entries are fully validated here;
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
    records: dict[str, UKReviewedExclusion] = {}
    for name, entry in values.items():
        if isinstance(entry, UKReviewedExclusion):
            records[name] = entry
            continue
        if not isinstance(entry, Mapping):
            raise TypeError(
                f"{label} reviewed exclusion {name!r} must be an object with "
                f"fields {sorted(_REVIEWED_EXCLUSION_FIELDS)} (schema 2); "
                f"got {type(entry).__name__}."
            )
        if not _REVIEWED_EXCLUSION_FIELDS <= set(entry) or (
            set(entry)
            - _REVIEWED_EXCLUSION_FIELDS
            - _REVIEWED_EXCLUSION_OPTIONAL_FIELDS
        ):
            raise ValueError(
                f"{label} reviewed exclusion {name!r} fields must be exactly "
                f"{sorted(_REVIEWED_EXCLUSION_FIELDS)}, optionally with "
                f"{sorted(_REVIEWED_EXCLUSION_OPTIONAL_FIELDS)}; got "
                f"{sorted(entry)}."
            )
        try:
            records[name] = UKReviewedExclusion(
                **{
                    field_name: entry[field_name]
                    for field_name in sorted(
                        set(entry)
                        & (
                            _REVIEWED_EXCLUSION_FIELDS
                            | _REVIEWED_EXCLUSION_OPTIONAL_FIELDS
                        )
                    )
                }
            )
        except ValueError as exc:
            raise ValueError(f"{label}: exclusion {name!r}: {exc}") from exc
    return dict(sorted(records.items()))


def coerce_input_mass_reference_registry(
    value: object, *, label: str
) -> dict[str, UKCurrentBuildReference]:
    """Validate the closed-world input-mass reference registry.

    Its one kind is the current build of the cut's own line
    (``{"kind": "current_build", "scope_note": ...}``); a file pinned by
    identity, as the enhanced-FRS entry was, is refused.
    """

    if not isinstance(value, Mapping) or not value:
        raise TypeError(f"{label} reference_registry must be a non-empty mapping.")
    records: dict[str, UKCurrentBuildReference] = {}
    for name, entry in value.items():
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ValueError(
                f"{label} reference_registry names must be non-empty trimmed "
                f"strings; got {name!r}."
            )
        if isinstance(entry, UKCurrentBuildReference):
            if entry.name != name:
                raise ValueError(
                    f"{label} reference_registry entry {name!r} carries "
                    f"reference name {entry.name!r}."
                )
            records[name] = entry
            continue
        if not isinstance(entry, Mapping):
            raise TypeError(
                f"{label} reference_registry entry {name!r} must be an object."
            )
        if set(entry) != {"kind", "scope_note"} or entry.get("kind") != "current_build":
            raise ValueError(
                f"{label} reference_registry entry {name!r} must be exactly "
                '{"kind": "current_build", "scope_note": ...}; a reference pinned '
                "by file identity is no longer accepted (microcosm#1095)."
            )
        records[name] = UKCurrentBuildReference(
            name=name, scope_note=entry["scope_note"]
        )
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


def _reviewed_exclusion_reasons(
    records: Mapping[str, UKReviewedExclusion],
    *,
    now: date,
) -> tuple[dict[str, str], list[str], list[str]]:
    """Project records to the shared gates' flat reasons, in-force only.

    Returns the in-force ``{column: reason}`` projection plus the sorted
    expired and premature names. Out-of-force entries are withheld so the
    underlying failure fires; the UK wrappers append the receipt context
    beside it.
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


def _expired_exclusion_failure(
    records: Mapping[str, UKReviewedExclusion],
    expired: list[str],
    *,
    family: str,
) -> str:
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


def _premature_exclusion_failure(
    records: Mapping[str, UKReviewedExclusion],
    premature: list[str],
    *,
    family: str,
) -> str:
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


def _read_register_payload(
    source: str | Path | None, *, resource: str
) -> tuple[Mapping[str, object], str]:
    if source is None:
        raw = files("microcosm.build.uk").joinpath(resource).read_text("utf-8")
        label = resource
    else:
        raw = Path(source).read_text(encoding="utf-8")
        label = str(source)

    # Duplicate keys, non-finite numbers and malformed text are refused
    # (microcosm#1759: the shared strict reader). A gate that fails closed
    # records the class of the error (gate_battery, ``evaluation_error.type``),
    # so the refusal stays a plain ValueError with the reader's text.
    try:
        payload = read_strict_json(raw, label=label)
    except DeclaredRegisterError as error:
        raise ValueError(str(error)) from error
    if not isinstance(payload, Mapping):
        raise ValueError(f"{label}: exclusion register must be a JSON object.")
    return payload, label


def load_uk_reviewed_exclusion_register(
    source: str | Path | None,
    *,
    resource: str,
) -> dict[str, UKReviewedExclusion]:
    """Load one committed reviewed-exclusion register (schema 2, #610).

    ``source`` overrides the committed default (``resource``, a JSON file
    under ``microcosm.build.uk``). The register schema is
    ``{"schema_version": 2, "description": ..., "exclusions": {column:
    {reason, approved_by, adjudication, approved_on, expires_on}}}`` — every
    entry is a complete approval receipt, re-validated by the gates so a
    register cannot bypass the discipline by construction order. Expiry is
    enforced at gate evaluation, never here.
    """

    payload, label = _read_register_payload(source, resource=resource)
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
    return coerce_reviewed_exclusions(exclusions, label=label)


def load_uk_reference_scoped_exclusion_register(
    source: str | Path | None,
    *,
    resource: str,
) -> dict[str, Mapping[str, UKReviewedExclusion]]:
    """Load the schema-3 per-reference input-mass exclusion register."""

    payload, label = _read_register_payload(source, resource=resource)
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
    description = payload.get("description")
    if not isinstance(description, str) or not description.strip():
        raise ValueError(
            f"{label}: exclusion register description must be a non-empty string."
        )
    references = payload.get("references")
    if not isinstance(references, Mapping):
        raise ValueError(
            f"{label}: exclusion register must carry a 'references' object."
        )
    result: dict[str, Mapping[str, UKReviewedExclusion]] = {}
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
                exclusions, label=f"{label} reference {reference!r}"
            )
        )
    return dict(sorted(result.items()))


def load_uk_local_area_support_exclusion_register(
    source: str | Path | None,
    *,
    resource: str = "local_area_support_exclusions.json",
) -> dict[str, dict[str, UKReviewedExclusion]]:
    """Load the schema-3 local-area support register and both approval blocks."""

    payload, label = _read_register_payload(source, resource=resource)
    expected_fields = {
        "schema_version",
        "description",
        "exclusions",
        "bound_despite_support_floor",
    }
    if set(payload) != expected_fields:
        raise ValueError(
            f"{label}: local-area support register fields must be exactly "
            f"{sorted(expected_fields)}, got {sorted(payload)}."
        )
    if (
        type(payload.get("schema_version")) is not int
        or payload.get("schema_version") != 3
    ):
        raise ValueError(
            f"{label}: local-area support register schema_version must be 3, "
            f"got {payload.get('schema_version')!r}."
        )
    description = payload.get("description")
    if not isinstance(description, str) or not description.strip():
        raise ValueError(
            f"{label}: local-area support register description must be a "
            "non-empty string."
        )
    result: dict[str, dict[str, UKReviewedExclusion]] = {}
    for block in ("exclusions", "bound_despite_support_floor"):
        entries = payload.get(block)
        if not isinstance(entries, Mapping):
            raise ValueError(
                f"{label}: local-area support register must carry a {block!r} object."
            )
        result[block] = coerce_reviewed_exclusions(entries, label=f"{label} {block!r}")
    return result


@functools.cache
def uk_default_input_mass_reviewed_exclusions() -> Mapping[
    str, Mapping[str, UKReviewedExclusion]
]:
    """Committed schema-3 per-reference input-mass exclusions."""

    return MappingProxyType(
        load_uk_reference_scoped_exclusion_register(
            None, resource=UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE
        )
    )


def _is_ratio(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= 0.0
    )


def _left_chain_ok(left: object, ratios: Mapping[str, Any]) -> bool:
    """Each column that left the chain: why, its last ratio and build."""

    return isinstance(left, Mapping) and all(
        isinstance(entry, Mapping)
        and set(entry) == {"reason", "last_ratio", "last_build"}
        and entry["reason"] in UK_SINCE_BASELINE_LEFT_REASONS
        and _is_ratio(entry["last_ratio"])
        and isinstance(entry["last_build"], str)
        and entry["last_build"].count("@") == 1
        and column not in ratios
        for column, entry in left.items()
    )


def load_uk_input_mass_reference(source: str | Path) -> UKInputMassReference:
    """Load the input-mass reference a cut wrote from its reference build.

    Schema 2: ``{"schema_version": 2, "kind": "uk_input_mass_reference",
    "label": "<release>@<build>", "identity": {filename, revision, sha256,
    vintage}, "totals": {column: weighted_total}, "carriers": {column:
    distinct source households}}``. The revision is the build, the totals
    and carriers are :func:`uk_input_mass_totals` and
    :func:`uk_input_mass_carriers` of the build's export frame at its own
    solved weights (:func:`~.cut_reference.uk_input_mass_reference_payload`). The file stays
    beside the cut's reference: its totals are licensed-data aggregates.
    """

    path = Path(source)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path}: input-mass reference must be a JSON object.")
    if payload.get("schema_version") != UK_INPUT_MASS_REFERENCE_SCHEMA_VERSION:
        raise ValueError(
            f"{path}: input-mass reference schema_version must be "
            f"{UK_INPUT_MASS_REFERENCE_SCHEMA_VERSION}, got "
            f"{payload.get('schema_version')!r}; the enhanced-FRS totals retired "
            "with microcosm#1095, so write the reference from the line's current "
            "build (tools/resolve_uk_reference.py)."
        )
    if payload.get("kind") != UK_INPUT_MASS_REFERENCE_KIND:
        raise ValueError(
            f"{path}: input-mass reference kind must be {UK_INPUT_MASS_REFERENCE_KIND!r}."
        )
    identity = payload.get("identity")
    if not isinstance(identity, Mapping):
        raise ValueError(f"{path}: input-mass reference needs an 'identity' object.")
    totals = payload.get("totals")
    carriers = payload.get("carriers")
    if not isinstance(totals, Mapping) or not isinstance(carriers, Mapping):
        raise ValueError(
            f"{path}: input-mass reference needs 'totals' and 'carriers' objects."
        )
    label = payload.get("label")
    if not isinstance(label, str) or label.count("@") != 1:
        raise ValueError(
            f"{path}: input-mass reference label must be <release>@<build>."
        )
    if label.split("@", 1)[1] != identity.get("revision"):
        raise ValueError(
            f"{path}: input-mass reference label {label!r} does not name the "
            f"build its identity records ({identity.get('revision')!r})."
        )
    since_baseline = payload.get("since_baseline")
    if since_baseline is not None:
        ratios = (
            since_baseline.get("ratios")
            if isinstance(since_baseline, Mapping)
            else None
        )
        baseline = (
            since_baseline.get("baseline")
            if isinstance(since_baseline, Mapping)
            else None
        )
        left = (
            since_baseline.get("left") if isinstance(since_baseline, Mapping) else None
        )
        if (
            not isinstance(baseline, str)
            or baseline.count("@") != 1
            or not isinstance(ratios, Mapping)
            or not all(_is_ratio(value) for value in ratios.values())
            or not _left_chain_ok(left, ratios)
        ):
            raise ValueError(
                f"{path}: since_baseline names its baseline <release>@<build>, "
                "a finite, non-negative ratio per column, and the columns that "
                "left the chain, each with its reason, last ratio and last build."
            )
        since_baseline = {
            "baseline": baseline,
            "ratios": {str(name): float(value) for name, value in ratios.items()},
            "left": {
                str(name): {
                    "reason": str(entry["reason"]),
                    "last_ratio": float(entry["last_ratio"]),
                    "last_build": str(entry["last_build"]),
                }
                for name, entry in left.items()
            },
        }
    return UKInputMassReference(
        totals=dict(totals),
        filename=str(identity.get("filename", "")),
        revision=str(identity.get("revision", "")),
        sha256=str(identity.get("sha256", "")),
        vintage=str(identity.get("vintage", "")),
        label=label,
        carriers=dict(carriers),
        since_baseline=since_baseline,
    )


@dataclass(frozen=True)
class UKInputMassReference:
    """Frozen reference totals and pinned identity for input-mass parity.

    The reference choice is load-bearing (#327): comparing a calibrated
    artifact against a raw base flags correct target-aligned drift as
    failure, so callers must name exactly which frozen artifact the totals
    were measured from. The identity is recorded in the gate details and
    bound into the terminal report's evidence digest.
    """

    totals: Mapping[str, float]
    filename: str
    revision: str
    sha256: str
    vintage: str
    label: str | None = None
    carriers: Mapping[str, int] | None = None
    #: The reference's own change since a fixed baseline, which the gate
    #: continues: ``{"baseline": "<release>@<build>", "ratios": {column:
    #: total / baseline total}, "left": {column: {"reason", "last_ratio",
    #: "last_build"}}}`` (the review of microcosm#1574).
    since_baseline: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.carriers is not None:
            carriers: dict[str, int] = {}
            for name, count in self.carriers.items():
                if type(count) is not int or count < 0:
                    raise ValueError(
                        "UK input-mass reference carriers must be non-negative "
                        f"integers; got {name!r} -> {count!r}."
                    )
                carriers[str(name)] = count
            object.__setattr__(
                self, "carriers", MappingProxyType(dict(sorted(carriers.items())))
            )
        if not isinstance(self.totals, Mapping) or not self.totals:
            raise ValueError(
                "UK input-mass reference totals must be a non-empty mapping."
            )
        normalized: dict[str, float] = {}
        for name, total in self.totals.items():
            column = str(name)
            value = float(total)
            if not column or not math.isfinite(value):
                raise ValueError(
                    "UK input-mass reference totals must map non-empty column "
                    f"names to finite totals; got {name!r} -> {total!r}."
                )
            normalized[column] = value
        object.__setattr__(
            self, "totals", MappingProxyType(dict(sorted(normalized.items())))
        )
        for field_name in ("filename", "revision", "vintage"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"UK input-mass reference {field_name} must be non-empty."
                )
        if (
            not isinstance(self.sha256, str)
            or len(self.sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.sha256)
        ):
            raise ValueError(
                "UK input-mass reference sha256 must be a lowercase sha256."
            )

    @property
    def identity(self) -> dict[str, str]:
        return {
            "filename": self.filename,
            "revision": self.revision,
            "sha256": self.sha256,
            "vintage": self.vintage,
        }


def _input_mass_reference_evidence_sha256(
    reference: UKInputMassReference,
) -> str:
    payload = {
        "reference": {
            "identity": reference.identity,
            "totals": {name: float(total) for name, total in reference.totals.items()},
        }
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _validate_input_mass_reference_for_descriptor(
    reference: UKInputMassReference,
    descriptor: UKInputMassReferenceDescriptor,
) -> None:
    if not isinstance(descriptor, UKInputMassReferenceDescriptor):
        raise TypeError("descriptor must be UKInputMassReferenceDescriptor.")
    expected_identity = descriptor.identity
    if reference.identity != expected_identity:
        raise ValueError(
            "UK input-mass reference identity must match the reviewed "
            f"{descriptor.name}; expected {expected_identity}, got "
            f"{reference.identity}."
        )
    observed_digest = _input_mass_reference_evidence_sha256(reference)
    if observed_digest != descriptor.totals_sha256:
        raise ValueError(
            "UK input-mass reference totals must match the reviewed "
            f"{descriptor.name}; expected canonical evidence sha256 "
            f"{descriptor.totals_sha256}, got {observed_digest}."
        )


@dataclass(frozen=True)
class UKInputMassParityPolicy:
    """Reviewed thresholds and exclusion register for input-mass parity.

    There are deliberately no defaults: the US tolerances (0.5 relative, a
    $1e9 USD floor over a 337k-record pool) are calibrated to US incidents
    and dollar scales. UK values are measured between consecutive certified
    builds of a line, the current build being the reference (microcosm#1095),
    and are recorded with their derivation when committed.
    """

    relative_tolerance: float
    minimum_reference_total: float
    #: The largest share of its reference total a column's total may lose
    #: (microcosm#1095): with a symmetric tolerance above one, the drift test
    #: alone fails no drop short of zero.
    maximum_relative_drop: float
    reviewed_exclusions: Mapping[str, UKReviewedExclusion] = field(default_factory=dict)

    def __post_init__(self) -> None:
        tolerance = float(self.relative_tolerance)
        floor = float(self.minimum_reference_total)
        drop = float(self.maximum_relative_drop)
        if not math.isfinite(drop) or not 0.0 <= drop <= 1.0:
            raise ValueError(
                "UK input-mass maximum_relative_drop must be a share in [0, 1], "
                f"got {self.maximum_relative_drop!r}."
            )
        object.__setattr__(self, "maximum_relative_drop", drop)
        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError(
                "UK input-mass relative_tolerance must be finite and "
                f"non-negative, got {self.relative_tolerance!r}."
            )
        if not math.isfinite(floor) or floor < 0.0:
            raise ValueError(
                "UK input-mass minimum_reference_total must be finite and "
                f"non-negative, got {self.minimum_reference_total!r}."
            )
        object.__setattr__(self, "relative_tolerance", tolerance)
        object.__setattr__(self, "minimum_reference_total", floor)
        object.__setattr__(
            self,
            "reviewed_exclusions",
            MappingProxyType(
                coerce_reviewed_exclusions(
                    self.reviewed_exclusions, label="UK input-mass"
                )
            ),
        )

    def policy_payload(self) -> dict[str, object]:
        return {
            "relative_tolerance": self.relative_tolerance,
            "minimum_reference_total": self.minimum_reference_total,
            "maximum_relative_drop": self.maximum_relative_drop,
            "reviewed_exclusions": {
                name: record.policy_payload()
                for name, record in sorted(self.reviewed_exclusions.items())
            },
        }


def uk_input_mass_totals(
    frame: Frame,
    *,
    columns: Iterable[str] | None = None,
) -> dict[str, float]:
    """Weighted totals of the national frame's numeric and boolean columns.

    A thin UK wrapper over the shared
    :func:`microcosm.build.input_mass.input_mass_totals`: keys are flat frame
    column names (the frame enforces global uniqueness across entity tables),
    and the exported weight columns are removed after the shared helper runs —
    the weight vector is plumbing, not mass, but it is a real engine-known
    column on the UK frame, so neither the schema-derived structural set nor
    a caller's ``columns`` allowlist can be trusted to exclude it. The UK's
    lineage identifiers (``UK_LINEAGE_IDENTIFIER_COLUMNS``: build ids, source
    ids and the true source) are skipped as structural, as entity ids are
    (microcosm#931).
    """

    totals = input_mass_totals(
        frame, columns=columns, identifiers=UK_LINEAGE_IDENTIFIER_COLUMNS
    )
    for column in UK_EXPORTED_WEIGHT_COLUMNS:
        totals.pop(column, None)
    return totals


def uk_input_mass_carriers(
    frame: Frame,
    *,
    columns: Iterable[str] | None = None,
) -> dict[str, int]:
    """Distinct source households carrying each column :func:`uk_input_mass_totals` sums.

    A column's carriers are the distinct true source households
    (``source_household_id``, read by
    :func:`~microcosm.build.uk_runtime.receipt_counts.source_household_ids`;
    microcosm#931) among rows of positive weight whose value is nonzero (a
    boolean: ``True``), counted as the stage receipts count support
    (:func:`~microcosm.build.uk_runtime.receipt_counts.distinct_count`):
    support copies and clones repeat their source household, so they count
    once. A person or benefit unit row counts its household's source. A
    figure resting on fewer than ``UK_DISCLOSURE_FLOOR`` carriers is withheld
    from what a report prints (microcosm#1095).
    """

    from microcosm.build.uk_runtime.receipt_counts import (
        distinct_count,
        source_household_ids,
    )

    schema = frame.schema
    household = frame.table("household")
    household_sources = pd.Series(
        source_household_ids(household, stage="input-mass carriers"),
        index=household[schema.id_column("household")].to_numpy(),
    )
    person = frame.table("person")
    person_sources = household_sources.reindex(
        person[schema.membership_column("household")].to_numpy()
    ).to_numpy()
    benunit_sources = None
    if "benunit" in frame.entities:
        first_member = (
            pd.DataFrame(
                {
                    "benunit": person[schema.membership_column("benunit")].to_numpy(),
                    "source": person_sources,
                }
            )
            .drop_duplicates("benunit")
            .set_index("benunit")["source"]
        )
        benunit_sources = first_member.reindex(
            frame.table("benunit")[schema.id_column("benunit")].to_numpy()
        ).to_numpy()
    sources_by_entity = {
        "household": household_sources.to_numpy(),
        "person": person_sources,
        "benunit": benunit_sources,
    }
    structural = input_mass_structural_columns(
        schema, identifiers=UK_LINEAGE_IDENTIFIER_COLUMNS
    )
    requested = None if columns is None else {str(name) for name in columns}
    carriers: dict[str, int] = {}
    for entity in frame.entities:
        sources = sources_by_entity.get(entity)
        if sources is None:
            continue
        table = frame.table(entity)
        weights = np.asarray(frame.resolve_weights(entity).values, dtype=np.float64)
        for column in table.columns:
            if column in structural or column in UK_EXPORTED_WEIGHT_COLUMNS:
                continue
            if requested is not None and column not in requested:
                continue
            values = table[column]
            if pd.api.types.is_bool_dtype(values):
                nonzero = values.fillna(False).to_numpy(dtype=bool)
            elif pd.api.types.is_numeric_dtype(values):
                numeric = pd.to_numeric(values, errors="coerce").fillna(0.0)
                nonzero = numeric.to_numpy(dtype=np.float64) != 0.0
            else:
                continue
            carriers[column] = distinct_count(sources, nonzero, weights)
    return carriers


def _thin_columns(
    candidate_carriers: Mapping[str, int] | None,
    reference_carriers: Mapping[str, int] | None,
) -> frozenset[str]:
    """Columns one or two source households carry on either side."""

    from microcosm.build.uk_runtime.receipt_counts import UK_DISCLOSURE_FLOOR

    if candidate_carriers is None or reference_carriers is None:
        return frozenset()
    return frozenset(
        column
        for column in set(candidate_carriers) | set(reference_carriers)
        if any(
            0 < count < UK_DISCLOSURE_FLOOR
            for count in (
                candidate_carriers.get(column),
                reference_carriers.get(column),
            )
            if count is not None
        )
    )


def _thin_reference_columns(
    reference_carriers: Mapping[str, int] | None,
) -> frozenset[str]:
    """Columns one or two source households carry on the reference side."""

    from microcosm.build.uk_runtime.receipt_counts import UK_DISCLOSURE_FLOOR

    if reference_carriers is None:
        return frozenset()
    return frozenset(
        column
        for column, count in reference_carriers.items()
        if 0 < count < UK_DISCLOSURE_FLOOR
    )


def _excess_drops(
    candidate_totals: Mapping[str, float],
    reference_totals: Mapping[str, float],
    *,
    maximum_relative_drop: float,
    minimum_reference_total: float,
) -> dict[str, float]:
    """Columns whose total fell by more than the reviewed share of the reference's.

    Drift is the shared gate's, signed: ``(candidate - reference) /
    |reference|``. A column absent from the candidate or at exactly zero is
    the shared gate's failure already, and a reference total at or below the
    floor is skipped as the shared gate skips it.
    """

    drops: dict[str, float] = {}
    for column, reference_total in reference_totals.items():
        reference_total = float(reference_total)
        if abs(reference_total) <= minimum_reference_total:
            continue
        if column not in candidate_totals:
            continue
        candidate_total = float(candidate_totals[column])
        if candidate_total == 0.0:
            continue
        drift = (candidate_total - reference_total) / abs(reference_total)
        if drift < -maximum_relative_drop:
            drops[str(column)] = drift
    return drops


def _since_baseline(
    candidate_totals: Mapping[str, float],
    reference: UKInputMassReference,
    thin: frozenset[str],
) -> dict[str, Any] | None:
    """Continue the reference's change since the baseline, or None without one.

    A column leaves the chain where its ratio cannot be continued: absent on
    a side, a zero reference total, or one or two source households on a
    side (its figures are withheld). It stays listed, with the reason and
    the last ratio the chain recorded for it, as of the reference, and the
    reference's own list carries forward (round 2 of the review of
    microcosm#1574): a column driven down and then dropped, or carried to
    zero under a reviewed exclusion, does not vanish from the record. The
    last ratio is one the reference's own certification already recorded,
    so the list adds no figure.
    """

    chain = reference.since_baseline
    if not chain:
        return None
    ratios: dict[str, float] = {}
    left: dict[str, dict[str, Any]] = {
        column: dict(entry) for column, entry in chain["left"].items()
    }
    for column, ratio in chain["ratios"].items():
        reference_total = reference.totals.get(column)
        candidate_total = candidate_totals.get(column)
        if reference_total is None or candidate_total is None:
            reason = "absent"
        elif float(reference_total) == 0.0:
            reason = "zero_reference_total"
        elif column in thin:
            reason = "thin"
        else:
            ratios[column] = (
                float(ratio) * float(candidate_total) / float(reference_total)
            )
            continue
        left[column] = {
            "reason": reason,
            "last_ratio": float(ratio),
            "last_build": reference.label,
        }
    return {
        "baseline": chain["baseline"],
        "ratios": dict(sorted(ratios.items())),
        "left": dict(sorted(left.items())),
    }


def _withheld_failure(message: str, thin: frozenset[str]) -> str:
    column = message.split(":", 1)[0]
    if column not in thin:
        return message
    return (
        f"{column}: its mass check failed on a column one or two source "
        "households carry on one side; the figures are withheld."
    )


def uk_input_mass_parity_gate(
    candidate_totals: Mapping[str, float],
    reference: UKInputMassReference,
    *,
    descriptor: UKInputMassReferenceDescriptor,
    policy: UKInputMassParityPolicy,
    candidate_name: str = "uk_release_candidate",
    now: date | None = None,
    candidate_carriers: Mapping[str, int] | None = None,
) -> GateResult:
    """Require persisted UK input mass to survive against the reference.

    Wraps :func:`microcosm.build.gates.input_mass_parity_gate` verbatim — a
    zero candidate total fails at any tolerance (the #278 signature),
    candidate-only columns are reported and never fail, and near-zero
    reference columns are skipped — and adds the universal exclusion
    discipline the shared gate lacks: an exclusion whose column is now
    within tolerance is stale and **fails**; an exclusion outside the audited
    surface (absent from the reference, or below the reference floor) is
    dormant and reported.

    Given both sides' carriers (``candidate_carriers`` and the reference's
    own), a column one or two source households carry on the candidate side
    is still checked, but its figures never reach the report: its failure
    reads by name, and it leaves ``worst_drifts`` for
    ``withheld_thin_columns`` (UKDS disclosure control, microcosm#1095). A
    column one or two source households carry on the reference side is not
    judged at all: a total that rests on one or two households is no
    population mass to hold a candidate to. Its figures are withheld as
    well, it is named in ``unjudged_thin_reference_columns``, and an
    exclusion on it is dormant (microcosm#1765). The reference's carriers
    alone decide this.

    The shared gate's tolerance is symmetric, so above one it fails no drop
    short of zero; ``policy.maximum_relative_drop`` bounds how much of its
    reference total a column may lose (microcosm#1095). A reviewed exclusion
    covers both checks, and is stale only if the column passes both.

    No check compares a column of ``UK_INPUT_MASS_SKIPPED_COLUMNS``. The
    shared gate drops them from both sides, and so does every check here:
    the drop limit, the exclusion discipline, the carriers and the record
    since the baseline. A reference resolved before the lineage identifiers
    joined the set still totals them, and they are not lost mass
    (microcosm#931). A baseline chain that holds them records them as left,
    with the reason ``absent``.
    """

    if not isinstance(reference, UKInputMassReference):
        raise TypeError("reference must be UKInputMassReference.")
    if not isinstance(descriptor, UKInputMassReferenceDescriptor):
        raise TypeError("descriptor must be UKInputMassReferenceDescriptor.")
    if not isinstance(policy, UKInputMassParityPolicy):
        raise TypeError("policy must be UKInputMassParityPolicy.")
    _validate_input_mass_reference_for_descriptor(reference, descriptor)
    evaluated_on = exclusion_evaluation_date(now)
    records = dict(policy.reviewed_exclusions)
    exclusions, expired, premature = _reviewed_exclusion_reasons(
        records, now=evaluated_on
    )
    unjudged = _thin_reference_columns(
        None
        if reference.carriers is None
        else without_structural_columns(
            reference.carriers, UK_INPUT_MASS_SKIPPED_COLUMNS
        )
    )
    judged_candidate = {
        column: total
        for column, total in candidate_totals.items()
        if column not in unjudged
    }
    judged_reference = {
        column: total
        for column, total in reference.totals.items()
        if column not in unjudged
    }
    base = input_mass_parity_gate(
        judged_candidate,
        judged_reference,
        candidate_name=candidate_name,
        reference_name=reference.filename,
        relative_tolerance=policy.relative_tolerance,
        minimum_reference_total=policy.minimum_reference_total,
        reviewed_exclusions=exclusions,
        structural_columns=UK_INPUT_MASS_SKIPPED_COLUMNS,
    )
    # The checks below read the columns the shared gate compared: both sides
    # less the columns UK input mass never totals (microcosm#931).
    skipped = UK_INPUT_MASS_SKIPPED_COLUMNS
    candidate = without_structural_columns(candidate_totals, skipped)
    reference_totals = without_structural_columns(reference.totals, skipped)
    judged_candidate = without_structural_columns(judged_candidate, skipped)
    judged_reference = without_structural_columns(judged_reference, skipped)
    all_drops = _excess_drops(
        judged_candidate,
        judged_reference,
        maximum_relative_drop=policy.maximum_relative_drop,
        minimum_reference_total=policy.minimum_reference_total,
    )
    drops = {
        column: drift for column, drift in all_drops.items() if column not in exclusions
    }

    stale: list[str] = []
    dormant: list[str] = []
    for column in sorted(exclusions):
        if column not in judged_reference:
            dormant.append(column)
            continue
        if abs(judged_reference[column]) <= policy.minimum_reference_total:
            dormant.append(column)
            continue
        # Re-check the single excluded column without its exclusion, reusing
        # the shared gate's exact semantics (zero-fail, drift, absence).
        probe = input_mass_parity_gate(
            ({column: judged_candidate[column]} if column in judged_candidate else {}),
            {column: judged_reference[column]},
            candidate_name=candidate_name,
            reference_name=reference.filename,
            relative_tolerance=policy.relative_tolerance,
            minimum_reference_total=policy.minimum_reference_total,
        )
        # Stale only if the column passes the drop limit too.
        if probe.passed and column not in all_drops:
            stale.append(column)

    thin = (
        _thin_columns(
            *(
                None
                if carriers is None
                else without_structural_columns(carriers, skipped)
                for carriers in (candidate_carriers, reference.carriers)
            )
        )
        | unjudged
    )
    since_baseline = _since_baseline(candidate, reference, thin)
    failures = [_withheld_failure(message, thin) for message in base.failures]
    for column, drift in sorted(drops.items()):
        failures.append(
            _withheld_failure(
                f"{column}: {candidate_name} total fell by {-drift:.6g} of the "
                f"reference's, beyond the reviewed maximum drop "
                f"{policy.maximum_relative_drop:.6g}.",
                thin,
            )
        )
    if stale:
        failures.append(
            "Stale reviewed input-mass exclusions — the column is within "
            f"tolerance now, remove the exclusion: {stale}."
        )
    if expired:
        failures.append(
            _expired_exclusion_failure(records, expired, family="input-mass")
        )
    if premature:
        failures.append(
            _premature_exclusion_failure(records, premature, family="input-mass")
        )
    return GateResult(
        name=UK_INPUT_MASS_PARITY_GATE_NAME,
        passed=not failures,
        failures=tuple(failures),
        details={
            **dict(base.details),
            "worst_drifts": {
                name: drift
                for name, drift in dict(base.details["worst_drifts"]).items()
                if name not in thin
            },
            "withheld_thin_columns": sorted(
                thin & (set(reference_totals) | set(candidate))
            ),
            # Names only: thin on the reference side, so not judged.
            "unjudged_thin_reference_columns": sorted(
                unjudged & (set(reference_totals) | set(candidate))
            ),
            "maximum_relative_drop": policy.maximum_relative_drop,
            # Names only: a column's drift is in worst_drifts unless it is thin.
            "excess_drops": sorted(drops),
            # Each column's total as a ratio of the fixed baseline's, the
            # reference's ratio times this comparison's: a record, no verdict.
            **({"since_baseline": since_baseline} if since_baseline else {}),
            "stale_exclusions": stale,
            "dormant_exclusions": dormant,
            "expired_exclusions": expired,
            "premature_exclusions": premature,
            "exclusions_evaluated_on": evaluated_on.isoformat(),
            "reference": descriptor.name,
            "reference_scope_note": descriptor.scope_note,
            "reference_identity": reference.identity,
            "reference_label": reference.label,
        },
    )


def uk_qrf_tail_concentration_columns(
    frame: Frame,
    *,
    output_columns: Iterable[str] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, object]]:
    """Assemble per-column weighted evidence for the declared QRF surface.

    No release gate reads it since microcosm#1276 removed the tail gate; the
    weighted-integrity baselines tool and the #1276 redesign measure on it.
    The surface defaults to every output declared by a
    ``fit_weighted_qrf_stage*`` operation in the HMRC source manifest, less the
    report columns ``spi_benefit_coherence`` replaces on every SPI-channel row
    (microcosm#1100, read from that stage's declaration): after it those
    columns hold only FRS respondents' own reports, no forest draw, so the
    #462 broadcast cannot occur in them. They are listed in the surface as
    ``superseded_by_spi_benefit_coherence``.
    Unlike the US wrapper, there is **no sparsity filter**: on the UK staging
    pool the SPI channel is a large fraction of all persons, so a
    nonzero-share cutoff would silently skip exactly the columns where the
    risk lives (#609). Every declared, present, numeric output is returned.
    """

    if output_columns is None:
        # Lazy import: the source-contract module owns manifest knowledge and
        # pulls in the full HMRC runtime, which this module must not require
        # at import time.
        from microcosm.build.uk_runtime.hmrc_source_contract import (
            uk_hmrc_weighted_qrf_output_columns,
            uk_spi_coherence_superseded_columns,
        )

        superseded_columns = set(uk_spi_coherence_superseded_columns())
        all_declared = uk_hmrc_weighted_qrf_output_columns()
        declared = tuple(c for c in all_declared if c not in superseded_columns)
        superseded = [c for c in all_declared if c in superseded_columns]
    else:
        declared = tuple(str(name) for name in output_columns)
        superseded = []
    if not declared:
        raise ValueError("UK QRF tail-concentration surface must be non-empty.")

    person = frame.table("person")
    person_weights = np.asarray(
        frame.resolve_weights("person").values, dtype=np.float64
    )
    values: dict[str, np.ndarray] = {}
    weights: dict[str, np.ndarray] = {}
    checked: list[str] = []
    absent: list[str] = []
    non_numeric: list[str] = []
    for column in declared:
        if column not in person.columns:
            absent.append(column)
            values[column] = np.array([], dtype=np.float64)
            weights[column] = np.array([], dtype=np.float64)
            continue
        series = person[column]
        if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(
            series
        ):
            non_numeric.append(column)
            values[column] = np.array([], dtype=np.float64)
            weights[column] = np.array([], dtype=np.float64)
            continue
        numeric = pd.to_numeric(series, errors="coerce").fillna(0.0)
        values[column] = numeric.to_numpy(dtype=np.float64)
        weights[column] = person_weights
        checked.append(column)
    surface: dict[str, object] = {
        "declared_qrf_outputs": len(declared),
        "checked_columns": sorted(checked),
        "absent_columns": absent,
        "non_numeric_columns": non_numeric,
        "density_filter": "none: every declared output is checked (#609)",
        "superseded_by_spi_benefit_coherence": superseded,
    }
    return values, weights, surface
