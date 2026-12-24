"""Input-mass parity against the current build of a release line, for any country.

A rebuilt artifact can zero or drain an input column no target binds while
every calibrated target still fits (microcosm#278). The gate compares the
candidate's weighted per-column totals with those of the current build of
its own release line, as the Hub's ``releases.json`` names it when the run
resolves its inputs (microcosm#1095). The design was the UK's
(:mod:`microcosm.build.uk_runtime.weighted_integrity`); it is shared so the
US and every later country run one rule (microcosm#2088, María's ruling of
15 December 2026). A country declares its values, its receipts and its
columns; this module holds the rule.

For each reference column, after the declared structural columns leave both
sides (identifiers and codes are not mass):

1. a reference total at or below the floor is not judged;
2. a receipt in force for this reference build excludes the column. It is
   *stale*, and fails, when the column passes without it; it is *dormant*,
   and reported, when the reference does not carry the column or carries it
   at or below the floor;
3. a column absent from the candidate fails;
4. a candidate total of exactly zero fails at any tolerance (#278);
5. ``|drift| > relative_tolerance`` fails, with ``drift = (candidate -
   reference) / |reference|``;
6. ``drift < -maximum_relative_drop`` fails: with a tolerance above one, the
   symmetric band alone fails no drop short of zero;
7. an expired or premature receipt fails.

The reference is the record the run resolved, checked against its
descriptor (identity and a digest of its totals) before any total is read.
A country with a disclosure rule on small cells declares it as
:class:`CarrierWithholding`: a column carried by fewer distinct units than
its floor is still judged on the candidate side but its figures leave the
report, and one that thin on the reference side is not judged at all.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

from microcosm.build.gates import GateResult, input_mass_parity_gate
from microcosm.build.input_mass import without_structural_columns
from microcosm.build.reviewed_exclusions import (
    ReviewedExclusion,
    coerce_reviewed_exclusions,
    exclusion_evaluation_date,
    expired_exclusion_failure,
    in_force_exclusion_reasons,
    premature_exclusion_failure,
)

__all__ = [
    "INPUT_MASS_COLUMN_CLASSES",
    "INPUT_MASS_FAILING_CLASSES",
    "INPUT_MASS_PARITY_GATE_NAME",
    "INPUT_MASS_REFERENCE_SCHEMA_VERSION",
    "INPUT_MASS_VALUE_METHOD",
    "NO_COMPARISON_TERMS",
    "SINCE_BASELINE_LEFT_REASONS",
    "CarrierWithholding",
    "ColumnComparison",
    "ComparisonTerms",
    "CurrentBuildReference",
    "InputMassParityPolicy",
    "InputMassReference",
    "InputMassReferenceDescriptor",
    "InputMassValueProposal",
    "SplitTerm",
    "SummedTerm",
    "TermCarriers",
    "classify_input_mass_columns",
    "coerce_input_mass_reference_registry",
    "continue_since_baseline",
    "current_build_input_mass_parity_gate",
    "excess_drops",
    "input_mass_drift_table",
    "input_mass_reference_evidence_sha256",
    "load_input_mass_reference",
    "propose_input_mass_values",
    "split_counts_both",
    "thin_columns",
    "thin_reference_columns",
    "validate_input_mass_reference_for_descriptor",
]

INPUT_MASS_PARITY_GATE_NAME = "input_mass_parity"

#: The input-mass reference file a run writes from its reference build
#: (microcosm#1095): schema 2 names the build. Schema 1 held the enhanced
#: FRS's totals, which retired with it.
INPUT_MASS_REFERENCE_SCHEMA_VERSION = 2

#: Why a column leaves the record of change since the baseline, where it
#: stays listed with its last ratio (round 2 of the review of
#: microcosm#1574): absent from the candidate or the reference, a zero
#: reference total (no ratio continues), or a thin column on a side (its
#: figures are withheld).
SINCE_BASELINE_LEFT_REASONS = ("absent", "zero_reference_total", "thin")

_SHA256_HEX = frozenset("0123456789abcdef")


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in _SHA256_HEX for character in value)
    )


@dataclass(frozen=True)
class InputMassReferenceDescriptor:
    """The reviewed identity of one input-mass reference.

    :meth:`CurrentBuildReference.descriptor_for` makes it from the reference
    file a run wrote, so the identity and the totals digest the gate checks
    are the reference's own.
    """

    name: str
    filename: str
    revision: str
    sha256: str
    vintage: str
    totals_sha256: str
    scope_note: str

    message_label: ClassVar[str] = "Input-mass reference descriptor"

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
                    f"{self.message_label} {field_name} must be a non-empty string."
                )
            if value != value.strip():
                raise ValueError(
                    f"{self.message_label} {field_name} must not "
                    f"carry surrounding whitespace; got {value!r}."
                )
        for field_name in ("sha256", "totals_sha256"):
            if not _is_sha256(getattr(self, field_name)):
                raise ValueError(
                    f"{self.message_label} {field_name} must be a lowercase sha256."
                )

    @property
    def identity(self) -> dict[str, str]:
        """The sidecar identity mapping shape."""

        return {
            "filename": self.filename,
            "revision": self.revision,
            "sha256": self.sha256,
            "vintage": self.vintage,
        }

    def spec_payload(self) -> dict[str, object]:
        """The checks.json registry entry shape."""

        return {
            "identity": self.identity,
            "totals_sha256": self.totals_sha256,
            "scope_note": self.scope_note,
        }


@dataclass(frozen=True)
class InputMassReference:
    """A reference build's totals and identity for input-mass parity.

    The reference choice is load-bearing (#327): comparing a calibrated
    artifact against a raw base flags correct target-aligned drift as
    failure, so callers must name exactly which build the totals were
    measured from. The identity is recorded in the gate details and bound
    into the report's evidence digest.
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

    message_label: ClassVar[str] = "Input-mass reference"

    def __post_init__(self) -> None:
        if self.carriers is not None:
            carriers: dict[str, int] = {}
            for name, count in self.carriers.items():
                if type(count) is not int or count < 0:
                    raise ValueError(
                        f"{self.message_label} carriers must be non-negative "
                        f"integers; got {name!r} -> {count!r}."
                    )
                carriers[str(name)] = count
            object.__setattr__(
                self, "carriers", MappingProxyType(dict(sorted(carriers.items())))
            )
        if not isinstance(self.totals, Mapping) or not self.totals:
            raise ValueError(
                f"{self.message_label} totals must be a non-empty mapping."
            )
        normalized: dict[str, float] = {}
        for name, total in self.totals.items():
            column = str(name)
            value = float(total)
            if not column or not math.isfinite(value):
                raise ValueError(
                    f"{self.message_label} totals must map non-empty column "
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
                    f"{self.message_label} {field_name} must be non-empty."
                )
        if not _is_sha256(self.sha256):
            raise ValueError(f"{self.message_label} sha256 must be a lowercase sha256.")

    @property
    def identity(self) -> dict[str, str]:
        return {
            "filename": self.filename,
            "revision": self.revision,
            "sha256": self.sha256,
            "vintage": self.vintage,
        }


def input_mass_reference_evidence_sha256(reference: InputMassReference) -> str:
    """The canonical digest of a reference's identity and totals."""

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


@dataclass(frozen=True)
class CurrentBuildReference:
    """The input-mass reference kind: the current build of the run's own line.

    The spec names the kind, not a file (microcosm#1095): a run compares its
    candidate with the build its line's ``releases.json`` named when the run
    resolved its inputs, and every report records which build that was. The
    concrete descriptor is made from the reference file the run wrote
    (:meth:`descriptor_for`).
    """

    name: str
    scope_note: str

    message_label: ClassVar[str] = "Input-mass reference"
    descriptor_class: ClassVar[type[InputMassReferenceDescriptor]] = (
        InputMassReferenceDescriptor
    )
    no_build_message: ClassVar[str] = (
        "The input-mass reference names no build; a run's reference file "
        "records the build it was measured from."
    )

    def __post_init__(self) -> None:
        for field_name in ("name", "scope_note"):
            value = getattr(self, field_name)
            if (
                not isinstance(value, str)
                or not value.strip()
                or value != value.strip()
            ):
                raise ValueError(
                    f"{self.message_label} {field_name} must be a non-empty "
                    "trimmed string."
                )

    def spec_payload(self) -> dict[str, object]:
        """The checks.json registry entry shape."""

        return {"kind": "current_build", "scope_note": self.scope_note}

    def descriptor_for(
        self, reference: InputMassReference
    ) -> InputMassReferenceDescriptor:
        if reference.label is None:
            raise ValueError(self.no_build_message)
        return self.descriptor_class(
            name=self.name,
            filename=reference.filename,
            revision=reference.revision,
            sha256=reference.sha256,
            vintage=reference.vintage,
            totals_sha256=input_mass_reference_evidence_sha256(reference),
            scope_note=self.scope_note,
        )


def coerce_input_mass_reference_registry[Reference: CurrentBuildReference](
    value: object,
    *,
    label: str,
    reference_class: type[Reference] = CurrentBuildReference,
) -> dict[str, Reference]:
    """Validate the closed-world input-mass reference registry.

    Its one kind is the current build of the run's own line
    (``{"kind": "current_build", "scope_note": ...}``); a file pinned by
    identity, as the enhanced-FRS entry was, is refused.
    """

    if not isinstance(value, Mapping) or not value:
        raise TypeError(f"{label} reference_registry must be a non-empty mapping.")
    records: dict[str, Reference] = {}
    for name, entry in value.items():
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ValueError(
                f"{label} reference_registry names must be non-empty trimmed "
                f"strings; got {name!r}."
            )
        if isinstance(entry, reference_class):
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
        records[name] = reference_class(name=name, scope_note=entry["scope_note"])
    return dict(sorted(records.items()))


def validate_input_mass_reference_for_descriptor(
    reference: InputMassReference,
    descriptor: InputMassReferenceDescriptor,
    *,
    descriptor_class: type[InputMassReferenceDescriptor] = (
        InputMassReferenceDescriptor
    ),
) -> None:
    """Refuse a reference whose identity or totals are not the descriptor's."""

    if not isinstance(descriptor, descriptor_class):
        raise TypeError(f"descriptor must be {descriptor_class.__name__}.")
    expected_identity = descriptor.identity
    if reference.identity != expected_identity:
        raise ValueError(
            f"{reference.message_label} identity must match the reviewed "
            f"{descriptor.name}; expected {expected_identity}, got "
            f"{reference.identity}."
        )
    observed_digest = input_mass_reference_evidence_sha256(reference)
    if observed_digest != descriptor.totals_sha256:
        raise ValueError(
            f"{reference.message_label} totals must match the reviewed "
            f"{descriptor.name}; expected canonical evidence sha256 "
            f"{descriptor.totals_sha256}, got {observed_digest}."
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
        and entry["reason"] in SINCE_BASELINE_LEFT_REASONS
        and _is_ratio(entry["last_ratio"])
        and isinstance(entry["last_build"], str)
        and entry["last_build"].count("@") == 1
        and column not in ratios
        for column, entry in left.items()
    )


def load_input_mass_reference[Reference: InputMassReference](
    source: str | Path,
    *,
    kind: str,
    reference_class: type[Reference] = InputMassReference,
    require_carriers: bool = False,
    schema_hint: str = "write the reference from the line's current build",
) -> Reference:
    """Load the input-mass reference a run wrote from its reference build.

    Schema 2: ``{"schema_version": 2, "kind": <kind>, "label":
    "<release>@<build>", "identity": {filename, revision, sha256, vintage},
    "totals": {column: weighted_total}}``, with ``"carriers": {column:
    distinct units}`` where the country counts carriers
    (``require_carriers``) and an optional ``since_baseline`` chain. The
    revision is the build.
    """

    path = Path(source)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path}: input-mass reference must be a JSON object.")
    if payload.get("schema_version") != INPUT_MASS_REFERENCE_SCHEMA_VERSION:
        raise ValueError(
            f"{path}: input-mass reference schema_version must be "
            f"{INPUT_MASS_REFERENCE_SCHEMA_VERSION}, got "
            f"{payload.get('schema_version')!r}; {schema_hint}."
        )
    if payload.get("kind") != kind:
        raise ValueError(f"{path}: input-mass reference kind must be {kind!r}.")
    identity = payload.get("identity")
    if not isinstance(identity, Mapping):
        raise ValueError(f"{path}: input-mass reference needs an 'identity' object.")
    totals = payload.get("totals")
    carriers = payload.get("carriers")
    if require_carriers:
        if not isinstance(totals, Mapping) or not isinstance(carriers, Mapping):
            raise ValueError(
                f"{path}: input-mass reference needs 'totals' and 'carriers' objects."
            )
    else:
        if not isinstance(totals, Mapping):
            raise ValueError(f"{path}: input-mass reference needs a 'totals' object.")
        if carriers is not None and not isinstance(carriers, Mapping):
            raise ValueError(
                f"{path}: input-mass reference 'carriers', when present, must be "
                "an object."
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
    return reference_class(
        totals=dict(totals),
        filename=str(identity.get("filename", "")),
        revision=str(identity.get("revision", "")),
        sha256=str(identity.get("sha256", "")),
        vintage=str(identity.get("vintage", "")),
        label=label,
        carriers=None if carriers is None else dict(carriers),
        since_baseline=since_baseline,
    )


@dataclass(frozen=True)
class InputMassParityPolicy:
    """Reviewed thresholds and receipts for input-mass parity.

    There are deliberately no defaults: each country measures its values
    between consecutive certified builds of a line, the current build being
    the reference (microcosm#1095), and records them with their derivation
    in its gate declaration.
    """

    relative_tolerance: float
    minimum_reference_total: float
    #: The largest share of its reference total a column's total may lose
    #: (microcosm#1095): with a symmetric tolerance above one, the drift test
    #: alone fails no drop short of zero.
    maximum_relative_drop: float
    reviewed_exclusions: Mapping[str, ReviewedExclusion] = field(default_factory=dict)

    message_label: ClassVar[str] = "Input-mass"
    receipt_class: ClassVar[type[ReviewedExclusion]] = ReviewedExclusion

    def __post_init__(self) -> None:
        tolerance = float(self.relative_tolerance)
        floor = float(self.minimum_reference_total)
        drop = float(self.maximum_relative_drop)
        if not math.isfinite(drop) or not 0.0 <= drop <= 1.0:
            raise ValueError(
                f"{self.message_label} maximum_relative_drop must be a share in "
                f"[0, 1], got {self.maximum_relative_drop!r}."
            )
        object.__setattr__(self, "maximum_relative_drop", drop)
        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError(
                f"{self.message_label} relative_tolerance must be finite and "
                f"non-negative, got {self.relative_tolerance!r}."
            )
        if not math.isfinite(floor) or floor < 0.0:
            raise ValueError(
                f"{self.message_label} minimum_reference_total must be finite and "
                f"non-negative, got {self.minimum_reference_total!r}."
            )
        object.__setattr__(self, "relative_tolerance", tolerance)
        object.__setattr__(self, "minimum_reference_total", floor)
        object.__setattr__(
            self,
            "reviewed_exclusions",
            MappingProxyType(
                coerce_reviewed_exclusions(
                    self.reviewed_exclusions,
                    label=self.message_label,
                    receipt=self.receipt_class,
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


@dataclass(frozen=True)
class SummedTerm:
    """Columns the gate grades as one total, under the first one's name.

    When a country's targets bind columns only as their sum, a reference's
    split between them is an artifact of its own weight solve, and a column
    graded alone measures that artifact (microcosm#2088). On each side where
    ``column`` is present it carries the sum of ``columns`` (``column``
    first). A side that lost ``column`` stays without it, so the gate still
    refuses the loss. With ``members_alone`` the other columns keep their own
    totals and are graded alone as well; without it they leave both sides,
    and only the sum is graded.
    """

    column: str
    columns: tuple[str, ...]
    members_alone: bool

    def __post_init__(self) -> None:
        columns = self.columns
        if (
            isinstance(columns, str)
            or not isinstance(columns, tuple | list)
            or len(columns) < 2
            or len(set(columns)) != len(columns)
            or not all(_is_column_name(name) for name in columns)
        ):
            raise ValueError(
                f"summed term {self.column!r} must sum two or more distinct, "
                f"trimmed column names; got {columns!r}."
            )
        object.__setattr__(self, "columns", tuple(columns))
        if self.columns[0] != self.column:
            raise ValueError(
                f"summed term {self.column!r} must list its own column first; "
                f"got {list(self.columns)}."
            )
        if type(self.members_alone) is not bool:
            raise ValueError(
                f"summed term {self.column!r} members_alone must be true or "
                f"false; got {self.members_alone!r}."
            )

    def declaration(self) -> dict[str, object]:
        return {"columns": list(self.columns), "members_alone": self.members_alone}


@dataclass(frozen=True)
class SplitTerm:
    """A column a later build split in two, compared on the reference's terms.

    A reference built before the split holds both parts in ``column`` and no
    record of ``split_column``. Against it, the candidate's ``column`` counts
    its ``split_column`` too, so both sides measure the same mass. Once any
    reference record holds ``split_column``, each column is compared on its
    own. A candidate that lost ``column`` stays without it, so the gate still
    refuses the loss (Schedule E line 32, microcosm#1261; pensions,
    microcosm#1068).
    """

    column: str
    split_column: str

    def __post_init__(self) -> None:
        if (
            not _is_column_name(self.column)
            or not _is_column_name(self.split_column)
            or self.column == self.split_column
        ):
            raise ValueError(
                "split term must name two distinct, trimmed columns; got "
                f"{self.column!r} and {self.split_column!r}."
            )


@dataclass(frozen=True)
class TermCarriers:
    """Whether a record holds a split term's column: what a total can't tell.

    A weighted total can't tell records that cancel from no records at all,
    so the split rule reads these. ``candidate`` maps a column to whether a
    candidate record under a nonzero weight holds it nonzero (the gate
    guards the mass the weighted build keeps). ``reference`` maps a column to
    whether a reference record, at any weight, holds it nonzero (one such
    record shows the reference carries the split). A column absent from a
    mapping was not measured: it reads as not held, and its total is not
    checked against it.
    """

    candidate: Mapping[str, bool]
    reference: Mapping[str, bool]


def _is_column_name(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _nonzero_total(total: float) -> bool:
    return math.isfinite(float(total)) and float(total) != 0.0


def split_counts_both(
    term: SplitTerm,
    candidate_totals: Mapping[str, float],
    reference_totals: Mapping[str, float],
    carriers: TermCarriers,
) -> bool:
    """Whether the candidate's ``term.column`` counts ``term.split_column`` too.

    It does when the candidate measures ``term.column`` and a record under a
    nonzero weight carries it, and no reference record carries
    ``term.split_column``.

    Raises:
        ValueError: If a measured column's nonzero total has no carrier. A
            record carries every nonzero total, so the carriers then came
            from frames other than the ones the totals came from.
    """

    total = candidate_totals.get(term.column, 0.0)
    if (
        term.column in carriers.candidate
        and _nonzero_total(total)
        and not carriers.candidate[term.column]
    ):
        raise ValueError(
            f"{term.column}: the candidate totals {total:.6g} but no candidate "
            "record with nonzero weight carries it; read the carriers from the "
            "frames the totals came from."
        )
    split_total = reference_totals.get(term.split_column, 0.0)
    if (
        term.split_column in carriers.reference
        and _nonzero_total(split_total)
        and not carriers.reference[term.split_column]
    ):
        raise ValueError(
            f"{term.split_column}: the reference totals {split_total:.6g} but no "
            "reference record carries it; read the carriers from the frames the "
            "totals came from."
        )
    return (
        term.column in candidate_totals
        and bool(carriers.candidate.get(term.column, False))
        and not carriers.reference.get(term.split_column, False)
    )


@dataclass(frozen=True)
class ComparisonTerms:
    """The terms on which a country's gate compares columns, declared.

    Summed terms apply to both sides first; split terms then align the
    candidate to the reference. Each term's column, and each column a sum
    counts, appears in one term only.
    """

    summed: tuple[SummedTerm, ...] = ()
    split: tuple[SplitTerm, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "summed", tuple(self.summed))
        object.__setattr__(self, "split", tuple(self.split))
        named: list[str] = [
            *(name for term in self.summed for name in term.columns),
            *(name for term in self.split for name in (term.column, term.split_column)),
        ]
        repeated = sorted({name for name in named if named.count(name) > 1})
        if repeated:
            raise ValueError(
                f"comparison terms name these columns more than once: {repeated}."
            )

    @property
    def columns(self) -> frozenset[str]:
        """Every column a term names."""

        return frozenset(
            [
                *(name for term in self.summed for name in term.columns),
                *(
                    name
                    for term in self.split
                    for name in (term.column, term.split_column)
                ),
            ]
        )

    @classmethod
    def from_declaration(cls, payload: object) -> ComparisonTerms:
        """Read ``{"summed": {column: {"columns", "members_alone"}}, "split":
        {column: split_column}}``, as a gate declaration states it."""

        if payload is None:
            return cls()
        if not isinstance(payload, Mapping) or not set(payload) <= {
            "summed",
            "split",
        }:
            raise ValueError(
                "comparison_terms must be an object with 'summed' and/or 'split'."
            )
        summed = payload.get("summed", {})
        split = payload.get("split", {})
        if not isinstance(summed, Mapping) or not isinstance(split, Mapping):
            raise ValueError("comparison_terms 'summed' and 'split' must be objects.")
        terms: list[SummedTerm] = []
        for column, entry in summed.items():
            if not isinstance(entry, Mapping) or set(entry) != {
                "columns",
                "members_alone",
            }:
                raise ValueError(
                    f"summed term {column!r} must be exactly {{'columns', "
                    f"'members_alone'}}; got {entry!r}."
                )
            terms.append(
                SummedTerm(
                    column=column,
                    columns=tuple(entry["columns"]),
                    members_alone=entry["members_alone"],
                )
            )
        return cls(
            summed=tuple(terms),
            split=tuple(
                SplitTerm(column=column, split_column=split_column)
                for column, split_column in split.items()
            ),
        )

    def declaration(self) -> dict[str, object]:
        """The declared shape :meth:`from_declaration` reads."""

        return {
            "summed": {term.column: term.declaration() for term in self.summed},
            "split": {term.column: term.split_column for term in self.split},
        }

    def summed_totals(self, totals: Mapping[str, float]) -> dict[str, float]:
        """``totals`` with each summed column carrying its columns' sum.

        A summed column absent from ``totals`` stays absent, and the other
        columns of its sum do not create it. A non-finite total stays
        non-finite, so the gate's own refusal reads it.
        """

        out = dict(totals)
        for term in self.summed:
            if term.column in totals:
                out[term.column] = sum(
                    float(totals.get(name, 0.0)) for name in term.columns
                )
            if not term.members_alone:
                for name in term.columns[1:]:
                    out.pop(name, None)
        return out

    def counts(
        self,
        candidate_totals: Mapping[str, float],
        reference_totals: Mapping[str, float],
        carriers: TermCarriers | None,
    ) -> dict[str, list[str]]:
        """The ``<column>_counts`` details: the columns a compared mass measures.

        Read on summed totals (:meth:`summed_totals`).
        """

        details = {
            f"{term.column}_counts": list(term.columns)
            for term in self.summed
            if term.column in reference_totals
        }
        for term in self.split:
            if split_counts_both(
                term, candidate_totals, reference_totals, self._carriers(carriers)
            ):
                details[f"{term.column}_counts"] = [term.column, term.split_column]
        return details

    def on_reference_terms(
        self,
        candidate_totals: Mapping[str, float],
        reference_totals: Mapping[str, float],
        carriers: TermCarriers | None,
    ) -> dict[str, float]:
        """The candidate's totals with each split term on the reference's terms.

        Read on summed totals (:meth:`summed_totals`).
        """

        aligned = dict(candidate_totals)
        for term in self.split:
            if split_counts_both(
                term, candidate_totals, reference_totals, self._carriers(carriers)
            ):
                aligned[term.column] += aligned.get(term.split_column, 0.0)
        return aligned

    def apply(
        self,
        candidate_totals: Mapping[str, float],
        reference_totals: Mapping[str, float],
        carriers: TermCarriers | None,
    ) -> tuple[dict[str, float], dict[str, float], dict[str, list[str]]]:
        """Both sides on these terms, and the ``<column>_counts`` details."""

        candidate = self.summed_totals(candidate_totals)
        reference = self.summed_totals(reference_totals)
        return (
            self.on_reference_terms(candidate, reference, carriers),
            reference,
            self.counts(candidate, reference, carriers),
        )

    def _carriers(self, carriers: TermCarriers | None) -> TermCarriers:
        if carriers is None:
            raise ValueError(
                "split comparison terms need both sides' carriers (TermCarriers)."
            )
        return carriers


#: No comparison terms: every column is compared on its own.
NO_COMPARISON_TERMS = ComparisonTerms()


@dataclass(frozen=True)
class CarrierWithholding:
    """A country's disclosure rule on carriers, declared to the gate.

    A column that fewer than ``floor`` distinct units carry on a side is
    *thin*. On the candidate side it is still judged, but its figures never
    reach the report: its failure reads ``failure_text`` (``{column}`` is
    its name) and it leaves ``worst_drifts`` for ``withheld_thin_columns``.
    Thin on the reference side, it is not judged at all: a total resting on
    so few units is no population mass to hold a candidate to. The UK
    declares its UKDS floor (microcosm#1095); a country whose totals may be
    published declares none.
    """

    floor: int
    failure_text: str

    def __post_init__(self) -> None:
        if type(self.floor) is not int or self.floor < 1:
            raise ValueError(
                f"carrier withholding floor must be a positive integer, got "
                f"{self.floor!r}."
            )
        if "{column}" not in self.failure_text:
            raise ValueError(
                "carrier withholding failure_text must name the column as '{column}'."
            )


def thin_columns(
    candidate_carriers: Mapping[str, int] | None,
    reference_carriers: Mapping[str, int] | None,
    *,
    floor: int,
) -> frozenset[str]:
    """Columns fewer than ``floor`` units carry on either side.

    Without both sides' carriers nothing is thin.
    """

    if candidate_carriers is None or reference_carriers is None:
        return frozenset()
    return frozenset(
        column
        for column in set(candidate_carriers) | set(reference_carriers)
        if any(
            0 < count < floor
            for count in (
                candidate_carriers.get(column),
                reference_carriers.get(column),
            )
            if count is not None
        )
    )


def thin_reference_columns(
    reference_carriers: Mapping[str, int] | None,
    *,
    floor: int,
) -> frozenset[str]:
    """Columns fewer than ``floor`` units carry on the reference side."""

    if reference_carriers is None:
        return frozenset()
    return frozenset(
        column for column, count in reference_carriers.items() if 0 < count < floor
    )


#: The class of each compared column, as the gate judges it. Classes that
#: fail are ``absent``, ``zero``, ``out_of_band`` and ``excess_drop``.
INPUT_MASS_COLUMN_CLASSES = (
    "below_reference_floor",
    "unjudged_thin_reference",
    "excluded",
    "absent",
    "zero",
    "out_of_band",
    "excess_drop",
    "in_band",
    "candidate_only",
)
#: The classes the gate fails, when no receipt in force excludes the column.
INPUT_MASS_FAILING_CLASSES = frozenset({"absent", "zero", "out_of_band", "excess_drop"})


@dataclass(frozen=True)
class ColumnComparison:
    """One compared column: its class and its drift, a ratio.

    ``drift`` is ``(candidate - reference) / |reference|``, and -1.0 for a
    column absent from the candidate, as the shared gate reads it. It is
    ``None`` where no ratio exists (candidate-only, a reference at or below
    the floor, a column not judged) and where a country's withholding hides
    the figure (a thin column).
    """

    column: str
    column_class: str
    drift: float | None

    def row(self) -> dict[str, object]:
        return {"column": self.column, "class": self.column_class, "drift": self.drift}


def classify_input_mass_columns(
    candidate_totals: Mapping[str, float],
    reference_totals: Mapping[str, float],
    *,
    relative_tolerance: float,
    minimum_reference_total: float,
    maximum_relative_drop: float,
    excluded: Iterable[str] = (),
    unjudged: Iterable[str] = (),
    withheld: Iterable[str] = (),
) -> dict[str, ColumnComparison]:
    """Classify every compared column as the input-mass gate judges it.

    Pass both sides as the gate compares them: on the comparison's terms,
    less the structural columns. ``excluded`` names the columns a receipt in
    force excludes, ``unjudged`` the columns too thin on the reference side
    to judge, and ``withheld`` the columns whose figures a country withholds.
    The US preflight, the dry run and the drift table read these classes, so
    no reader keeps band arithmetic of its own (microcosm#2088).
    """

    excluded_columns = frozenset(excluded)
    unjudged_columns = frozenset(unjudged)
    withheld_columns = frozenset(withheld)
    classes: dict[str, ColumnComparison] = {}
    for column, reference_value in reference_totals.items():
        reference_total = float(reference_value)
        drift: float | None = None
        if column not in candidate_totals:
            # The shared gate's convention: an absent column lost all its mass.
            drift = -1.0
        elif reference_total != 0.0:
            drift = (float(candidate_totals[column]) - reference_total) / abs(
                reference_total
            )
        if column in unjudged_columns:
            column_class, drift = "unjudged_thin_reference", None
        elif abs(reference_total) <= minimum_reference_total:
            column_class, drift = "below_reference_floor", None
        elif column in excluded_columns:
            column_class = "excluded"
        elif column not in candidate_totals:
            column_class = "absent"
        elif float(candidate_totals[column]) == 0.0:
            column_class = "zero"
        elif drift is not None and abs(drift) > relative_tolerance:
            column_class = "out_of_band"
        elif drift is not None and drift < -maximum_relative_drop:
            column_class = "excess_drop"
        else:
            column_class = "in_band"
        if column in withheld_columns:
            drift = None
        classes[str(column)] = ColumnComparison(str(column), column_class, drift)
    for column in candidate_totals:
        if column not in reference_totals:
            classes[str(column)] = ColumnComparison(str(column), "candidate_only", None)
    return dict(sorted(classes.items()))


def input_mass_drift_table(
    classes: Mapping[str, ColumnComparison],
) -> list[dict[str, object]]:
    """The drift table: each compared column's class and drift, ratios only.

    It holds no total, so a country that withholds small cells publishes it
    with its thin columns by name only (their drift is ``None``). It carries
    no verdict of its own: the gate's failures do.
    """

    return [classes[column].row() for column in sorted(classes)]


#: The classes whose drift sets the values: the columns the gate judges with
#: no receipt in force. ``absent`` and ``zero`` fail at any value, so they set
#: nothing.
_VALUE_SETTING_CLASSES = frozenset({"in_band", "out_of_band", "excess_drop"})

#: The method :func:`propose_input_mass_values` applies, as its record names it.
INPUT_MASS_VALUE_METHOD = (
    "microcosm#1095 (María's rulings of 10 November 2026 for the UK and 16 "
    "December 2026 for the US): the tolerance is the exact largest |drift| of "
    "the judged columns, with no headroom; the drop limit is their largest "
    "drop, rounded up to the next 0.1; a judged column below -1 needs a "
    "receipt and sets neither value"
)


@dataclass(frozen=True)
class InputMassValueProposal:
    """The values the method of microcosm#1095 reads off one drift table.

    ``relative_tolerance`` is the exact largest ``|drift|`` of the judged
    columns, with no headroom. ``maximum_relative_drop`` is their largest
    drop, rounded up to the next 0.1, and at least 0.1. A judged column whose
    drift is below -1 (a sign change, or a negative total that more than
    doubles) fails any drop limit at or below one: it sets neither value and
    is listed in ``needs_receipt``. ``receipts`` gives each excluded column's
    drift and whether it passes the proposed values without its receipt
    (stale, which the gate fails). The table holds no totals, so staleness is
    read from the drift alone; the gate decides it on the totals. A
    ``fails_at_any_value`` column is absent or zero. The proposal holds
    ratios only.
    """

    judged: int
    relative_tolerance: float
    tolerance_column: str | None
    maximum_relative_drop: float
    largest_drop: float
    drop_column: str | None
    spread: Mapping[str, float]
    needs_receipt: Mapping[str, float]
    receipts: Mapping[str, Mapping[str, object]]
    fails_at_any_value: Mapping[str, str]

    def record(self) -> dict[str, object]:
        return {
            "kind": "input_mass_value_proposal",
            "method": INPUT_MASS_VALUE_METHOD,
            "judged": self.judged,
            "relative_tolerance": self.relative_tolerance,
            "tolerance_column": self.tolerance_column,
            "maximum_relative_drop": self.maximum_relative_drop,
            "largest_drop": self.largest_drop,
            "drop_column": self.drop_column,
            "spread": dict(self.spread),
            "needs_receipt": dict(self.needs_receipt),
            "receipts": {column: dict(row) for column, row in self.receipts.items()},
            "fails_at_any_value": dict(self.fails_at_any_value),
        }


def _quantile(ordered: list[float], q: float) -> float:
    """Linear interpolation between the closest ranks, as numpy's default."""

    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _drift_rows(rows: Iterable[Mapping[str, object]]) -> list[ColumnComparison]:
    comparisons: list[ColumnComparison] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping) or set(row) != {"column", "class", "drift"}:
            raise ValueError(
                f"a drift table row is {{'column', 'class', 'drift'}}; got {row!r}."
            )
        column, column_class, drift = row["column"], row["class"], row["drift"]
        if not _is_column_name(column):
            raise ValueError(f"drift table column must be a name; got {column!r}.")
        if column in seen:
            raise ValueError(f"drift table names {column!r} twice.")
        seen.add(column)
        if column_class not in INPUT_MASS_COLUMN_CLASSES:
            raise ValueError(
                f"drift table column {column!r} has class {column_class!r}; "
                f"classes are {list(INPUT_MASS_COLUMN_CLASSES)}."
            )
        if drift is not None and (
            isinstance(drift, bool)
            or not isinstance(drift, int | float)
            or not math.isfinite(drift)
        ):
            raise ValueError(
                f"drift table column {column!r} drift must be a finite ratio "
                f"or null; got {drift!r}."
            )
        comparisons.append(
            ColumnComparison(
                str(column), str(column_class), None if drift is None else float(drift)
            )
        )
    return comparisons


def propose_input_mass_values(
    rows: Iterable[Mapping[str, object]],
) -> InputMassValueProposal:
    """Read the tolerance and the drop limit off a drift table (microcosm#1095).

    ``rows`` is a gate's drift table (:func:`input_mass_drift_table`): one row
    per compared column, with its ``column``, ``class`` and ``drift``. The
    values are the ones the method gives for the pair of builds the table
    compares (:data:`INPUT_MASS_VALUE_METHOD`); a country rules them. A row
    with no drift (withheld, unjudged, below the floor, candidate-only) sets
    nothing, so a country that withholds thin columns reads the same values
    from its published table.
    """

    comparisons = _drift_rows(rows)
    judged = {
        row.column: row.drift
        for row in comparisons
        if row.column_class in _VALUE_SETTING_CLASSES and row.drift is not None
    }
    needs_receipt = {column: drift for column, drift in judged.items() if drift < -1.0}
    setting = {column: drift for column, drift in judged.items() if drift >= -1.0}

    tolerance, tolerance_column = 0.0, None
    largest_drop, drop_column = 0.0, None
    for column in sorted(setting):
        drift = setting[column]
        # The first column, by name, with the largest drift sets the
        # tolerance, also when every drift is zero; a drop column is named
        # only when a column drops.
        if tolerance_column is None or abs(drift) > tolerance:
            tolerance, tolerance_column = abs(drift), column
        if -drift > largest_drop:
            largest_drop, drop_column = -drift, column
    # The least tenth at or above the largest drop, and at least 0.1. Float
    # error can lift an exact tenth one step (0.3 * 10 is 3.0000000000000004),
    # so step back while the tenth below still covers the drop.
    tenths = math.ceil(largest_drop * 10.0)
    if tenths > 1 and (tenths - 1) / 10.0 >= largest_drop:
        tenths -= 1
    drop_limit = max(1, tenths) / 10.0

    sizes = sorted(abs(drift) for drift in setting.values())
    spread = (
        {
            "columns": len(sizes),
            "median": _quantile(sizes, 0.5),
            "p90": _quantile(sizes, 0.9),
            "p99": _quantile(sizes, 0.99),
            "max": sizes[-1],
        }
        if sizes
        else {"columns": 0}
    )

    def passes(drift: float) -> bool:
        # An absent or zero column reads -1.0 on a positive reference and
        # fails at any value.
        return drift != -1.0 and abs(drift) <= tolerance and drift >= -drop_limit

    receipts = {
        row.column: {
            "drift": row.drift,
            "stale": None if row.drift is None else passes(row.drift),
        }
        for row in comparisons
        if row.column_class == "excluded"
    }
    return InputMassValueProposal(
        judged=len(judged),
        relative_tolerance=tolerance,
        tolerance_column=tolerance_column,
        maximum_relative_drop=drop_limit,
        largest_drop=largest_drop,
        drop_column=drop_column,
        spread=spread,
        needs_receipt=dict(sorted(needs_receipt.items())),
        receipts=dict(sorted(receipts.items())),
        fails_at_any_value={
            row.column: row.column_class
            for row in comparisons
            if row.column_class in {"absent", "zero"}
        },
    )


def excess_drops(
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


def continue_since_baseline(
    candidate_totals: Mapping[str, float],
    reference: InputMassReference,
    thin: frozenset[str],
    *,
    reference_totals: Mapping[str, float] | None = None,
) -> dict[str, Any] | None:
    """Continue the reference's change since the baseline, or None without one.

    A column leaves the chain where its ratio cannot be continued: absent on
    a side, a zero reference total, or a thin column on a side (its figures
    are withheld). It stays listed, with the reason and the last ratio the
    chain recorded for it, as of the reference, and the reference's own list
    carries forward (round 2 of the review of microcosm#1574): a column
    driven down and then dropped, or carried to zero under a reviewed
    exclusion, does not vanish from the record. The last ratio is one the
    reference's own certification already recorded, so the list adds no
    figure. ``reference_totals`` are the reference's totals on the
    comparison's terms (the record's own by default).
    """

    chain = reference.since_baseline
    if not chain:
        return None
    totals = reference.totals if reference_totals is None else reference_totals
    ratios: dict[str, float] = {}
    left: dict[str, dict[str, Any]] = {
        column: dict(entry) for column, entry in chain["left"].items()
    }
    for column, ratio in chain["ratios"].items():
        reference_total = totals.get(column)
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


def _withheld_failure(
    message: str, thin: frozenset[str], withholding: CarrierWithholding | None
) -> str:
    column = message.split(":", 1)[0]
    if withholding is None or column not in thin:
        return message
    return withholding.failure_text.format(column=column)


def current_build_input_mass_parity_gate(
    candidate_totals: Mapping[str, float],
    reference: InputMassReference,
    *,
    descriptor: InputMassReferenceDescriptor,
    policy: InputMassParityPolicy,
    candidate_name: str,
    gate_name: str = INPUT_MASS_PARITY_GATE_NAME,
    now: date | None = None,
    structural_columns: Iterable[str] = (),
    candidate_carriers: Mapping[str, int] | None = None,
    withholding: CarrierWithholding | None = None,
    terms: ComparisonTerms = NO_COMPARISON_TERMS,
    term_carriers: TermCarriers | None = None,
    drift_table: bool = False,
    reference_class: type[InputMassReference] = InputMassReference,
    descriptor_class: type[InputMassReferenceDescriptor] = (
        InputMassReferenceDescriptor
    ),
    policy_class: type[InputMassParityPolicy] = InputMassParityPolicy,
) -> GateResult:
    """Grade ``candidate_totals`` against the current build (module docstring).

    It reuses the shared :func:`microcosm.build.gates.input_mass_parity_gate`
    for the band, the floor, zero and absence, and adds the drop limit and
    the receipt discipline the shared band lacks: a receipt whose column is
    now within tolerance and above the drop limit is stale and **fails**; a
    receipt outside the audited surface (absent from the reference, or below
    the reference floor) is dormant and reported. ``structural_columns``
    leave both sides before any check, so a reference written before a
    column joined the set, which still totals it, compares on the
    candidate's columns (microcosm#931).

    ``withholding`` applies a country's carrier floor to both sides'
    carriers (``candidate_carriers`` and the reference's own, less the
    structural columns); without it nothing is withheld and the details
    carry no withholding keys.

    ``terms`` are the country's declared comparison terms: summed columns
    on both sides, then split columns on the reference's terms (read with
    ``term_carriers``). Every check reads the totals on these terms, and
    the details name each column whose mass measures more than one
    (``<column>_counts``). A term may not name a structural column.

    With ``drift_table`` the details carry every compared column's class
    and drift (:func:`input_mass_drift_table`): ratios only, a thin column
    by name only.
    """

    if not isinstance(reference, reference_class):
        raise TypeError(f"reference must be {reference_class.__name__}.")
    if not isinstance(descriptor, descriptor_class):
        raise TypeError(f"descriptor must be {descriptor_class.__name__}.")
    if not isinstance(policy, policy_class):
        raise TypeError(f"policy must be {policy_class.__name__}.")
    validate_input_mass_reference_for_descriptor(
        reference, descriptor, descriptor_class=descriptor_class
    )
    evaluated_on = exclusion_evaluation_date(now)
    records = dict(policy.reviewed_exclusions)
    exclusions, expired, premature = in_force_exclusion_reasons(
        records, now=evaluated_on
    )
    skipped = frozenset(str(column) for column in structural_columns)
    structural_terms = sorted(terms.columns & skipped)
    if structural_terms:
        raise ValueError(
            f"comparison terms name structural columns: {structural_terms}."
        )
    candidate_totals, reference_on_terms, term_counts = terms.apply(
        candidate_totals, reference.totals, term_carriers
    )

    def _carriers(carriers: Mapping[str, int] | None) -> Mapping[str, int] | None:
        if carriers is None:
            return None
        return without_structural_columns(carriers, skipped)

    if withholding is None:
        unjudged: frozenset[str] = frozenset()
    else:
        unjudged = thin_reference_columns(
            _carriers(reference.carriers), floor=withholding.floor
        )
    judged_candidate = {
        column: total
        for column, total in candidate_totals.items()
        if column not in unjudged
    }
    judged_reference = {
        column: total
        for column, total in reference_on_terms.items()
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
        structural_columns=skipped,
    )
    # The checks below read the columns the shared gate compared: both sides
    # less the structural columns (microcosm#931) and the columns too thin on
    # the reference side to judge.
    candidate = without_structural_columns(candidate_totals, skipped)
    reference_totals = without_structural_columns(reference_on_terms, skipped)
    judged_candidate = without_structural_columns(judged_candidate, skipped)
    judged_reference = without_structural_columns(judged_reference, skipped)
    all_drops = excess_drops(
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

    if withholding is None:
        thin: frozenset[str] = frozenset()
    else:
        thin = (
            thin_columns(
                _carriers(candidate_carriers),
                _carriers(reference.carriers),
                floor=withholding.floor,
            )
            | unjudged
        )
    since_baseline = continue_since_baseline(
        candidate, reference, thin, reference_totals=reference_on_terms
    )
    failures = [
        _withheld_failure(message, thin, withholding) for message in base.failures
    ]
    for column, drift in sorted(drops.items()):
        failures.append(
            _withheld_failure(
                f"{column}: {candidate_name} total fell by {-drift:.6g} of the "
                f"reference's, beyond the reviewed maximum drop "
                f"{policy.maximum_relative_drop:.6g}.",
                thin,
                withholding,
            )
        )
    if stale:
        failures.append(
            "Stale reviewed input-mass exclusions — the column is within "
            f"tolerance now, remove the exclusion: {stale}."
        )
    if expired:
        failures.append(
            expired_exclusion_failure(records, expired, family="input-mass")
        )
    if premature:
        failures.append(
            premature_exclusion_failure(records, premature, family="input-mass")
        )
    withheld_details: dict[str, object] = {}
    if withholding is not None:
        withheld_details = {
            "withheld_thin_columns": sorted(
                thin & (set(reference_totals) | set(candidate))
            ),
            # Names only: thin on the reference side, so not judged.
            "unjudged_thin_reference_columns": sorted(
                unjudged & (set(reference_totals) | set(candidate))
            ),
        }
    return GateResult(
        name=gate_name,
        passed=not failures,
        failures=tuple(failures),
        details={
            **dict(base.details),
            "worst_drifts": {
                name: drift
                for name, drift in dict(base.details["worst_drifts"]).items()
                if name not in thin
            },
            # Names only: the columns a compared mass measures.
            **term_counts,
            **withheld_details,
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
            **(
                {
                    "drift_table": input_mass_drift_table(
                        classify_input_mass_columns(
                            candidate,
                            reference_totals,
                            relative_tolerance=policy.relative_tolerance,
                            minimum_reference_total=policy.minimum_reference_total,
                            maximum_relative_drop=policy.maximum_relative_drop,
                            excluded=exclusions,
                            unjudged=unjudged,
                            withheld=thin,
                        )
                    )
                }
                if drift_table
                else {}
            ),
        },
    )
