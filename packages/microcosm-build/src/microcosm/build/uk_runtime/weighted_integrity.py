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

The input-mass gate is the shared rule of
:mod:`microcosm.build.input_mass_policy` (microcosm#2088): the reference
identity record, the drop limit and the reviewed-exclusion discipline
(mandatory receipt, dormant entries reported, stale entries fail). The UK
declares what is its own: its receipts' labels and release lines
(:class:`UKReviewedExclusion`), the columns input mass never totals
(``UK_INPUT_MASS_SKIPPED_COLUMNS``), and its carrier withholding (UKDS
disclosure control).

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
  inputs (the SPI donor tape, the HMRC surface, and a raw FRS directory) are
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
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.input_mass import (
    input_mass_structural_columns,
    input_mass_totals,
)
from microcosm.build.input_mass_policy import (
    INPUT_MASS_PARITY_GATE_NAME,
    INPUT_MASS_REFERENCE_SCHEMA_VERSION,
    SINCE_BASELINE_LEFT_REASONS,
    CarrierWithholding,
    CurrentBuildReference,
    InputMassParityPolicy,
    InputMassReference,
    InputMassReferenceDescriptor,
    current_build_input_mass_parity_gate,
    input_mass_reference_evidence_sha256,
    load_input_mass_reference,
)
from microcosm.build.input_mass_policy import (
    coerce_input_mass_reference_registry as _coerce_input_mass_reference_registry,
)
from microcosm.build.reviewed_exclusions import (
    ReviewedExclusion,
    exclusion_evaluation_date,
    expired_exclusion_failure,
    parse_reference_scoped_exclusion_register,
    parse_reviewed_exclusion_register,
    premature_exclusion_failure,
    read_register_payload,
)
from microcosm.build.reviewed_exclusions import (
    coerce_reviewed_exclusions as _coerce_reviewed_exclusions,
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

UK_INPUT_MASS_PARITY_GATE_NAME = INPUT_MASS_PARITY_GATE_NAME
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
UK_INPUT_MASS_REFERENCE_SCHEMA_VERSION = INPUT_MASS_REFERENCE_SCHEMA_VERSION
UK_INPUT_MASS_REFERENCE_KIND = "uk_input_mass_reference"
#: Why a column leaves the record of change since the baseline, where it
#: stays listed with its last ratio (round 2 of the review of
#: microcosm#1574): absent from the candidate or the reference, a zero
#: reference total (no ratio continues), or one or two source households on
#: a side (its figures are withheld).
UK_SINCE_BASELINE_LEFT_REASONS = SINCE_BASELINE_LEFT_REASONS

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


@dataclass(frozen=True)
class UKInputMassReferenceDescriptor(InputMassReferenceDescriptor):
    """Named pinned reference for the UK input-mass parity comparison."""

    message_label: ClassVar[str] = "UK input-mass reference descriptor"


@dataclass(frozen=True)
class UKCurrentBuildReference(CurrentBuildReference):
    """The input-mass reference kind: the current build of the cut's own line.

    The spec names the kind, not a file (microcosm#1095): a cut compares its
    candidate with the build its line's ``releases.json`` named when the cut
    fetched its inputs, and every report records which build that was. The
    concrete descriptor is made from the reference file the cut wrote
    (:meth:`descriptor_for`), so the identity and totals digest the gate
    checks are the reference's own.
    """

    message_label: ClassVar[str] = "UK input-mass reference"
    descriptor_class: ClassVar[type[InputMassReferenceDescriptor]] = (
        UKInputMassReferenceDescriptor
    )
    no_build_message: ClassVar[str] = (
        "The input-mass reference names no build; a cut's reference file "
        "records the build it was measured from."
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


@dataclass(frozen=True)
class UKReviewedExclusion(ReviewedExclusion):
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

    receipt_label: ClassVar[str] = "UK reviewed exclusion"
    release_line_choices: ClassVar[frozenset[str]] = UK_RELEASE_LINES


def coerce_reviewed_exclusions(
    values: object, *, label: str
) -> dict[str, UKReviewedExclusion]:
    """Validate a schema-2 exclusion mapping into UK receipts.

    The shared rule
    (:func:`microcosm.build.reviewed_exclusions.coerce_reviewed_exclusions`)
    with the UK receipt.
    """

    return _coerce_reviewed_exclusions(values, label=label, receipt=UKReviewedExclusion)


def coerce_input_mass_reference_registry(
    value: object, *, label: str
) -> dict[str, UKCurrentBuildReference]:
    """Validate the closed-world input-mass reference registry.

    The shared rule
    (:func:`microcosm.build.input_mass_policy.coerce_input_mass_reference_registry`)
    with the UK reference kind: the current build of the cut's own line.
    """

    return _coerce_input_mass_reference_registry(
        value, label=label, reference_class=UKCurrentBuildReference
    )


# The shared receipt failures, under the names the UK terminal gates import.
_expired_exclusion_failure = expired_exclusion_failure
_premature_exclusion_failure = premature_exclusion_failure

#: The package that holds the UK's committed registers.
_UK_REGISTER_PACKAGE = "microcosm.build.uk"


def _read_register_payload(
    source: str | Path | None, *, resource: str
) -> tuple[Mapping[str, object], str]:
    """Read one UK register: every UK register loader reads through here."""

    return read_register_payload(
        source, resource=resource, package=_UK_REGISTER_PACKAGE
    )


def load_uk_reviewed_exclusion_register(
    source: str | Path | None,
    *,
    resource: str,
) -> dict[str, UKReviewedExclusion]:
    """Load one committed reviewed-exclusion register (schema 2, #610).

    ``source`` overrides the committed default (``resource``, a JSON file
    under ``microcosm.build.uk``). The shared rule
    (:func:`microcosm.build.reviewed_exclusions.parse_reviewed_exclusion_register`)
    validates it into UK receipts. Expiry is enforced at gate evaluation,
    never here.
    """

    payload, label = _read_register_payload(source, resource=resource)
    return parse_reviewed_exclusion_register(
        payload, label=label, receipt=UKReviewedExclusion
    )


def load_uk_reference_scoped_exclusion_register(
    source: str | Path | None,
    *,
    resource: str,
) -> dict[str, Mapping[str, UKReviewedExclusion]]:
    """Load the schema-3 per-reference input-mass exclusion register."""

    payload, label = _read_register_payload(source, resource=resource)
    return parse_reference_scoped_exclusion_register(
        payload, label=label, receipt=UKReviewedExclusion
    )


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

    return load_input_mass_reference(
        source,
        kind=UK_INPUT_MASS_REFERENCE_KIND,
        reference_class=UKInputMassReference,
        require_carriers=True,
        schema_hint=(
            "the enhanced-FRS totals retired with microcosm#1095, so write the "
            "reference from the line's current build (tools/resolve_uk_reference.py)"
        ),
    )


@dataclass(frozen=True)
class UKInputMassReference(InputMassReference):
    """Frozen reference totals and pinned identity for input-mass parity.

    The reference choice is load-bearing (#327): comparing a calibrated
    artifact against a raw base flags correct target-aligned drift as
    failure, so callers must name exactly which frozen artifact the totals
    were measured from. The identity is recorded in the gate details and
    bound into the terminal report's evidence digest.
    """

    message_label: ClassVar[str] = "UK input-mass reference"


# The shared digest, under the name the UK battery imports.
_input_mass_reference_evidence_sha256 = input_mass_reference_evidence_sha256


@dataclass(frozen=True)
class UKInputMassParityPolicy(InputMassParityPolicy):
    """Reviewed thresholds and exclusion register for input-mass parity.

    There are deliberately no defaults: the US tolerances (0.5 relative, a
    $1e9 USD floor over a 337k-record pool) are calibrated to US incidents
    and dollar scales. UK values are measured between consecutive certified
    builds of a line, the current build being the reference (microcosm#1095),
    and are recorded with their derivation when committed.
    """

    message_label: ClassVar[str] = "UK input-mass"
    receipt_class: ClassVar[type[ReviewedExclusion]] = UKReviewedExclusion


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


#: A failure on a thin column reads by name only (UKDS disclosure control,
#: microcosm#1095).
UK_THIN_COLUMN_FAILURE = (
    "{column}: its mass check failed on a column one or two source "
    "households carry on one side; the figures are withheld."
)


def _uk_withholding() -> CarrierWithholding:
    """The UK's carrier rule: fewer than ``UK_DISCLOSURE_FLOOR`` source households."""

    from microcosm.build.uk_runtime.receipt_counts import UK_DISCLOSURE_FLOOR

    return CarrierWithholding(
        floor=UK_DISCLOSURE_FLOOR, failure_text=UK_THIN_COLUMN_FAILURE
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

    The shared rule
    (:func:`microcosm.build.input_mass_policy.current_build_input_mass_parity_gate`)
    with the UK's declarations: a zero candidate total fails at any
    tolerance (the #278 signature), candidate-only columns are reported and
    never fail, near-zero reference columns are skipped, an exclusion whose
    column is now within tolerance is stale and **fails**, and an exclusion
    outside the audited surface (absent from the reference, or below the
    reference floor) is dormant and reported.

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

    return current_build_input_mass_parity_gate(
        candidate_totals,
        reference,
        descriptor=descriptor,
        policy=policy,
        candidate_name=candidate_name,
        gate_name=UK_INPUT_MASS_PARITY_GATE_NAME,
        now=now,
        structural_columns=UK_INPUT_MASS_SKIPPED_COLUMNS,
        candidate_carriers=candidate_carriers,
        withholding=_uk_withholding(),
        reference_class=UKInputMassReference,
        descriptor_class=UKInputMassReferenceDescriptor,
        policy_class=UKInputMassParityPolicy,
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
