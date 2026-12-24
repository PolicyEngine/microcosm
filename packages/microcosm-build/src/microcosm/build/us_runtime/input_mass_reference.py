"""The US export input-mass check against the current build (microcosm#2088).

The US national release compares its export's input mass with the current
build of the US national line, as the Hub's ``releases.json`` names it when
route A resolves the run. This is the UK design of microcosm#1095, on the
shared rule of :mod:`microcosm.build.input_mass_policy`: a symmetric band, a
one-sided drop limit, a floor, and reviewed exclusions scoped to the
reference build. A receipt that is stale, expired or premature fails, and a
receipt off the judged surface is reported as dormant.

This module holds the US declarations:

- the reference kind and its record (``us_input_mass_reference``, schema 2).
  The record holds the totals of the engine input columns at the build's own
  weights, and per column the number of records that hold a nonzero amount at
  any weight. The split terms of :data:`US_INPUT_MASS_TERMS` read those
  counts. ``tools/resolve_us_reference.py`` writes the record beside the
  run's copy of the reference. The record holds aggregates of a licensed
  build, so it is never committed;
- the policy values, which ``us/checks.json`` pins;
- the structural columns: engine inputs whose values are codes, not mass;
- the register of reviewed exclusions, ``us/input_mass_reviewed_exclusions.json``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.input_mass import without_structural_columns
from microcosm.build.input_mass_policy import (
    INPUT_MASS_REFERENCE_SCHEMA_VERSION,
    CurrentBuildReference,
    InputMassParityPolicy,
    InputMassReference,
    InputMassReferenceDescriptor,
    TermCarriers,
    current_build_input_mass_parity_gate,
    load_input_mass_reference,
)
from microcosm.build.reviewed_exclusions import (
    ReviewedExclusion,
    load_reference_scoped_exclusion_register,
)
from microcosm.build.us_runtime.input_mass import (
    US_INPUT_MASS_TERMS,
    us_input_mass_totals,
)
from microcosm.data.contract import US_NATIONAL_RELEASE_ID
from microcosm.frame import Frame

__all__ = [
    "US_CURRENT_BUILD_REFERENCE",
    "US_EXPORT_INPUT_MASS_MAXIMUM_RELATIVE_DROP",
    "US_EXPORT_INPUT_MASS_MINIMUM_REFERENCE_TOTAL",
    "US_EXPORT_INPUT_MASS_RELATIVE_TOLERANCE",
    "US_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE",
    "US_INPUT_MASS_REFERENCE_KIND",
    "US_INPUT_MASS_REFERENCE_NAME",
    "US_INPUT_MASS_REFERENCE_REGISTRY",
    "US_INPUT_MASS_REFERENCE_REGISTRY_DECLARATION",
    "US_INPUT_MASS_RELEASE_LINE",
    "US_INPUT_MASS_STRUCTURAL_COLUMNS",
    "US_INPUT_MASS_TERMS_DECLARATION",
    "USCurrentBuildReference",
    "USInputMassParityPolicy",
    "USInputMassReference",
    "USInputMassReferenceDescriptor",
    "USReviewedExclusion",
    "load_us_input_mass_exclusion_register",
    "load_us_input_mass_reference",
    "us_current_build_input_mass_parity_gate",
    "us_export_input_mass_policy",
    "us_input_mass_carriers",
    "us_input_mass_reference_label",
    "us_input_mass_reference_payload",
    "us_input_mass_reviewed_exclusions",
    "us_term_carriers",
    "us_totals_on_terms",
]

#: The ``kind`` of a US input-mass reference record.
US_INPUT_MASS_REFERENCE_KIND = "us_input_mass_reference"

#: The release line the US export check runs on. A receipt may name it in
#: ``release_lines``; one that names no line applies on it too.
US_INPUT_MASS_RELEASE_LINE = "national"

#: The reference kind ``us/checks.json`` names.
US_INPUT_MASS_REFERENCE_NAME = "current_build"

#: The symmetric tolerance, the floor and the one-sided drop limit of the US
#: export check, pinned from ``us/checks.json`` (María's ruling of 16 December
#: 2026, microcosm#2088), set by the UK method of microcosm#1095. The
#: tolerance is the exact largest drift between the 27 November 2026 certified
#: build (``populace-us-2024-3b3de63-12693b9db03d-20261127T193416Z``) and the
#: current build (``populace-us-2024-spm-20260915``) over the judged engine
#: input columns, with no headroom: ``casualty_loss``, +5.0439. The drop limit
#: is the same pair's largest drop with no sign change and no receipt
#: (``long_term_capital_gains_on_collectibles``, 0.7445 of its reference
#: total), rounded up to the next 0.1. The floor stays at $1B. The tolerance
#: is symmetric, so above one it fails no drop short of zero, and the drop
#: limit bounds the share of its reference total a column may lose.
#: ``tools/measure_input_mass_drift.py`` proposes both values from a drift
#: table.
US_EXPORT_INPUT_MASS_RELATIVE_TOLERANCE = 5.043903789033258
US_EXPORT_INPUT_MASS_MINIMUM_REFERENCE_TOTAL = 1.0e9
US_EXPORT_INPUT_MASS_MAXIMUM_RELATIVE_DROP = 0.8

#: Engine input columns whose values are codes or years, not mass, skipped on
#: both sides (the shared structural rule, microcosm#931; María's ruling of 16
#: December 2026 for the six after the two geography codes). A sum of codes
#: or years moves with the weights and measures nothing. The lineage ids of
#: the current build (``*_source_id``, ``source_row_id``, ``source_year``) are
#: not engine inputs, so the check never totals them.
US_INPUT_MASS_STRUCTURAL_COLUMNS: frozenset[str] = frozenset(
    {
        "congressional_district_geoid",
        "detailed_industry_recode",
        "detailed_occupation_recode",
        "first_home_mortgage_origination_year",
        "major_industry_recode",
        "second_home_mortgage_origination_year",
        "state_fips",
        "treasury_tipped_occupation_code",
    }
)

#: The comparison terms as ``us/checks.json`` declares them.
US_INPUT_MASS_TERMS_DECLARATION: Mapping[str, Any] = MappingProxyType(
    US_INPUT_MASS_TERMS.declaration()
)

#: The register of reviewed exclusions, a resource of ``microcosm.build.us``.
US_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE = "input_mass_reviewed_exclusions.json"
_US_REGISTER_PACKAGE = "microcosm.build.us"


@dataclass(frozen=True)
class USInputMassReferenceDescriptor(InputMassReferenceDescriptor):
    """The concrete reference of one US export check."""

    message_label: ClassVar[str] = "US input-mass reference descriptor"


@dataclass(frozen=True)
class USCurrentBuildReference(CurrentBuildReference):
    """The reference kind: the current build of the US national line.

    The spec names the kind, not a file. Route A resolves the build that
    ``releases.json`` names when the run starts, and every report records
    which build that was. The descriptor is made from the run's reference
    record (:meth:`descriptor_for`), so the identity and the totals digest
    the gate checks are the record's own.
    """

    message_label: ClassVar[str] = "US input-mass reference"
    descriptor_class: ClassVar[type[InputMassReferenceDescriptor]] = (
        USInputMassReferenceDescriptor
    )
    no_build_message: ClassVar[str] = (
        "The input-mass reference names no build; the run's reference record "
        "(tools/resolve_us_reference.py) records the build it was measured from."
    )


US_CURRENT_BUILD_REFERENCE = USCurrentBuildReference(
    name=US_INPUT_MASS_REFERENCE_NAME,
    scope_note=(
        "The current build of the US national line, as releases.json named it "
        "when route A resolved the run (microcosm#2088): totals of the engine "
        "input columns at each build's own weights."
    ),
)

US_INPUT_MASS_REFERENCE_REGISTRY = MappingProxyType(
    {US_CURRENT_BUILD_REFERENCE.name: US_CURRENT_BUILD_REFERENCE}
)

#: The reference registry as ``us/checks.json`` declares it.
US_INPUT_MASS_REFERENCE_REGISTRY_DECLARATION: Mapping[str, Mapping[str, str]] = (
    MappingProxyType(
        {
            name: MappingProxyType(
                {"kind": "current_build", "scope_note": reference.scope_note}
            )
            for name, reference in US_INPUT_MASS_REFERENCE_REGISTRY.items()
        }
    )
)


@dataclass(frozen=True)
class USReviewedExclusion(ReviewedExclusion):
    """One reviewed exclusion of the US export check and its approval receipt."""

    receipt_label: ClassVar[str] = "US reviewed exclusion"
    release_line_choices: ClassVar[frozenset[str]] = frozenset(
        {US_INPUT_MASS_RELEASE_LINE}
    )


@dataclass(frozen=True)
class USInputMassReference(InputMassReference):
    """One US reference record: the build, its totals and its carriers."""

    message_label: ClassVar[str] = "US input-mass reference"


@dataclass(frozen=True)
class USInputMassParityPolicy(InputMassParityPolicy):
    """The US export check's values and the receipts of its reference build."""

    message_label: ClassVar[str] = "US input-mass"
    receipt_class: ClassVar[type[ReviewedExclusion]] = USReviewedExclusion


def us_input_mass_reference_label(build: str) -> str:
    """The ``<release>@<build>`` label of a build of the US national line."""

    return f"{US_NATIONAL_RELEASE_ID}@{build}"


def load_us_input_mass_exclusion_register(
    source: str | Path | None = None,
) -> dict[str, Mapping[str, USReviewedExclusion]]:
    """The US register: receipts keyed by the reference build they were earned on."""

    return load_reference_scoped_exclusion_register(
        source,
        resource=US_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE,
        package=_US_REGISTER_PACKAGE,
        receipt=USReviewedExclusion,
    )


def us_input_mass_reviewed_exclusions(
    reference_label: str, *, source: str | Path | None = None
) -> dict[str, USReviewedExclusion]:
    """The receipts earned on one reference build, on the national line.

    A receipt earned on another build never applies: a promotion leaves it
    in the register, unread, until the register drops it.
    """

    register = load_us_input_mass_exclusion_register(source)
    return {
        column: receipt
        for column, receipt in register.get(reference_label, {}).items()
        if receipt.applies_on(US_INPUT_MASS_RELEASE_LINE)
    }


def us_export_input_mass_policy(
    reviewed_exclusions: Mapping[str, USReviewedExclusion],
) -> USInputMassParityPolicy:
    """The pinned US values with one reference build's receipts."""

    return USInputMassParityPolicy(
        relative_tolerance=US_EXPORT_INPUT_MASS_RELATIVE_TOLERANCE,
        minimum_reference_total=US_EXPORT_INPUT_MASS_MINIMUM_REFERENCE_TOTAL,
        maximum_relative_drop=US_EXPORT_INPUT_MASS_MAXIMUM_RELATIVE_DROP,
        reviewed_exclusions=dict(reviewed_exclusions),
    )


def load_us_input_mass_reference(source: str | Path) -> USInputMassReference:
    """Read and check one US reference record (schema 2, with carriers)."""

    return load_input_mass_reference(
        source,
        kind=US_INPUT_MASS_REFERENCE_KIND,
        reference_class=USInputMassReference,
        require_carriers=True,
        schema_hint=(
            "write the reference from the national line's current build "
            "(tools/resolve_us_reference.py)"
        ),
    )


def _nonzero(values: pd.Series) -> np.ndarray | None:
    """Which records hold a nonzero amount, as the totals convert values."""

    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False).to_numpy(dtype=np.float64) != 0.0
    if pd.api.types.is_numeric_dtype(values):
        numeric = pd.to_numeric(values, errors="coerce").fillna(0.0)
        return numeric.to_numpy(dtype=np.float64) != 0.0
    return None


def us_input_mass_carriers(
    frame: Frame, *, columns: Iterable[str] | None = None
) -> dict[str, int]:
    """Per totalled column, the records that hold a nonzero amount, at any weight.

    The columns are those :func:`us_input_mass_totals` totals with the same
    ``columns``, so the record holds one count per total. A split term reads
    the reference's count of its split column: a reference record that holds
    an amount shows the reference carries the split, whatever its weight.
    """

    totalled = us_input_mass_totals(frame, columns=columns)
    counts: dict[str, int] = {}
    for entity in frame.entities:
        table = frame.table(entity)
        for column in table.columns:
            if column not in totalled:
                continue
            held = _nonzero(table[column])
            counts[str(column)] = 0 if held is None else int(held.sum())
    return dict(sorted(counts.items()))


def us_input_mass_reference_payload(
    frame: Frame,
    *,
    columns: Iterable[str],
    build: str,
    filename: str,
    sha256: str,
    vintage: str,
) -> dict[str, object]:
    """The reference record of one build of the US national line (schema 2).

    ``columns`` is the engine's input-variable list, as the release check
    passes it, so both sides total the same columns. The record holds
    aggregates of a licensed build: write it beside the run's copy of the
    reference, never into the repository.
    """

    columns = tuple(columns)
    return {
        "schema_version": INPUT_MASS_REFERENCE_SCHEMA_VERSION,
        "kind": US_INPUT_MASS_REFERENCE_KIND,
        "label": us_input_mass_reference_label(build),
        "identity": {
            "filename": filename,
            "revision": build,
            "sha256": sha256,
            "vintage": vintage,
        },
        "totals": us_input_mass_totals(frame, columns=columns),
        "carriers": us_input_mass_carriers(frame, columns=columns),
    }


def _held_under_weight(frame: Frame, column: str) -> bool | None:
    """Whether a record under a nonzero weight holds a nonzero ``column``.

    ``None`` when the frame has no numeric column of that name.
    """

    for entity in frame.entities:
        table = frame.table(entity)
        if column not in table.columns:
            continue
        held = _nonzero(table[column])
        if held is None:
            return None
        weights = np.asarray(frame.resolve_weights(entity).values, dtype=np.float64)
        return bool((held & (weights != 0.0)).any())
    return None


def us_term_carriers(candidate: Frame, reference: InputMassReference) -> TermCarriers:
    """Which split columns have carriers: the candidate's frame, the reference's record.

    A candidate column counts only records under a nonzero weight, because
    the check guards the mass the weighted build keeps. A reference split
    column counts every record. A column the reference record does not total
    is not carried.
    """

    reference_carriers = reference.carriers or {}
    candidate_held: dict[str, bool] = {}
    reference_held: dict[str, bool] = {}
    for term in US_INPUT_MASS_TERMS.split:
        held = _held_under_weight(candidate, term.column)
        if held is not None:
            candidate_held[term.column] = held
        if term.split_column in reference_carriers:
            reference_held[term.split_column] = (
                int(reference_carriers[term.split_column]) > 0
            )
    return TermCarriers(candidate=candidate_held, reference=reference_held)


def us_totals_on_terms(
    candidate_totals: Mapping[str, float],
    reference: InputMassReference,
    *,
    term_carriers: TermCarriers,
) -> tuple[dict[str, float], dict[str, float]]:
    """Both sides as the gate compares them: less the structural columns, on the terms.

    A reader that shows masses beside the gate's drift table (the dry run,
    the preflight) reads them here, so its masses are the ones the table's
    ratios divide.
    """

    candidate = without_structural_columns(
        candidate_totals, US_INPUT_MASS_STRUCTURAL_COLUMNS
    )
    reference_totals = without_structural_columns(
        reference.totals, US_INPUT_MASS_STRUCTURAL_COLUMNS
    )
    candidate, reference_totals, _counts = US_INPUT_MASS_TERMS.apply(
        candidate, reference_totals, term_carriers
    )
    return dict(candidate), dict(reference_totals)


def us_current_build_input_mass_parity_gate(
    candidate_totals: Mapping[str, float],
    reference: USInputMassReference,
    *,
    term_carriers: TermCarriers,
    policy: USInputMassParityPolicy,
    candidate_name: str = "export_frame",
    now: date | None = None,
) -> GateResult:
    """Judge the export's input mass against the current build, on the shared rule.

    The US structural columns are skipped on both sides, and the US
    comparison terms apply before every check. The details carry the drift
    table (:func:`microcosm.build.input_mass_policy.input_mass_drift_table`):
    every compared column's class and drift, ratios only.
    """

    return current_build_input_mass_parity_gate(
        candidate_totals,
        reference,
        descriptor=US_CURRENT_BUILD_REFERENCE.descriptor_for(reference),
        policy=policy,
        candidate_name=candidate_name,
        now=now,
        structural_columns=US_INPUT_MASS_STRUCTURAL_COLUMNS,
        terms=US_INPUT_MASS_TERMS,
        term_carriers=term_carriers,
        drift_table=True,
        reference_class=USInputMassReference,
        descriptor_class=USInputMassReferenceDescriptor,
        policy_class=USInputMassParityPolicy,
    )
