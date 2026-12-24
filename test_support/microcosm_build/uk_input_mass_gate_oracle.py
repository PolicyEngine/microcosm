"""The UK input-mass gate as it stood before the shared rule: a test oracle.

Commit 2 of the shared input-mass work (microcosm#2088; María's ruling of 15
December 2026) moved :func:`~microcosm.build.uk_runtime.weighted_integrity.uk_input_mass_parity_gate`
onto :mod:`microcosm.build.input_mass_policy`, with no change of verdict.
This module is the UK gate and its helpers verbatim from the commit before
that move (the structural skip of microcosm#931 included). A property test
compares the two on generated inputs
(``tests/engine_free/uk/test_uk_input_mass_shared_rule.py``).

Do not edit it to follow the live gate: a difference is the test's finding.
When a ruling changes the UK rule on purpose, the copy and its test change
together, in that commit.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, date, datetime
from typing import Any

from microcosm.build.gates import GateResult, input_mass_parity_gate
from microcosm.build.input_mass import without_structural_columns
from microcosm.build.uk_runtime.weighted_integrity import (
    UK_INPUT_MASS_PARITY_GATE_NAME,
    UK_INPUT_MASS_SKIPPED_COLUMNS,
    UKInputMassParityPolicy,
    UKInputMassReference,
    UKInputMassReferenceDescriptor,
    UKReviewedExclusion,
)

__all__ = ["frozen_uk_input_mass_parity_gate"]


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


def frozen_uk_input_mass_parity_gate(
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
