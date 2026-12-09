"""UK build verification: the national checks' runner and the composer of
the UK verification report.

The June national driver retired with microcosm#757 and took the only
executor of the 16 declared national preflight/terminal checks with it.
This module is their executable home (issue #757 item B5): a scoped
``GateBatteryRun`` over ``UK_NATIONAL_GATE_SCOPE`` evaluated against the
calibrated candidate, plus the reconciliation of the three check reports a
UK build writes that the 2026-08-25 audit (issue comment 5413502559)
specified: the spine build's report, the calibration step's report and the
release-cut report must together cover every check the UK check file
declares, with no gap and no overlap beyond ``UK_SHARED_GATE_IDS``, and
the phase and digest checks apply to the three together rather than to
each one.

:func:`compose_uk_verification_report` writes the result as the build's
verification report, ``verification_report.json`` of kind
``microcosm_verification_report``
(:mod:`microcosm.data.verification_report`, tracker task 7b · 10). The
report records each check group's ``--checks`` mode and verdict, every
check's result, and each part report's SHA-256; the release manifest
records the report's, so a part cannot change after verification without
the release contract refusing it. Nothing is signed. Whether a build may be
published comes only from the report, never from a single part report.

Builds verified before the verification report existed ship
``release_certification.json`` instead: of kind
``microcosm_release_certification`` (tracker task 7b · 6), or, before that,
``uk_release_certification``. Nothing writes either kind any more; the
release contract and the UK reference lookup
(:mod:`microcosm.build.uk_runtime.cut_reference`) still read both.

Evidence adaptation only, never verdict re-implementation: every check in
the release-cut run uses the same ``UK_GATE_REGISTRY`` binding the June
runner used; this module reconstructs the evidence the retired runner drew
from live stage objects out of the artifacts the split pipeline persists
(the spine build sidecar, the calibration step's diagnostics and build
record, the per-run licensed input-mass reference).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from datetime import date
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from microcosm.build.country_spec import GatesManifest, load_country_spec
from microcosm.build.gate_battery import (
    GATE_BATTERY_ATTESTATION_SCHEMA_VERSION,
    BlockingMode,
    EvidenceContext,
    GateBatteryBlockedError,
    GateBatteryRun,
)
from microcosm.build.gates import FitWeightRecord
from microcosm.build.uk_runtime.battery_bindings import UK_GATE_REGISTRY
from microcosm.build.uk_runtime.calibration_run import (
    UK_CALIBRATION_GATE_SCOPE,
    UK_LOCAL_DIAGNOSTIC_GATE_SCOPE,
    UK_LOCAL_GATE_SCOPE,
    UK_NATIONAL_GATE_SCOPE,
    UK_SHARED_GATE_IDS,
    UK_SPINE_GATE_SCOPE,
    finalize_uk_scoped_gate_report,
    uk_aggregate_admin_totals,
    uk_scoped_gate_manifest,
)
from microcosm.build.uk_runtime.cgt_projection import (
    UK_CGT_PROJECTION_ENGINE_LABEL_PREFIX,
    uk_cgt_projection_read_from_engine,
)
from microcosm.build.uk_runtime.terminal_gates import uk_export_candidate_columns
from microcosm.data.verification_report import (
    CHECK_GROUPS,
    PASSING_STATUSES,
    VerificationReportError,
    compose_verification_report,
)

__all__ = [
    "UK_CERTIFICATION_CHECK_FILES",
    "UK_CERTIFICATION_COMPARISON_REPORT_FILE",
    "UK_RELEASE_CERTIFICATION_KIND",
    "UK_RELEASE_CERTIFICATION_SCHEMA_VERSION",
    "UK_RELEASE_CUT_POSTURE",
    "UKReleaseCertificationError",
    "compose_uk_verification_report",
    "rehydrate_uk_fit_weight_records",
    "run_uk_release_cut_battery",
    "uk_national_gate_manifest",
    "uk_release_cut_scope_exclusions",
    "uk_reform_validation_record",
    "uk_release_parity_evidence",
]

#: The kind and last schema of the record UK certification wrote before the
#: shared record (tracker task 7b · 6). Nothing writes it now; the release
#: contract mirrors both to check builds certified before that change.
#: Schema 4 recorded the reform validation the certification checked
#: (``reform_validation``, with the ids of the reforms it scored). Schema 3
#: dropped schema 2's HMAC-SHA256 ``attestation`` block. Schema 2
#: (microcosm#1095) named the reference build the candidate was compared with, the
#: current national build, and read a head-to-head receipt with no verdict;
#: schema 1 compared with the enhanced FRS under a strict rule.
UK_RELEASE_CERTIFICATION_SCHEMA_VERSION = 4
UK_RELEASE_CERTIFICATION_KIND = "uk_release_certification"
#: Each part's report as the release folder holds it, the record's
#: ``checks`` (``tools/assemble_uk_release_dir.py`` copies each byte for
#: byte). The release contract mirrors these names.
UK_CERTIFICATION_CHECK_FILES: Mapping[str, str] = {
    "spine": "spine_gates.json",
    "calibration_seam": "terminal_gates.json",
    "release_cut": "release_cut_gates.json",
}
#: The score receipt, the record's ``comparison.report``, as the release
#: folder holds it.
UK_CERTIFICATION_COMPARISON_REPORT_FILE = "score_vs_reference.json"
UK_RELEASE_CUT_POSTURE = "release_cut"
UK_CERTIFICATION_EXCLUDED_GATE_IDS = frozenset(UK_LOCAL_GATE_SCOPE) | frozenset(
    UK_LOCAL_DIAGNOSTIC_GATE_SCOPE
)

#: Each certification part's declared scope, phases, and manifest policy
#: suffix. The suffixes are load-bearing: they are what the producers bake
#: into their scoped manifests, so the re-derived digests only match a part
#: that really ran the committed spec under its declared scope.
_PART_SCOPES: Mapping[str, Mapping[str, object]] = {
    "spine": {
        "scope": UK_SPINE_GATE_SCOPE,
        "phases": ("assembled", "transferred"),
        "policy_suffix": "spine_build_scope",
        "posture": None,
    },
    "calibration_seam": {
        "scope": UK_CALIBRATION_GATE_SCOPE,
        "phases": ("terminal",),
        "policy_suffix": "calibration_seam_scope",
        "posture": "calibration_seam",
    },
    "release_cut": {
        "scope": UK_NATIONAL_GATE_SCOPE,
        "phases": ("preflight", "terminal"),
        "policy_suffix": "release_cut_scope",
        "posture": UK_RELEASE_CUT_POSTURE,
    },
}


#: The seam's projection fence records where its projection came from. The
#: seam accepts a projection stated from the manifest pins when no engine is
#: installed (the secrets-free fast lane, a data-only build) and labels the
#: receipt; certification requires the fence to have read an installed
#: engine, so that label can never certify a cut.
_PROJECTION_GATE_ID = "uk_cgt_projection_entrants"


class UKReleaseCertificationError(ValueError):
    """A certification refusal: the parts do not certify the candidate."""


@lru_cache(maxsize=1)
def _uk_gates_spec() -> GatesManifest:
    # The committed spec is immutable within a process; the composer derives
    # digests for three scopes per certification, so one validated load
    # serves them all.
    return load_country_spec("uk").gates


@lru_cache(maxsize=1)
def uk_national_gate_manifest() -> GatesManifest:
    """The release-cut battery's scoped manifest (preflight + terminal)."""

    return uk_scoped_gate_manifest(
        UK_NATIONAL_GATE_SCOPE,
        phases=("preflight", "terminal"),
        policy_suffix="release_cut_scope",
    )


def uk_release_cut_scope_exclusions() -> dict[str, str]:
    """Why each declared gate outside the national scope is not run here."""

    spec = _uk_gates_spec()
    exclusions: dict[str, str] = {}
    for entry in spec.gates:
        if entry.id in UK_NATIONAL_GATE_SCOPE:
            continue
        if entry.id in UK_SPINE_GATE_SCOPE:
            exclusions[entry.id] = (
                "spine-construction gate; owned by the spine build's scoped battery."
            )
        elif entry.id in UK_CALIBRATION_GATE_SCOPE:
            exclusions[entry.id] = (
                "calibration-seam gate; owned by the seam's scoped battery."
            )
        elif entry.id in UK_CERTIFICATION_EXCLUDED_GATE_IDS:
            exclusions[entry.id] = (
                "local-candidate gate; certified on the local line, not the "
                "national one (microcosm#146 shipped the local variant)."
            )
        else:  # pragma: no cover - closed-world classification is import-enforced
            raise RuntimeError(
                f"UK gate {entry.id!r} belongs to no declared battery scope."
            )
    return exclusions


def rehydrate_uk_fit_weight_records(
    sidecar: Mapping[str, Any],
) -> tuple[FitWeightRecord, ...] | None:
    """The weights-audit evidence, rehydrated from the spine build sidecar.

    ``None`` (sidecar carries no ``fit_weight_records`` block — a pre-#757
    spine) leaves the artifact unsupplied so the audit records a named
    ``evidence_absent`` gap, which blocks at release-candidate strictness. A
    present block with any empty per-stage list coerces to ``()``: a fitting
    stage that emitted nothing is a failed audit, never a vacuous pass.
    """

    block = sidecar.get("fit_weight_records")
    if block is None:
        return None
    if not isinstance(block, Mapping):
        raise UKReleaseCertificationError(
            "spine sidecar fit_weight_records must map stage names to record lists."
        )
    collected: list[FitWeightRecord] = []
    empty_stages: list[str] = []
    for stage_name, records in block.items():
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
            raise UKReleaseCertificationError(
                f"spine sidecar fit_weight_records[{stage_name!r}] must be a "
                "list of records; an unreadable block is corruption, not an "
                "empty audit."
            )
        if not records:
            empty_stages.append(str(stage_name))
            continue
        for record in records:
            if not isinstance(record, Mapping) or not (
                {"fit_name", "weight_kind"} <= set(record)
            ):
                raise UKReleaseCertificationError(
                    f"spine sidecar fit_weight_records[{stage_name!r}] carries "
                    "a malformed record; an unreadable record is corruption, "
                    "not an empty audit."
                )
            collected.append(
                FitWeightRecord(
                    fit_name=str(record["fit_name"]),
                    weight_kind=str(record["weight_kind"]),
                )
            )
    if empty_stages:
        # A fitting stage that recorded nothing is a failed audit: hand the
        # binding the empty tuple its refusal path exists for.
        return ()
    return tuple(collected)


def uk_release_parity_evidence(
    frame: Any,
    *,
    diagnostics_targets: Sequence[Mapping[str, Any]],
    reference_registry: Any,
) -> SimpleNamespace:
    """The parity-trio evidence over persisted inputs, sides never aliased.

    Candidate columns come from the staged frame; the export-surface gate
    reads the reference's columns from the cut's reference surface itself
    (the ``reference_surface`` artifact, microcosm#1095), where until then
    they came from the frozen enhanced-FRS instrument. Candidate targets
    come from the solve's realized diagnostics rows; reference targets from
    the independently recompiled (and exclusion-pruned) register at
    ``name@period`` grain — the same two-source rule the retired June
    runner's ``_stage_parity_evidence`` enforced.
    """

    target_relative_errors: dict[str, float] = {}
    for row in diagnostics_targets:
        name = str(row["name"])
        if "@" not in name:
            raise UKReleaseCertificationError(
                f"diagnostics target {name!r} is not labeled at name@period "
                "grain; the reference side is keyed name@period, so a "
                "bare-name row would silently fall out of the comparison."
            )
        metadata = row.get("metadata")
        if isinstance(metadata, Mapping) and metadata.get("model_figures_withheld"):
            # A build from before María's ruling of 2026-10-26, which dropped
            # the withholding, left this row's figures blank; the fit gate
            # judges every row, so the run cannot be certified here.
            raise UKReleaseCertificationError(
                f"diagnostics target {name!r} withholds its model figures; "
                "rebuild the run to certify it."
            )
        target_relative_errors[name] = float(row["relative_error"])
    return SimpleNamespace(
        candidate_columns=uk_export_candidate_columns(frame),
        candidate_targets=set(target_relative_errors),
        reference_targets={
            f"{spec.name}@{spec.period}" for spec in reference_registry.specs
        },
        target_relative_errors=target_relative_errors,
    )


def _unsupported_by_period(
    unsupported: Mapping[object, Sequence[Mapping[str, object]]],
    registries: Mapping[object, Any],
    scope: str,
) -> dict[object, tuple[Mapping[str, object], ...]]:
    """One entry for each compiled period, or refuse.

    The caller keeps the compile's report for every period it compiled. A
    period with a registry and no report means the report was dropped, which
    would let the parity gate read an unresolved reference as a plain fixture
    row.
    """

    missing = sorted(str(period) for period in registries if period not in unsupported)
    if missing:
        raise ValueError(
            f"UK release-cut {scope} compile reported no unsupported-reference "
            f"list for period(s) {missing}; pass an empty list where every "
            "reference resolved."
        )
    return {period: tuple(unsupported[period]) for period in registries}


def run_uk_release_cut_battery(
    frame: Any,
    *,
    report_path: Path,
    release_id: str,
    diagnostics_sha256: str,
    coverage_engine: Any,
    build_stage_names: Sequence[str],
    ledger_registries: Mapping[object, Any],
    local_ledger_registries: Mapping[object, Any],
    ledger_unsupported: Mapping[object, Sequence[Mapping[str, object]]],
    local_ledger_unsupported: Mapping[object, Sequence[Mapping[str, object]]],
    parity_evidence: Any,
    fit_weight_records: tuple[FitWeightRecord, ...] | None,
    input_mass_reference: Mapping[str, Any],
    reference_surface: Any,
    exclusions_evaluated_on: date,
    gate_registry: Mapping[str, Any] | None = None,
    spine_frame: Any | None = None,
    enforce: bool = True,
) -> dict[str, Any]:
    """Run the 18 national gates over the calibrated candidate.

    ``spine_frame`` is the frame the spine build produced, the evidence the
    input-coverage gate's family build-state half reads (typed importance
    weights and each stage's mass receipt); the calibrated candidate is the
    evidence for everything else. ``reference_surface`` is the cut's
    reference build's surface, whose carried inputs the coverage gate
    requires (microcosm#1095).

    Always release-candidate strict: this battery exists to verify a cut,
    so an ``evidence_absent`` gap blocks rather than being tolerated. With
    ``enforce`` (the build group's ``enforce`` mode), a blocked phase writes
    the finished report, posture and scope included, and raises
    :class:`~microcosm.build.gate_battery.GateBatteryBlockedError`; the
    later phase stays unreached. Without it (``report`` mode) both phases
    run whatever fails, as an evidence build runs them, and the report
    records every result.
    The local-surface compile gates run here too: the certification is the
    declared owner of the whole national scope, so the caller supplies both
    the national and the local compiled registries. Beside each it supplies
    the compile's unsupported references by period (empty where every
    reference resolved): the compile-parity gates need them to tell a
    reference that did not resolve from a fixture row with no counterpart.
    The battery refuses to run on a policyengine-uk other than the pinned one
    (microcosm#1095), since its coverage engine is the installed one.
    """

    from microcosm.build.uk_runtime.hmrc_uprating import (
        assert_installed_engine_is_pinned,
    )

    assert_installed_engine_is_pinned()
    battery = GateBatteryRun(
        uk_national_gate_manifest(),
        release_id=release_id,
        report_path=report_path,
        release_candidate=True,
        registry=UK_GATE_REGISTRY if gate_registry is None else gate_registry,
        release_evidence={"calibration_diagnostics_sha256": diagnostics_sha256},
    )
    preflight_artifacts: dict[str, Any] = {
        "coverage_engine": coverage_engine,
        "build_stage_names": tuple(str(name) for name in build_stage_names),
        "uk_ledger_compiled_registries": dict(ledger_registries),
        "uk_ledger_compiled_local_registries": dict(local_ledger_registries),
        "uk_ledger_compile_unsupported": _unsupported_by_period(
            ledger_unsupported, ledger_registries, "national"
        ),
        "uk_ledger_compile_local_unsupported": _unsupported_by_period(
            local_ledger_unsupported, local_ledger_registries, "local"
        ),
    }

    def write_report(aggregate_admin_measurement: object) -> dict[str, Any]:
        payload = battery.report_payload()
        finalize_uk_scoped_gate_report(
            payload,
            posture=UK_RELEASE_CUT_POSTURE,
            scope_exclusions=uk_release_cut_scope_exclusions(),
            aggregate_admin_measurement=aggregate_admin_measurement,
        )
        _write_json(report_path, payload)
        return payload

    battery.run_phase("preflight", EvidenceContext(artifacts=preflight_artifacts))
    if enforce:
        try:
            battery.enforce("preflight", mode=BlockingMode.BLOCKS_ARTIFACT)
        except GateBatteryBlockedError:
            # The terminal phase never ran, so there is no admin measurement.
            write_report(None)
            raise

    admin_totals, admin_receipt = uk_aggregate_admin_totals(
        frame, uk_national_gate_manifest()
    )
    terminal_artifacts: dict[str, Any] = {
        "coverage_engine": coverage_engine,
        "rules_engine": coverage_engine,
        "build_stage_names": tuple(str(name) for name in build_stage_names),
        "exclusions_evaluated_on": exclusions_evaluated_on,
        "parity_evidence": parity_evidence,
        "aggregate_admin": admin_totals,
        "input_mass_reference": input_mass_reference,
        "reference_surface": reference_surface,
        "release_line": "national",
    }
    if fit_weight_records is not None:
        terminal_artifacts["fit_weight_records"] = fit_weight_records
    if spine_frame is not None:
        terminal_artifacts["spine_frame"] = spine_frame
    battery.run_phase(
        "terminal", EvidenceContext(frame=frame, artifacts=terminal_artifacts)
    )
    if enforce:
        try:
            battery.enforce("terminal", mode=BlockingMode.BLOCKS_ARTIFACT)
        except GateBatteryBlockedError:
            write_report(admin_receipt)
            raise
    return write_report(admin_receipt)


# ---------------------------------------------------------------------------
# The multi-part certification composer
# ---------------------------------------------------------------------------


def _since_baseline_if_recorded(
    release_cut: Mapping[str, Any],
) -> dict[str, Any] | None:
    """:func:`_since_baseline`, or None when the release cut's input-mass or
    coverage check did not pass and recorded no change since the baseline:
    a build whose verification failed there. Two checks that passed without
    recording it are refused, as :func:`_since_baseline` refuses them."""

    gates = release_cut.get("gates") or {}
    statuses = {
        (gates.get(gate_id) or {}).get("status")
        for gate_id in ("uk_input_mass_parity", "uk_release_input_coverage")
    }
    try:
        return _since_baseline(release_cut)
    except UKReleaseCertificationError:
        if statuses <= {"passed"}:
            raise
        return None


def _since_baseline(release_cut: Mapping[str, Any]) -> dict[str, Any]:
    """The release cut's change since the baseline, from its two gates.

    The input-mass gate continues each column's ratio to the baseline's
    total and lists the columns that have left the chain; the coverage gate
    names the baseline's inputs this build no longer carries. Both continue
    the reference's own record, so the next cut reads it from this
    certification without loading any baseline. A chain whose baseline is
    not the national line's origin has restarted, and the certification
    says so (``restarted_from``; round 2 of the review of microcosm#1574).
    """

    from microcosm.build.uk_runtime.cut_reference import (
        UK_NATIONAL_SINCE_BASELINE_ORIGIN,
    )
    from microcosm.build.uk_runtime.release_identity import UK_NATIONAL_RELEASE_ID

    gates = release_cut.get("gates") or {}

    def block(gate_id: str) -> Mapping[str, Any] | None:
        details = (gates.get(gate_id) or {}).get("details") or {}
        value = details.get("since_baseline")
        return value if isinstance(value, Mapping) else None

    mass = block("uk_input_mass_parity")
    coverage = block("uk_release_input_coverage")
    if mass is None or coverage is None or not isinstance(mass.get("left"), Mapping):
        raise UKReleaseCertificationError(
            "The release-cut report records no change since the baseline: the "
            "cut's reference evidence predates it, so write it again (the "
            "reference step of tools/run_uk_cut.py)."
        )
    baseline = mass.get("baseline")
    if baseline != coverage.get("baseline") or not str(baseline).startswith(
        f"{UK_NATIONAL_RELEASE_ID}@"
    ):
        raise UKReleaseCertificationError(
            "The release-cut report's input-mass and coverage gates must chain "
            f"from one national baseline; they name {baseline!r} and "
            f"{coverage.get('baseline')!r}."
        )
    return {
        "baseline": str(baseline),
        "restarted_from": (
            None
            if baseline == UK_NATIONAL_SINCE_BASELINE_ORIGIN
            else UK_NATIONAL_SINCE_BASELINE_ORIGIN
        ),
        "input_mass_ratios": dict(sorted(mass["ratios"].items())),
        "input_mass_left": dict(sorted(mass["left"].items())),
        "baseline_inputs": sorted(coverage["inputs"]),
        "inputs_dropped": sorted(coverage["dropped"]),
    }


def compose_uk_verification_report(
    *,
    release_id: str,
    candidate_name: str,
    candidate_path: Path,
    candidate_sha256: str,
    spine_sha256: str,
    spine_report_path: Path,
    seam_report_path: Path,
    release_cut_report_path: Path,
    spine_sidecar: Mapping[str, Any],
    build_record: Mapping[str, Any],
    build_record_sha256: str,
    code: Mapping[str, Any],
    build_commit: str,
    changed_since_build: Sequence[str],
    score_receipt_path: Path,
    reform_validation_path: Path,
    reference_record: Mapping[str, Any],
    exclusions_evaluated_on: date,
    report_path: Path,
    modes: Mapping[str, str] | None = None,
    reviewed_unresolvable_measures: Mapping[str, Any] | None = None,
    overrides: Sequence[str] = (),
) -> dict[str, Any]:
    """Verify the build from its three check reports, then write and return
    its verification report (:mod:`microcosm.data.verification_report`).

    ``modes`` gives each check group its ``--checks`` mode, ``enforce`` for
    both when omitted. Unless the build group is skipped, the three check
    reports must each be the report of its part of the committed check file
    (its scope, phases, posture, digests and attestation schema), and
    together run every national check once, ``UK_SHARED_GATE_IDS`` twice;
    each check's result is the status its reports recorded
    (:func:`microcosm.build.verification.check_results`). A failed blocking
    check is the build group's ``failed`` verdict, which the report records,
    never a refusal here: the verification command refuses to assemble the
    build. When the build group is skipped no check report is read, and
    every check is ``skipped``.

    Every mode refuses a report it cannot tie to this build: the spine
    supplied must be the parent the calibration recorded, the build record
    must have staged this candidate, whose bytes must measure
    ``candidate_sha256``, and, when the check reports are read, the spine
    report must be the one the spine's sidecar and the build record bind,
    the calibration seam's report the one the build record binds, and both
    later reports measured on the build record's diagnostics. The comparison
    must have measured this candidate against the cut's own reference
    (``reference_record``, the current national build the cut recorded when
    it fetched it), the spine must be of one geographic clone whose
    geography binding is a release's (:func:`_verify_spine_geography`,
    microcosm#931), and the candidate's reform validation must be complete
    (:func:`uk_reform_validation_record`).

    The report's build is ``build_record["build_id"]``, the ID the release
    assembler publishes the build under; ``build_record_sha256`` is the
    build record file's digest; ``code`` is the commit that verified the
    build (its ``repository``, ``git_commit`` and ``git_dirty``),
    ``build_commit`` the commit that built it and ``changed_since_build``
    the paths changed between the two. Its checks are the three check
    reports and its comparison is the reference with the score receipt, each
    named as the release folder holds it (:data:`UK_CERTIFICATION_CHECK_FILES`,
    :data:`UK_CERTIFICATION_COMPARISON_REPORT_FILE`), and
    ``reform_validation`` names ``reform_validation.json`` with its SHA-256.
    ``overrides`` are the overrides of the build checks verification was
    given: ``--allow-missing-staging`` at most, which ``tools/verify_build.py``
    gives the assembly too.
    """

    from microcosm.build.uk_runtime.cut_reference import UKCutReference
    from microcosm.build.uk_runtime.release_identity import UK_NATIONAL_RELEASE_ID
    from microcosm.build.verification import check_file_reference, check_results

    modes = dict(modes or {group: "enforce" for group in CHECK_GROUPS})
    reference = UKCutReference.from_record(reference_record)
    if reference.release != UK_NATIONAL_RELEASE_ID:
        raise UKReleaseCertificationError(
            f"A national verification compares with the national release; the "
            f"reference record names {reference.label}."
        )
    # After a promotion, re-resolving would name the candidate itself, and a
    # comparison with itself passes every gate (the review of microcosm#1574).
    if reference.sha256 == candidate_sha256 or reference.build == build_record.get(
        "build_id"
    ):
        raise UKReleaseCertificationError(
            f"The cut's reference {reference.label} is the candidate itself; a "
            "cut cannot be verified against its own build."
        )
    _verify_candidate_identity(
        build_record=build_record,
        candidate_path=candidate_path,
        candidate_sha256=candidate_sha256,
        spine_sha256=spine_sha256,
    )
    declared = _uk_gates_spec()
    declared_ids = {entry.id for entry in declared.gates}
    declared_phases = tuple(declared.phases)
    reads_reports = modes["build"] != "skip"

    parts_raw: dict[str, tuple[dict[str, Any], bytes]] = {}
    part_summaries: dict[str, dict[str, Any]] = {}
    if reads_reports:
        parts_raw = {
            "spine": _load_part(spine_report_path),
            "calibration_seam": _load_part(seam_report_path),
            "release_cut": _load_part(release_cut_report_path),
        }
        for part_name, (payload, raw_bytes) in parts_raw.items():
            spec = _PART_SCOPES[part_name]
            _verify_part(
                part_name,
                payload,
                scope=frozenset(spec["scope"]),
                phases=tuple(spec["phases"]),
                policy_suffix=str(spec["policy_suffix"]),
                posture=spec["posture"],
            )
            part_summaries[part_name] = {
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "release_id": str(payload["release_id"]),
                "phases": list(payload["phases"]),
                "entry_ids": sorted(payload["gates"]),
                "gates_manifest_sha256": str(payload["gates_manifest_sha256"]),
                "policy_sha256": str(payload["policy_sha256"]),
                "statuses": _status_census(payload),
            }
        _verify_union(
            parts_raw,
            declared_ids=declared_ids,
            declared_phases=declared_phases,
            certification_excluded_ids=UK_CERTIFICATION_EXCLUDED_GATE_IDS,
        )
        _verify_report_identity(
            spine_report_bytes=parts_raw["spine"][1],
            seam_report_bytes=parts_raw["calibration_seam"][1],
            seam_payload=parts_raw["calibration_seam"][0],
            release_cut_payload=parts_raw["release_cut"][0],
            spine_sidecar=spine_sidecar,
            build_record=build_record,
            release_id=release_id,
        )
    _verify_spine_geography(spine_sidecar)
    score_receipt_bytes = score_receipt_path.read_bytes()
    score_receipt = json.loads(score_receipt_bytes)
    _verify_score_receipt(
        score_receipt,
        candidate_sha256=candidate_sha256,
        reference=reference,
        reviewed_unresolvable_measures=reviewed_unresolvable_measures,
        evaluated_on=exclusions_evaluated_on,
    )
    # After the parts' own checks, so a part for another release is refused
    # for that; the verification command checks the reform validation
    # earlier.
    reform_validation = uk_reform_validation_record(
        reform_validation_path,
        candidate_sha256=candidate_sha256,
        release_id=release_id,
    )
    try:
        results = check_results(
            declared,
            modes=modes,
            reports={name: payload for name, (payload, _raw) in parts_raw.items()},
            excluded=UK_CERTIFICATION_EXCLUDED_GATE_IDS,
        )
    except ValueError as unreported:
        raise UKReleaseCertificationError(str(unreported)) from unreported

    full_digests = _full_manifest_digests()
    run_config = build_record.get("run_config", {})
    try:
        report = compose_verification_report(
            country="uk",
            release=release_id,
            build=build_record.get("build_id"),  # type: ignore[arg-type]
            modes=modes,
            results=results,
            dataset={
                "filename": candidate_path.name,
                "sha256": candidate_sha256,
                "size_bytes": candidate_path.stat().st_size,
            },
            check_file=check_file_reference("uk", declared),
            code=code,
            build_commit=build_commit,
            changed_since_build=changed_since_build,
            build_record={"sha256": build_record_sha256},
            checks={
                part_name: {
                    "filename": UK_CERTIFICATION_CHECK_FILES[part_name],
                    "sha256": summary["sha256"],
                }
                for part_name, summary in part_summaries.items()
            },
            reform_validation=reform_validation,
            overrides=overrides,
            # What the cut was compared with: the current national build when
            # the cut fetched its inputs (microcosm#1095), and the score
            # receipt that compared the two.
            comparison={
                "reference": {
                    "release": reference.release,
                    "build": reference.build,
                    "filename": reference.filename,
                    "sha256": reference.sha256,
                    "built_with_model_package": dict(
                        reference.built_with_model_package
                    ),
                    # The release's current build, or a listed build the
                    # operator pinned for a release with none (the review of
                    # microcosm#1574).
                    "selection": reference.selection,
                },
                "report": {
                    "filename": UK_CERTIFICATION_COMPARISON_REPORT_FILE,
                    "sha256": hashlib.sha256(score_receipt_bytes).hexdigest(),
                },
            },
            uk={
                "candidate_name": candidate_name,
                # The spine whose stage receipts the release cut measured:
                # bound to the parent the calibration recorded, never an
                # operator's choice.
                "parent_spine": {"sha256": spine_sha256},
                # The change since a fixed baseline, chained across cuts so a
                # slow drift shows: a record, with no verdict (the review of
                # microcosm#1574). None when no release-cut report was read,
                # or its checks failed before recording it.
                "since_baseline": (
                    _since_baseline_if_recorded(parts_raw["release_cut"][0])
                    if reads_reports
                    else None
                ),
                "parts": part_summaries,
                "spec": {
                    "gates_manifest_sha256": full_digests["gates_manifest_sha256"],
                    "policy_sha256": full_digests["policy_sha256"],
                    "spec_fingerprint": full_digests["spec_fingerprint"],
                    "declared_entry_count": len(declared_ids),
                    "declared_phases": list(declared_phases),
                    "shared_gate_ids": sorted(UK_SHARED_GATE_IDS),
                    "certification_excluded_gate_ids": sorted(
                        UK_CERTIFICATION_EXCLUDED_GATE_IDS
                    ),
                },
                "doctrine": {
                    "payload": dict(run_config.get("doctrine", {})),
                    "overrides": dict(run_config.get("doctrine_overrides", {})),
                },
                # The diagnostics the build record binds, which the read
                # check reports were measured on (_verify_report_identity).
                "diagnostics_sha256": str(
                    (
                        build_record.get("artifacts", {}).get("diagnostics_json") or {}
                    ).get("sha256")
                ),
                "score_evaluation": _score_receipt_summary(score_receipt),
                "exclusions_evaluated_on": exclusions_evaluated_on.isoformat(),
            },
        )
    except VerificationReportError as malformed:
        raise UKReleaseCertificationError(str(malformed)) from malformed
    # In the report's own field order.
    _write_json(report_path, report, sort_keys=False)
    return report


# ---------------------------------------------------------------------------
# Refusal helpers
# ---------------------------------------------------------------------------


def _load_part(path: Path) -> tuple[dict[str, Any], bytes]:
    if not path.is_file():
        raise UKReleaseCertificationError(f"certification part absent: {path}")
    raw = path.read_bytes()
    payload = json.loads(raw)
    if not isinstance(payload, Mapping):
        raise UKReleaseCertificationError(
            f"certification part {path} is not a JSON object."
        )
    return dict(payload), raw


def _verify_part(
    part_name: str,
    payload: Mapping[str, Any],
    *,
    scope: frozenset[str],
    phases: tuple[str, ...],
    policy_suffix: str,
    posture: str | None,
) -> None:
    if payload.get("schema_version") != 4:
        raise UKReleaseCertificationError(
            f"{part_name}: schema_version must be 4, got "
            f"{payload.get('schema_version')!r}."
        )
    if payload.get("country") != "uk":
        raise UKReleaseCertificationError(f"{part_name}: country must be 'uk'.")
    # A part that blocked, or whose blocking checks did not pass, is not
    # refused here: its checks' statuses give the build group its verdict
    # (microcosm.build.verification.check_results).
    _verify_blocked_part_records_a_failure(part_name, payload)
    if list(payload.get("phases", ())) != list(phases):
        raise UKReleaseCertificationError(
            f"{part_name}: phases must be {list(phases)}, got "
            f"{payload.get('phases')!r}."
        )
    if posture is not None and payload.get("posture") != posture:
        raise UKReleaseCertificationError(
            f"{part_name}: posture must be {posture!r}, got {payload.get('posture')!r}."
        )
    gates = payload.get("gates")
    if not isinstance(gates, Mapping) or set(gates) != set(scope):
        missing = sorted(set(scope) - set(gates or ()))
        extra = sorted(set(gates or ()) - set(scope))
        raise UKReleaseCertificationError(
            f"{part_name}: entry ids must equal the declared scope; "
            f"missing {missing}, extra {extra}."
        )
    _verify_projection_source(part_name, gates)
    expected = _scoped_digests(scope, phases=phases, policy_suffix=policy_suffix)
    for field in ("gates_manifest_sha256", "policy_sha256"):
        if payload.get(field) != expected[field]:
            raise UKReleaseCertificationError(
                f"{part_name}: {field} does not match the committed spec's "
                f"scoped manifest ({payload.get(field)!r} != "
                f"{expected[field]!r}); the part did not run the declared "
                "gate spec."
            )
    _verify_part_attestation(part_name, payload)


def _verify_blocked_part_records_a_failure(
    part_name: str, payload: Mapping[str, Any]
) -> None:
    """Refuse a part that says it blocked but records no blocking check
    that did not pass.

    A runner blocks only on a release-blocking check that failed or whose
    evidence was absent (``microcosm.build.gate_battery``), never on a
    diagnostic one, so such a part contradicts itself; read as it stands,
    it would give the build group a pass (reviews 1 and 2 of tracker task
    7b · 10). The blocking setting is the committed check file's.
    """

    blocked_at = payload.get("blocked_at_phase")
    if blocked_at is None:
        return
    gates = payload.get("gates")
    entries = {entry.id: entry for entry in _uk_gates_spec().gates}
    blocking_not_passed = sorted(
        check_id
        for check_id, result in (gates.items() if isinstance(gates, Mapping) else ())
        if check_id in entries
        and entries[check_id].criticality == "release_blocking"
        and (result.get("status") if isinstance(result, Mapping) else None)
        not in PASSING_STATUSES
    )
    if not blocking_not_passed:
        raise UKReleaseCertificationError(
            f"{part_name}: blocked at phase {blocked_at!r}, but it records no "
            "blocking check that did not pass; a part blocks only on one."
        )


def _verify_projection_source(part_name: str, gates: Mapping[str, Any]) -> None:
    """Refuse a part whose projection fence passed without reading an
    installed engine.

    Only the calibration seam carries the fence. Its ``details`` record the
    projection's source: ``policyengine-uk==<version>`` when the seam read
    the installed engine, the pins label when it had none. A pinned
    projection passes the gate (the binding drift-checks it against itself),
    which is why the refusal lives here, on the only path to a verified
    build. A fence that did not pass fails the build group through its
    status, and may record no source, so only a passed one is checked.
    """

    entry = gates.get(_PROJECTION_GATE_ID)
    if not isinstance(entry, Mapping) or entry.get("status") != "passed":
        return
    details = entry.get("details")
    engine = details.get("projection_engine") if isinstance(details, Mapping) else None
    if not uk_cgt_projection_read_from_engine(engine):
        raise UKReleaseCertificationError(
            f"{part_name}: {_PROJECTION_GATE_ID}.details.projection_engine must "
            f"name the installed engine ({UK_CGT_PROJECTION_ENGINE_LABEL_PREFIX}"
            f"<version>), got {engine!r}; a fence projected from the manifest "
            "pins evaluates the gate but cannot certify."
        )


def _verify_part_attestation(part_name: str, payload: Mapping[str, Any]) -> None:
    """Refuse a part whose attestation is absent or of another schema.

    A part carries no signature; the certification records its SHA-256. A
    part written under an older attestation schema (6 carried an HMAC
    signature) comes from code before this one and cannot certify.
    """

    attestation = payload.get("attestation")
    if not isinstance(attestation, Mapping):
        raise UKReleaseCertificationError(f"{part_name}: attestation absent.")
    if attestation.get("schema_version") != GATE_BATTERY_ATTESTATION_SCHEMA_VERSION:
        raise UKReleaseCertificationError(
            f"{part_name}: attestation.schema_version must be "
            f"{GATE_BATTERY_ATTESTATION_SCHEMA_VERSION}, got "
            f"{attestation.get('schema_version')!r}."
        )


def _verify_union(
    parts: Mapping[str, tuple[Mapping[str, Any], bytes]],
    *,
    declared_ids: set[str],
    declared_phases: tuple[str, ...],
    certification_excluded_ids: frozenset[str] = frozenset(),
) -> None:
    seen: dict[str, list[str]] = {}
    phases_covered: set[str] = set()
    for part_name, (payload, _raw) in parts.items():
        for gate_id in payload["gates"]:
            seen.setdefault(gate_id, []).append(part_name)
        phases_covered.update(str(phase) for phase in payload["phases"])
    union = set(seen)
    undeclared_exclusions = sorted(certification_excluded_ids - declared_ids)
    if undeclared_exclusions:
        raise UKReleaseCertificationError(
            "certification exclusions name undeclared gate ids: "
            f"{undeclared_exclusions}."
        )
    evaluated_exclusions = sorted(certification_excluded_ids & union)
    if evaluated_exclusions:
        raise UKReleaseCertificationError(
            "certification-excluded gate ids were evaluated by national parts: "
            f"{evaluated_exclusions}."
        )
    gap = sorted(declared_ids - union - set(certification_excluded_ids))
    if gap:
        raise UKReleaseCertificationError(
            f"certification gap: declared gate ids evaluated by no part: {gap}."
        )
    undeclared = sorted(union - declared_ids)
    if undeclared:
        raise UKReleaseCertificationError(
            f"certification parts evaluate undeclared gate ids: {undeclared}."
        )
    overlap = sorted(
        gate_id
        for gate_id, owners in seen.items()
        if len(owners) > 1 and gate_id not in UK_SHARED_GATE_IDS
    )
    if overlap:
        raise UKReleaseCertificationError(
            f"certification overlap beyond the declared shared ids: {overlap}."
        )
    for shared in sorted(UK_SHARED_GATE_IDS):
        if len(seen.get(shared, [])) < 2:
            raise UKReleaseCertificationError(
                f"declared shared gate id {shared!r} was evaluated by "
                f"{seen.get(shared, [])}; a shared id must be measured on "
                "both of its frames."
            )
    if phases_covered != set(declared_phases):
        raise UKReleaseCertificationError(
            f"certification phase coverage {sorted(phases_covered)} does not "
            f"equal the declared phase order {list(declared_phases)}."
        )


def _verify_candidate_identity(
    *,
    build_record: Mapping[str, Any],
    candidate_path: Path,
    candidate_sha256: str,
    spine_sha256: str,
) -> None:
    """Refuse a candidate the build record did not stage, or a spine the
    calibration did not consume: checked in every mode."""

    # The spine supplied as stage evidence must be the parent the
    # calibration consumed: the build record carries that parent's digest
    # twice (input posture and source pins), and both must name it.
    recorded_parents = {
        "input_posture.sha256": (build_record.get("input_posture") or {}).get("sha256"),
        "source_pins.input_h5.sha256": (
            (build_record.get("source_pins") or {}).get("input_h5") or {}
        ).get("sha256"),
    }
    if any(value != spine_sha256 for value in recorded_parents.values()):
        raise UKReleaseCertificationError(
            "the spine supplied as stage evidence is not the parent the "
            f"calibration recorded: build record {recorded_parents}, supplied "
            f"{spine_sha256!r}; the family build-state gates were measured on "
            "another build's receipts."
        )
    staged = (build_record.get("artifacts") or {}).get("staging_h5") or {}
    if staged.get("sha256") != candidate_sha256:
        raise UKReleaseCertificationError(
            "the seam's build record staged a different candidate than the "
            "one under verification."
        )
    measured_candidate = hashlib.sha256(candidate_path.read_bytes()).hexdigest()
    if measured_candidate != candidate_sha256:
        raise UKReleaseCertificationError(
            f"candidate bytes measure {measured_candidate}, not the pinned "
            f"{candidate_sha256}."
        )


def _verify_report_identity(
    *,
    spine_report_bytes: bytes,
    seam_report_bytes: bytes,
    seam_payload: Mapping[str, Any],
    release_cut_payload: Mapping[str, Any],
    spine_sidecar: Mapping[str, Any],
    build_record: Mapping[str, Any],
    release_id: str,
) -> None:
    """Refuse check reports this build did not write: checked whenever the
    reports are read. Whether their checks passed is the verdict's, not a
    refusal."""

    sidecar_binding = spine_sidecar.get("spine_gate_report")
    if not isinstance(sidecar_binding, Mapping):
        raise UKReleaseCertificationError(
            "spine sidecar carries no spine_gate_report binding."
        )
    spine_report_sha = hashlib.sha256(spine_report_bytes).hexdigest()
    if sidecar_binding.get("sha256") != spine_report_sha:
        raise UKReleaseCertificationError(
            "spine battery report bytes do not match the sidecar's binding; "
            "the report does not describe this spine build."
        )
    provenance = build_record.get("spine_provenance", {})
    recorded = provenance.get("spine_gate_report", {})
    if recorded.get("sha256") != spine_report_sha:
        raise UKReleaseCertificationError(
            "the seam's build record binds a different spine battery report "
            "than the one supplied; the calibration did not consume this "
            "spine build."
        )
    artifacts = build_record.get("artifacts", {})
    seam_report_sha = hashlib.sha256(seam_report_bytes).hexdigest()
    recorded_seam = artifacts.get("terminal_gate_json", {})
    if recorded_seam.get("sha256") != seam_report_sha:
        raise UKReleaseCertificationError(
            "the seam battery report bytes do not match the build record's binding."
        )
    diagnostics_sha = artifacts.get("diagnostics_json", {}).get("sha256")
    for part_name, payload in (
        ("calibration_seam", seam_payload),
        ("release_cut", release_cut_payload),
    ):
        evidence = payload.get("release_evidence", {})
        if evidence.get("calibration_diagnostics_sha256") != diagnostics_sha:
            raise UKReleaseCertificationError(
                f"{part_name}: release evidence pins a different diagnostics "
                "digest than the build record; the parts were not measured "
                "on one calibration."
            )
    if release_cut_payload.get("release_id") != release_id:
        raise UKReleaseCertificationError(
            "the release-cut battery ran under release id "
            f"{release_cut_payload.get('release_id')!r}, not the "
            f"verification's {release_id!r}."
        )
    if release_cut_payload.get("release_candidate") is not True:
        raise UKReleaseCertificationError(
            "the release-cut battery must run at release-candidate strictness."
        )


def _verify_spine_geography(spine_sidecar: Mapping[str, Any]) -> None:
    """Refuse a spine whose areas a national release cannot certify.

    The certifier's half of the geography binding check (microcosm#931; the
    dense release pre-flight's is the other). The national line builds on a
    geography-first spine of one geographic clone, so the spine's build
    sidecar must record K = 1 (``geographic_clone_count``, the int one; a
    sidecar that records none describes one clone, as the bound checkpoint
    reads it) and a ``geography`` block that is a release's. The block is
    held, with the sidecar's K beside it, to K = 1 by the helper the
    pre-flight holds a dense candidate's binding to,
    :func:`~microcosm.build.uk_runtime.country_adapter.uk_spine_geography_binding_failures`:
    the atomic law, keyed on the geography key, under a definition named by
    its SHA-256, on exactly the conditioned supports ``sources.yaml``
    registers, on the spine's area stream. The certifier tool holds the
    sidecar to the one the calibration recorded (its digest in the build
    record's ``spine_provenance``) and runs this check before its battery as
    well. The refusal names each field that fails and K, never a value.
    """

    from microcosm.build.uk_runtime import country_adapter
    from microcosm.build.uk_runtime.spine_posture import NATIONAL_CLONE_COUNT

    lead = (
        "a national release certifies only a spine of one geographic clone "
        "whose geography binding is a release's (microcosm#931); "
    )
    clones = spine_sidecar.get("geographic_clone_count", NATIONAL_CLONE_COUNT)
    geography = spine_sidecar.get("geography")
    if not (isinstance(geography, Mapping) and geography):
        refusal = (
            "the spine sidecar records no geography binding (a spine that "
            "runs no area draw writes none)"
        )
        if type(clones) is not int or clones != NATIONAL_CLONE_COUNT:
            refusal += (
                f", and its geographic_clone_count is not K = {NATIONAL_CLONE_COUNT}"
            )
        raise UKReleaseCertificationError(lead + refusal + ".")
    failures = country_adapter.uk_spine_geography_binding_failures(
        {**geography, "geographic_clone_count": clones},
        clone_count=NATIONAL_CLONE_COUNT,
    )
    if failures:
        raise UKReleaseCertificationError(
            lead + "the spine sidecar's binding fails: " + "; ".join(failures) + "."
        )


#: The head-to-head receipt a certification reads (candidate_score schema 2).
UK_SCORE_RECEIPT_SCHEMA_VERSION = 2


def _verify_score_receipt(
    receipt: Mapping[str, Any],
    *,
    candidate_sha256: str,
    reference: Any,
    reviewed_unresolvable_measures: Mapping[str, Any] | None = None,
    evaluated_on: date | None = None,
) -> None:
    artifacts = receipt.get("artifacts")
    scored = (
        artifacts.get("candidate", {}).get("sha256")
        if isinstance(artifacts, Mapping)
        else None
    )
    if scored != candidate_sha256:
        raise UKReleaseCertificationError(
            "the score receipt's artifacts.candidate.sha256 is "
            f"{scored!r}, not the candidate under certification "
            f"({candidate_sha256!r}); the comparison must be measured on "
            "this candidate's bytes."
        )
    # The comparison (microcosm#1095) decides nothing; the certifier requires
    # that it was made, on this candidate, against the cut's own reference,
    # and that its surface closes over the rows it pruned.
    evaluation = receipt.get("evaluation")
    if (
        not isinstance(evaluation, Mapping)
        or evaluation.get("schema_version") != UK_SCORE_RECEIPT_SCHEMA_VERSION
    ):
        raise UKReleaseCertificationError(
            "the score receipt carries no schema-2 evaluation block; re-score "
            "the candidate against the cut's reference with "
            "tools/score_uk_national_candidate.py."
        )
    scored_reference = (
        artifacts.get("reference", {}).get("sha256")
        if isinstance(artifacts, Mapping)
        else None
    )
    recorded = receipt.get("reference")
    named = (
        (recorded.get("release"), recorded.get("build"), recorded.get("sha256"))
        if isinstance(recorded, Mapping)
        else None
    )
    if scored_reference != reference.sha256 or named != (
        reference.release,
        reference.build,
        reference.sha256,
    ):
        raise UKReleaseCertificationError(
            "the score receipt compared the candidate with another reference "
            f"than the cut's ({reference.label}, {reference.sha256}); re-score "
            "the candidate against the reference the cut recorded."
        )
    surface = evaluation.get("scored_surface")
    counts = (
        {key: surface.get(key) for key in ("n_scored", "n_pruned", "n_surface")}
        if isinstance(surface, Mapping)
        else {}
    )
    if (
        len(counts) != 3
        or not all(isinstance(value, int) and value >= 0 for value in counts.values())
        or counts["n_scored"] + counts["n_pruned"] != counts["n_surface"]
        or counts["n_scored"] == 0
    ):
        raise UKReleaseCertificationError(
            "the score receipt's scored surface does not close: n_scored + "
            "n_pruned must equal n_surface with at least one scored target."
        )
    # Every pruned measure must stand on the committed reviewed register,
    # under the cut's own reference: the scorer's inference is re-checked
    # here against the register of record, so a receipt scored under another
    # register, or another reference's entries, cannot certify.
    pruned = receipt.get("reference_unresolvable_pruned")
    measures = pruned.get("measures", []) if isinstance(pruned, Mapping) else []
    if measures:
        from microcosm.build.uk_runtime.candidate_score import (
            load_uk_reference_unresolvable_measures,
            uk_reference_unresolvable_register_digest,
        )

        reviewed = (
            load_uk_reference_unresolvable_measures(reference_label=reference.label)
            if reviewed_unresolvable_measures is None
            else reviewed_unresolvable_measures
        )
        unlisted = sorted(str(m) for m in measures if str(m) not in reviewed)
        if unlisted:
            raise UKReleaseCertificationError(
                "the score receipt pruned targets through measure(s) not on the "
                "reviewed reference-unresolvable register for "
                f"{reference.label}: {unlisted}; pruning from both arms stands "
                "only on a signed entry, so the cut cannot be certified on this "
                "receipt."
            )
        if reviewed_unresolvable_measures is None:
            register = pruned.get("reviewed_register")
            named_digest = (
                register.get("sha256") if isinstance(register, Mapping) else None
            )
            committed = uk_reference_unresolvable_register_digest()["sha256"]
            if named_digest != committed:
                raise UKReleaseCertificationError(
                    "the score receipt was scored under reference-unresolvable "
                    f"register {named_digest!r}, not the committed register "
                    f"({committed}); re-score the candidate on the register of "
                    "record."
                )
        # An entry suppresses only inside its window, at the certification's
        # own evaluation date: a receipt scored while an entry was in force
        # does not outlive the entry.
        if evaluated_on is not None:
            out_of_window = {
                str(m): (
                    f"expired {reviewed[str(m)].expires_on}"
                    if reviewed[str(m)].expired(evaluated_on)
                    else f"takes force {reviewed[str(m)].approved_on}"
                )
                for m in measures
                if reviewed[str(m)].expired(evaluated_on)
                or reviewed[str(m)].premature(evaluated_on)
            }
            if out_of_window:
                raise UKReleaseCertificationError(
                    "the score receipt pruned targets through reviewed "
                    "reference-unresolvable entries outside their window on "
                    f"{evaluated_on.isoformat()}: {out_of_window}; renew the "
                    "adjudication or re-score the candidate."
                )


def _score_receipt_summary(receipt: Mapping[str, Any]) -> dict[str, Any]:
    evaluation = receipt["evaluation"]
    surface = evaluation["scored_surface"]
    return {
        "reference": evaluation["reference"],
        "n_scored": surface["n_scored"],
        "n_pruned": surface["n_pruned"],
        "n_surface": surface["n_surface"],
        **dict(evaluation["losses"]),
        **dict(evaluation["targets"]),
    }


def _status_census(payload: Mapping[str, Any]) -> dict[str, int]:
    census: dict[str, int] = {}
    for entry in payload["gates"].values():
        status = str(entry.get("status"))
        census[status] = census.get(status, 0) + 1
    return census


@lru_cache(maxsize=8)
def _scoped_digests(
    scope: frozenset[str],
    *,
    phases: tuple[str, ...],
    policy_suffix: str,
) -> dict[str, str]:
    manifest = uk_scoped_gate_manifest(
        scope, phases=phases, policy_suffix=policy_suffix
    )
    return _manifest_digests(manifest)


@lru_cache(maxsize=1)
def _full_manifest_digests() -> dict[str, str]:
    return _manifest_digests(_uk_gates_spec())


def _manifest_digests(manifest: GatesManifest) -> dict[str, str]:
    run = GateBatteryRun(
        manifest,
        release_id="uk-certification-digest-derivation",
        report_path=Path(os.devnull),
        release_candidate=False,
        registry=UK_GATE_REGISTRY,
    )
    return {
        "gates_manifest_sha256": run.gates_manifest_sha256,
        "policy_sha256": run.policy_sha256,
        "spec_fingerprint": run.spec_fingerprint,
    }


def uk_reform_validation_record(
    path: Path, *, candidate_sha256: str, release_id: str
) -> dict[str, Any]:
    """The certification's record of the reform validation at ``path``.

    Refuses a file that is missing, is not JSON, or is not a complete reform
    validation, for the release ``release_id``, of the candidate whose
    digest is ``candidate_sha256``
    (:func:`~microcosm.build.uk_runtime.reform_validation.uk_reform_validation_failures`):
    every configured HMRC ready-reckoner change scored on it, each with a
    finite simulated effect beside its official figure. The record names the
    file the release carries and its bytes' digest; the file names the
    reforms it scored.
    """

    from microcosm.build.uk_runtime.reform_validation import (
        UK_REFORM_VALIDATION_FILENAME,
        uk_reform_validation_failures,
    )

    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError as missing:
        raise UKReleaseCertificationError(
            f"The reform validation {path} is missing; the national build "
            "runner's reform-validation step writes it "
            "(tools/validate_uk_reforms.py)."
        ) from missing
    try:
        payload = json.loads(raw)
    except ValueError as malformed:
        raise UKReleaseCertificationError(
            f"The reform validation {path} is not JSON: {malformed}"
        ) from malformed
    failures = uk_reform_validation_failures(
        payload, dataset_sha256=candidate_sha256, release_id=release_id
    )
    if failures:
        raise UKReleaseCertificationError(
            "The reform validation is not complete for this candidate: "
            + " ".join(failures)
        )
    return {
        "filename": UK_REFORM_VALIDATION_FILENAME,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _write_json(
    path: Path, payload: Mapping[str, Any], *, sort_keys: bool = True
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=sort_keys, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
