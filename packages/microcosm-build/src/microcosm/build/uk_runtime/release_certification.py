"""UK release-cut certification: the national battery's runner and composer.

The June national driver retired with microcosm#757 and took the only
executor of the 16 declared national preflight/terminal gates with it.
This module is their executable home (issue #757 item B5): a
``GateBatteryRun`` over the ``national`` part of ``uk/checks.json``
evaluated against the calibrated candidate, plus the **multi-part release
certification** the 2026-08-25 audit (issue comment 5413502559) specified —
the spine build's battery report (the ``spine`` part), the calibration
seam's battery report (the ``calibration`` part), and the release-cut
battery report (the ``national`` part) must union to the declared entries
outside the ``local`` and ``local_diagnostic`` parts with no gap and no
entry in two parts, with the stage and digest checks moving from
per-report to per-certification. The certification
records each part's SHA-256 and the release manifest records the
certification's, so a part cannot change after certifying without the
release contract refusing it; nothing is signed. A candidate's
shippability verdict comes only from the certification, never from a
single part's report.

The certification is the record every certified US and UK build ships,
``release_certification.json`` of kind ``microcosm_release_certification``
(:mod:`microcosm.data.release_certification`, tracker task 7b · 6), with
the UK's fields in its ``uk`` part. Builds certified before that record
carry a record of kind ``uk_release_certification``; nothing writes that
kind any more, and the release contract and the UK reference lookup
(:mod:`microcosm.build.uk_runtime.cut_reference`) still read it.

Evidence adaptation only, never verdict re-implementation: every gate in
the release-cut battery runs the UK binding the registry hands a UK run
(``check_bindings("uk")``), the binding the June runner used; this module
reconstructs the evidence the retired runner drew from live stage objects
out of the artifacts the split pipeline persists (the spine build sidecar,
the seam's diagnostics and build record, the per-run licensed input-mass
reference).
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

from microcosm.build.check_registry import check_bindings
from microcosm.build.check_run import (
    CheckRun,
    StageBlockedError,
    StageResult,
    open_check_run,
)
from microcosm.build.country_spec import GatesManifest, load_country_spec
from microcosm.build.gate_battery import (
    GATE_BATTERY_ATTESTATION_SCHEMA_VERSION,
    GATE_BATTERY_SCHEMA_VERSION,
    BlockingMode,
    EvidenceContext,
    GateBatteryRun,
    GatePhaseReport,
    part_manifest,
)
from microcosm.build.gates import FitWeightRecord
from microcosm.build.uk_runtime.calibration_run import (
    finalize_uk_scoped_gate_report,
    uk_aggregate_admin_totals,
)
from microcosm.build.uk_runtime.cgt_projection import (
    UK_CGT_PROJECTION_ENGINE_LABEL_PREFIX,
    uk_cgt_projection_read_from_engine,
)
from microcosm.build.uk_runtime.household_base_checks import (
    NATIONAL_RELEASE_PART,
    NATIONAL_RELEASE_STAGE,
)
from microcosm.build.uk_runtime.terminal_gates import uk_export_candidate_columns
from microcosm.data.release_certification import (
    ReleaseCertificationError,
    compose_release_certification,
)

__all__ = [
    "UK_CERTIFICATION_CHECK_FILES",
    "UK_CERTIFICATION_COMPARISON_REPORT_FILE",
    "UK_RELEASE_CERTIFICATION_KIND",
    "UK_RELEASE_CERTIFICATION_SCHEMA_VERSION",
    "UK_RELEASE_CUT_POSTURE",
    "UKReleaseCertificationError",
    "compose_uk_release_certification",
    "evaluate_uk_national_release_parts",
    "rehydrate_uk_fit_weight_records",
    "run_uk_national_part",
    "run_uk_national_release_part",
    "uk_national_gate_manifest",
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
#: The parts of ``uk/checks.json`` a national certification leaves out: the
#: local-area candidate's entries, certified on the local-area build; its
#: release checks (``local_release``), which the candidate preflight decides
#: on the finished build; the certifier's own checks (``national_release``),
#: decided in their own part file before the record is composed; the national
#: build's feed pin (``national_feed``), decided in its own part file, which
#: ``--allow-unpinned-feed`` waives, so a build made with the option
#: certifies as one made without it; and the promotion parts
#: (``national_promotion``, ``local_promotion``), evaluated when a build is
#: promoted, against the release's current build then.
_CERTIFICATION_EXCLUDED_PARTS = (
    "local",
    "local_diagnostic",
    "local_release",
    "national_release",
    "national_feed",
    "national_promotion",
    "local_promotion",
)

#: Each certification part's part of ``uk/checks.json`` and posture. The
#: part fixes the entries, stages and manifest policy, so the re-derived
#: digests only match a report that really ran the committed check file's
#: part.
_CERTIFICATION_PARTS: Mapping[str, Mapping[str, object]] = {
    "spine": {"part": "spine", "posture": None},
    "calibration_seam": {"part": "calibration", "posture": "calibration_seam"},
    "release_cut": {"part": "national", "posture": UK_RELEASE_CUT_POSTURE},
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


def _uk_part(part: str) -> GatesManifest:
    return part_manifest(_uk_gates_spec(), part)


#: The declared ids the national certification leaves out: the entries of
#: the parts in :data:`_CERTIFICATION_EXCLUDED_PARTS`.
UK_CERTIFICATION_EXCLUDED_GATE_IDS = frozenset(
    entry.id for part in _CERTIFICATION_EXCLUDED_PARTS for entry in _uk_part(part).gates
)


@lru_cache(maxsize=1)
def uk_national_gate_manifest() -> GatesManifest:
    """The release-cut battery's manifest: the ``national`` part
    (``national.preflight`` and ``national.end``)."""

    return _uk_part("national")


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


def run_uk_national_release_part(
    evidence: EvidenceContext,
    *,
    results_path: Path,
    release_id: str,
    gate_registry: Mapping[str, Any] | None = None,
) -> StageResult:
    """Run the certifier's own checks: the ``national_release`` part.

    One enforcing run as a release candidate, so absent evidence blocks,
    with stage ``national_release.final`` on ``evidence``
    (``household_base_checks.national_release_evidence``), finished to
    ``results_path``.

    Raises:
        StageBlockedError: An entry blocks; the part file is written first,
            stopped at the stage.
    """

    manifest = _uk_part(NATIONAL_RELEASE_PART)
    with open_check_run(
        manifest,
        NATIONAL_RELEASE_PART,
        release_id=release_id,
        results_path=results_path,
        release_candidate=True,
        registry=check_bindings("uk") if gate_registry is None else gate_registry,
    ) as run:
        result = run.run_stage(NATIONAL_RELEASE_STAGE, evidence)
        run.finish()
    return result


def evaluate_uk_national_release_parts(
    frame: Any,
    *,
    national_release_evidence: EvidenceContext,
    national_release_results_path: Path,
    national_results_path: Path,
    report_path: Path,
    release_id: str,
    gate_registry: Mapping[str, Any] | None = None,
    **national: Any,
) -> dict[str, Any]:
    """Run the certifier's two parts over the calibrated candidate.

    The ``national_release`` part first (:func:`run_uk_national_release_part`),
    before anything else is evaluated, then the ``national`` part
    (:func:`run_uk_national_part`, which takes ``national``, its evidence,
    and writes ``release_cut_gates.json``).

    Returns:
        The ``release_cut_gates.json`` payload.

    Raises:
        StageBlockedError: A stage of either part blocks; its part file is
            written first, and the ``national`` part's block is also recorded
            in ``release_cut_gates.json``.
    """

    run_uk_national_release_part(
        national_release_evidence,
        results_path=national_release_results_path,
        release_id=release_id,
        gate_registry=gate_registry,
    )
    return run_uk_national_part(
        frame,
        report_path=report_path,
        results_path=national_results_path,
        release_id=release_id,
        gate_registry=gate_registry,
        **national,
    )


def run_uk_national_part(
    frame: Any,
    *,
    report_path: Path,
    results_path: Path,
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
) -> dict[str, Any]:
    """Run the ``national`` part's checks over the calibrated candidate.

    ``spine_frame`` is the frame the spine build produced, the evidence the
    input-coverage gate's family build-state half reads (typed importance
    weights and each stage's mass receipt); the calibrated candidate is the
    evidence for everything else. ``reference_surface`` is the cut's
    reference build's surface, whose carried inputs the coverage gate
    requires (microcosm#1095).

    One enforcing run as a release candidate, so an ``evidence_absent`` gap
    blocks rather than being tolerated: stages ``national.preflight`` and
    ``national.end`` run in it and it finishes to ``results_path``. A stage
    that blocks stops the run there, its part file written. Each stage is
    also recorded in ``release_cut_gates.json`` (``report_path``) as before,
    a block marked there (``BlockingMode.MARKS_ARTIFACT``) before the stop is
    raised again, so a blocked report records ``blocked_at_phase`` and gets
    neither ``posture`` nor ``aggregate_admin_measurement``.
    The local-surface compile gates run here too: the certification is the
    declared owner of the whole national scope, so the caller supplies both
    the national and the local compiled registries. Beside each it supplies
    the compile's unsupported references by period (empty where every
    reference resolved): the compile-parity gates need them to tell a
    reference that did not resolve from a fixture row with no counterpart.
    The run refuses to start on a policyengine-uk other than the pinned one
    (microcosm#1095), since its coverage engine is the installed one.

    Raises:
        StageBlockedError: A stage blocks; both files are written first.
    """

    from microcosm.build.uk_runtime.hmrc_uprating import (
        assert_installed_engine_is_pinned,
    )

    assert_installed_engine_is_pinned()
    manifest = uk_national_gate_manifest()
    registry = check_bindings("uk") if gate_registry is None else gate_registry
    battery = GateBatteryRun(
        manifest,
        release_id=release_id,
        report_path=report_path,
        release_candidate=True,
        registry=registry,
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
    with open_check_run(
        manifest,
        "national",
        release_id=release_id,
        results_path=results_path,
        release_candidate=True,
        registry=registry,
    ) as run:
        _run_and_record(
            run,
            battery,
            "national.preflight",
            EvidenceContext(artifacts=preflight_artifacts),
        )
        admin_totals, admin_receipt = uk_aggregate_admin_totals(frame, manifest)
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
        _run_and_record(
            run,
            battery,
            "national.end",
            EvidenceContext(frame=frame, artifacts=terminal_artifacts),
        )
        run.finish()
    payload = battery.report_payload()
    finalize_uk_scoped_gate_report(
        payload,
        posture=UK_RELEASE_CUT_POSTURE,
        aggregate_admin_measurement=admin_receipt,
    )
    _write_json(report_path, payload)
    return payload


def _run_and_record(
    run: CheckRun, battery: GateBatteryRun, stage: str, evidence: EvidenceContext
) -> None:
    """Run ``stage`` in the part's run and record what it decided in
    ``release_cut_gates.json``, marking a block there; a block's stop is the
    part run's, raised again once the report is written."""

    try:
        result = run.run_stage(stage, evidence)
    except StageBlockedError as stopped:
        for decided in stopped.results:
            battery.record_phase(
                GatePhaseReport(decided.stage, tuple(decided.outcomes.values()))
            )
            battery.enforce(decided.stage, mode=BlockingMode.MARKS_ARTIFACT)
        raise
    battery.record_phase(GatePhaseReport(stage, tuple(result.outcomes.values())))
    battery.enforce(stage, mode=BlockingMode.MARKS_ARTIFACT)


# ---------------------------------------------------------------------------
# The multi-part certification composer
# ---------------------------------------------------------------------------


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


def compose_uk_release_certification(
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
    certification_path: Path,
    overrides: Sequence[str] = (),
) -> dict[str, Any]:
    """Verify the three parts' reports, then write and return the record.

    Every check is a refusal: a certification only exists when the parts
    union to the declared entries outside the ``local`` and
    ``local_diagnostic`` parts with no gap, no entry in two parts, the
    stages of the three parts covered, the current attestation schema, the
    committed check file's part digests, green release-blocking verdicts, a
    closed identity join from the spine report through the sidecar, the
    build record, the diagnostics digest, and the candidate bytes, and a
    complete reform validation of the candidate
    (:func:`uk_reform_validation_record`), whose record the certification
    holds. The cut's reference (``reference_record``, the current national
    build the cut recorded when it fetched it) must be the national release's
    and not the candidate. The checks of the household base's geography and
    of the head-to-head receipt are entries of the ``national_release`` part,
    which the certifier runs before it composes the record
    (:func:`run_uk_national_release_part`).

    The record is the shared ``release_certification.json``
    (:func:`microcosm.data.release_certification.compose_release_certification`):
    the build is ``build_record["build_id"]``, the ID the release assembler
    publishes the build under; ``build_record_sha256`` is the build record
    file's digest; ``code`` is the commit that certified the build (its
    ``repository``, ``git_commit`` and ``git_dirty``), ``build_commit`` the
    commit that built it and ``changed_since_build`` the paths changed
    between the two. The checks are the three parts' reports and the
    comparison is the reference with the score receipt, each named as the
    release folder holds it (:data:`UK_CERTIFICATION_CHECK_FILES`,
    :data:`UK_CERTIFICATION_COMPARISON_REPORT_FILE`), and
    ``reform_validation`` names ``reform_validation.json`` with its SHA-256.
    The part summaries name no file path: the record ships in the release,
    and its checks name each report. ``overrides`` are the overrides of the build checks
    certification was given: ``--allow-missing-staging`` at most, which
    ``tools/certify_build.py`` gives the assembly too.
    """

    from microcosm.build.uk_runtime.cut_reference import UKCutReference
    from microcosm.build.uk_runtime.release_identity import UK_NATIONAL_RELEASE_ID

    reference = UKCutReference.from_record(reference_record)
    if reference.release != UK_NATIONAL_RELEASE_ID:
        raise UKReleaseCertificationError(
            f"A national certification compares with the national line; the "
            f"reference record names {reference.label}."
        )
    # After a promotion, re-resolving would name the candidate itself, and a
    # comparison with itself passes every gate (the review of microcosm#1574).
    if reference.sha256 == candidate_sha256 or reference.build == build_record.get(
        "build_id"
    ):
        raise UKReleaseCertificationError(
            f"The cut's reference {reference.label} is the candidate itself; a "
            "cut cannot be certified against its own build."
        )
    parts_raw = {
        "spine": _load_part(spine_report_path),
        "calibration_seam": _load_part(seam_report_path),
        "release_cut": _load_part(release_cut_report_path),
    }
    declared = _uk_gates_spec()
    declared_ids = {entry.id for entry in declared.gates}
    declared_phases = tuple(declared.phases)
    # The stages the three certified parts hold, in declared order; the
    # local-area parts' stages are certified on the local-area build.
    certified_stages = tuple(
        stage
        for spec in _CERTIFICATION_PARTS.values()
        for stage in _uk_part(str(spec["part"])).phases
    )

    part_summaries: dict[str, dict[str, Any]] = {}
    for part_name, (payload, raw_bytes) in parts_raw.items():
        spec = _CERTIFICATION_PARTS[part_name]
        _verify_part(
            part_name,
            payload,
            part=str(spec["part"]),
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
        {name: (payload, raw) for name, (payload, raw) in parts_raw.items()},
        declared_ids=declared_ids,
        declared_phases=certified_stages,
        certification_excluded_ids=UK_CERTIFICATION_EXCLUDED_GATE_IDS,
    )
    _verify_identity_join(
        spine_report_bytes=parts_raw["spine"][1],
        seam_report_bytes=parts_raw["calibration_seam"][1],
        seam_payload=parts_raw["calibration_seam"][0],
        release_cut_payload=parts_raw["release_cut"][0],
        spine_sidecar=spine_sidecar,
        build_record=build_record,
        candidate_path=candidate_path,
        candidate_sha256=candidate_sha256,
        spine_sha256=spine_sha256,
        release_id=release_id,
    )
    score_receipt_bytes = score_receipt_path.read_bytes()
    score_receipt = json.loads(score_receipt_bytes)
    # After the parts' own checks, so a part for another release is refused
    # for that; the certifier command checks the reform validation earlier.
    reform_validation = uk_reform_validation_record(
        reform_validation_path,
        candidate_sha256=candidate_sha256,
        release_id=release_id,
    )

    full_digests = _full_manifest_digests()
    run_config = build_record.get("run_config", {})
    try:
        certification = compose_release_certification(
            country="uk",
            release=release_id,
            build=build_record.get("build_id"),  # type: ignore[arg-type]
            tier="certified",
            dataset={
                "filename": candidate_path.name,
                "sha256": candidate_sha256,
                "size_bytes": candidate_path.stat().st_size,
            },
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
                    # The line's current build, or a listed build the operator
                    # pinned for a line with none (the review of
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
                # microcosm#1574).
                "since_baseline": _since_baseline(parts_raw["release_cut"][0]),
                "parts": part_summaries,
                "spec": {
                    "gates_manifest_sha256": full_digests["gates_manifest_sha256"],
                    "policy_sha256": full_digests["policy_sha256"],
                    "spec_fingerprint": full_digests["spec_fingerprint"],
                    "declared_entry_count": len(declared_ids),
                    "declared_phases": list(declared_phases),
                    "certification_excluded_gate_ids": sorted(
                        UK_CERTIFICATION_EXCLUDED_GATE_IDS
                    ),
                },
                "doctrine": {
                    "payload": dict(run_config.get("doctrine", {})),
                    "overrides": dict(run_config.get("doctrine_overrides", {})),
                },
                "diagnostics_sha256": str(
                    parts_raw["calibration_seam"][0]["release_evidence"][
                        "calibration_diagnostics_sha256"
                    ]
                ),
                "score_evaluation": _score_receipt_summary(score_receipt),
                "exclusions_evaluated_on": exclusions_evaluated_on.isoformat(),
            },
        )
    except ReleaseCertificationError as malformed:
        raise UKReleaseCertificationError(str(malformed)) from malformed
    # In the record's own field order, as the US writes it.
    _write_json(certification_path, certification, sort_keys=False)
    return certification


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
    part: str,
    posture: str | None,
) -> None:
    manifest = _uk_part(part)
    scope = frozenset(entry.id for entry in manifest.gates)
    phases = tuple(manifest.phases)
    if payload.get("schema_version") != GATE_BATTERY_SCHEMA_VERSION:
        raise UKReleaseCertificationError(
            f"{part_name}: schema_version must be {GATE_BATTERY_SCHEMA_VERSION}, "
            f"got {payload.get('schema_version')!r}."
        )
    if payload.get("country") != "uk":
        raise UKReleaseCertificationError(f"{part_name}: country must be 'uk'.")
    if payload.get("blocked_at_phase") is not None:
        raise UKReleaseCertificationError(
            f"{part_name}: blocked at phase {payload['blocked_at_phase']!r}; "
            "a blocked part cannot certify."
        )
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
            f"{part_name}: entry ids must equal the {part!r} part's; "
            f"missing {missing}, extra {extra}."
        )
    failing = sorted(
        gate_id
        for gate_id, entry in gates.items()
        if entry.get("criticality") == "release_blocking"
        and entry.get("status") != "passed"
    )
    if failing:
        raise UKReleaseCertificationError(
            f"{part_name}: release-blocking entries not passed: {failing}."
        )
    _verify_projection_source(part_name, gates)
    expected = _part_digests(part)
    for field in ("gates_manifest_sha256", "policy_sha256"):
        if payload.get(field) != expected[field]:
            raise UKReleaseCertificationError(
                f"{part_name}: {field} does not match the committed check "
                f"file's {part!r} part ({payload.get(field)!r} != "
                f"{expected[field]!r}); the part did not run the declared "
                "gate spec."
            )
    _verify_part_attestation(part_name, payload)


def _verify_projection_source(part_name: str, gates: Mapping[str, Any]) -> None:
    """Refuse a part whose projection fence did not read an installed engine.

    Only the calibration seam carries the fence. Its ``details`` record the
    projection's source: ``policyengine-uk==<version>`` when the seam read
    the installed engine, the pins label when it had none. A pinned
    projection passes the gate (the binding drift-checks it against itself),
    which is why the refusal lives here, on the only path to a certified cut.
    """

    entry = gates.get(_PROJECTION_GATE_ID)
    if entry is None:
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
    # Every entry has one stage, so one part: no id may be certified twice.
    overlap = sorted(gate_id for gate_id, owners in seen.items() if len(owners) > 1)
    if overlap:
        raise UKReleaseCertificationError(
            f"certification parts evaluate entries in more than one part: {overlap}."
        )
    if phases_covered != set(declared_phases):
        raise UKReleaseCertificationError(
            f"certification stage coverage {sorted(phases_covered)} does not "
            f"equal the certified parts' stages {list(declared_phases)}."
        )


def _verify_identity_join(
    *,
    spine_report_bytes: bytes,
    seam_report_bytes: bytes,
    seam_payload: Mapping[str, Any],
    release_cut_payload: Mapping[str, Any],
    spine_sidecar: Mapping[str, Any],
    build_record: Mapping[str, Any],
    candidate_path: Path,
    candidate_sha256: str,
    spine_sha256: str,
    release_id: str,
) -> None:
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
    staged = artifacts.get("staging_h5", {})
    if staged.get("sha256") != candidate_sha256:
        raise UKReleaseCertificationError(
            "the seam's build record staged a different candidate than the "
            "one under certification."
        )
    measured_candidate = hashlib.sha256(candidate_path.read_bytes()).hexdigest()
    if measured_candidate != candidate_sha256:
        raise UKReleaseCertificationError(
            f"candidate bytes measure {measured_candidate}, not the pinned "
            f"{candidate_sha256}."
        )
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
            f"certification's {release_id!r}."
        )
    if release_cut_payload.get("release_candidate") is not True:
        raise UKReleaseCertificationError(
            "the release-cut battery must run at release-candidate strictness."
        )
    if release_cut_payload.get("shippable") is not True:
        raise UKReleaseCertificationError(
            "the release-cut battery's own report is not shippable."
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
def _part_digests(part: str) -> dict[str, str]:
    """The digests a report of one part of ``uk/checks.json`` carries."""

    return _manifest_digests(_uk_part(part))


@lru_cache(maxsize=1)
def _full_manifest_digests() -> dict[str, str]:
    return _manifest_digests(_uk_gates_spec())


def _manifest_digests(manifest: GatesManifest) -> dict[str, str]:
    # A run states every condition its entries apply under; the digests hash
    # the declarations, never the values, so each is stated false.
    run = GateBatteryRun(
        manifest,
        release_id="uk-certification-digest-derivation",
        report_path=Path(os.devnull),
        release_candidate=False,
        registry=check_bindings("uk"),
        conditions={
            entry.applies_when.condition: False
            for entry in manifest.gates
            if entry.applies_when is not None
        },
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
