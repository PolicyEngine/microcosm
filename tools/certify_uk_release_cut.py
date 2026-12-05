"""Certify a calibrated UK national candidate for release.

The release-cut certification producer (microcosm#757 item B5): runs the 18
declared national preflight/terminal gates over the calibrated candidate —
the executable home the June driver's retirement left empty — then composes
the multi-part certification over the spine build's battery report, the
calibration seam's battery report, and the fresh release-cut report. The
parts must union to the full declared gate-entry set with no gap and no
overlap beyond the declared shared ids, each signed by its producer, over
one closed identity join (spine report -> sidecar -> build record ->
diagnostics -> candidate bytes). The spine's build sidecar must be the one
the build record's digest names, and its geography binding a release's: one
geographic clone, the areas drawn on the conditioned supports sources.yaml
registers, under the definition those supports compose (recomputed from the
three ``--spine-support-*`` files), with the resource and stage artifact
pins of the package the certifier runs from, all checked before any gate
runs; the candidate must carry no geographic clone index (microcosm#931). A
candidate's shippability verdict comes only from the certification this
driver writes.

The battery always runs at release-candidate strictness: evidence_absent
gaps block. The head-to-head score receipt is cross-pinned into the
certification (the audit's third carried defect), so the comparison is signed
run evidence rather than a null slot. The certification names the reference
the cut was compared with, the current national build the cut recorded
(``--reference-record``, microcosm#1095), and refuses a receipt measured
against any other. It refuses a candidate whose reform validation
(``--reform-validation-json``, HMRC's ready-reckoner changes scored on the
candidate by ``tools/validate_uk_reforms.py``) is missing or incomplete,
before any gate runs, and records the file's digest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path

from microcosm.build.ledger_artifact import load_ledger_consumer_artifact
from microcosm.build.logbook_adoption import (
    AttemptState,
    append_phase,
    apply_error_verdict,
    error_receipt_path,
    git_code_pin,
    local_artifact_reference,
    record_terminal_attempt,
    resolve_predecessor,
    role_pins_digest,
    write_error_receipt,
)
from microcosm.build.uk_runtime.chronicle_feed import (
    require_uk_chronicle_feed_row_contracts,
)
from microcosm.build.uk_runtime.derived_facts import uk_derived_fact_rows
from microcosm.build.uk_runtime.frs_release import load_uk_frs_release
from microcosm.build.uk_runtime.hmrc_uprating import assert_installed_engine_is_pinned
from microcosm.build.uk_runtime.ledger_targets import (
    compile_uk_local_target_registry,
    compile_uk_target_registry,
    load_uk_local_area_crosswalk,
    uk_registry_on_calibration_line,
)
from microcosm.build.uk_runtime.measure_simulation import (
    apply_uk_calibration_measure_exclusions,
    load_uk_calibration_measure_exclusions,
)
from microcosm.build.uk_runtime.national_frame import (
    UK_NATIONAL_EXPORT_DROPPED_COLUMNS,
    load_uk_national_frame,
)
from microcosm.build.uk_runtime.reference_surface import load_uk_reference_surface
from microcosm.build.uk_runtime.release_certification import (
    UKReleaseCertificationError,
    _verify_spine_geography,
    compose_uk_release_certification,
    rehydrate_uk_fit_weight_records,
    run_uk_release_cut_battery,
    uk_reform_validation_record,
    uk_release_parity_evidence,
)
from microcosm.build.uk_runtime.release_identity import UK_NATIONAL_RELEASE_ID
from microcosm.build.uk_runtime.release_input_coverage import (
    PolicyEngineUKCoverageEngine,
)
from microcosm.build.uk_runtime.support_floor import (
    load_uk_support_floor_declaration,
    narrow_uk_registry_by_support_floor,
    uk_support_floor_from_payload,
)
from microcosm.build.uk_runtime.weight_year import uk_solve_year_frame
from microcosm.build.uk_runtime.weighted_integrity import (
    exclusion_evaluation_date,
    load_uk_input_mass_reference,
)

_SHA256 = re.compile(r"[0-9a-f]{64}")
_REPOSITORY = Path(__file__).resolve().parents[1]
_PIPELINE = "uk-frs-release-certification"
_LEDGER_COMPILE_PARITY_PERIODS = (2025,)
_LOCAL_COMPILE_PARITY_PERIOD = 2025


def _ledger_facts_size(path: Path) -> int:
    """The consumer facts file's size: the artifact directory holds it."""

    facts = path / "consumer_facts.jsonl" if path.is_dir() else path
    return facts.stat().st_size


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    # The engine freeze, before either H5 is hashed (microcosm#1095).
    assert_installed_engine_is_pinned()
    started_at = time.perf_counter()
    started_ts = datetime.now(UTC)
    code_pin = git_code_pin(_REPOSITORY)
    predecessor = resolve_predecessor(args.logbook_prev_row_digest)
    # Logbook pin roles carry exactly the digest and the byte size, as the
    # builds' do; a digest alone refused every real certification up front.
    source_pins = {
        "candidate_h5": {
            "sha256": args.candidate_sha256,
            "size_bytes": args.candidate_h5.stat().st_size,
        },
        "ledger_facts": {
            "sha256": args.ledger_facts_sha256,
            "size_bytes": _ledger_facts_size(args.ledger_facts),
        },
        "spine_h5": {
            "sha256": args.spine_sha256,
            "size_bytes": args.spine_h5.stat().st_size,
        },
    }
    state = AttemptState(
        build_id=f"{_PIPELINE}-attempt-{started_ts.strftime('%Y%m%dT%H%M%SZ')}",
        identity_digest=hashlib.sha256(
            json.dumps(
                {
                    "pipeline": _PIPELINE,
                    "release_id": args.release_id,
                    "candidate_sha256": args.candidate_sha256,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest(),
        input_pins_digest=role_pins_digest(source_pins),
        phases_reached=["attempt_started"],
        gate_verdicts={},
    )
    spool_dir = args.certification_json.parent / "logbook-spool"
    try:
        summary = _run(args, state)
    except BaseException as error:
        error_path = write_error_receipt(
            error_receipt_path(
                args.certification_json.parent / "logbook-receipts",
                build_id=state.build_id,
            ),
            state=state,
            pipeline=_PIPELINE,
            error=error,
        )
        apply_error_verdict(
            state,
            f"{local_artifact_reference(error_path, repository_hint=_REPOSITORY)}"
            "#/error_type",
        )
        record_terminal_attempt(
            state=state,
            started_at=started_at,
            started_ts=started_ts,
            pipeline=_PIPELINE,
            rung="f100",
            seed=None,
            code_pin=code_pin,
            disposition=(
                "discarded" if isinstance(error, KeyboardInterrupt) else "failed"
            ),
            predecessor=predecessor,
            spool_dir=spool_dir,
        )
        raise
    state.artifact_location = local_artifact_reference(
        args.certification_json, repository_hint=_REPOSITORY
    )
    record_terminal_attempt(
        state=state,
        started_at=started_at,
        started_ts=started_ts,
        pipeline=_PIPELINE,
        rung="f100",
        seed=None,
        code_pin=code_pin,
        disposition="certified",
        predecessor=predecessor,
        spool_dir=spool_dir,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _nested(payload: object, *keys: str) -> object:
    """Walk mapping keys, returning None where the path is absent."""

    current = payload
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _verify_spine_package(sidecar: dict, args: argparse.Namespace) -> None:
    """Refuse a spine built from another package than the certifier's.

    The spine may have been built at another commit than the one certifying
    it (microcosm#931), so the sidecar the calibration recorded is held to
    this checkout's package: its ``resource_pins`` and ``stage_artifact_pins``
    must be the package's for the stages it ran
    (``spine_build.uk_spine_package_pin_failures``), and its geography
    block's ``definition_sha256`` must name the definition the three
    conditioned supports compose
    (``country_adapter.uk_spine_definition_failures``). The supports are
    ``--spine-support-ew``, ``--spine-support-scotland`` and
    ``--spine-support-ni`` (``spine_build.SPINE_SUPPORT_FLAGS``), each held to
    sources.yaml's conditioned register first. The refusal names flags,
    fields, stages, resources and artifacts, never a digest or a path.
    """

    from microcosm.build.uk_runtime.country_adapter import (
        uk_spine_definition_failures,
    )
    from microcosm.build.uk_runtime.spine_build import (
        SPINE_SUPPORT_FLAGS,
        _atomic_support_argument,
        registered_atomic_support_payloads,
        uk_spine_package_pin_failures,
    )

    paths = {
        system: getattr(args, _atomic_support_argument(flag), None)
        for system, flag in SPINE_SUPPORT_FLAGS.items()
    }
    missing = [
        flag for system, flag in SPINE_SUPPORT_FLAGS.items() if paths[system] is None
    ]
    if missing:
        raise SystemExit(
            f"error: the certifier requires {', '.join(missing)}: the conditioned "
            "atomic-area supports the spine's areas were drawn on, from which it "
            "recomputes the spine's area definition (microcosm#931)."
        )
    try:
        supports = registered_atomic_support_payloads(paths, flags=SPINE_SUPPORT_FLAGS)
    except ValueError as refused:
        raise SystemExit(f"error: {refused}") from refused
    failures = [
        *(
            f"its geography binding's {failure}"
            for failure in uk_spine_definition_failures(
                sidecar.get("geography"), supports
            )
        ),
        *(f"its {failure}" for failure in uk_spine_package_pin_failures(sidecar)),
    ]
    if failures:
        raise SystemExit(
            "error: a release certifies only a spine built from the package it is "
            "certified with (microcosm#931); the spine sidecar fails it: "
            + "; ".join(failures)
            + "."
        )


def _refuse_clone_indexed_candidate(frame) -> None:
    """Refuse a national candidate that carries a geographic clone index.

    The national line's release boundary drops each entity's clone index,
    constant on the one-clone spine the line builds on (microcosm#931), and
    the release cut's degenerate-surface gate, which skips what the national
    line drops at export, would let a kept one through. So the certifier
    refuses such a candidate itself; the refusal names the columns, never a
    value.
    """

    carried = [
        column
        for entity, columns in UK_NATIONAL_EXPORT_DROPPED_COLUMNS.items()
        for column in columns
        if column in frame.table(entity).columns
    ]
    if carried:
        raise SystemExit(
            "error: a national release carries no geographic clone index "
            f"(microcosm#931); the candidate carries {', '.join(carried)}."
        )


def _run(args: argparse.Namespace, state: AttemptState) -> dict[str, object]:
    measured = hashlib.sha256(args.candidate_h5.read_bytes()).hexdigest()
    if measured != args.candidate_sha256:
        raise SystemExit(
            "error: --candidate-h5 sha mismatch: "
            f"measured {measured}, pinned {args.candidate_sha256}"
        )
    spine_measured = hashlib.sha256(args.spine_h5.read_bytes()).hexdigest()
    if spine_measured != args.spine_sha256:
        raise SystemExit(
            "error: --spine-h5 sha mismatch: "
            f"measured {spine_measured}, pinned {args.spine_sha256}"
        )
    sidecar_path = args.spine_h5.with_suffix(".build.json")
    if not sidecar_path.is_file():
        raise SystemExit(f"error: spine build sidecar absent: {sidecar_path}")
    sidecar_bytes = sidecar_path.read_bytes()
    sidecar = json.loads(sidecar_bytes.decode("utf-8"))
    spine_report_path = args.spine_h5.with_suffix(".spine_gates.json")

    diagnostics_bytes = args.diagnostics_json.read_bytes()
    diagnostics = json.loads(diagnostics_bytes)
    diagnostics_sha = hashlib.sha256(diagnostics_bytes).hexdigest()
    build_record = json.loads(args.build_record_json.read_text(encoding="utf-8"))
    recorded_diagnostics = (
        build_record.get("artifacts", {}).get("diagnostics_json", {}).get("sha256")
    )
    if recorded_diagnostics != diagnostics_sha:
        raise SystemExit(
            "error: --diagnostics-json bytes do not match the build record's "
            f"binding ({diagnostics_sha} != {recorded_diagnostics})"
        )
    # The spine is stage evidence for the family build-state gates, so it
    # must be the parent the calibration actually consumed: the build record
    # and the signed diagnostics both carry that parent's digest. A spine
    # regenerated at the same path after the solve pins fine on its own hash
    # and would lend another build's receipts to this candidate.
    recorded_parents = {
        "build_record.input_posture.sha256": _nested(
            build_record, "input_posture", "sha256"
        ),
        "build_record.source_pins.input_h5.sha256": _nested(
            build_record, "source_pins", "input_h5", "sha256"
        ),
        "diagnostics.build.input_posture.sha256": _nested(
            diagnostics, "build", "input_posture", "sha256"
        ),
    }
    mismatched = {
        key: value
        for key, value in recorded_parents.items()
        if value != args.spine_sha256
    }
    if mismatched:
        raise SystemExit(
            "error: --spine-h5 is not the candidate's recorded parent: the "
            f"calibration recorded {mismatched}, the supplied spine measures "
            f"{args.spine_sha256}; the family build-state evidence must come "
            "from the spine this candidate was calibrated from."
        )
    # The spine's build sidecar is evidence too: its stage names and
    # fit-weight records feed the release-cut battery, and the certification
    # holds its geography binding to a release's (microcosm#931). So it must
    # be the sidecar the calibration bound, whose digest the build record
    # carries; one written beside the spine since would lend the candidate
    # another build's binding.
    recorded_sidecar = _nested(build_record, "spine_provenance", "sidecar", "sha256")
    if recorded_sidecar != hashlib.sha256(sidecar_bytes).hexdigest():
        raise SystemExit(
            "error: the spine build sidecar beside --spine-h5 is not the one the "
            "calibration recorded (build_record.spine_provenance.sidecar.sha256); "
            "its stage names, fit-weight records and geography binding must be "
            "the ones this candidate was calibrated on."
        )
    # The geography binding, before any gate runs: the composer holds the
    # sidecar to it again, but a spine it refuses should not cost the
    # release-cut battery and its signed report first (microcosm#931).
    try:
        _verify_spine_geography(sidecar)
    except UKReleaseCertificationError as refused:
        raise SystemExit(f"error: {refused}") from refused
    # And to the package this certifier runs from, also before any gate: the
    # spine's recorded resource and stage artifact pins, and its area
    # definition, recomputed from the conditioned supports (microcosm#931).
    _verify_spine_package(sidecar, args)
    # The reform validation, also before the release checks run: the
    # composer checks it again and records it, but a candidate whose reforms
    # were not all scored on it must not cost those checks first.
    try:
        uk_reform_validation_record(
            args.reform_validation_json,
            candidate_sha256=args.candidate_sha256,
            release_id=args.release_id,
        )
    except UKReleaseCertificationError as refused:
        raise SystemExit(f"error: {refused}") from refused
    append_phase(state, "inputs_bound")

    artifact = load_ledger_consumer_artifact(
        args.ledger_facts,
        expected_facts_sha256=args.ledger_facts_sha256,
        expected_manifest_sha256=args.ledger_manifest_sha256,
    )
    # The rows' row contracts: the committed pin's on the committed feed, and
    # declared ones on any other.
    require_uk_chronicle_feed_row_contracts(
        artifact.fact_schema_versions, facts_sha256=artifact.facts_sha256
    )
    ledger_registries = {}
    # The compile's own report of the references that did not resolve at each
    # parity period travels with the registry: the parity gate needs it to
    # reproduce the ledger_absent rows the signed resources carry. Unlike the
    # full build, which refuses an unresolved calibration-year reference, this
    # producer keeps the partial registry and leaves the verdict to the gates.
    ledger_unsupported = {}
    # Microcosm-derived facts compile beside the feed: the high-value homes
    # local cells (microcosm#1240) and region rows (microcosm#1301), DESNZ's
    # energy split onto constituencies (microcosm#1095), and CenTax's parent
    # cells (microcosm#1399).
    facts = (*artifact.facts, *uk_derived_fact_rows())
    for period in _LEDGER_COMPILE_PARITY_PERIODS:
        compilation = compile_uk_target_registry(facts, target_period=period)
        ledger_registries[period] = compilation.registry
        ledger_unsupported[period] = compilation.unsupported
    local_compilation = compile_uk_local_target_registry(
        facts,
        target_period=_LOCAL_COMPILE_PARITY_PERIOD,
        crosswalk=load_uk_local_area_crosswalk(),
    )
    local_ledger_registries = {_LOCAL_COMPILE_PARITY_PERIOD: local_compilation.registry}
    local_ledger_unsupported = {
        _LOCAL_COMPILE_PARITY_PERIOD: local_compilation.unsupported
    }
    calibration_year = load_uk_frs_release().calibration_year
    if calibration_year in ledger_registries:
        reference_compiled = ledger_registries[calibration_year]
    else:
        reference_compiled = compile_uk_target_registry(
            facts, target_period=calibration_year
        ).registry
    # The calibration reference is the national line's surface: the rows that
    # bind on the local line only leave it as they leave the national solve
    # (calibration_lines, microcosm#1301); compile parity keeps them.
    reference_compiled, _line_receipt = uk_registry_on_calibration_line(
        reference_compiled, line="national"
    )
    evaluated_on = exclusion_evaluation_date(None)
    exclusions = load_uk_calibration_measure_exclusions()
    reference_registry, _receipt = apply_uk_calibration_measure_exclusions(
        reference_compiled, exclusions, now=evaluated_on
    )
    # The support floor drops rows on the candidate's spine (microcosm#1095
    # U3). The certifier cannot recompute support, so it reads the drops the
    # run recorded and checks them against the declared floor.
    floor_declaration = load_uk_support_floor_declaration()
    reference_registry = narrow_uk_registry_by_support_floor(
        reference_registry,
        _nested(diagnostics, "build", "measure_exclusions") or {},
        None
        if floor_declaration is None
        else uk_support_floor_from_payload(floor_declaration),
    )
    append_phase(state, "registries_compiled")

    frame, _provenance = load_uk_national_frame(args.candidate_h5)
    _refuse_clone_indexed_candidate(frame)
    # A release carries its weights at the dataset's year (microcosm#796 A19).
    # The gates stand on the solved weights, which policyengine-uk's own
    # projection to the calibration year gives back.
    frame = uk_solve_year_frame(frame, solve_year=calibration_year)
    # The spine frame is the evidence for the stage families' build state
    # (importance weights, mass receipts); the candidate is calibrated.
    spine_frame, _spine_provenance = load_uk_national_frame(args.spine_h5)
    engine = PolicyEngineUKCoverageEngine()
    reference_surface = _reference_surface(args)
    parity_evidence = uk_release_parity_evidence(
        frame,
        diagnostics_targets=diagnostics["targets"],
        reference_registry=reference_registry,
    )
    report = run_uk_release_cut_battery(
        frame,
        report_path=args.release_cut_gate_json,
        release_id=args.release_id,
        diagnostics_sha256=diagnostics_sha,
        coverage_engine=engine,
        build_stage_names=sidecar["stages"],
        ledger_registries=ledger_registries,
        local_ledger_registries=local_ledger_registries,
        ledger_unsupported=ledger_unsupported,
        local_ledger_unsupported=local_ledger_unsupported,
        parity_evidence=parity_evidence,
        fit_weight_records=rehydrate_uk_fit_weight_records(sidecar),
        input_mass_reference=_input_mass_reference(args),
        reference_surface=reference_surface,
        exclusions_evaluated_on=evaluated_on,
        spine_frame=spine_frame,
    )
    append_phase(state, "release_cut_gates_evaluated")
    for gate_id, payload in report["gates"].items():
        state.gate_verdicts[gate_id] = {
            "verdict": payload["status"],
            "receipt": (f"local://{args.release_cut_gate_json.name}#/gates/{gate_id}"),
        }

    certification = compose_uk_release_certification(
        release_id=args.release_id,
        candidate_name=args.candidate_name,
        candidate_path=args.candidate_h5,
        candidate_sha256=args.candidate_sha256,
        spine_sha256=args.spine_sha256,
        spine_report_path=spine_report_path,
        seam_report_path=args.seam_gate_report,
        release_cut_report_path=args.release_cut_gate_json,
        spine_sidecar=sidecar,
        build_record=build_record,
        score_receipt_path=args.score_receipt,
        reform_validation_path=args.reform_validation_json,
        reference_record=json.loads(args.reference_record.read_text()),
        exclusions_evaluated_on=evaluated_on,
        certification_path=args.certification_json,
    )
    append_phase(state, "certification_written")
    return {
        "certification_json": str(args.certification_json),
        "certification_sha256": hashlib.sha256(
            args.certification_json.read_bytes()
        ).hexdigest(),
        "release_cut_gate_json": str(args.release_cut_gate_json),
        "shippable": certification["shippable"],
        "parts": {
            name: part["statuses"] for name, part in certification["parts"].items()
        },
    }


def _national_reference_record(args: argparse.Namespace) -> dict:
    """The cut's reference record, refused unless it names a national build.

    The certifier certifies the national line, so its reference is the
    national line's (the review of microcosm#1574): a dense build's files
    agree with a dense record, so the line itself is checked here.
    """

    reference = json.loads(args.reference_record.read_text())
    if reference.get("release") != UK_NATIONAL_RELEASE_ID:
        raise SystemExit(
            f"error: the reference record names {reference.get('release')}, not "
            f"{UK_NATIONAL_RELEASE_ID}; the certifier compares a national cut with "
            "the national line's current build."
        )
    return reference


def _input_mass_reference(args: argparse.Namespace):
    """The cut's input-mass reference, refused unless it is the cut's reference.

    The score and the input-mass gate compare with one build (microcosm#1095):
    the reference record names it, and the input-mass file must too.
    """

    reference = _national_reference_record(args)
    loaded = load_uk_input_mass_reference(args.input_mass_reference)
    label = f"{reference.get('release')}@{reference.get('build')}"
    if loaded.label != label or loaded.sha256 != reference.get("sha256"):
        raise SystemExit(
            f"error: the input-mass reference names {loaded.label} "
            f"({loaded.sha256}), not the cut's reference {label}; write it from "
            "the cut's reference (tools/run_uk_cut.py's reference step)."
        )
    return loaded


def _reference_surface(args: argparse.Namespace):
    """The cut's reference surface, refused unless it is the cut's reference.

    The export-surface and input-coverage gates compare with the build the
    score and the input-mass gate compare with (microcosm#1095).
    """

    reference = _national_reference_record(args)
    loaded = load_uk_reference_surface(args.reference_surface)
    label = f"{reference.get('release')}@{reference.get('build')}"
    if loaded.label != label or loaded.sha256 != reference.get("sha256"):
        raise SystemExit(
            f"error: the reference surface names {loaded.label} "
            f"({loaded.sha256}), not the cut's reference {label}; write it from "
            "the cut's reference (tools/run_uk_cut.py's reference step)."
        )
    return loaded


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-h5", required=True, type=Path)
    parser.add_argument("--candidate-sha256", required=True, type=_sha256)
    parser.add_argument(
        "--candidate-name",
        required=True,
        help="The dataset name the certification certifies, e.g. microcosm_uk_2024.",
    )
    parser.add_argument("--spine-h5", required=True, type=Path)
    parser.add_argument("--spine-sha256", required=True, type=_sha256)
    parser.add_argument("--diagnostics-json", required=True, type=Path)
    parser.add_argument("--build-record-json", required=True, type=Path)
    parser.add_argument("--seam-gate-report", required=True, type=Path)
    parser.add_argument("--ledger-facts", required=True, type=Path)
    parser.add_argument("--ledger-facts-sha256", required=True, type=_sha256)
    parser.add_argument("--ledger-manifest-sha256", required=True, type=_sha256)
    parser.add_argument("--input-mass-reference", required=True, type=Path)
    parser.add_argument(
        "--reference-surface",
        required=True,
        type=Path,
        help="The export surface and carried inputs of the cut's reference.",
    )
    parser.add_argument("--score-receipt", required=True, type=Path)
    parser.add_argument(
        "--reform-validation-json",
        required=True,
        type=Path,
        help=(
            "The candidate's reform validation (tools/validate_uk_reforms.py); "
            "the certification refuses one that is missing or incomplete."
        ),
    )
    parser.add_argument(
        "--reference-record",
        required=True,
        type=Path,
        help="The cut's record of the reference it was compared with.",
    )
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--release-cut-gate-json", type=Path)
    parser.add_argument("--certification-json", type=Path)
    parser.add_argument("--logbook-prev-row-digest", type=_sha256)
    # The spine's three conditioned supports, from which the certifier
    # recomputes the spine's area definition; required where the inputs are
    # bound (_verify_spine_package, microcosm#931).
    from microcosm.build.uk_runtime.spine_build import SPINE_SUPPORT_FLAGS

    for system, flag in SPINE_SUPPORT_FLAGS.items():
        parser.add_argument(
            flag,
            type=Path,
            help=(
                f"The {system} conditioned atomic-area support the spine's "
                "areas were drawn on, held to sources.yaml's conditioned "
                "register; the certifier recomputes the spine's area "
                "definition from the three (microcosm#931)."
            ),
        )
    args = parser.parse_args(argv)
    args.release_cut_gate_json = (
        args.release_cut_gate_json
        or args.candidate_h5.with_suffix(".release_cut_gates.json")
    )
    args.certification_json = args.certification_json or args.candidate_h5.with_suffix(
        ".release_certification.json"
    )
    distinct = {
        "--candidate-h5": args.candidate_h5,
        "--spine-h5": args.spine_h5,
        "--diagnostics-json": args.diagnostics_json,
        "--build-record-json": args.build_record_json,
        "--seam-gate-report": args.seam_gate_report,
        "--release-cut-gate-json": args.release_cut_gate_json,
        "--certification-json": args.certification_json,
        "--score-receipt": args.score_receipt,
        "--reform-validation-json": args.reform_validation_json,
        "--reference-record": args.reference_record,
        "--reference-surface": args.reference_surface,
    }
    resolved: dict[Path, str] = {}
    for flag, path in distinct.items():
        canonical = path.resolve()
        if canonical in resolved:
            parser.error(f"{flag} aliases {resolved[canonical]}: {path}")
        resolved[canonical] = flag
    return args


def _sha256(value: str) -> str:
    if not _SHA256.fullmatch(value):
        raise argparse.ArgumentTypeError("expected a 64-character lowercase sha256")
    return value


if __name__ == "__main__":
    raise SystemExit(main())
