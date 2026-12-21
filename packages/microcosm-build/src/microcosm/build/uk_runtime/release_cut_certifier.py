"""Certify a calibrated UK national candidate for release.

The release-cut certification producer (microcosm#757 item B5), moved here
from ``tools/certify_uk_release_cut.py`` and run by ``tools/certify_build.py``
on a UK build folder: runs the 18 declared national preflight/terminal gates
over the calibrated candidate — the executable home the June driver's
retirement left empty — then composes the multi-part certification over the
spine build's battery report, the calibration seam's battery report, and the
fresh release-cut report. The parts must union to the full declared
gate-entry set with no gap and no overlap beyond the declared shared ids,
each recorded by its SHA-256, over one closed identity join (spine report ->
sidecar -> build record -> diagnostics -> candidate bytes). The spine's
build sidecar must be the one the build record's digest names, and its
geography binding a release's: one geographic clone, the areas drawn on the
conditioned supports sources.yaml registers, under the definition those
supports compose (recomputed from the three supports in
``UKReleaseCutCertificationInputs.spine_supports``), with the resource and
stage artifact pins of the package the certifier runs from, all checked
before any gate runs; the candidate must carry no geographic clone index
(microcosm#931). A candidate's shippability verdict comes only from the
certification this module writes.

The battery always runs at release-candidate strictness: evidence_absent
gaps block. The head-to-head score receipt is cross-pinned into the
certification (the audit's third carried defect), so the comparison is
recorded run evidence rather than a null slot. The certification names the
reference the cut was compared with, the current national build the cut
recorded (``reference_record``, microcosm#1095), and refuses a receipt
measured against any other. It refuses a candidate whose reform validation
(``UKReleaseCutCertificationInputs.reform_validation``, HMRC's
ready-reckoner changes scored on the candidate by
``tools/validate_uk_reforms.py``) is missing or incomplete, before any gate
runs, and records the file's digest.

The certification is the shared record ``release_certification.json``
(:func:`microcosm.build.uk_runtime.release_certification.compose_uk_release_certification`).
It names the commit that certified the build, which must be a clean
checkout, the commit that built it and the paths changed between the two;
both are read before any check runs.

Every certification attempt records one Logbook row, under the pipeline
``UK_RELEASE_CUT_CERTIFICATION_PIPELINE``, in a ``logbook-spool/`` folder
beside the record: a successful attempt as ``certified``, a failed one as
``failed`` (``discarded`` when interrupted) with an error report in
``logbook-receipts/``.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass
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
    uk_fact_filter,
    uk_registry_on_calibration_line,
)
from microcosm.build.uk_runtime.measure_simulation import (
    apply_uk_calibration_measure_exclusions,
    load_uk_calibration_measure_exclusions,
)
from microcosm.build.uk_runtime.national_build_folder import (
    UK_RELEASE_CUT_CERTIFICATION_PIPELINE,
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

__all__ = [
    "UK_RELEASE_CUT_CERTIFICATION_PIPELINE",
    "UKReleaseCutCertificationInputs",
    "certify_uk_release_cut",
]

_SHA256 = re.compile(r"[0-9a-f]{64}")
_GIT_COMMIT = re.compile(r"[0-9a-f]{40}")
#: The checkout the certifying commit and the Logbook references come from
#: (the workspace root above ``packages/``); the current directory when the
#: package runs installed.
REPOSITORY = next(
    (
        parent
        for parent in Path(__file__).resolve().parents
        if (parent / "pyproject.toml").is_file() and (parent / "packages").is_dir()
    ),
    Path.cwd(),
)
_CODE_REPOSITORY = "PolicyEngine/microcosm"
_PIPELINE = UK_RELEASE_CUT_CERTIFICATION_PIPELINE
_LEDGER_COMPILE_PARITY_PERIODS = (2025,)
_LOCAL_COMPILE_PARITY_PERIOD = 2025


@dataclass(frozen=True)
class UKReleaseCutCertificationInputs:
    """Everything one UK release-cut certification reads and writes.

    ``tools/certify_build.py`` derives each from a UK build folder. The
    spine's three conditioned supports, ``spine_supports``, are keyed by
    their system (``spine_build.SPINE_SUPPORT_FLAGS``); the certifier
    recomputes the spine's area definition from them (microcosm#931).
    ``logbook_prev_row_digest`` is the Logbook row the certification's row
    follows: the national build's own. ``repository`` is the checkout whose
    commit certifies the build. ``overrides`` are the overrides of the build
    checks the certification was given, which its record lists.
    ``reform_validation`` is the candidate's reform validation, which
    ``tools/validate_uk_reforms.py`` writes.
    """

    candidate_h5: Path
    candidate_sha256: str
    candidate_name: str
    spine_h5: Path
    spine_sha256: str
    diagnostics_json: Path
    build_record_json: Path
    seam_gate_report: Path
    ledger_facts: Path
    ledger_facts_sha256: str
    ledger_manifest_sha256: str
    input_mass_reference: Path
    reference_surface: Path
    score_receipt: Path
    reform_validation: Path
    reference_record: Path
    release_id: str
    release_cut_gate_json: Path
    certification_json: Path
    spine_supports: Mapping[str, Path]
    logbook_prev_row_digest: str | None = None
    repository: Path = REPOSITORY
    overrides: tuple[str, ...] = ()


def _ledger_facts_size(path: Path) -> int:
    """The consumer facts file's size: the artifact directory holds it."""

    facts = path / "consumer_facts.jsonl" if path.is_dir() else path
    return facts.stat().st_size


def certify_uk_release_cut(
    inputs: UKReleaseCutCertificationInputs,
) -> dict[str, object]:
    """Certify the candidate ``inputs`` names, write its record and return a
    summary of the certification.

    Raises:
        SystemExit: Naming the check that refused the candidate. The
            attempt's Logbook row and error report are written first.
    """

    _refuse_malformed_inputs(inputs)
    # The engine freeze, before either H5 is hashed (microcosm#1095).
    assert_installed_engine_is_pinned()
    started_at = time.perf_counter()
    started_ts = datetime.now(UTC)
    code_pin = git_code_pin(inputs.repository)
    predecessor = resolve_predecessor(inputs.logbook_prev_row_digest)
    # Logbook pin roles carry exactly the digest and the byte size, as the
    # builds' do; a digest alone refused every real certification up front.
    source_pins = {
        "candidate_h5": {
            "sha256": inputs.candidate_sha256,
            "size_bytes": inputs.candidate_h5.stat().st_size,
        },
        "ledger_facts": {
            "sha256": inputs.ledger_facts_sha256,
            "size_bytes": _ledger_facts_size(inputs.ledger_facts),
        },
        "spine_h5": {
            "sha256": inputs.spine_sha256,
            "size_bytes": inputs.spine_h5.stat().st_size,
        },
    }
    state = AttemptState(
        build_id=f"{_PIPELINE}-attempt-{started_ts.strftime('%Y%m%dT%H%M%SZ')}",
        identity_digest=hashlib.sha256(
            json.dumps(
                {
                    "pipeline": _PIPELINE,
                    "release_id": inputs.release_id,
                    "candidate_sha256": inputs.candidate_sha256,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest(),
        input_pins_digest=role_pins_digest(source_pins),
        phases_reached=["attempt_started"],
        gate_verdicts={},
    )
    spool_dir = inputs.certification_json.parent / "logbook-spool"
    try:
        summary = _run(inputs, state, certifying_commit=code_pin)
    except BaseException as error:
        error_path = write_error_receipt(
            error_receipt_path(
                inputs.certification_json.parent / "logbook-receipts",
                build_id=state.build_id,
            ),
            state=state,
            pipeline=_PIPELINE,
            error=error,
        )
        apply_error_verdict(
            state,
            f"{local_artifact_reference(error_path, repository_hint=inputs.repository)}"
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
        inputs.certification_json, repository_hint=inputs.repository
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
    return summary


def _refuse_malformed_inputs(inputs: UKReleaseCutCertificationInputs) -> None:
    """Refuse a digest that is not one, and two inputs that are one file."""

    for field in (
        "candidate_sha256",
        "spine_sha256",
        "ledger_facts_sha256",
        "ledger_manifest_sha256",
    ):
        if not _SHA256.fullmatch(str(getattr(inputs, field))):
            raise SystemExit(f"error: {field} must be a 64-character lowercase sha256.")
    if inputs.logbook_prev_row_digest is not None and not _SHA256.fullmatch(
        inputs.logbook_prev_row_digest
    ):
        raise SystemExit(
            "error: logbook_prev_row_digest must be a 64-character lowercase sha256."
        )
    distinct = {
        field: getattr(inputs, field)
        for field in (
            "candidate_h5",
            "spine_h5",
            "diagnostics_json",
            "build_record_json",
            "seam_gate_report",
            "release_cut_gate_json",
            "certification_json",
            "score_receipt",
            "reform_validation",
            "reference_record",
            "reference_surface",
        )
    }
    resolved: dict[Path, str] = {}
    for field, file in distinct.items():
        canonical = Path(file).resolve()
        if canonical in resolved:
            raise SystemExit(
                f"error: {field} is the same file as {resolved[canonical]}: {file}"
            )
        resolved[canonical] = field


def _git(repository: Path, *argv: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ("git", "-C", str(repository), *argv),
        capture_output=True,
        text=True,
        check=False,
    )


def _git_dirty_paths(repository: Path) -> list[str]:
    """The tracked files the checkout changes, as ``git status`` lists them."""

    listed = _git(repository, "status", "--porcelain", "--untracked-files=no")
    if listed.returncode != 0:
        raise SystemExit(
            f"error: could not read the checkout's state at {repository}: "
            f"{listed.stderr.strip()}"
        )
    return [entry for entry in listed.stdout.splitlines() if entry.strip()]


def _changed_since_build(
    repository: Path, *, build_commit: str, certifying_commit: str
) -> list[str]:
    """The paths changed between the build's commit and the certifying one.

    The record carries them (``changed_since_build``). A checkout that does
    not have the build's commit cannot say what changed, so it refuses.
    """

    if build_commit == certifying_commit:
        return []
    if _git(repository, "cat-file", "-e", f"{build_commit}^{{commit}}").returncode:
        raise SystemExit(
            f"error: the build was built at {build_commit}, which this checkout "
            f"does not have; fetch it, so certification at {certifying_commit} "
            "can record what changed since the build."
        )
    changed = _git(
        repository,
        "diff",
        "--name-only",
        "--no-renames",
        "-z",
        build_commit,
        certifying_commit,
    )
    if changed.returncode:
        raise SystemExit(
            f"error: could not list the paths changed between {build_commit} and "
            f"{certifying_commit}: {changed.stderr.strip()}"
        )
    return sorted(path for path in changed.stdout.split("\0") if path)


def _certifying_code(
    repository: Path, *, build_commit: object, certifying_commit: str
) -> tuple[dict[str, object], list[str]]:
    """The record's ``code`` and ``changed_since_build``, checked before any
    gate runs.

    The record names the commit that certified the build and requires a
    clean checkout, and names the commit that built it, the build's
    ``diagnostics.build.code_pin``, which the build record binds by digest.
    """

    if not isinstance(build_commit, str) or not _GIT_COMMIT.fullmatch(build_commit):
        raise SystemExit(
            "error: the build records no commit (diagnostics.build.code_pin is "
            f"{build_commit!r}); certification records the commit that built "
            "the build, so build it again with its Logbook row."
        )
    dirty = _git_dirty_paths(repository)
    if dirty:
        raise SystemExit(
            "error: refusing to certify a build from a dirty checkout; the "
            "certification records the commit it ran at: "
            + "; ".join(dirty[:5])
            + ("; ..." if len(dirty) > 5 else "")
        )
    changed = _changed_since_build(
        repository, build_commit=build_commit, certifying_commit=certifying_commit
    )
    code = {
        "repository": _CODE_REPOSITORY,
        "git_commit": certifying_commit,
        "git_dirty": False,
    }
    return code, changed


def _nested(payload: object, *keys: str) -> object:
    """Walk mapping keys, returning None where the path is absent."""

    current = payload
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _verify_spine_package(
    sidecar: dict, inputs: UKReleaseCutCertificationInputs
) -> None:
    """Refuse a spine built from another package than the certifier's.

    The spine may have been built at another commit than the one certifying
    it (microcosm#931), so the sidecar the calibration recorded is held to
    this checkout's package: its ``resource_pins`` and ``stage_artifact_pins``
    must be the package's for the stages it ran
    (``spine_build.uk_spine_package_pin_failures``), and its geography
    block's ``definition_sha256`` must name the definition the three
    conditioned supports compose
    (``country_adapter.uk_spine_definition_failures``). The supports are
    the spine's ``--spine-support-ew``, ``--spine-support-scotland`` and
    ``--spine-support-ni`` (``spine_build.SPINE_SUPPORT_FLAGS``), each held to
    sources.yaml's conditioned register first. The refusal names flags,
    fields, stages, resources and artifacts, never a digest or a path.
    """

    from microcosm.build.uk_runtime.country_adapter import (
        uk_spine_definition_failures,
    )
    from microcosm.build.uk_runtime.local_doctrine import UK_NATIONAL_FRS_YEARS
    from microcosm.build.uk_runtime.spine_build import (
        SPINE_SUPPORT_FLAGS,
        registered_atomic_support_payloads,
        uk_spine_package_pin_failures,
    )

    paths = {
        system: inputs.spine_supports.get(system) for system in SPINE_SUPPORT_FLAGS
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
        # The national line reads its recipe's FRS years; a sidecar that
        # records none read the anchor alone (microcosm#1765).
        *(
            [
                f"its FRS years {sidecar['frs_vintages']!r} are not the national "
                f"recipe's {list(UK_NATIONAL_FRS_YEARS)}"
            ]
            if sidecar.get("frs_vintages") is not None
            and sidecar.get("frs_vintages") != list(UK_NATIONAL_FRS_YEARS)
            else []
        ),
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


def _run(
    inputs: UKReleaseCutCertificationInputs,
    state: AttemptState,
    *,
    certifying_commit: str,
) -> dict[str, object]:
    measured = hashlib.sha256(inputs.candidate_h5.read_bytes()).hexdigest()
    if measured != inputs.candidate_sha256:
        raise SystemExit(
            "error: --candidate-h5 sha mismatch: "
            f"measured {measured}, pinned {inputs.candidate_sha256}"
        )
    spine_measured = hashlib.sha256(inputs.spine_h5.read_bytes()).hexdigest()
    if spine_measured != inputs.spine_sha256:
        raise SystemExit(
            "error: --spine-h5 sha mismatch: "
            f"measured {spine_measured}, pinned {inputs.spine_sha256}"
        )
    sidecar_path = inputs.spine_h5.with_suffix(".build.json")
    if not sidecar_path.is_file():
        raise SystemExit(f"error: spine build sidecar absent: {sidecar_path}")
    sidecar_bytes = sidecar_path.read_bytes()
    sidecar = json.loads(sidecar_bytes.decode("utf-8"))
    spine_report_path = inputs.spine_h5.with_suffix(".spine_gates.json")

    diagnostics_bytes = inputs.diagnostics_json.read_bytes()
    diagnostics = json.loads(diagnostics_bytes)
    diagnostics_sha = hashlib.sha256(diagnostics_bytes).hexdigest()
    build_record_bytes = inputs.build_record_json.read_bytes()
    build_record = json.loads(build_record_bytes.decode("utf-8"))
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
    # and the diagnostics both carry that parent's digest. A spine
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
        if value != inputs.spine_sha256
    }
    if mismatched:
        raise SystemExit(
            "error: --spine-h5 is not the candidate's recorded parent: the "
            f"calibration recorded {mismatched}, the supplied spine measures "
            f"{inputs.spine_sha256}; the family build-state evidence must come "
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
    # release-cut battery and its report first (microcosm#931).
    try:
        _verify_spine_geography(sidecar)
    except UKReleaseCertificationError as refused:
        raise SystemExit(f"error: {refused}") from refused
    # And to the package this certifier runs from, also before any gate: the
    # spine's recorded resource and stage artifact pins, and its area
    # definition, recomputed from the conditioned supports (microcosm#931).
    _verify_spine_package(sidecar, inputs)
    # The reform validation, also before the release checks run: the
    # composer checks it again and records it, but a candidate whose reforms
    # were not all scored on it must not cost those checks first.
    try:
        uk_reform_validation_record(
            inputs.reform_validation,
            candidate_sha256=inputs.candidate_sha256,
            release_id=inputs.release_id,
        )
    except UKReleaseCertificationError as refused:
        raise SystemExit(f"error: {refused}") from refused
    # The commits the record names, and a clean checkout, before any gate.
    build_commit = _nested(diagnostics, "build", "code_pin")
    code, changed_since_build = _certifying_code(
        inputs.repository,
        build_commit=build_commit,
        certifying_commit=certifying_commit,
    )
    append_phase(state, "inputs_bound")

    # The national and local-area compiles below read only the facts their
    # references select; the file is still read and checked whole.
    artifact = load_ledger_consumer_artifact(
        inputs.ledger_facts,
        expected_facts_sha256=inputs.ledger_facts_sha256,
        expected_manifest_sha256=inputs.ledger_manifest_sha256,
        keep_fact=uk_fact_filter(national=True, local=True),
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

    frame, _provenance = load_uk_national_frame(inputs.candidate_h5)
    _refuse_clone_indexed_candidate(frame)
    # A release carries its weights at the dataset's year (microcosm#796 A19).
    # The gates stand on the solved weights, which policyengine-uk's own
    # projection to the calibration year gives back.
    frame = uk_solve_year_frame(frame, solve_year=calibration_year)
    # The spine frame is the evidence for the stage families' build state
    # (importance weights, mass receipts); the candidate is calibrated.
    spine_frame, _spine_provenance = load_uk_national_frame(inputs.spine_h5)
    engine = PolicyEngineUKCoverageEngine()
    reference_surface = _reference_surface(inputs)
    parity_evidence = uk_release_parity_evidence(
        frame,
        diagnostics_targets=diagnostics["targets"],
        reference_registry=reference_registry,
    )
    report = run_uk_release_cut_battery(
        frame,
        report_path=inputs.release_cut_gate_json,
        release_id=inputs.release_id,
        diagnostics_sha256=diagnostics_sha,
        coverage_engine=engine,
        build_stage_names=sidecar["stages"],
        ledger_registries=ledger_registries,
        local_ledger_registries=local_ledger_registries,
        ledger_unsupported=ledger_unsupported,
        local_ledger_unsupported=local_ledger_unsupported,
        parity_evidence=parity_evidence,
        fit_weight_records=rehydrate_uk_fit_weight_records(sidecar),
        input_mass_reference=_input_mass_reference(inputs),
        reference_surface=reference_surface,
        exclusions_evaluated_on=evaluated_on,
        spine_frame=spine_frame,
    )
    append_phase(state, "release_cut_gates_evaluated")
    for gate_id, payload in report["gates"].items():
        state.gate_verdicts[gate_id] = {
            "verdict": payload["status"],
            "receipt": (
                f"local://{inputs.release_cut_gate_json.name}#/gates/{gate_id}"
            ),
        }

    certification = compose_uk_release_certification(
        release_id=inputs.release_id,
        candidate_name=inputs.candidate_name,
        candidate_path=inputs.candidate_h5,
        candidate_sha256=inputs.candidate_sha256,
        spine_sha256=inputs.spine_sha256,
        spine_report_path=spine_report_path,
        seam_report_path=inputs.seam_gate_report,
        release_cut_report_path=inputs.release_cut_gate_json,
        spine_sidecar=sidecar,
        build_record=build_record,
        build_record_sha256=hashlib.sha256(build_record_bytes).hexdigest(),
        code=code,
        build_commit=str(build_commit),
        changed_since_build=changed_since_build,
        score_receipt_path=inputs.score_receipt,
        reform_validation_path=inputs.reform_validation,
        reference_record=json.loads(inputs.reference_record.read_text()),
        exclusions_evaluated_on=evaluated_on,
        certification_path=inputs.certification_json,
        overrides=inputs.overrides,
    )
    append_phase(state, "certification_written")
    return {
        "certification_json": str(inputs.certification_json),
        "certification_sha256": hashlib.sha256(
            inputs.certification_json.read_bytes()
        ).hexdigest(),
        "release_cut_gate_json": str(inputs.release_cut_gate_json),
        "release": certification["release"],
        "build": certification["build"],
        "certified": certification["certified"],
        "parts": {
            name: part["statuses"]
            for name, part in certification["uk"]["parts"].items()
        },
    }


def _national_reference_record(inputs: UKReleaseCutCertificationInputs) -> dict:
    """The cut's reference record, refused unless it names a national build.

    The certifier certifies the national line, so its reference is the
    national line's (the review of microcosm#1574): a dense build's files
    agree with a dense record, so the line itself is checked here.
    """

    reference = json.loads(inputs.reference_record.read_text())
    if reference.get("release") != UK_NATIONAL_RELEASE_ID:
        raise SystemExit(
            f"error: the reference record names {reference.get('release')}, not "
            f"{UK_NATIONAL_RELEASE_ID}; the certifier compares a national cut with "
            "the national line's current build."
        )
    return reference


def _input_mass_reference(inputs: UKReleaseCutCertificationInputs):
    """The cut's input-mass reference, refused unless it is the cut's reference.

    The score and the input-mass gate compare with one build (microcosm#1095):
    the reference record names it, and the input-mass file must too.
    """

    reference = _national_reference_record(inputs)
    loaded = load_uk_input_mass_reference(inputs.input_mass_reference)
    label = f"{reference.get('release')}@{reference.get('build')}"
    if loaded.label != label or loaded.sha256 != reference.get("sha256"):
        raise SystemExit(
            f"error: the input-mass reference names {loaded.label} "
            f"({loaded.sha256}), not the cut's reference {label}; write it from "
            "the cut's reference (tools/run_uk_cut.py's reference step)."
        )
    return loaded


def _reference_surface(inputs: UKReleaseCutCertificationInputs):
    """The cut's reference surface, refused unless it is the cut's reference.

    The export-surface and input-coverage gates compare with the build the
    score and the input-mass gate compare with (microcosm#1095).
    """

    reference = _national_reference_record(inputs)
    loaded = load_uk_reference_surface(inputs.reference_surface)
    label = f"{reference.get('release')}@{reference.get('build')}"
    if loaded.label != label or loaded.sha256 != reference.get("sha256"):
        raise SystemExit(
            f"error: the reference surface names {loaded.label} "
            f"({loaded.sha256}), not the cut's reference {label}; write it from "
            "the cut's reference (tools/run_uk_cut.py's reference step)."
        )
    return loaded
