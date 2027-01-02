"""Assemble a certified UK national candidate into a publishable release build.

This derivative packaging step closes the certification/build-record identity
join, mints the calibration weight bundle, writes the two release manifests,
copies the certified evidence byte-for-byte, and runs the build checks on the
finished release directory before printing its publication and promotion
commands: a run whose progress uploads never reached the staging repository
is refused unless ``--allow-missing-staging`` says to go on, the release
contract runs, and the build manifest records that they did, with the
override if given. The assembly must be given the overrides the certification
record lists, so the two records list the same. Upload still runs the whole
contract: the checks it leaves to a build that recorded its own are all US or
local-area checks.

``tools/certify_build.py`` runs it on a UK build folder once certification
has written the folder's ``release_certification.json``, the shared record of
kind ``microcosm_release_certification``; it assembles only a certified
record of that kind. The release manifest lists the record under the key
``release_certification``.

The release manifest also lists the build's Orrery inputs: its graph schema,
its execution overlay and each upstream file they link, which the build's own
manifest (``--candidate-manifest-json``, ``rowwise_candidate_manifest.json``)
registers under ``orrery/`` and which lie beside it. Each is copied into the
release folder and listed, under ``orrery_schema``, ``orrery_execution_overlay``
or ``orrery_upstream_<sha256>``, as an artifact of kind ``orrery_input``
(``microcosm.data.contract.ORRERY_INPUT_ARTIFACT_KIND``) with the role a
staged bundle gives its file, so the driver's stage step and the upload hand
them to the emitter, which submits them to the collector. A finished build stages no bundle of its own, so this is how its
inputs reach the collector; a build whose graph step registered nothing lists
none.

The national release publishes each build into its own folder,
``releases/microcosm-uk-2024-25-national/<build>/``, through the emitter.
The build is the calibration attempt ID, and both manifests name the release
and the build; nothing is tagged. The publication command lists the build,
and makes it current only when its verification report allows it
(docs/automatic-promotion.md); the promotion command, run after review,
makes a build it left not current the release's current build.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import shutil
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np

from microcosm.build.check_run import recorded_part_policy
from microcosm.build.staging_v2 import (
    StagingContractError,
    validate_staging_delivery,
)
from microcosm.build.uk_runtime.local_targets import load_uk_population_contract
from microcosm.build.uk_runtime.national_frame import (
    load_uk_national_frame,
    uk_build_identifiers,
    uk_time_period,
)
from microcosm.build.uk_runtime.release_identity import UK_NATIONAL_RELEASE_ID
from microcosm.build.uk_runtime.spi_dependency import (
    UK_SPI_PUBLIC_USE_TAPE_KEY,
    uk_check_spi_public_use_tape_marker,
    uk_spi_public_use_tape_marker_for_stage_names,
)
from microcosm.build.uk_runtime.weight_year import uk_weights_are_at_dataset_year
from microcosm.data.build_checks import ALLOW_MISSING_STAGING, complete_build_checks
from microcosm.data.contract import (
    ORRERY_INPUT_ARTIFACT_KIND,
    orrery_input_role,
    release_artifact_role,
)
from microcosm.data.release_certification import (
    RELEASE_CERTIFICATION_ARTIFACT_KEY,
    RELEASE_CERTIFICATION_ARTIFACT_KIND,
    RELEASE_CERTIFICATION_FILENAME,
    RELEASE_CERTIFICATION_KIND,
)

_GIT_COMMIT = re.compile(r"[0-9a-f]{40}")
_REPO_ID = "policyengine/populace-uk-private"
_DATASET_KEY = "microcosm_uk_2024_25"
_DATASET_FILENAME = f"{_DATASET_KEY}.h5"
_RUNTIME_PACKAGES = (
    "python",
    "policyengine-core",
    "policyengine-uk",
    "microcosm-data",
    "microcosm-build",
    "microcosm-calibrate",
)
#: The evidence a national release ships beside its manifests, in
#: release-manifest order: the artifact key, the release-directory filename, and
#: the name ``_assemble`` measures its digest under.
_EVIDENCE = (
    ("calibration_diagnostics", "calibration_diagnostics.json", "diagnostics"),
    (
        RELEASE_CERTIFICATION_ARTIFACT_KEY,
        RELEASE_CERTIFICATION_FILENAME,
        "certification",
    ),
    ("terminal_gates", "terminal_gates.json", "calibration seam report"),
    ("release_cut_gates", "release_cut_gates.json", "release-cut report"),
    ("spine_gates", "spine_gates.json", "spine report"),
    # The head-to-head with the reference (microcosm#1095).
    ("score_vs_reference", "score_vs_reference.json", "score receipt"),
    # HMRC's ready-reckoner changes scored on the candidate, which the
    # certification checked; the emitter hands it to the collector by role.
    ("reform_validation", "reform_validation.json", "reform validation"),
)


def _uk_publisher_labels() -> dict[str, str]:
    """Read the UK provider labels from the normalized target contract."""

    contract = load_uk_population_contract()
    providers = contract.get("hierarchy", {}).get("providers", {})
    return {
        str(provider_id): str(provider["label"])
        for provider_id, provider in providers.items()
    }


def _refuse_non_release_smoke_spine(spine_h5: Path) -> None:
    """Reject bounded smoke output before any release files are created."""

    sidecar_path = spine_h5.with_suffix(".build.json")
    if sidecar_path.is_file():
        sidecar = _load_json(sidecar_path, label="spine build sidecar")
        if (
            sidecar.get("non_release") is True
            or sidecar.get("release_posture") == "non_release_smoke"
        ):
            raise SystemExit(
                "error: release assembly refuses a non-release smoke spine sidecar"
            )
    if not spine_h5.is_file():
        return
    try:
        import h5py

        with h5py.File(spine_h5, mode="r") as file:
            non_release = bool(file.attrs.get("populace_non_release", False))
            posture = file.attrs.get("populace_release_posture", "")
            if isinstance(posture, bytes):
                posture = posture.decode("utf-8")
    except OSError:
        return
    if non_release or posture == "smoke":
        raise SystemExit("error: release assembly refuses a non-release smoke H5")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    summary = _assemble(args)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _assemble(args: argparse.Namespace) -> dict[str, object]:
    if args.candidate_h5.name != _DATASET_FILENAME:
        raise SystemExit(
            "error: the national line's candidate is "
            f"{_DATASET_FILENAME} as written by "
            "tools/build_uk_rowwise_candidate.py --release-role national; "
            f"--candidate-h5 was {args.candidate_h5.name}"
        )
    _refuse_non_release_smoke_spine(args.spine_h5)
    check_parts = _recorded_check_parts(args.check_results)
    certification_bytes = args.certification_json.read_bytes()
    certification = _load_json_bytes(certification_bytes, label="--certification-json")
    _require_equal(
        "release_certification.kind",
        certification.get("kind"),
        RELEASE_CERTIFICATION_KIND,
    )
    _require_equal("release_certification.country", certification.get("country"), "uk")
    build_record = _load_json(args.build_record_json, label="--build-record-json")
    raw_staging_delivery = build_record.get("staging_delivery")
    if not isinstance(raw_staging_delivery, Mapping):
        raise SystemExit(
            "error: build record is missing valid staging-delivery evidence"
        )
    try:
        staging_delivery = validate_staging_delivery(raw_staging_delivery)
    except StagingContractError as error:
        raise SystemExit(
            f"error: invalid staging-delivery evidence: {error}"
        ) from error
    diagnostics_bytes = args.diagnostics_json.read_bytes()
    diagnostics = _load_json_bytes(diagnostics_bytes, label="--diagnostics-json")

    spine_report_path = args.spine_h5.with_suffix(".spine_gates.json")
    inputs = {
        "candidate": args.candidate_h5,
        "certification": args.certification_json,
        "diagnostics": args.diagnostics_json,
        "calibration seam report": args.seam_gate_report,
        "release-cut report": args.release_cut_gate_json,
        "spine report": spine_report_path,
        "score receipt": args.score_receipt,
        "reform validation": args.reform_validation_json,
        "spine H5": args.spine_h5,
    }
    measured = {name: _sha256(path) for name, path in inputs.items()}

    dataset = _mapping(certification.get("dataset"), "release_certification.dataset")
    artifacts = _mapping(build_record.get("artifacts"), "build_record.artifacts")
    staging_h5 = _mapping(
        artifacts.get("staging_h5"), "build_record.artifacts.staging_h5"
    )
    diagnostics_artifact = _mapping(
        artifacts.get("diagnostics_json"),
        "build_record.artifacts.diagnostics_json",
    )
    terminal_artifact = _mapping(
        artifacts.get("terminal_gate_json"),
        "build_record.artifacts.terminal_gate_json",
    )
    uk_part = _mapping(certification.get("uk"), "release_certification.uk")
    # The parts' summaries give the build manifest each part's check results;
    # the record's checks name each part's report by digest.
    parts = _mapping(uk_part.get("parts"), "release_certification.uk.parts")
    spine_part = _mapping(parts.get("spine"), "release_certification.uk.parts.spine")
    seam_part = _mapping(
        parts.get("calibration_seam"),
        "release_certification.uk.parts.calibration_seam",
    )
    release_cut_part = _mapping(
        parts.get("release_cut"), "release_certification.uk.parts.release_cut"
    )
    checks = _mapping(certification.get("checks"), "release_certification.checks")
    spine_check = _mapping(checks.get("spine"), "release_certification.checks.spine")
    seam_check = _mapping(
        checks.get("calibration_seam"), "release_certification.checks.calibration_seam"
    )
    release_cut_check = _mapping(
        checks.get("release_cut"), "release_certification.checks.release_cut"
    )
    comparison = _mapping(
        certification.get("comparison"), "release_certification.comparison"
    )
    score_binding = _mapping(
        comparison.get("report"), "release_certification.comparison.report"
    )
    reform_validation_binding = _mapping(
        certification.get("reform_validation"),
        "release_certification.reform_validation",
    )
    input_posture = _mapping(
        build_record.get("input_posture"), "build_record.input_posture"
    )

    _require_equal(
        "release_certification.dataset.filename vs the national dataset filename",
        dataset.get("filename"),
        _DATASET_FILENAME,
    )
    _require_equal(
        "candidate bytes vs release_certification.dataset.sha256",
        measured["candidate"],
        dataset.get("sha256"),
    )
    _require_equal(
        "candidate bytes vs build_record.artifacts.staging_h5.sha256",
        measured["candidate"],
        staging_h5.get("sha256"),
    )
    _require_equal(
        "diagnostics bytes vs release_certification.uk.diagnostics_sha256",
        measured["diagnostics"],
        uk_part.get("diagnostics_sha256"),
    )
    _require_equal(
        "diagnostics bytes vs build_record.artifacts.diagnostics_json.sha256",
        measured["diagnostics"],
        diagnostics_artifact.get("sha256"),
    )
    _require_equal(
        "calibration seam report vs build_record.artifacts.terminal_gate_json.sha256",
        measured["calibration seam report"],
        terminal_artifact.get("sha256"),
    )
    _require_equal(
        "calibration seam report vs release_certification.checks.calibration_seam.sha256",
        measured["calibration seam report"],
        seam_check.get("sha256"),
    )
    _require_equal(
        "release-cut report vs release_certification.checks.release_cut.sha256",
        measured["release-cut report"],
        release_cut_check.get("sha256"),
    )
    _require_equal(
        "spine report vs release_certification.checks.spine.sha256",
        measured["spine report"],
        spine_check.get("sha256"),
    )
    _require_equal(
        "score receipt vs release_certification.comparison.report.sha256",
        measured["score receipt"],
        score_binding.get("sha256"),
    )
    _require_equal(
        "reform validation vs release_certification.reform_validation.sha256",
        measured["reform validation"],
        reform_validation_binding.get("sha256"),
    )
    _require_equal(
        "spine H5 vs build_record.input_posture.sha256",
        measured["spine H5"],
        input_posture.get("sha256"),
    )
    _require_equal(
        "release_certification.release",
        certification.get("release"),
        UK_NATIONAL_RELEASE_ID,
    )
    if certification.get("certified") is not True:
        raise SystemExit(
            "error: release_certification.certified must be true before release "
            "assembly"
        )
    # Certification was given the overrides its record lists; the build
    # checks here record theirs in the build manifest, and the two agree.
    given_overrides = [ALLOW_MISSING_STAGING] if args.allow_missing_staging else []
    if certification.get("overrides") != given_overrides:
        raise SystemExit(
            "error: release_certification.overrides lists "
            f"{certification.get('overrides')!r}, but the assembly was given "
            f"{given_overrides!r}; give the assembly the overrides certification "
            "was given, as tools/certify_build.py does."
        )

    # Release identity comes only from the certified diagnostics build block
    # (its bytes are pinned by release_certification.uk.diagnostics_sha256). The
    # separately supplied build record is convenience input and must agree
    # with the certified fields, never substitute for them.
    build_block = _mapping(diagnostics.get("build"), "diagnostics.build")
    attempt_id = build_block.get("build_id")
    if not isinstance(attempt_id, str) or not attempt_id:
        raise SystemExit("error: diagnostics.build.build_id must be a non-empty string")
    _require_equal(
        "build_record.build_id vs certified diagnostics.build.build_id",
        build_record.get("build_id"),
        attempt_id,
    )
    # The record certifies the build under the ID both manifests name.
    _require_equal(
        "release_certification.build vs certified diagnostics.build.build_id",
        certification.get("build"),
        attempt_id,
    )
    orrery_inputs = _orrery_inputs(
        args.candidate_manifest_json,
        attempt_id=attempt_id,
        candidate_sha256=measured["candidate"],
    )
    certified_input_posture = _mapping(
        build_block.get("input_posture"), "diagnostics.build.input_posture"
    )
    _require_equal(
        "spine H5 vs certified diagnostics.build.input_posture.sha256",
        measured["spine H5"],
        certified_input_posture.get("sha256"),
    )
    spi_marker = _spi_public_use_tape_marker(build_block)
    runtime = _runtime_versions(build_block, dict(args.runtime_version))
    code_pin = _diagnostics_code_pin(diagnostics)
    # The commit the record says built the build is the one the manifests
    # name as the build's code.
    _require_equal(
        "release_certification.build_commit vs certified diagnostics.build.code_pin",
        certification.get("build_commit"),
        code_pin,
    )
    calibration_filename = f"{_DATASET_KEY}_calibration.npz"
    # Nothing is written in place: assembly stages into a private directory,
    # validates there, and only then atomically renames into empty
    # destinations — a late failure can never leave a plausible partial
    # release or corrupt a previous assembly.
    destination = args.out_dir / UK_NATIONAL_RELEASE_ID
    if destination.exists() or destination.is_symlink():
        raise SystemExit(
            f"error: {destination} already exists; remove the previous "
            "assembly before re-assembling"
        )
    # Beside the dataset: the national build folder's artifacts/, which is
    # publication's artifact root.
    npz_destination = args.candidate_h5.parent / calibration_filename
    if npz_destination.exists() or npz_destination.is_symlink():
        raise SystemExit(
            f"error: {npz_destination} already exists; remove it before re-assembling"
        )
    staging_parent = args.out_dir / f".assemble-{uuid.uuid4().hex}"
    # The NPZ stages beside its own destination, not under staging_parent:
    # its finalizing rename must never cross a filesystem boundary, where
    # Path.rename raises and the staging cleanup would delete the artifact
    # out from under an already-renamed release directory.
    # The temp name must keep the .npz suffix: np.savez appends it to any
    # other filename, silently writing beside the path the code then hashes.
    calibration_path = npz_destination.with_name(
        f".{calibration_filename}.{uuid.uuid4().hex}.tmp.npz"
    )
    target_surface = _mapping(
        diagnostics.get("target_surface"), "diagnostics.target_surface"
    )
    target_registry = _mapping(
        diagnostics.get("target_registry"), "diagnostics.target_registry"
    )
    candidate_frame, _candidate_provenance = load_uk_national_frame(args.candidate_h5)
    spine_frame, _spine_provenance = load_uk_national_frame(args.spine_h5)
    # The NPZ pairs the two weight vectors row by row, so the household axes
    # must be identical — same ids, same order — before the pairing is
    # digested and shipped as authoritative. A digest over mis-paired bytes
    # authenticates the bytes, not the pairing.
    # A release renumbers its identifiers and keeps the build's beside them
    # (microcosm#1194); the spine carries the build's own.
    candidate_ids = uk_build_identifiers(
        candidate_frame.table("household"), "household"
    )
    spine_ids = uk_build_identifiers(spine_frame.table("household"), "household")
    if candidate_ids.shape != spine_ids.shape or not np.array_equal(
        candidate_ids, spine_ids
    ):
        detail = (
            f"{candidate_ids.shape[0]} vs {spine_ids.shape[0]} household rows"
            if candidate_ids.shape != spine_ids.shape
            else "household ids differ"
        )
        raise SystemExit(
            f"error: candidate and spine household axes are misaligned "
            f"({detail}); the calibration NPZ would pair weights across "
            "different households"
        )
    # The NPZ carries the dataset's own household weights, so it pairs with
    # the H5 row by row. On a release they stand at the dataset's year
    # (microcosm#796 A19); the build manifest says which.
    household_weight = np.asarray(
        candidate_frame.weights_for("household").values, dtype=np.float64
    )
    household_weight_year = {
        "dataset_year": int(uk_time_period(candidate_frame)),
        "basis": (
            "dataset_year"
            if uk_weights_are_at_dataset_year(candidate_frame)
            else "as_solved"
        ),
    }
    initial_household_weight = np.asarray(
        spine_frame.weights_for("household").values, dtype=np.float64
    )

    staging_parent.mkdir(parents=True)
    try:
        return _stage_and_finalize(
            args=args,
            staging_parent=staging_parent,
            destination=destination,
            npz_destination=npz_destination,
            calibration_path=calibration_path,
            calibration_filename=calibration_filename,
            household_weight=household_weight,
            initial_household_weight=initial_household_weight,
            household_weight_year=household_weight_year,
            measured=measured,
            attempt_id=attempt_id,
            runtime=runtime,
            code_pin=code_pin,
            target_surface=target_surface,
            target_registry=target_registry,
            spine_part=spine_part,
            seam_part=seam_part,
            release_cut_part=release_cut_part,
            spine_report_path=spine_report_path,
            staging_delivery=staging_delivery,
            spi_marker=spi_marker,
            check_parts=check_parts,
            orrery_inputs=orrery_inputs,
        )
    finally:
        shutil.rmtree(staging_parent, ignore_errors=True)
        calibration_path.unlink(missing_ok=True)


class _OrreryInput(NamedTuple):
    """One Orrery input of the build: its file beside the candidate manifest,
    its file name and its SHA-256."""

    source: Path
    name: str
    sha256: str


def _orrery_inputs(
    candidate_manifest_path: Path, *, attempt_id: str, candidate_sha256: str
) -> dict[str, _OrreryInput]:
    """The build's Orrery inputs, by their release-manifest keys.

    The manifest must be this build's: its ``build_id`` is the attempt and
    its dataset the candidate. Each ``orrery/`` output whose file is an Orrery
    input (``microcosm.data.contract.orrery_input_role``: the schema, the
    overlay and each upstream file) must lie beside the manifest with the
    bytes it records, and an upstream file must be named for its SHA-256; the
    evidence files it also registers there are not inputs the collector
    takes, and are left out.
    """

    manifest = _load_json(candidate_manifest_path, label="--candidate-manifest-json")
    _require_equal(
        "candidate manifest build_id vs certified diagnostics.build.build_id",
        manifest.get("build_id"),
        attempt_id,
    )
    outputs = _mapping(manifest.get("outputs"), "candidate manifest outputs")
    dataset = _mapping(outputs.get("dataset"), "candidate manifest outputs.dataset")
    _require_equal(
        "candidate bytes vs the candidate manifest's outputs.dataset.sha256",
        candidate_sha256,
        dataset.get("sha256"),
    )
    directory = candidate_manifest_path.parent
    inputs: dict[str, _OrreryInput] = {}
    for key, entry in outputs.items():
        name = key.removeprefix("orrery/")
        role = orrery_input_role(name)
        if name == key or role is None:
            continue
        recorded = _mapping(entry, f"candidate manifest outputs[{key!r}]")
        source = directory / name
        if not source.is_file():
            raise SystemExit(
                f"error: the build's Orrery input {name}, which the candidate "
                f"manifest registers under {key!r}, is not in {directory}"
            )
        digest = _sha256(source)
        if digest != recorded.get("sha256"):
            raise SystemExit(
                f"error: {name} has SHA-256 {digest}, but the candidate manifest "
                f"records {recorded.get('sha256')!r} for {key!r}"
            )
        if name == "graph.schema.json":
            release_key = "orrery_schema"
        elif name == "graph.execution.json":
            release_key = "orrery_execution_overlay"
        else:
            named = name.removeprefix("upstream-").removesuffix(".json")
            if named != digest:
                raise SystemExit(
                    f"error: the build's Orrery input {name} is not named for "
                    f"its SHA-256 {digest}"
                )
            release_key = f"orrery_upstream_{digest}"
        inputs[release_key] = _OrreryInput(source, name, digest)
    return inputs


def _recorded_check_parts(part_files: list[Path]) -> dict[str, str] | None:
    """Each ``--check-results`` file's one finished part, by name, with the
    policy digest it records, in the order given; None when none is given,
    as for a build made before the part files existed.

    The build manifest records them as ``code.check_parts`` (tracker task
    2.1 · 6), and the release contract compares the build's
    ``check_results.json`` with them.
    """

    if not part_files:
        return None
    check_parts: dict[str, str] = {}
    for part_file in part_files:
        try:
            part, policy_sha256 = recorded_part_policy(part_file)
        except ValueError as error:
            raise SystemExit(f"error: --check-results {error}") from error
        if part in check_parts:
            raise SystemExit(
                f"error: --check-results names two files of part {part!r}."
            )
        check_parts[part] = policy_sha256
    return check_parts


def uk_national_release_manifests(
    *,
    measured: Mapping[str, str],
    calibration_filename: str,
    calibration_sha: str,
    household_weight_year: Mapping[str, object],
    attempt_id: str,
    runtime: Mapping[str, str],
    code_pin: str,
    target_surface: Mapping[str, object],
    target_registry: Mapping[str, object],
    spine_part: Mapping[str, object],
    seam_part: Mapping[str, object],
    release_cut_part: Mapping[str, object],
    staging_delivery: Mapping[str, object],
    spi_marker: Mapping[str, object],
    created_at: str,
    publisher_labels: Mapping[str, str],
    check_parts: Mapping[str, str] | None = None,
    orrery_inputs: Mapping[str, tuple[str, str]] | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    """Return the national release build's build and release manifests.

    A pure function of its inputs: the assembler writes exactly these two
    documents, and ``tools/generate_release_contract_fixtures.py`` writes the
    release-contract golden fixtures (docs/release-contract.md, C1) with this
    same function, so a change to either manifest's shape is a change to those
    fixtures. ``check_parts``, when given, is each part's policy digest as its
    own part file records it, which the build manifest records beside the
    build's commit (``code.check_parts``). ``orrery_inputs``, when given, is
    each of the build's Orrery inputs as its key, file name and SHA-256, which
    the release manifest lists after the evidence.
    """

    # The build is the calibration attempt: both manifests name it, and the
    # release, so the emitter can publish it into its own folder.
    build_manifest = {
        "release": UK_NATIONAL_RELEASE_ID,
        "build": attempt_id,
        "code": {
            "repository": "PolicyEngine/microcosm",
            "git_commit": code_pin,
            "git_dirty": False,
            **({"check_parts": dict(check_parts)} if check_parts is not None else {}),
        },
        "build_sha": code_pin[:7],
        "runtime": dict(runtime),
        "dataset": {
            "filename": _DATASET_FILENAME,
            "sha256": measured["candidate"],
        },
        "calibration": {
            "filename": calibration_filename,
            "sha256": calibration_sha,
            # The year ``household_weight`` stands at: the dataset's own on a
            # release, where policyengine-uk's projection then returns the
            # solved weights at the calibration year.
            "household_weight_year": dict(household_weight_year),
            "target_surface": {
                "sha256": target_surface.get("sha256"),
                "n_targets": target_surface.get("n_targets"),
            },
            "target_registry": {
                "version": target_registry.get("version"),
                "n_specs": target_registry.get("n_specs"),
            },
        },
        # Certified sources only: the certification's part statuses. The
        # build record's gate summary is uncertified convenience input and
        # deliberately does not reach the manifest.
        "gates": {
            "spine": spine_part.get("statuses"),
            "calibration_seam": seam_part.get("statuses"),
            "release_cut": release_cut_part.get("statuses"),
        },
        "created_at": created_at,
        "staging": dict(staging_delivery),
    }

    def artifact(key: str, kind: str, path: str, sha256: str) -> dict[str, str]:
        return {
            "kind": kind,
            "path": path,
            "repo_id": _REPO_ID,
            "sha256": sha256,
            "role": release_artifact_role(key, kind, path),
        }

    release_manifest = {
        "schema_version": 1,
        "release": UK_NATIONAL_RELEASE_ID,
        "build": attempt_id,
        "built_at": created_at,
        "built_with_core_package": {
            "name": "policyengine-core",
            "version": runtime["policyengine-core"],
        },
        "built_with_model_package": {
            "name": "policyengine-uk",
            "version": runtime["policyengine-uk"],
        },
        "data_package": {
            "name": "microcosm-data",
            "version": runtime["microcosm-data"],
        },
        "default_datasets": {"national": _DATASET_KEY},
        "compatible_core_packages": [
            {
                "name": "policyengine-core",
                "specifier": f"=={runtime['policyengine-core']}",
            }
        ],
        "compatible_model_packages": [
            {
                "name": "policyengine-uk",
                "specifier": f"=={runtime['policyengine-uk']}",
            }
        ],
        "artifacts": {
            # The microdata's own entry says whether it rests on the SPI
            # Public Use Tape; licensed_data carries the tape's conditions.
            _DATASET_KEY: {
                **artifact(
                    _DATASET_KEY, "microdata", _DATASET_FILENAME, measured["candidate"]
                ),
                "spi_public_use_tape_dependent": bool(spi_marker["dependent"]),
            },
            f"{_DATASET_KEY}_calibration": artifact(
                f"{_DATASET_KEY}_calibration",
                "calibration",
                calibration_filename,
                calibration_sha,
            ),
            # The certification record is listed with the kind of every
            # other evidence file.
            **{
                key: artifact(
                    key,
                    RELEASE_CERTIFICATION_ARTIFACT_KIND,
                    filename,
                    measured[measured_as],
                )
                for key, filename, measured_as in _EVIDENCE
            },
            # The collector's inputs for the build's Orrery graph files.
            **{
                key: artifact(key, ORRERY_INPUT_ARTIFACT_KIND, filename, sha256)
                for key, (filename, sha256) in (orrery_inputs or {}).items()
            },
        },
        "description": (
            "UK national calibration pipeline release build assembled from "
            f"attempt {attempt_id}."
        ),
        "publisher_labels": dict(publisher_labels),
        "licensed_data": {UK_SPI_PUBLIC_USE_TAPE_KEY: dict(spi_marker)},
    }
    return build_manifest, release_manifest


def _stage_and_finalize(
    *,
    args: argparse.Namespace,
    staging_parent: Path,
    destination: Path,
    npz_destination: Path,
    calibration_path: Path,
    calibration_filename: str,
    household_weight: np.ndarray,
    initial_household_weight: np.ndarray,
    household_weight_year: Mapping[str, object],
    measured: Mapping[str, str],
    attempt_id: str,
    runtime: Mapping[str, str],
    code_pin: str,
    target_surface: Mapping[str, object],
    target_registry: Mapping[str, object],
    spine_part: Mapping[str, object],
    seam_part: Mapping[str, object],
    release_cut_part: Mapping[str, object],
    spine_report_path: Path,
    staging_delivery: Mapping[str, object],
    spi_marker: Mapping[str, object],
    check_parts: Mapping[str, str] | None = None,
    orrery_inputs: Mapping[str, _OrreryInput] | None = None,
) -> dict[str, object]:
    orrery_inputs = orrery_inputs or {}
    np.savez(
        calibration_path,
        household_weight=household_weight,
        initial_household_weight=initial_household_weight,
    )
    calibration_sha = _sha256(calibration_path)

    created_at = datetime.now(UTC).isoformat()
    release_dir = staging_parent / UK_NATIONAL_RELEASE_ID
    release_dir.mkdir(parents=True)
    build_manifest, release_manifest = uk_national_release_manifests(
        measured=measured,
        calibration_filename=calibration_filename,
        calibration_sha=calibration_sha,
        household_weight_year=household_weight_year,
        attempt_id=attempt_id,
        runtime=runtime,
        code_pin=code_pin,
        target_surface=target_surface,
        target_registry=target_registry,
        spine_part=spine_part,
        seam_part=seam_part,
        release_cut_part=release_cut_part,
        staging_delivery=staging_delivery,
        spi_marker=spi_marker,
        created_at=created_at,
        check_parts=check_parts,
        publisher_labels=_uk_publisher_labels(),
        orrery_inputs={
            key: (item.name, item.sha256) for key, item in orrery_inputs.items()
        },
    )
    build_manifest_path = release_dir / "build_manifest.json"
    _write_json(build_manifest_path, build_manifest)
    release_manifest_path = release_dir / "release_manifest.json"
    _write_json(release_manifest_path, release_manifest)

    sources = {
        "calibration_diagnostics": args.diagnostics_json,
        RELEASE_CERTIFICATION_ARTIFACT_KEY: args.certification_json,
        "terminal_gates": args.seam_gate_report,
        "release_cut_gates": args.release_cut_gate_json,
        "spine_gates": spine_report_path,
        "score_vs_reference": args.score_receipt,
        "reform_validation": args.reform_validation_json,
    }
    evidence_summary: dict[str, dict[str, str]] = {}
    for key, filename, _measured_as in _EVIDENCE:
        copy_path = release_dir / filename
        shutil.copyfile(sources[key], copy_path)
        evidence_summary[key] = {
            "path": str(destination / filename),
            "sha256": _sha256(copy_path),
        }
    orrery_summary: dict[str, dict[str, str]] = {}
    for key, item in orrery_inputs.items():
        copy_path = release_dir / item.name
        shutil.copyfile(item.source, copy_path)
        copied = _sha256(copy_path)
        if copied != item.sha256:
            raise SystemExit(
                f"error: {item.name} changed while it was copied: SHA-256 "
                f"{copied}, not {item.sha256}"
            )
        orrery_summary[key] = {"path": str(destination / item.name), "sha256": copied}

    complete_build_checks(
        release_dir,
        command="tools/assemble_uk_release_dir.py",
        allow_missing_staging=args.allow_missing_staging,
    )

    # Only a directory that already validated moves into place, and only into
    # the destinations proven empty before staging began. Both renames stay
    # inside their own directory tree (the NPZ staged beside its
    # destination), so neither can fail on a filesystem boundary. The NPZ
    # lands first and the release directory is the commit point: a failure
    # between the two rolls the NPZ back rather than leaving a published
    # directory without its artifact.
    calibration_path.rename(npz_destination)
    try:
        release_dir.rename(destination)
    except BaseException:
        npz_destination.unlink(missing_ok=True)
        raise

    # Publication lists the build, current only when its verification report
    # allows it; the reviewed promotion is the second command.
    publish_command = shlex.join(
        [
            "uv",
            "run",
            "microcosm-publish-release-build",
            str(destination),
            "--repo-id",
            _REPO_ID,
            "--artifact-root",
            str(args.candidate_h5.parent),
        ]
    )
    promote_command = shlex.join(
        [
            "uv",
            "run",
            "microcosm-publish-release-build",
            str(destination),
            "--repo-id",
            _REPO_ID,
            "--promote",
        ]
    )
    return {
        "release_id": UK_NATIONAL_RELEASE_ID,
        "release": UK_NATIONAL_RELEASE_ID,
        "build": attempt_id,
        "release_dir": str(destination),
        "dataset": {
            "path": str(args.candidate_h5),
            "sha256": measured["candidate"],
        },
        "calibration": {
            "path": str(npz_destination),
            "sha256": calibration_sha,
        },
        "build_manifest": {
            "path": str(destination / "build_manifest.json"),
            "sha256": _sha256(destination / "build_manifest.json"),
        },
        "release_manifest": {
            "path": str(destination / "release_manifest.json"),
            "sha256": _sha256(destination / "release_manifest.json"),
        },
        "evidence": evidence_summary,
        "orrery_inputs": orrery_summary,
        "publish_command": publish_command,
        "promote_command": promote_command,
    }


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-h5", required=True, type=Path)
    parser.add_argument("--spine-h5", required=True, type=Path)
    parser.add_argument("--certification-json", type=Path)
    parser.add_argument("--build-record-json", required=True, type=Path)
    parser.add_argument("--diagnostics-json", required=True, type=Path)
    parser.add_argument("--seam-gate-report", required=True, type=Path)
    parser.add_argument("--release-cut-gate-json", type=Path)
    parser.add_argument("--score-receipt", required=True, type=Path)
    parser.add_argument("--reform-validation-json", required=True, type=Path)
    parser.add_argument(
        "--candidate-manifest-json",
        required=True,
        type=Path,
        help=(
            "the build's own manifest (rowwise_candidate_manifest.json), whose "
            "Orrery inputs, registered under orrery/ and beside it, the release "
            "manifest lists"
        ),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("releases"))
    parser.add_argument(
        "--check-results",
        action="append",
        default=[],
        type=Path,
        metavar="PART_FILE",
        help=(
            "a part file of the build's check results; give it once for each "
            "part the build and its certification wrote, and build_manifest.json "
            "records each part's policy digest (code.check_parts)"
        ),
    )
    parser.add_argument(
        "--runtime-version",
        action="append",
        default=[],
        type=_runtime_version,
        metavar="PACKAGE=VERSION",
    )
    parser.add_argument(
        ALLOW_MISSING_STAGING,
        action="store_true",
        help=(
            "assemble a run whose progress uploads never reached the staging "
            "repository, which is otherwise refused; build_manifest.json "
            "records the override"
        ),
    )
    args = parser.parse_args(argv)
    args.certification_json = args.certification_json or args.candidate_h5.with_suffix(
        ".release_certification.json"
    )
    args.release_cut_gate_json = (
        args.release_cut_gate_json
        or args.candidate_h5.with_suffix(".release_cut_gates.json")
    )
    distinct = {
        "--candidate-h5": args.candidate_h5,
        "--spine-h5": args.spine_h5,
        "--certification-json": args.certification_json,
        "--build-record-json": args.build_record_json,
        "--diagnostics-json": args.diagnostics_json,
        "--seam-gate-report": args.seam_gate_report,
        "--release-cut-gate-json": args.release_cut_gate_json,
        "--score-receipt": args.score_receipt,
        "--reform-validation-json": args.reform_validation_json,
        "--candidate-manifest-json": args.candidate_manifest_json,
    }
    resolved: dict[Path, str] = {}
    for flag, path in distinct.items():
        canonical = path.resolve()
        if canonical in resolved:
            parser.error(f"{flag} aliases {resolved[canonical]}: {path}")
        resolved[canonical] = flag
    return args


def _spi_public_use_tape_marker(
    build_block: Mapping[str, object],
) -> dict[str, object]:
    """The SPI Public Use Tape marker, rederived from the certified stage list.

    The spine provenance in the certified diagnostics names the stages the spine
    ran; the packaged spec says which of them read the tape. A provenance that
    also records a marker must agree with the rederived one (microcosm#1095).
    """

    provenance = _mapping(
        build_block.get("spine_provenance"), "diagnostics.build.spine_provenance"
    )
    try:
        marker = uk_spi_public_use_tape_marker_for_stage_names(
            [str(stage) for stage in provenance.get("stages") or ()]
        )
        uk_check_spi_public_use_tape_marker(
            provenance.get(UK_SPI_PUBLIC_USE_TAPE_KEY), marker
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc
    return marker


def _runtime_version(value: str) -> tuple[str, str]:
    package, separator, package_version = value.partition("=")
    if not separator or package not in _RUNTIME_PACKAGES or not package_version:
        raise argparse.ArgumentTypeError(
            "expected PACKAGE=VERSION for one of " + ", ".join(_RUNTIME_PACKAGES)
        )
    return package, package_version


def _runtime_versions(
    build_block: Mapping[str, object], overrides: dict[str, str]
) -> dict[str, str]:
    """Runtime pins from the certified diagnostics build block, and only there.

    The seam captures the calibrating environment's versions at solve time
    (``diagnostics.build.runtime``), pinned with the diagnostics bytes by
    ``release_certification.uk.diagnostics_sha256``. An override may re-assert a
    certified value but never replace it: a manifest pin that contradicts the
    certified provenance is an invented environment, which is exactly what the
    release contract cannot detect.
    """

    certified_runtime = _mapping(
        build_block.get("runtime"), "diagnostics.build.runtime"
    )
    runtime: dict[str, str] = {}
    for package in _RUNTIME_PACKAGES:
        value = certified_runtime.get(package)
        if not isinstance(value, str) or not value or value == "unavailable":
            raise SystemExit(
                f"error: diagnostics.build.runtime.{package!r} is missing or "
                "unresolved; the candidate must be re-cut by a seam that "
                "records runtime provenance"
            )
        override = overrides.get(package)
        if override is not None and override != value:
            raise SystemExit(
                f"error: --runtime-version {package}={override} contradicts "
                f"the certified provenance {value}"
            )
        runtime[package] = value
    return runtime


def _diagnostics_code_pin(diagnostics: Mapping[str, object]) -> str:
    build = _mapping(diagnostics.get("build"), "diagnostics.build")
    code_pin = build.get("code_pin")
    if not isinstance(code_pin, str) or not _GIT_COMMIT.fullmatch(code_pin):
        raise SystemExit(
            "error: diagnostics.build.code_pin must be a 40-character lowercase "
            "git commit"
        )
    return code_pin


def _load_json(path: Path, *, label: str) -> Mapping[str, object]:
    return _load_json_bytes(path.read_bytes(), label=label)


def _load_json_bytes(raw: bytes, *, label: str) -> Mapping[str, object]:
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SystemExit(f"error: {label} is not valid JSON: {error}") from error
    return _mapping(payload, label)


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise SystemExit(f"error: {label} must be a JSON object")
    return value


def _require_equal(label: str, actual: object, expected: object) -> None:
    if actual != expected:
        raise SystemExit(f"error: {label} mismatch: {actual!r} != {expected!r}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=1, allow_nan=False), encoding="utf-8"
    )
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
