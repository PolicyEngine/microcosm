"""UK national release-directory assembly and refusal coverage."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shlex
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.country_spec import load_country_spec
from microcosm.build.uk_runtime.local_targets import load_uk_population_contract
from microcosm.build.uk_runtime.national_frame import (
    uk_national_frame,
    uk_release_export_frame,
    write_uk_national_frame,
)
from microcosm.build.uk_runtime.release_certification import (
    compose_uk_release_certification,
)
from microcosm.build.uk_runtime.release_identity import UK_NATIONAL_RELEASE_ID
from microcosm.build.uk_runtime.weight_year import (
    uk_dataset_year_frame,
    uk_weight_projection_factor,
)
from microcosm.data.contract import ReleaseContractError, validate_release_dir
from microcosm.data.registry import DEFAULT_VARIANT, REGISTRY
from microcosm.frame import WeightKind
from test_support.microcosm_build.uk_local_candidate import part_file_document
from test_support.microcosm_build.uk_reform_validation import (
    write_complete_uk_reform_validation,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")


def _load_fixture_module():
    path = _TEST_PATHS.tests / "uk_certification_fixtures.py"
    spec = importlib.util.spec_from_file_location("uk_certification_fixtures", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_FIXTURES = _load_fixture_module()
_green_certification_inputs_fixture = _FIXTURES.green_certification_inputs
sha256 = _FIXTURES.sha256

_SHARED_FIXTURES = (_green_certification_inputs_fixture,)
_CODE_PIN = "5fa48f07436a806ad75ff76fd22cfb8613bddbe0"
#: The stages a national spine runs: the certified provenance names them, and the
#: assembler rederives the SPI Public Use Tape marker from them.
_SPINE_STAGES = tuple(stage.stage for stage in load_country_spec("uk").sources.stages)
_ATTEMPT_ID = "uk-frs-calibration-attempt-20260828T101112Z-1a2b3c4d"


def _load_driver_module():
    root = _TEST_PATHS.repository
    path = root / "tools" / "assemble_uk_release_dir.py"
    spec = importlib.util.spec_from_file_location("assemble_uk_release_dir", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_uk_release_publisher_labels_come_from_target_contract() -> None:
    driver = _load_driver_module()
    contract = load_uk_population_contract()
    expected = {
        provider_id: provider["label"]
        for provider_id, provider in contract["hierarchy"]["providers"].items()
    }

    assert driver._uk_publisher_labels() == expected


def test_national_dataset_filename_mirrors_registry() -> None:
    driver = _load_driver_module()

    assert driver._DATASET_KEY == "microcosm_uk_2024_25"
    assert driver._DATASET_FILENAME == f"{driver._DATASET_KEY}.h5"
    assert REGISTRY[("uk", 2025, DEFAULT_VARIANT)].filename == driver._DATASET_FILENAME


def _frame(weights: list[float], *, weight_kind: WeightKind):
    ids = np.arange(len(weights), dtype="int64")
    return uk_national_frame(
        person=pd.DataFrame(
            {
                "person_id": ids,
                "person_benunit_id": ids,
                "person_household_id": ids,
            }
        ),
        benunit=pd.DataFrame({"benunit_id": ids}),
        household=pd.DataFrame(
            {
                "household_id": ids,
                "household_weight": np.asarray(weights, dtype="float64"),
            }
        ),
        time_period="2024",
        weight_kind=weight_kind,
    )


def _diagnostics(
    spine_sha256: str,
    *,
    runtime: dict | None = None,
    spine_provenance: dict | None = None,
) -> dict:
    return {
        "schema_version": 6,
        "weight_entity": "household",
        "options": {"epochs": 2},
        "target_surface": {
            "schema_version": 1,
            "weight_entity": "household",
            "n_targets": 1,
            "n_records": 2,
            "constraint_matrix": {"rows": 1, "columns": 2, "nnz": 1},
            "sha256": "a" * 64,
            "names_sha256": "b" * 64,
            "values_sha256": "c" * 64,
        },
        "target_registry": {
            "country": "uk",
            "version": "registry-test-v1",
            "n_specs": 1,
        },
        "targets": [
            {
                "name": "ons.population@2024",
                "target_name": "ons.population",
                "period": 2024,
                "entity": "household",
                "target": 2.0,
                "compiled_target": 2.0,
                "initial_estimate": 2.0,
                "final_estimate": 2.0,
                "relative_error": 0.0,
                "source": "synthetic test",
                "measure": {"column": "household_id"},
                "filter": None,
                "metadata": {},
            }
        ],
        "loss_trajectory": [1.0, 0.0],
        "skipped": [],
        "n_records": 2,
        "effective_sample_size": 1.0,
        "top_1pct_weight_share": 1.0,
        "uk_diagnostics": {
            "schema_version": 1,
            "weights": {
                "n_records": 2,
                "positive_weight_records": 1,
                "zero_weight_records": 1,
                "total_weight": 4.0,
                "effective_sample_size": 1.0,
                "ess_fraction": 0.5,
                "median_positive_weight": 4.0,
                "max_weight": 4.0,
                "max_to_median_positive_weight": 1.0,
                "top_1pct_weight_share": 1.0,
            },
            "zero_weight_rows_by_stratum": [
                {
                    "stratum": {"household_is_spi_synthetic": False},
                    "rows": 2,
                    "positive_weight_rows": 1,
                    "zero_weight_rows": 1,
                    "weight_sum": 4.0,
                }
            ],
            "target_pass_rates_by_geography_level": [
                {
                    "geography_level": level,
                    "n_targets": 1 if level == "national" else 0,
                    "n_scored": 1 if level == "national" else 0,
                    "n_skipped": 0,
                    "n_within_10pct": 1 if level == "national" else 0,
                    "pass_rate": 1.0 if level == "national" else None,
                }
                for level in (
                    "national",
                    "region",
                    "country",
                    "local_authority",
                    "constituency",
                )
            ],
        },
        "build": {
            "code_pin": _CODE_PIN,
            "build_id": _ATTEMPT_ID,
            "input_posture": {"tier": "staging_candidate", "sha256": spine_sha256},
            "runtime": dict(_SIGNED_RUNTIME if runtime is None else runtime),
            "spine_provenance": (
                {"stages": list(_SPINE_STAGES)}
                if spine_provenance is None
                else spine_provenance
            ),
        },
    }


_SIGNED_RUNTIME = {
    "python": "3.13.5",
    "policyengine-core": "3.19.0",
    "policyengine-uk": "2.89.0",
    "microcosm-data": "0.1.0",
    "microcosm-build": "0.1.0",
    "microcosm-calibrate": "0.1.0",
}


@pytest.fixture
def assembler_inputs(green_certification_inputs, tmp_path: Path):
    return _build_assembler_inputs(green_certification_inputs, tmp_path)


def _build_assembler_inputs(
    green_certification_inputs,
    tmp_path: Path,
    *,
    spine_frame=None,
    candidate_frame=None,
    runtime=None,
    spine_provenance=None,
):
    pytest.importorskip("tables")  # pandas HDF backend
    pytest.importorskip("h5py")
    candidate = green_certification_inputs["candidate_path"]
    spine = tmp_path / "spine.h5"
    if candidate_frame is None:
        candidate_frame = _frame([0.0, 4.0], weight_kind=WeightKind.CALIBRATED)
    write_uk_national_frame(candidate_frame, candidate)
    if spine_frame is None:
        spine_frame = _frame([1.0, 2.0], weight_kind=WeightKind.DESIGN)
    write_uk_national_frame(spine_frame, spine)

    diagnostics_path = tmp_path / "calibration_diagnostics.json"
    diagnostics_path.write_text(
        json.dumps(
            _diagnostics(
                sha256(spine), runtime=runtime, spine_provenance=spine_provenance
            )
        ),
        encoding="utf-8",
    )
    diagnostics_sha = sha256(diagnostics_path)
    for report_name in ("seam_report_path", "release_cut_report_path"):
        report_path = green_certification_inputs[report_name]
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["release_evidence"]["calibration_diagnostics_sha256"] = diagnostics_sha
        if report_name == "release_cut_report_path":
            report["release_id"] = UK_NATIONAL_RELEASE_ID
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
        )

    candidate_sha = sha256(candidate)
    score_path = green_certification_inputs["score_receipt_path"]
    score = json.loads(score_path.read_text(encoding="utf-8"))
    score["artifacts"]["candidate"].update(
        sha256=candidate_sha, size_bytes=candidate.stat().st_size
    )
    score_path.write_text(json.dumps(score), encoding="utf-8")
    # The reform validation scored this candidate too.
    reform_validation_path = write_complete_uk_reform_validation(
        green_certification_inputs["reform_validation_path"],
        dataset_sha256=candidate_sha,
        release_id=UK_NATIONAL_RELEASE_ID,
    )

    build_record = green_certification_inputs["build_record"]
    build_record.update(
        build_id=_ATTEMPT_ID,
        # The calibration's recorded parent is the spine this fixture writes,
        # in both places the seam records it; the certifier binds the
        # supplied spine to it.
        input_posture={"sha256": sha256(spine)},
        source_pins={
            "input_h5": {"sha256": sha256(spine), "size_bytes": spine.stat().st_size}
        },
        gate_summary={"uk_target_fit": "passed"},
    )
    build_record["spine_provenance"]["rules_engine"] = {
        "name": "policyengine-uk",
        "version": "2.89.0",
    }
    build_record["artifacts"] = {
        "staging_h5": {"sha256": candidate_sha},
        "diagnostics_json": {"sha256": diagnostics_sha},
        "terminal_gate_json": {
            "sha256": sha256(green_certification_inputs["seam_report_path"])
        },
    }
    build_record["staging_delivery"] = {
        "contract_version": 2,
        "enabled": False,
        "mode": "disabled",
        "run_id": None,
        "configured_repository": None,
        "upload_attempts": 0,
        "upload_successes": 0,
        "read_back": "not_requested",
        "last_error_code": None,
        "opt_out_reason": "test fixture deliberately disables staging",
    }

    # Certification records the build record's digest, so the record is
    # written first; the build's commit is the one the diagnostics name.
    build_record_path = tmp_path / "build_record.json"
    build_record_path.write_text(json.dumps(build_record), encoding="utf-8")
    certification_path = tmp_path / "release_certification.json"
    compose_inputs = {
        **green_certification_inputs,
        "release_id": UK_NATIONAL_RELEASE_ID,
        "candidate_name": candidate.stem,
        "candidate_sha256": candidate_sha,
        "spine_sha256": sha256(spine),
        "build_record_sha256": sha256(build_record_path),
        "build_commit": _CODE_PIN,
        "certification_path": certification_path,
    }
    compose_uk_release_certification(**compose_inputs)
    # The build's own manifest, which registers its Orrery inputs under
    # orrery/ beside it; this one registers none.
    candidate_manifest_path = tmp_path / "rowwise_candidate_manifest.json"
    candidate_manifest_path.write_text(
        json.dumps(
            {
                "build_id": _ATTEMPT_ID,
                "outputs": {"dataset": {"sha256": candidate_sha}},
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "releases"
    argv = [
        "--candidate-h5",
        str(candidate),
        "--spine-h5",
        str(spine),
        "--certification-json",
        str(certification_path),
        "--build-record-json",
        str(build_record_path),
        "--diagnostics-json",
        str(diagnostics_path),
        "--seam-gate-report",
        str(green_certification_inputs["seam_report_path"]),
        "--release-cut-gate-json",
        str(green_certification_inputs["release_cut_report_path"]),
        "--score-receipt",
        str(score_path),
        "--reform-validation-json",
        str(reform_validation_path),
        "--candidate-manifest-json",
        str(candidate_manifest_path),
        "--out-dir",
        str(out_dir),
        "--runtime-version",
        "policyengine-core=3.19.0",
    ]
    return {
        "argv": argv,
        "candidate": candidate,
        "candidate_manifest": candidate_manifest_path,
        "spine": spine,
        "diagnostics": diagnostics_path,
        "certification": certification_path,
        "score": score_path,
        "reform_validation": reform_validation_path,
        "out_dir": out_dir,
    }


def test_assemble_green_release_dir(assembler_inputs, capsys) -> None:
    driver = _load_driver_module()
    assert driver.main(assembler_inputs["argv"]) == 0
    summary = json.loads(capsys.readouterr().out)
    release_dir = assembler_inputs["out_dir"] / UK_NATIONAL_RELEASE_ID

    validate_release_dir(release_dir)
    calibration_path = assembler_inputs["candidate"].with_name(
        "microcosm_uk_2024_25_calibration.npz"
    )
    with np.load(calibration_path) as calibration:
        np.testing.assert_array_equal(
            calibration.files,
            [
                "household_weight",
                "initial_household_weight",
            ],
        )
        np.testing.assert_array_equal(calibration["household_weight"], [0.0, 4.0])
        np.testing.assert_array_equal(
            calibration["initial_household_weight"], [1.0, 2.0]
        )
    assert not list(assembler_inputs["candidate"].parent.glob(".*.tmp.npz"))

    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    release_manifest = json.loads((release_dir / "release_manifest.json").read_text())
    assert build_manifest["dataset"]["filename"] == driver._DATASET_FILENAME
    # The fixture candidate was written as solved, never divided for release.
    assert build_manifest["calibration"]["household_weight_year"] == {
        "dataset_year": 2024,
        "basis": "as_solved",
    }
    assert build_manifest["staging"] == {
        "contract_version": 2,
        "enabled": False,
        "mode": "disabled",
        "run_id": None,
        "configured_repository": None,
        "upload_attempts": 0,
        "upload_successes": 0,
        "read_back": "not_requested",
        "last_error_code": None,
        "opt_out_reason": "test fixture deliberately disables staging",
    }
    # The build publishes into its own folder: both manifests name the release
    # and the build (the calibration attempt), and nothing names a tag.
    for manifest in (build_manifest, release_manifest):
        assert (manifest.get("release"), manifest.get("build")) == (
            UK_NATIONAL_RELEASE_ID,
            _ATTEMPT_ID,
        )
        assert not {"build_id", "attempt_id", "cut_tag"} & set(manifest)
    # The assembler ran the release contract's data checks and recorded that
    # it did, so upload checks only the files, their digests and the manifests.
    assert build_manifest["build_checks"] == {
        "schema_version": 1,
        "build": _ATTEMPT_ID,
        "command": "tools/assemble_uk_release_dir.py",
        "overrides": [],
    }
    assert release_manifest["built_at"] == build_manifest["created_at"]
    assert release_manifest["built_with_core_package"]["name"] == "policyengine-core"
    assert release_manifest["built_with_model_package"]["name"] == "policyengine-uk"
    assert release_manifest["default_datasets"] == {"national": driver._DATASET_KEY}
    assert release_manifest["artifacts"][driver._DATASET_KEY]["path"] == (
        driver._DATASET_FILENAME
    )
    assert (
        release_manifest["artifacts"][f"{driver._DATASET_KEY}_calibration"]["path"]
        == f"{driver._DATASET_KEY}_calibration.npz"
    )
    assert not any(
        "revision" in entry for entry in release_manifest["artifacts"].values()
    )
    assert {
        key: entry["role"] for key, entry in release_manifest["artifacts"].items()
    } == {
        driver._DATASET_KEY: "dataset",
        f"{driver._DATASET_KEY}_calibration": "calibration_weights",
        "calibration_diagnostics": "calibration_diagnostics",
        "release_certification": "release_certification",
        "terminal_gates": "terminal_gates",
        "release_cut_gates": "release_cut_gates",
        "spine_gates": "spine_gates",
        "score_vs_reference": "score_vs_reference",
        # The emitter hands the reform validation to the collector by role.
        "reform_validation": "reform_validation",
    }
    assert "dataset_role" not in release_manifest
    # The spine ran the SPI stages, so the release says it rests on the tape,
    # on the microdata's own entry and with the tape's conditions.
    assert release_manifest["artifacts"][driver._DATASET_KEY][
        "spi_public_use_tape_dependent"
    ]
    tape = release_manifest["licensed_data"]["spi_public_use_tape"]
    assert tape["study"] == "SN 9638"
    assert tape["dependent"] is True
    assert "spi_income_band_donors" in tape["stages"]
    assert len(tape["conditions"]) == 2
    assert (
        release_dir / "calibration_diagnostics.json"
    ).read_bytes() == assembler_inputs["diagnostics"].read_bytes()
    assert (
        release_dir / "release_certification.json"
    ).read_bytes() == assembler_inputs["certification"].read_bytes()
    # The release ships the shared record of this build, listed in the
    # release manifest with every other evidence file's kind.
    record = json.loads((release_dir / "release_certification.json").read_text())
    assert (record["kind"], record["country"], record["release"]) == (
        "microcosm_release_certification",
        "uk",
        UK_NATIONAL_RELEASE_ID,
    )
    assert (record["build"], record["build_commit"]) == (_ATTEMPT_ID, _CODE_PIN)
    assert record["build_record"] == {
        "sha256": sha256(assembler_inputs["diagnostics"].parent / "build_record.json")
    }
    listed = release_manifest["artifacts"]["release_certification"]
    assert (listed["path"], listed["kind"], listed["sha256"]) == (
        "release_certification.json",
        "diagnostics",
        sha256(assembler_inputs["certification"]),
    )
    assert (release_dir / "reform_validation.json").read_bytes() == assembler_inputs[
        "reform_validation"
    ].read_bytes()
    assert (summary.get("release"), summary.get("build")) == (
        UK_NATIONAL_RELEASE_ID,
        _ATTEMPT_ID,
    )
    assert "cut_tag" not in summary
    assert summary["release_dir"] == str(release_dir)
    # The commands are rendered shell-safe; parse them back rather than
    # comparing one quoting. The publication lists the build without making
    # it current; the reviewed promotion is the separate second command.
    assert shlex.split(summary["publish_command"]) == [
        "uv",
        "run",
        "microcosm-publish-release-build",
        str(release_dir),
        "--repo-id",
        "policyengine/populace-uk-private",
        "--artifact-root",
        str(assembler_inputs["candidate"].parent),
    ]
    assert shlex.split(summary["promote_command"]) == [
        "uv",
        "run",
        "microcosm-publish-release-build",
        str(release_dir),
        "--repo-id",
        "policyengine/populace-uk-private",
        "--promote",
    ]


#: The UK national release's parts whose own files the assembler reads.
_UK_NATIONAL_BUILD_MANIFEST_PARTS = (
    "calibration",
    "national_feed",
    "national",
    "national_release",
)


def test_uk_national_assembly_records_each_part_s_own_digest(
    assembler_inputs, tmp_path: Path, capsys
) -> None:
    """Tracker task 2.1 · 6: the build manifest's ``code`` names, beside the
    build's commit, each part's policy digest as the file ``--check-results``
    names records it; without the option it names none, as before."""
    digests = {
        part: hashlib.sha256(f"the build's {part} policy".encode()).hexdigest()
        for part in _UK_NATIONAL_BUILD_MANIFEST_PARTS
    }
    argv = list(assembler_inputs["argv"])
    for part, digest in digests.items():
        part_path = tmp_path / f"microcosm_uk_2024_25.{part}.check_results.json"
        part_path.write_text(
            json.dumps(part_file_document(part, policy_sha256=digest)),
            encoding="utf-8",
        )
        argv += ["--check-results", str(part_path)]
    without = list(assembler_inputs["argv"])
    without[without.index("--out-dir") + 1] = str(tmp_path / "without")
    driver = _load_driver_module()

    assert driver.main(argv) == 0
    # The weights file each assembly writes beside the candidate.
    assembler_inputs["candidate"].with_name(
        "microcosm_uk_2024_25_calibration.npz"
    ).unlink()
    assert driver.main(without) == 0
    capsys.readouterr()

    def manifest_code(out_dir: Path) -> dict:
        manifest_path = out_dir / UK_NATIONAL_RELEASE_ID / "build_manifest.json"
        return json.loads(manifest_path.read_text())["code"]

    code = manifest_code(assembler_inputs["out_dir"])
    assert code["git_commit"] == _CODE_PIN
    assert code["check_parts"] == digests
    assert "check_parts" not in manifest_code(tmp_path / "without")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        pytest.param(
            lambda document: document["parts"][0].update(finished=False),
            "is not finished",
            id="unfinished",
        ),
        pytest.param(
            lambda document: document["parts"].append(
                {**document["parts"][0], "part": "spine"}
            ),
            "holds 2 parts",
            id="two_parts",
        ),
    ],
)
def test_uk_national_assembly_refuses_a_part_file_that_is_not_one_finished_part(
    assembler_inputs, tmp_path: Path, change, message: str
) -> None:
    document = part_file_document("national")
    change(document)
    part_path = tmp_path / "microcosm_uk_2024_25.national.check_results.json"
    part_path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises((SystemExit, ValueError), match=message):
        _load_driver_module().main(
            [*assembler_inputs["argv"], "--check-results", str(part_path)]
        )
    assert not (assembler_inputs["out_dir"] / UK_NATIONAL_RELEASE_ID).exists()


def test_an_assembled_national_build_publishes_through_the_emitter(
    assembler_inputs, capsys, monkeypatch
) -> None:
    """The publication checks the assembled directory with the release
    contract itself, not a replaced one, and hands every file over."""
    from microcosm.build import release_publication
    from microcosm.data.contract import (
        BUILD_MANIFEST_FILE_ROLE,
        RELEASE_MANIFEST_FILE_ROLE,
    )
    from test_support.microcosm_build.emitter import FakeEmitterClient

    # The command lists the repository's files to refuse one that still has
    # latest*.json pointer files; here the list is in memory and has none, so
    # the test never queries the private UK repository.
    listed: list[str] = []

    def switched_repository_files(repository: str) -> list[str]:
        listed.append(repository)
        return ["releases.json"]

    monkeypatch.setattr(
        release_publication,
        "_repository_files",
        switched_repository_files,
        raising=False,
    )
    driver = _load_driver_module()
    assert driver.main(assembler_inputs["argv"]) == 0
    capsys.readouterr()
    release_dir = assembler_inputs["out_dir"] / UK_NATIONAL_RELEASE_ID
    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    # The assembler writes the build-folder layout, which names the build.
    assert manifest.get("build") == _ATTEMPT_ID
    client = FakeEmitterClient()

    outcome = release_publication.publish_release_build(
        release_dir,
        artifact_root=assembler_inputs["candidate"].parent,
        client=client,
    )

    assert outcome.published and outcome.succeeded and not outcome.current
    (request,) = client.release_requests
    assert (request.release, request.build, request.release_role) == (
        UK_NATIONAL_RELEASE_ID,
        _ATTEMPT_ID,
        "national",
    )
    assert {item.name: item.role for item in request.files} == {
        "release_manifest.json": RELEASE_MANIFEST_FILE_ROLE,
        "build_manifest.json": BUILD_MANIFEST_FILE_ROLE,
        **{entry["path"]: entry["role"] for entry in manifest["artifacts"].values()},
    }
    folder = f"releases/{UK_NATIONAL_RELEASE_ID}/{_ATTEMPT_ID}"
    published_dataset = client.hub_files[
        ("policyengine/populace-uk-private", f"{folder}/{driver._DATASET_FILENAME}")
    ]
    assert published_dataset == assembler_inputs["candidate"].read_bytes()
    assert listed == ["policyengine/populace-uk-private"]


def test_assemble_preserves_successful_version_2_delivery(
    assembler_inputs, capsys
) -> None:
    record_path = assembler_inputs["diagnostics"].parent / "build_record.json"
    record = json.loads(record_path.read_text())
    delivery = {
        "contract_version": 2,
        "enabled": True,
        "mode": "local_and_remote",
        "run_id": "uk-calibration-run",
        "configured_repository": "policyengine/populace-uk-staging",
        "upload_attempts": 8,
        "upload_successes": 8,
        "read_back": "passed",
        "last_error_code": None,
        "opt_out_reason": None,
    }
    record["staging_delivery"] = delivery
    record_path.write_text(json.dumps(record), encoding="utf-8")

    assert _load_driver_module().main(assembler_inputs["argv"]) == 0
    capsys.readouterr()
    manifest = json.loads(
        (
            assembler_inputs["out_dir"] / UK_NATIONAL_RELEASE_ID / "build_manifest.json"
        ).read_text()
    )

    assert manifest["staging"] == delivery


def test_assemble_refuses_a_build_whose_progress_uploads_never_arrived(
    assembler_inputs, capsys
) -> None:
    """A run whose staging uploads never arrived was never on the staging
    dashboard: the assembler refuses it, leaving no release, unless told to go
    on, and records that it was told."""
    record_path = assembler_inputs["diagnostics"].parent / "build_record.json"
    record = json.loads(record_path.read_text())
    record["staging_delivery"] = {
        "contract_version": 2,
        "enabled": True,
        "mode": "local_and_remote",
        "run_id": "uk-calibration-run",
        "configured_repository": "policyengine/populace-uk-staging",
        "upload_attempts": 3,
        "upload_successes": 0,
        "read_back": "not_requested",
        "last_error_code": "UPLOAD_FAILED",
        "opt_out_reason": None,
    }
    record_path.write_text(json.dumps(record), encoding="utf-8")
    driver = _load_driver_module()
    release_dir = assembler_inputs["out_dir"] / UK_NATIONAL_RELEASE_ID

    with pytest.raises(ReleaseContractError, match="--allow-missing-staging"):
        driver.main(assembler_inputs["argv"])
    assert not release_dir.exists()
    assert not list(assembler_inputs["candidate"].parent.glob("*_calibration.npz"))

    # Certification was given the override too, and its record lists it.
    _rewrite_certification(assembler_inputs, overrides=["--allow-missing-staging"])
    assert driver.main([*assembler_inputs["argv"], "--allow-missing-staging"]) == 0
    capsys.readouterr()
    manifest = json.loads((release_dir / "build_manifest.json").read_text())
    assert manifest["build_checks"]["overrides"] == ["--allow-missing-staging"]


@pytest.mark.parametrize(
    ("recorded", "given"),
    [
        pytest.param([], ["--allow-missing-staging"], id="given-not-recorded"),
        pytest.param(["--allow-missing-staging"], [], id="recorded-not-given"),
    ],
)
def test_assemble_refuses_a_staging_override_the_certification_did_not_take(
    assembler_inputs, recorded, given
) -> None:
    """tools/certify_build.py gives certification and assembly the same
    --allow-missing-staging, so the certification record and the build
    manifest's build_checks record list the same overrides; an assembly given
    other overrides than the record lists is refused, leaving no release."""
    _rewrite_certification(assembler_inputs, overrides=recorded)

    with pytest.raises(SystemExit, match=r"release_certification\.overrides"):
        _load_driver_module().main([*assembler_inputs["argv"], *given])
    assert not (assembler_inputs["out_dir"] / UK_NATIONAL_RELEASE_ID).exists()


_RELEASE_CONTRACT_C1 = (
    paths_for("microcosm-data").tests / "fixtures" / "release_contract" / "v1" / "c1"
)
#: Maps whose keys are data rather than schema: the provider ids of the labels.
_DATA_KEYED_PATHS = frozenset({("publisher_labels",)})


def _json_shape(value: object, path: tuple[str, ...] = ()) -> object:
    """A JSON document's keys and value types, without its values."""

    if isinstance(value, dict):
        if path in _DATA_KEYED_PATHS:
            return {"*": sorted({_json_shape(item) for item in value.values()})}
        return {key: _json_shape(item, (*path, key)) for key, item in value.items()}
    if isinstance(value, list):
        # A list's length is a value, not part of its shape: the golden's SPI
        # Public Use Tape marker names one synthetic stage, while an assembly
        # from the packaged spec names every stage that reads the tape.
        shapes: list[object] = []
        for item in value:
            shape = _json_shape(item, (*path, "[]"))
            if shape not in shapes:
                shapes.append(shape)
        return shapes
    return type(value).__name__


def test_assembled_release_has_the_release_contract_golden_shape(
    assembler_inputs, capsys
) -> None:
    """The C1 golden fixture (docs/release-contract.md) is what this assembler
    ships: a real assembly's manifests match it key for key and type for type,
    and its directory holds exactly the inventory's files."""

    record_path = assembler_inputs["diagnostics"].parent / "build_record.json"
    record = json.loads(record_path.read_text())
    # The golden records a delivered run; a deliberate opt-out has the same keys
    # but null strings, so match the delivery to compare types too.
    golden_build = json.loads(
        (
            _RELEASE_CONTRACT_C1 / UK_NATIONAL_RELEASE_ID / "build_manifest.json"
        ).read_text()
    )
    record["staging_delivery"] = golden_build["staging"]
    record_path.write_text(json.dumps(record), encoding="utf-8")

    assert _load_driver_module().main(assembler_inputs["argv"]) == 0
    capsys.readouterr()
    release_dir = assembler_inputs["out_dir"] / UK_NATIONAL_RELEASE_ID

    for name in ("build_manifest.json", "release_manifest.json"):
        assembled = json.loads((release_dir / name).read_text())
        if name == "build_manifest.json":
            # The golden is the manifest writer's output; the record of the
            # build's own checks is added after the release contract passes.
            assert assembled.pop("build_checks")["command"] == (
                "tools/assemble_uk_release_dir.py"
            )
        golden = json.loads(
            (_RELEASE_CONTRACT_C1 / UK_NATIONAL_RELEASE_ID / name).read_text()
        )
        assert _json_shape(assembled) == _json_shape(golden), name
    inventory = json.loads((_RELEASE_CONTRACT_C1 / "inventory.json").read_text())
    assert (
        sorted(path.name for path in release_dir.iterdir())
        == inventory["release_directory_files"]
    )


#: The file the graph step registers under orrery/ that is not an input the
#: collector takes: the execution evidence index.
_ORRERY_EVIDENCE_INDEX = "execution.evidence.json"


def _orrery_input_key(name: str) -> str:
    """The release manifest's key for the Orrery input in file ``name``."""

    if name == "graph.schema.json":
        return "orrery_schema"
    if name == "graph.execution.json":
        return "orrery_execution_overlay"
    return "orrery_upstream_" + name.removeprefix("upstream-").removesuffix(".json")


def _register_orrery_inputs(assembler_inputs) -> dict[str, bytes]:
    """Write a finished build's Orrery files beside its candidate manifest
    and register each under orrery/, as the graph step does
    (``orrery_inputs.finalize_graph``); return each file's bytes by name."""

    manifest_path = assembler_inputs["candidate_manifest"]
    upstream = [b'{"upstream": "first"}\n', b'{"upstream": "second"}\n']
    files = {
        "graph.schema.json": b'{"schema": "graph"}\n',
        "graph.execution.json": b'{"overlay": "execution"}\n',
        **{
            f"upstream-{hashlib.sha256(body).hexdigest()}.json": body
            for body in upstream
        },
        _ORRERY_EVIDENCE_INDEX: b'{"runs": []}\n',
    }
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, body in files.items():
        (manifest_path.parent / name).write_bytes(body)
        manifest["outputs"][f"orrery/{name}"] = {
            "path": f"/published/build/{name}",
            "sha256": hashlib.sha256(body).hexdigest(),
            "bytes": len(body),
        }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return files


def test_a_finished_build_lists_its_orrery_inputs(
    assembler_inputs, tmp_path: Path, capsys
) -> None:
    """Tracker task 3.1 · 6: a finished national attempt no longer stages its
    own bundle, so the release manifest lists the build's Orrery inputs (its
    graph schema, its execution overlay and each upstream file), with the
    roles a staged bundle gives them, and the release folder holds them. The
    release contract, the verifier's check of each listed file and the
    driver's stage step take them, so the emitter submits them to the
    collector; the evidence index is not among them."""
    from microcosm.build import build_verification
    from microcosm.build.staging_dataset import StagedDatasetBundle, output_role

    files = _register_orrery_inputs(assembler_inputs)
    inputs = {
        name: body for name, body in files.items() if name != _ORRERY_EVIDENCE_INDEX
    }
    driver = _load_driver_module()

    assert driver.main(assembler_inputs["argv"]) == 0
    capsys.readouterr()

    release_dir = assembler_inputs["out_dir"] / UK_NATIONAL_RELEASE_ID
    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    listed = {
        key: entry
        for key, entry in manifest["artifacts"].items()
        if entry["kind"] == "orrery_input"
    }
    assert listed == {
        _orrery_input_key(name): {
            "kind": "orrery_input",
            "path": name,
            "repo_id": driver._REPO_ID,
            "sha256": hashlib.sha256(body).hexdigest(),
            "role": output_role(f"orrery/{name}"),
        }
        for name, body in inputs.items()
    }
    assert sorted(entry["role"] for entry in listed.values()) == [
        "execution_overlay",
        "orrery_schema",
        "orrery_upstream",
        "orrery_upstream",
    ]
    for name, body in inputs.items():
        assert (release_dir / name).read_bytes() == body
    assert not (release_dir / _ORRERY_EVIDENCE_INDEX).exists()

    validate_release_dir(release_dir)
    artifact_root = assembler_inputs["candidate"].parent
    checked = build_verification._data_files(release_dir, manifest, artifact_root)
    assert set(inputs) <= {item["path"] for item in checked}
    bundle = StagedDatasetBundle.from_build_folder(
        release_dir,
        run_id="orrery-inputs-check",
        sidecar_dir=tmp_path / "sidecars",
        artifact_root=artifact_root,
    )
    assert {item.name: item.role for item in bundle.files if item.name in inputs} == {
        name: output_role(f"orrery/{name}") for name in inputs
    }


def test_a_build_without_orrery_inputs_lists_none(assembler_inputs, capsys) -> None:
    """A build whose graph step registered nothing (its graph failed, which
    leaves the dataset's result unchanged) assembles with no Orrery input."""
    driver = _load_driver_module()

    assert driver.main(assembler_inputs["argv"]) == 0
    capsys.readouterr()

    release_dir = assembler_inputs["out_dir"] / UK_NATIONAL_RELEASE_ID
    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    assert not [
        entry
        for entry in manifest["artifacts"].values()
        if entry["kind"] == "orrery_input"
    ]


@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        ("another_build", "candidate manifest build_id"),
        ("another_candidate", "candidate bytes vs the candidate manifest"),
        ("changed_bytes", "graph.schema.json has SHA-256"),
        ("missing_file", "graph.execution.json, which the candidate manifest"),
        ("misnamed_upstream", "is not named for its SHA-256"),
    ],
)
def test_assemble_refuses_a_candidate_manifest_that_is_not_this_build_s(
    assembler_inputs, change: str, refusal: str
) -> None:
    manifest_path = assembler_inputs["candidate_manifest"]
    _register_orrery_inputs(assembler_inputs)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if change == "another_build":
        manifest["build_id"] = "uk-frs-calibration-attempt-another"
    elif change == "another_candidate":
        manifest["outputs"]["dataset"]["sha256"] = "0" * 64
    elif change == "changed_bytes":
        (manifest_path.parent / "graph.schema.json").write_bytes(b"{}\n")
    elif change == "misnamed_upstream":
        body = b'{"upstream": "misnamed"}\n'
        name = f"upstream-{'0' * 64}.json"
        (manifest_path.parent / name).write_bytes(body)
        manifest["outputs"][f"orrery/{name}"] = {
            "path": f"/published/build/{name}",
            "sha256": hashlib.sha256(body).hexdigest(),
            "bytes": len(body),
        }
    else:
        (manifest_path.parent / "graph.execution.json").unlink()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(SystemExit, match=refusal):
        _load_driver_module().main(assembler_inputs["argv"])
    assert not (assembler_inputs["out_dir"] / UK_NATIONAL_RELEASE_ID).exists()


def test_assemble_refuses_candidate_sha_mismatch(assembler_inputs) -> None:
    assembler_inputs["candidate"].write_bytes(
        assembler_inputs["candidate"].read_bytes() + b"tampered"
    )
    with pytest.raises(SystemExit, match="candidate bytes"):
        _load_driver_module().main(assembler_inputs["argv"])


def test_assemble_refuses_candidate_with_wrong_filename(assembler_inputs) -> None:
    candidate = assembler_inputs["candidate"]
    wrongly_named_candidate = candidate.with_name("microcosm_uk_2024.h5")
    wrongly_named_candidate.write_bytes(candidate.read_bytes())
    argv = list(assembler_inputs["argv"])
    argv[argv.index("--candidate-h5") + 1] = str(wrongly_named_candidate)

    with pytest.raises(
        SystemExit,
        match=(
            r"national line's candidate is microcosm_uk_2024_25\.h5 as written by "
            r"tools/build_uk_rowwise_candidate\.py --release-role national"
        ),
    ):
        _load_driver_module().main(argv)


def _rewrite_certification(assembler_inputs, **fields) -> None:
    certification = json.loads(assembler_inputs["certification"].read_text())
    certification.update(fields)
    assembler_inputs["certification"].write_text(json.dumps(certification))


def test_assemble_refuses_an_uncertified_record(assembler_inputs) -> None:
    _rewrite_certification(assembler_inputs, certified=False)
    with pytest.raises(SystemExit, match="certified must be true"):
        _load_driver_module().main(assembler_inputs["argv"])


def test_assemble_refuses_a_record_of_the_old_kind(assembler_inputs) -> None:
    """Certification writes only the shared record now; the assembler takes
    no other kind."""
    _rewrite_certification(assembler_inputs, kind="uk_release_certification")
    with pytest.raises(SystemExit, match=r"release_certification\.kind mismatch"):
        _load_driver_module().main(assembler_inputs["argv"])


def test_assemble_refuses_a_record_of_another_build(assembler_inputs) -> None:
    _rewrite_certification(
        assembler_inputs,
        build="uk-frs-calibration-attempt-20260901T000000Z-deadbeef",
    )
    with pytest.raises(
        SystemExit,
        match=r"release_certification\.build vs certified diagnostics\.build\.build_id",
    ):
        _load_driver_module().main(assembler_inputs["argv"])


def test_assemble_refuses_a_record_built_at_another_commit(assembler_inputs) -> None:
    _rewrite_certification(assembler_inputs, build_commit="f" * 40)
    with pytest.raises(
        SystemExit,
        match=(
            r"release_certification\.build_commit vs certified "
            r"diagnostics\.build\.code_pin"
        ),
    ):
        _load_driver_module().main(assembler_inputs["argv"])


def test_assemble_refuses_non_release_smoke_spine(assembler_inputs) -> None:
    h5py = pytest.importorskip("h5py")
    with h5py.File(assembler_inputs["spine"], mode="r+") as file:
        file.attrs["populace_non_release"] = True
        file.attrs["populace_release_posture"] = "smoke"

    with pytest.raises(SystemExit, match="non-release smoke H5"):
        _load_driver_module().main(assembler_inputs["argv"])


def test_assemble_refuses_non_release_smoke_sidecar(assembler_inputs) -> None:
    assembler_inputs["spine"].with_suffix(".build.json").write_text(
        json.dumps({"non_release": True, "release_posture": "non_release_smoke"}),
        encoding="utf-8",
    )

    with pytest.raises(SystemExit, match="non-release smoke spine sidecar"):
        _load_driver_module().main(assembler_inputs["argv"])


@pytest.mark.parametrize(
    "replacement",
    [
        None,
        {"contract_version": 999},
        {
            "contract_version": 2,
            "enabled": True,
            "mode": "local_and_remote",
            "run_id": "run",
            "configured_repository": None,
            "upload_attempts": 0,
            "upload_successes": 0,
            "read_back": "not_requested",
            "last_error_code": None,
            "opt_out_reason": None,
        },
    ],
)
def test_assemble_refuses_invalid_staging_delivery(
    assembler_inputs, replacement
) -> None:
    record_path = assembler_inputs["diagnostics"].parent / "build_record.json"
    record = json.loads(record_path.read_text())
    if replacement is None:
        del record["staging_delivery"]
    else:
        record["staging_delivery"] = replacement
    record_path.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(SystemExit, match="staging-delivery"):
        _load_driver_module().main(assembler_inputs["argv"])


def test_assemble_refuses_missing_score_receipt(assembler_inputs) -> None:
    assembler_inputs["score"].unlink()
    with pytest.raises(FileNotFoundError, match="score_vs_reference"):
        _load_driver_module().main(assembler_inputs["argv"])


def test_assemble_refuses_a_reform_validation_the_certification_did_not_check(
    assembler_inputs,
) -> None:
    write_complete_uk_reform_validation(
        assembler_inputs["reform_validation"],
        dataset_sha256="0" * 64,
        release_id=UK_NATIONAL_RELEASE_ID,
    )
    with pytest.raises(SystemExit, match="reform validation"):
        _load_driver_module().main(assembler_inputs["argv"])
    assert not (assembler_inputs["out_dir"] / UK_NATIONAL_RELEASE_ID).exists()


def test_assemble_refuses_missing_reform_validation(assembler_inputs) -> None:
    assembler_inputs["reform_validation"].unlink()
    with pytest.raises(FileNotFoundError, match="reform_validation"):
        _load_driver_module().main(assembler_inputs["argv"])


def test_assemble_takes_no_cut_tag(assembler_inputs, capsys) -> None:
    """A build in its own folder has no tag to name."""
    with pytest.raises(SystemExit):
        _load_driver_module().main(
            [
                *assembler_inputs["argv"],
                "--cut-tag",
                f"{UK_NATIONAL_RELEASE_ID}-20260828T101112Z-1a2b3c4d",
            ]
        )
    assert "unrecognized arguments: --cut-tag" in capsys.readouterr().err


def test_assemble_refuses_substituted_spine(assembler_inputs) -> None:
    # A same-shape spine with different weights, with only the uncertified build
    # record's digest updated to match: the certified diagnostics pin must catch
    # the substitution before any NPZ pairing happens.
    write_uk_national_frame(
        _frame([9.0, 9.0], weight_kind=WeightKind.DESIGN),
        assembler_inputs["spine"],
    )
    record_path = assembler_inputs["diagnostics"].parent / "build_record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["input_posture"]["sha256"] = sha256(assembler_inputs["spine"])
    record_path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SystemExit, match="certified diagnostics.build.input_posture"):
        _load_driver_module().main(assembler_inputs["argv"])


def test_assemble_refuses_build_record_attempt_id_tamper(assembler_inputs) -> None:
    record_path = assembler_inputs["diagnostics"].parent / "build_record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["build_id"] = "uk-frs-calibration-attempt-20260901T000000Z-deadbeef"
    record_path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SystemExit, match="certified diagnostics.build.build_id"):
        _load_driver_module().main(assembler_inputs["argv"])


def test_assemble_labels_weights_written_at_the_dataset_year(
    green_certification_inputs, tmp_path: Path
) -> None:
    """microcosm#796 A19: the NPZ pairs with the H5 it ships beside, so it
    carries the dataset-year weights and the build manifest says so."""
    released = uk_dataset_year_frame(
        _frame([0.0, 4.0], weight_kind=WeightKind.CALIBRATED), solve_year=2025
    )
    inputs = _build_assembler_inputs(
        green_certification_inputs, tmp_path, candidate_frame=released
    )
    driver = _load_driver_module()

    assert driver.main(inputs["argv"]) == 0

    release_dir = inputs["out_dir"] / UK_NATIONAL_RELEASE_ID
    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    assert build_manifest["calibration"]["household_weight_year"] == {
        "dataset_year": 2024,
        "basis": "dataset_year",
    }
    calibration_path = inputs["candidate"].with_name(
        "microcosm_uk_2024_25_calibration.npz"
    )
    with np.load(calibration_path) as calibration:
        np.testing.assert_array_equal(
            calibration["household_weight"],
            np.asarray([0.0, 4.0]) / uk_weight_projection_factor(2024, 2025),
        )


def test_assemble_pairs_a_renumbered_release_with_its_spine(
    green_certification_inputs, tmp_path: Path
) -> None:
    """microcosm#1194: the release renumbers its identifiers, so the row
    pairing with the spine stands on the build identifiers it keeps."""
    ids = np.asarray([5, 6], dtype="int64")

    def frame(weights, weight_kind):
        return uk_national_frame(
            person=pd.DataFrame(
                {
                    "person_id": ids,
                    "person_benunit_id": ids,
                    "person_household_id": ids,
                }
            ),
            benunit=pd.DataFrame({"benunit_id": ids}),
            household=pd.DataFrame({"household_id": ids}),
            time_period="2024",
            weight_kind=weight_kind,
            household_weights=np.asarray(weights, dtype="float64"),
        )

    released = uk_release_export_frame(frame([0.0, 4.0], WeightKind.CALIBRATED))
    assert released.table("household")["household_id"].tolist() == [1, 2]
    inputs = _build_assembler_inputs(
        green_certification_inputs,
        tmp_path,
        candidate_frame=released,
        spine_frame=frame([1.0, 2.0], WeightKind.DESIGN),
    )

    assert _load_driver_module().main(inputs["argv"]) == 0


def test_assemble_refuses_spine_with_different_household_count(
    green_certification_inputs, tmp_path: Path
) -> None:
    # The whole fixture chain signs the mismatched spine coherently, so the
    # row-alignment check itself is what refuses.
    inputs = _build_assembler_inputs(
        green_certification_inputs,
        tmp_path,
        spine_frame=_frame([1.0, 2.0, 3.0], weight_kind=WeightKind.DESIGN),
    )
    with pytest.raises(SystemExit, match="misaligned.*2 vs 3 household rows"):
        _load_driver_module().main(inputs["argv"])


def test_assemble_refuses_spine_with_different_household_ids(
    green_certification_inputs, tmp_path: Path
) -> None:
    ids = np.asarray([5, 6], dtype="int64")
    inputs = _build_assembler_inputs(
        green_certification_inputs,
        tmp_path,
        spine_frame=uk_national_frame(
            person=pd.DataFrame(
                {
                    "person_id": ids,
                    "person_benunit_id": ids,
                    "person_household_id": ids,
                }
            ),
            benunit=pd.DataFrame({"benunit_id": ids}),
            household=pd.DataFrame(
                {
                    "household_id": ids,
                    "household_weight": np.asarray([1.0, 2.0], dtype="float64"),
                }
            ),
            time_period="2024",
            weight_kind=WeightKind.DESIGN,
        ),
    )
    with pytest.raises(SystemExit, match="misaligned.*household ids differ"):
        _load_driver_module().main(inputs["argv"])


def test_assemble_refuses_runtime_override_contradicting_provenance(
    assembler_inputs,
) -> None:
    with pytest.raises(SystemExit, match="contradicts the certified provenance"):
        _load_driver_module().main(
            [
                *assembler_inputs["argv"],
                "--runtime-version",
                "policyengine-uk=9.99.0",
            ]
        )


def test_assemble_refuses_unresolved_runtime_provenance(
    green_certification_inputs, tmp_path: Path
) -> None:
    """A seam that could not resolve the engine's version signs
    ``unavailable``; the assembler refuses to pin a runtime it cannot
    authenticate, the packaging backstop behind the certifier's own refusal
    of a fence projected without an engine."""

    inputs = _build_assembler_inputs(
        green_certification_inputs,
        tmp_path,
        runtime={**_SIGNED_RUNTIME, "policyengine-uk": "unavailable"},
    )
    with pytest.raises(SystemExit, match="missing or unresolved"):
        _load_driver_module().main(inputs["argv"])


def test_assemble_refuses_existing_destination(assembler_inputs, capsys) -> None:
    driver = _load_driver_module()
    assert driver.main(assembler_inputs["argv"]) == 0
    capsys.readouterr()
    with pytest.raises(SystemExit, match="already exists"):
        driver.main(assembler_inputs["argv"])


def test_assemble_late_failure_leaves_no_partial_release(
    assembler_inputs, monkeypatch
) -> None:
    driver = _load_driver_module()

    def _explode(_release_dir, **_options):
        raise RuntimeError("late validation failure")

    monkeypatch.setattr(driver, "complete_build_checks", _explode)
    with pytest.raises(RuntimeError, match="late validation failure"):
        driver.main(assembler_inputs["argv"])
    out_dir = assembler_inputs["out_dir"]
    assert not (out_dir / UK_NATIONAL_RELEASE_ID).exists()
    assert not list(out_dir.glob(".assemble-*"))
    assert not list(assembler_inputs["candidate"].parent.glob("*_calibration.npz"))
    # The NPZ stages beside its destination as a dotted temp file; a late
    # failure must clean that up too.
    assert not list(assembler_inputs["candidate"].parent.glob(".*.tmp.npz"))


def test_assemble_refuses_reserialized_diagnostics(assembler_inputs) -> None:
    diagnostics = json.loads(assembler_inputs["diagnostics"].read_text())
    assembler_inputs["diagnostics"].write_text(
        json.dumps(diagnostics, indent=4), encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="diagnostics bytes"):
        _load_driver_module().main(assembler_inputs["argv"])


def test_assemble_refuses_a_recorded_spi_marker_its_stages_contradict(
    green_certification_inputs, tmp_path: Path
) -> None:
    inputs = _build_assembler_inputs(
        green_certification_inputs,
        tmp_path,
        spine_provenance={
            "stages": list(_SPINE_STAGES),
            "spi_public_use_tape": {
                "study": "SN 9638",
                "dependent": False,
                "stages": [],
                "conditions": [],
            },
        },
    )
    with pytest.raises(SystemExit, match="disagrees with the stages"):
        _load_driver_module().main(inputs["argv"])


def test_assemble_refuses_a_spine_stage_the_spec_does_not_declare(
    green_certification_inputs, tmp_path: Path
) -> None:
    inputs = _build_assembler_inputs(
        green_certification_inputs,
        tmp_path,
        spine_provenance={"stages": [*_SPINE_STAGES, "unknown_stage"]},
    )
    with pytest.raises(SystemExit, match="declares no stage"):
        _load_driver_module().main(inputs["argv"])
